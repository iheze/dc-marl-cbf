"""
MAPPO + Lagrangian Relaxation baseline agent.

Uses MAPPO with Lagrangian dual ascent for soft constraint enforcement.
Unlike DC-MARL-CBF, there is no CBF-QP safety filter — safety is
enforced purely through the reward penalty:
    r_safe = r - λ * c(s)
where λ is the Lagrangian multiplier and c(s) is the constraint cost.

Key enhancements:
  - Constraint-specific advantage: independent V_c(s) for cost estimation
  - Multiple Lagrangian update strategies: standard, adaptive, PID
  - Cost limit scheduling: gradual tightening from loose to strict
  - Detailed gradient tracking and convergence monitoring

The Lagrangian approach converts the constrained problem:
    max E[Σ γ^t r_t]  s.t.  E[Σ γ^t c_t] <= d
into the unconstrained dual:
    min_λ max_θ E[Σ γ^t (r_t - λ c_t)] + λ d

Paper reference: Section 5 (Baselines) — Lagrangian relaxation
without CBF safety filter.

Reference:
    Ray, A., Achiam, J., & Amodei, D. (2019). Benchmarking
    Safe Exploration in Deep Reinforcement Learning.
"""
from __future__ import annotations

import time
import math
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal
from typing import Dict, Tuple, Any, List, Optional

from ..config import TrainConfig
from ..networks.mappo import MAPPOActor, MAPPOCritic
from ..utils import compute_gae, compute_advantages


class MAPPOLagrangianAgent:
    """MAPPO with Lagrangian relaxation for safety.

    The Lagrangian multiplier λ is updated via gradient ascent on the
    dual function. Safety is enforced via soft penalty in the reward:
        r_safe = r - λ * c(s)

    Three Lagrangian update strategies are supported:
      1. 'standard': λ ← max(0, λ + η * (C - d))
         Simple gradient ascent on the dual function.
      2. 'adaptive': η adapts based on constraint violation trend
         Uses exponential moving average of violations.
      3. 'pid': Proportional-Integral-Derivative controller
         λ ← Kp*e + Ki*∫e + Kd*de/dt where e = C - d

    Cost limit scheduling:
      - Starts with a loose cost limit (high d)
      - Gradually tightens to the final cost limit (low d)
      - This curriculum helps avoid early training instability

    Key difference from DC-MARL-CBF:
      - No CBF-QP safety filter (safety via reward penalty only)
      - No GNN-CBF learned barrier function
      - No dual decomposition per agent (single global λ)
      - Constraints are soft (can be violated) vs hard (CBF guarantees)

    Args:
        env: Environment instance.
        config: TrainConfig.
        lagrangian_strategy: One of 'standard', 'adaptive', 'pid'.
    """

    def __init__(
        self,
        env,
        config: TrainConfig,
        lagrangian_strategy: str = "standard",
    ) -> None:
        self.env = env
        self.config = config
        self.device = torch.device(config.device)
        self.n_agents = env.n_agents
        self.obs_dim = env.obs_dim
        self.act_dim = env.act_dim
        self.state_dim = env.state_dim
        self.name = "mappo_lagrangian"

        # [Fix-P1] 位置维度：env.positions 列数（grid2d/warehouse/mujoco=2, uav3d=3）。
        # 此前 evaluate() 硬编码 obs[:, :2]，UAV3D 的 z 轴被截断。
        if hasattr(env, "positions") and env.positions.shape[1] in (2, 3):
            self.pos_dim = env.positions.shape[1]
        else:
            self.pos_dim = 2 if env.obs_dim < 8 else 3

        h = config.gnn_hidden_dim
        self.actor = MAPPOActor(self.obs_dim, self.act_dim, h).to(self.device)
        self.critic = MAPPOCritic(self.state_dim, h).to(self.device)

        # Cost value network V_c(s) for constraint cost estimation
        # This is separate from the reward value network V_r(s)
        self.cost_critic = MAPPOCritic(self.state_dim, h).to(self.device)

        self.actor_optim = optim.Adam(self.actor.parameters(), lr=config.policy_lr)
        self.critic_optim = optim.Adam(self.critic.parameters(), lr=config.value_lr)
        self.cost_critic_optim = optim.Adam(self.cost_critic.parameters(), lr=config.value_lr)

        # ── Lagrangian multiplier ──
        self.lagrangian_strategy = lagrangian_strategy
        self.dual_lambda = torch.tensor(0.0, device=self.device, requires_grad=False)
        self.dual_step_size = config.initial_dual_step_size
        self.dual_update_freq = config.dual_update_freq

        # Cost limit and scheduling
        # [Fix-P2] 以下魔法数字为手工标定的安全课程超参：
        #   cost_limit_initial/final：约束成本限额从宽松(0.2)线性收紧到严格(0.05)，
        #     与主算法 dcmarlcbf 的成本限额量级一致（碰撞率量级 ~0.05-0.2）；
        #   cost_limit_warmup=5000：训练步数，超过后限额固定在 final。
        self.cost_limit_initial = 0.2    # initial (loose) cost limit
        self.cost_limit_final = 0.05     # final (strict) cost limit
        self.cost_limit_warmup = 5000    # steps to reach final limit
        self.cost_limit = self.cost_limit_initial

        # PID controller state (for 'pid' strategy)
        # [Fix-P2] PID 增益为手工标定：Kp 主导响应速度，Ki 消除稳态误差，
        #   Kd 阻尼超调；integral 截断到 [-10, 10] 防止积分饱和（anti-windup）。
        self._pid_integral = 0.0
        self._pid_prev_error = 0.0
        self._pid_kp = 1.0      # proportional gain
        self._pid_ki = 0.01     # integral gain
        self._pid_kd = 0.1      # derivative gain

        # Adaptive strategy state
        # [Fix-P2] EMA 平滑系数 0.1：violation 序列的短期趋势估计，
        #   用于在违反上升时放大对偶步长（adaptive_eta 放大系数 5.0 见下方更新函数）。
        self._ema_violation = 0.0   # EMA of constraint violation
        self._ema_alpha = 0.1       # EMA smoothing factor

        # RL hyperparameters
        self.gamma = config.discount_factor
        self.gae_lambda = config.gae_lambda
        self.clip_eps = config.trust_region_radius
        self.max_grad_norm = config.max_grad_norm
        self.entropy_coef = config.entropy_coef

        self.iteration = 0

    # ──────────────────────────────────────────
    # Cost limit scheduling
    # ──────────────────────────────────────────

    def _update_cost_limit(self) -> None:
        """Update cost limit with gradual scheduling.

        Linearly interpolates from initial (loose) to final (strict)
        cost limit over the warmup period:
            d_k = d_init + (d_final - d_init) * min(k / warmup, 1)

        This curriculum approach helps training stability by allowing
        more constraint violations early when the policy is poor.
        """
        progress = min(self.iteration / max(self.cost_limit_warmup, 1), 1.0)
        self.cost_limit = (
            self.cost_limit_initial
            + (self.cost_limit_final - self.cost_limit_initial) * progress
        )

    # ──────────────────────────────────────────
    # Constraint advantage computation
    # ──────────────────────────────────────────

    def _compute_constraint_advantage(
        self,
        states: torch.Tensor,
        next_states: torch.Tensor,
        costs: torch.Tensor,
        dones: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute constraint cost advantage function.

        Uses the independent cost value network V_c(s) to estimate
        the expected cumulative constraint cost. The advantage is:
            A_c(s,a) = Q_c(s,a) - V_c(s)

        This is analogous to the reward advantage but for constraint
        costs, enabling the policy to distinguish between states with
        high vs low constraint costs.

        [Fix-P1] 修复原实现的两个错误：
          1. 基线 cost_values 用 cost_critic 对当前 states 的输出序列 V_c(s_t)，
             替代恒 0 的零基线（零基线使 advantage 退化为原始成本信号）；
          2. bootstrap 用 next_states 的 cost critic 输出 V_c(s_{t+1})，
             替代原实现把当前 states 全部当作 next states 的错误
             （原调用处还把 next_states 误传为 states）。

        Args:
            states: (T, state_dim) global states.
            next_states: (T, state_dim) next global states.
            costs: (T,) per-step constraint costs.
            dones: (T,) termination flags.

        Returns:
            cost_advantages: (T,) normalised cost advantages.
            cost_returns: (T,) cost return targets.
        """
        cost_values = self.cost_critic(states).squeeze(-1).detach()  # (T,)
        if next_states is not None:
            next_cost_values = self.cost_critic(next_states).squeeze(-1).detach()  # (T,)
        else:
            next_cost_values = None
        cost_advantages, cost_returns = compute_gae(
            costs.unsqueeze(0) if costs.dim() == 1 else costs,
            cost_values.unsqueeze(0) if cost_values.dim() == 1 else cost_values,
            dones.unsqueeze(0) if dones.dim() == 1 else dones,
            self.gamma, self.gae_lambda,
            next_cost_values,
        )
        cost_advantages = compute_advantages(cost_advantages)
        return cost_advantages.squeeze(0), cost_returns.squeeze(0)

    # ──────────────────────────────────────────
    # Lagrangian multiplier updates
    # ──────────────────────────────────────────

    def _update_lagrange_multiplier(
        self,
        constraint_cost: float,
        cost_limit: float,
    ) -> Dict[str, float]:
        """Update the Lagrangian multiplier λ.

        Supports three update strategies:

        1. 'standard': Gradient ascent on the dual function
            λ ← max(0, λ + η * (C - d))
            where C is the constraint cost and d is the cost limit.

        2. 'adaptive': Adaptive step size based on violation trend
            Uses EMA of violations to modulate the step size.
            When violations are increasing, step size grows;
            when decreasing, step size shrinks.

        3. 'pid': PID controller on the constraint violation
            λ ← Kp*e + Ki*∫e + Kd*de/dt
            where e = C - d. This provides smooth, stable
            multiplier updates with overshoot damping.

        Args:
            constraint_cost: Current average constraint cost C.
            cost_limit: Current cost limit d.

        Returns:
            metrics: Dict with lambda value, violation, etc.
        """
        violation = constraint_cost - cost_limit

        if self.lagrangian_strategy == "standard":
            # Standard gradient ascent
            self.dual_lambda = torch.clamp(
                self.dual_lambda + self.dual_step_size * violation,
                min=0.0,
            )

        elif self.lagrangian_strategy == "adaptive":
            # Adaptive: modulate step size by EMA violation trend
            self._ema_violation = (
                self._ema_alpha * violation
                + (1 - self._ema_alpha) * self._ema_violation
            )
            # Adaptive step size: larger when violations are growing
            adaptive_eta = self.dual_step_size * (
                1.0 + max(0.0, self._ema_violation) * 5.0
            )
            self.dual_lambda = torch.clamp(
                self.dual_lambda + adaptive_eta * violation,
                min=0.0,
            )

        elif self.lagrangian_strategy == "pid":
            # PID controller
            self._pid_integral += violation
            # Clamp integral to prevent windup
            self._pid_integral = np.clip(self._pid_integral, -10.0, 10.0)
            derivative = violation - self._pid_prev_error
            self._pid_prev_error = violation

            lambda_val = (
                self._pid_kp * violation
                + self._pid_ki * self._pid_integral
                + self._pid_kd * derivative
            )
            self.dual_lambda = torch.tensor(
                max(0.0, lambda_val), device=self.device
            )

        return {
            "dual_lambda": self.dual_lambda.item(),
            "constraint_violation": violation,
            "constraint_cost": constraint_cost,
            "cost_limit": cost_limit,
        }

    # ──────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────

    def select_action(
        self, obs: np.ndarray, neighbors: np.ndarray,
        global_state: np.ndarray, deterministic: bool = False,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Select action using the current policy.

        Note: Unlike DC-MARL-CBF, there is no CBF-QP safety filter.
        Actions are directly output by the policy network.

        Args:
            obs: (n_agents, obs_dim) observations.
            neighbors: (n_agents, max_neighbors) neighbor indices.
            global_state: (state_dim,) global state.
            deterministic: Whether to use the mean action.

        Returns:
            actions: (n_agents, act_dim) sampled actions.
            info: Dict with value, log_prob, lambda.
        """
        with torch.no_grad():
            obs_t = torch.FloatTensor(obs).to(self.device)
            state_t = torch.FloatTensor(global_state).to(self.device).unsqueeze(0)
            action, log_prob, _entropy = self.actor.get_action(obs_t, deterministic=deterministic)
            value = self.critic(state_t).squeeze().item()
        actions = action.cpu().numpy()
        info = {
            "value": value,
            "log_prob": log_prob.cpu().numpy(),
            "dual_lambda": self.dual_lambda.item(),
        }
        return actions, info

    def update(self, transitions: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """MAPPO + Lagrangian update.

        Update procedure:
          1. Compute GAE for reward advantage
          2. Compute constraint advantage using cost critic
          3. PPO policy update with Lagrangian penalty
          4. Critic updates (reward + cost value networks)
          5. Lagrangian multiplier update (dual ascent)

        The total policy loss is:
            L = L_PPO + λ * C(s)
        where L_PPO is the standard PPO surrogate loss and
        C(s) is the constraint cost.

        Args:
            transitions: Dict of batched transition tensors.

        Returns:
            metrics: Combined metrics from all updates.
        """
        batch = {k: v.to(self.device) for k, v in transitions.items()}

        # Use global states for critic (not flattened multi-agent obs)
        states = batch["global_states"]          # (T, state_dim)
        next_states = batch["next_global_states"]  # (T, state_dim)
        T = states.shape[0]
        # Per-agent obs/actions for actor log_prob
        obs_agents = batch["obs"].reshape(T, self.n_agents, self.obs_dim)
        act_agents = batch["actions"].reshape(T, self.n_agents, self.act_dim)
        obs_flat = obs_agents.reshape(T * self.n_agents, self.obs_dim)
        actions_flat = act_agents.reshape(T * self.n_agents, self.act_dim)
        # [Fix-P0] trainer 按 per-agent 存储 log_probs：(T, n_agents)，取 per-step
        # 均值得到 (T,) 才能与 new_log_probs (T,) 计算 ratio；修复前直接
        # reshape(-1) 得到 (T*n_agents,) 与 (T,) 的 new_log_probs 广播错误。
        old_log_probs = (
            batch["log_probs"].reshape(T, self.n_agents).mean(dim=1)
            if batch["log_probs"].numel() == T * self.n_agents
            else batch["log_probs"].reshape(T)
        )  # (T,) per-step 均值
        rewards = batch["rewards"]   # (T, 1) summed across agents
        values = batch["values"]     # (T,) or (T, 1)
        dones = batch["dones"]       # (T, 1)

        # Ensure consistent shapes for GAE: all (T, 1)
        if values.dim() == 1:
            values = values.unsqueeze(-1)
        if rewards.dim() == 1:
            rewards = rewards.unsqueeze(-1)
        if dones.dim() == 1:
            dones = dones.unsqueeze(-1)

        # Update cost limit schedule
        self._update_cost_limit()

        # ── GAE for reward advantage ──
        all_next_values = self.critic(next_states).detach()  # (T, 1)
        # Use the last next_value for bootstrap, and shift the rest for TD targets
        next_value_bootstrap = all_next_values[-1:]  # (1, 1) for final bootstrap
        advantages, returns = compute_gae(
            rewards, values, dones, self.gamma, self.gae_lambda, next_value_bootstrap
        )
        advantages_norm = compute_advantages(advantages)

        # ── Constraint advantage ──
        constraint_cost_batch = batch.get(
            "constraint_cost", torch.zeros_like(rewards)
        )
        cost_advantages, cost_returns = self._compute_constraint_advantage(
            states, next_states,
            constraint_cost_batch.reshape(-1), dones.reshape(-1)
        )

        # ── PPO policy update with Lagrangian penalty ──
        new_log_probs_agents, _ = self.actor.get_log_prob(obs_flat, actions_flat)
        # Average per-agent log_probs back to per-step
        new_log_probs = new_log_probs_agents.reshape(T, self.n_agents).mean(dim=1)  # (T,)
        ratio = torch.exp(new_log_probs - old_log_probs)
        surr1 = ratio * advantages_norm.reshape(-1)
        surr2 = torch.clamp(ratio, 1 - self.clip_eps, 1 + self.clip_eps) * advantages_norm.reshape(-1)
        policy_loss = -torch.min(surr1, surr2).mean()

        # Entropy bonus for exploration
        mean, log_std = self.actor(obs_flat)
        std = log_std.exp()
        dist = Normal(mean, std)
        entropy = dist.entropy().sum(dim=-1).mean()
        entropy_bonus = -self.entropy_coef * entropy

        # [Fix-P1] Lagrangian 惩罚改为带策略梯度的成本 surrogate：λ * E[r(θ) * A_c]
        # （ratio 对新策略可微）。原实现 λ * C(s) 中 C(s) 是 batch 叶子张量
        # （requires_grad=False），backward 时对 actor 不产生任何策略梯度，惩罚
        # 形同虚设。λ 用 detach() 使其只作系数，对偶更新仍在下方单独进行。
        constraint_cost_mean = constraint_cost_batch.mean()
        cost_surrogate = (ratio * cost_advantages.reshape(-1)).mean()
        lagrangian_penalty = self.dual_lambda.detach() * cost_surrogate

        total_loss = policy_loss + entropy_bonus + lagrangian_penalty

        self.actor_optim.zero_grad()
        total_loss.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
        self.actor_optim.step()

        # ── Reward critic update ──
        v_pred = self.critic(states).squeeze(-1)
        value_loss = nn.functional.mse_loss(v_pred, returns.reshape(-1))
        self.critic_optim.zero_grad()
        value_loss.backward()
        nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
        self.critic_optim.step()

        # ── Cost critic update ──
        cv_pred = self.cost_critic(states).squeeze(-1)
        cost_loss = nn.functional.mse_loss(cv_pred, cost_returns.reshape(-1))
        self.cost_critic_optim.zero_grad()
        cost_loss.backward()
        nn.utils.clip_grad_norm_(self.cost_critic.parameters(), self.max_grad_norm)
        self.cost_critic_optim.step()

        # ── Lagrangian multiplier update ──
        self.iteration += 1
        lag_metrics = {}
        if self.iteration % self.dual_update_freq == 0:
            lag_metrics = self._update_lagrange_multiplier(
                constraint_cost_mean.item(), self.cost_limit
            )

        # Compute gradient norm for logging
        grad_norm = 0.0
        for p in self.actor.parameters():
            if p.grad is not None:
                grad_norm += p.grad.norm().item() ** 2
        grad_norm = grad_norm ** 0.5

        return {
            "policy_loss": policy_loss.item(),
            "value_loss": value_loss.item(),
            "cost_loss": cost_loss.item(),
            "constraint_cost": constraint_cost_mean.item(),
            "entropy": entropy.item(),
            "total_loss": total_loss.item(),
            "grad_norm": grad_norm,
            "dual_lambda": self.dual_lambda.item(),
            "cost_limit": self.cost_limit,
            **lag_metrics,
        }

    # [Fix-P1] save/load：参考主算法 dcmarlcbf_agent.save/load，保存
    # actor/critic/cost_critic + 优化器 + 乘子状态（dual_lambda）与 iteration。
    def save(self, path: str) -> None:
        """Save MAPPO-Lagrangian checkpoint with networks, optimisers and multiplier.

        Args:
            path: Checkpoint file path.
        """
        torch.save({
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "cost_critic": self.cost_critic.state_dict(),
            "actor_optimizer": self.actor_optim.state_dict(),
            "critic_optimizer": self.critic_optim.state_dict(),
            "cost_critic_optimizer": self.cost_critic_optim.state_dict(),
            "dual_lambda": self.dual_lambda.item(),
            "iteration": self.iteration,
        }, path)

    def load(self, path: str) -> None:
        """Load MAPPO-Lagrangian checkpoint from file.

        Args:
            path: Checkpoint file path.
        """
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.actor.load_state_dict(ckpt["actor"])
        self.critic.load_state_dict(ckpt["critic"])
        if "cost_critic" in ckpt:
            self.cost_critic.load_state_dict(ckpt["cost_critic"])
        if "actor_optimizer" in ckpt:
            self.actor_optim.load_state_dict(ckpt["actor_optimizer"])
        if "critic_optimizer" in ckpt:
            self.critic_optim.load_state_dict(ckpt["critic_optimizer"])
        if "cost_critic_optimizer" in ckpt:
            self.cost_critic_optim.load_state_dict(ckpt["cost_critic_optimizer"])
        if "dual_lambda" in ckpt:
            self.dual_lambda = torch.tensor(ckpt["dual_lambda"], device=self.device)
        self.iteration = ckpt.get("iteration", self.iteration)

    def evaluate(self, env, n_episodes: int = 10) -> Dict[str, float]:
        """Evaluate MAPPO-Lagrangian agent over multiple episodes.

        Args:
            env: Evaluation environment.
            n_episodes: Number of evaluation episodes.

        Returns:
            Dict of metric name → value.
        """
        collision_rates, success_rates, makespans, costs, inf_times = [], [], [], [], []
        for _ in range(n_episodes):
            obs, info = env.reset()
            n = env.n_agents
            ep_col, ep_steps, total_cost, success = 0, 0, 0.0, False
            for _ in range(env.max_steps):
                positions = obs[:, :self.pos_dim] if obs.shape[1] >= self.pos_dim \
                    else np.zeros((n, self.pos_dim))
                neighbors = env.get_neighbor_graph(positions)
                gs = env.get_global_state()
                t0 = time.time()
                actions, _ = self.select_action(obs, neighbors, gs, deterministic=True)
                inf_times.append((time.time() - t0) * 1000)
                obs, rewards, dones, trunc, si = env.step(actions)
                total_cost += (-rewards.sum())
                ep_col += si.get("collisions", 0)
                ep_steps += 1
                if dones.all() or trunc:
                    success = bool(dones.all())
                    break
            collision_rates.append(ep_col / max(ep_steps, 1))
            success_rates.append(100.0 if success else 0.0)
            makespans.append(ep_steps)
            costs.append(total_cost)
        return {
            "collision_rate": float(np.mean(collision_rates)),
            "success_rate": float(np.mean(success_rates)),
            "makespan": float(np.mean(makespans)),
            "sum_of_costs": float(np.mean(costs)),
            "inference_time_ms": float(np.mean(inf_times)) if inf_times else 0.0,
        }
