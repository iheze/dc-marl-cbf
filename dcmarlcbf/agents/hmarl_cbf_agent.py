"""
HMARL-CBF (Hierarchical MARL + CBF) baseline agent.

Two-level hierarchical architecture for safe multi-agent coordination:
  - High-level policy (every H steps): generates sub-goals for each agent
  - Low-level policy (every step): tracks sub-goals + CBF-QP safety filter

The hierarchy enables temporal abstraction — the high-level policy
plans at a coarser timescale while the low-level controller ensures
reactive safety through CBF-QP filtering.

Architecture details:
  High-level:
    - Input: abstracted local observation (downsampled)
    - Network: 2-layer MLP (hidden=256)
    - Output: sub-goal distribution (Gaussian over goal space)
    - Temporal abstraction: updates sub-goal every H=10 steps

  Low-level:
    - Input: local observation + current sub-goal
    - Network: 3-layer MLP (hidden=128)
    - Output: continuous action
    - Safety: CBF-QP filter with hand-crafted CBF

Paper reference: Section 5 (Baselines) — hierarchical approach
without learned CBF or dual decomposition.

Reference:
    Ding, Y., et al. (2023). Hierarchical MARL for safe multi-agent
    coordination with Control Barrier Functions.
"""
from __future__ import annotations

import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal
from typing import Dict, Tuple, Any, List, Optional

from ..config import TrainConfig
from ..networks.mappo import MAPPOActor, MAPPOCritic
from ..networks.cbf_qp import CBFQPSolver
from ..utils import compute_gae, compute_advantages


class HMARLCBFAgent:
    """Hierarchical MARL + CBF safety filter baseline.

    Two-level architecture:
      - High-level policy: outputs sub-goals (desired velocities/positions)
        at a lower frequency (every H steps)
      - Low-level policy: tracks sub-goals with CBF-QP safety filtering
        at the full control frequency

    The high-level policy uses sparse rewards (sub-goal reached / task
    completion) while the low-level uses dense tracking error rewards.

    Args:
        env: Environment instance.
        config: TrainConfig.
        horizon: H, the temporal abstraction interval (high-level
            decision frequency). Default: 10.
    """

    def __init__(
        self,
        env,
        config: TrainConfig,
        horizon: int = 10,
    ) -> None:
        self.env = env
        self.config = config
        self.device = torch.device(config.device)
        self.n_agents = env.n_agents
        self.obs_dim = env.obs_dim
        self.act_dim = env.act_dim
        self.state_dim = env.state_dim
        self.safety_distance = config.safety_distance
        self.name = "hmarl_cbf"

        # [Fix-P1] 位置维度：env.positions 列数（grid2d/warehouse/mujoco=2, uav3d=3）。
        # 此前 CBF 过滤/evaluate 硬编码 obs[:, :2]，UAV3D 的 z 轴被截断。
        if hasattr(env, "positions") and env.positions.shape[1] in (2, 3):
            self.pos_dim = env.positions.shape[1]
        else:
            self.pos_dim = 2 if env.obs_dim < 8 else 3

        h = config.gnn_hidden_dim
        self.horizon = horizon  # H: high-level decision interval

        # ── High-level policy network ──
        # Input: abstracted observation (obs_dim)
        # Output: sub-goal (act_dim-dimensional, Gaussian)
        self.high_actor = self._build_high_level_actor(self.obs_dim, self.act_dim, 256)
        self.high_critic = MAPPOCritic(self.state_dim, 256).to(self.device)

        # ── Low-level policy network ──
        # Input: observation (obs_dim) + sub-goal (act_dim)
        # Output: continuous action (act_dim)
        low_input_dim = self.obs_dim + self.act_dim  # obs + sub-goal
        self.low_actor = MAPPOActor(low_input_dim, self.act_dim, h).to(self.device)
        self.low_critic = MAPPOCritic(self.state_dim, h).to(self.device)

        # Optimizers
        self.high_actor_optim = optim.Adam(self.high_actor.parameters(), lr=config.policy_lr)
        self.high_critic_optim = optim.Adam(self.high_critic.parameters(), lr=config.value_lr)
        self.low_actor_optim = optim.Adam(self.low_actor.parameters(), lr=config.policy_lr)
        self.low_critic_optim = optim.Adam(self.low_critic.parameters(), lr=config.value_lr)

        # CBF-QP with fixed (hand-crafted) CBF for safety filtering
        self.cbf_qp = CBFQPSolver(n_agents=self.n_agents, action_dim=self.act_dim)

        # RL hyperparameters
        self.gamma = config.discount_factor
        self.gae_lambda = config.gae_lambda
        self.clip_eps = config.trust_region_radius
        self.max_grad_norm = config.max_grad_norm

        # State tracking
        self.iteration = 0
        self._current_subgoals: Optional[torch.Tensor] = None
        self._subgoal_age: int = 0  # steps since last sub-goal update

    def _build_high_level_actor(
        self, obs_dim: int, goal_dim: int, hidden_dim: int
    ) -> nn.Module:
        """Build the high-level sub-goal generator network.

        Architecture: 2-layer MLP with Gaussian output head.
        The network outputs mean and log_std for the sub-goal
        distribution, enabling exploration in sub-goal space.

        Args:
            obs_dim: Input observation dimension.
            goal_dim: Sub-goal dimension (same as act_dim).
            hidden_dim: Hidden layer width.

        Returns:
            High-level actor module.
        """
        class HighLevelActor(nn.Module):
            """High-level policy: obs → sub-goal distribution.

            Outputs Gaussian parameters (mean, log_std) for sub-goals.
            The sub-goal represents a desired velocity or relative
            position target for the low-level controller.
            """
            def __init__(self, obs_dim: int, goal_dim: int, hidden_dim: int):
                super().__init__()
                self.trunk = nn.Sequential(
                    nn.Linear(obs_dim, hidden_dim),
                    nn.ReLU(inplace=True),
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.ReLU(inplace=True),
                )
                self.mean_head = nn.Linear(hidden_dim, goal_dim)
                self.log_std = nn.Parameter(
                    torch.full((goal_dim,), -0.3), requires_grad=True
                )
                # Small output init for stable start
                nn.init.xavier_uniform_(self.mean_head.weight, gain=0.01)
                nn.init.zeros_(self.mean_head.bias)

            def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
                """Compute sub-goal distribution parameters.

                Args:
                    obs: (batch, obs_dim) agent observations.

                Returns:
                    mean: (batch, goal_dim) sub-goal mean.
                    log_std: (goal_dim,) learnable log std.
                """
                feat = self.trunk(obs)
                mean = self.mean_head(feat)
                return mean, self.log_std

            def get_action(
                self, obs: torch.Tensor, deterministic: bool = False
            ) -> Tuple[torch.Tensor, torch.Tensor]:
                """Sample a sub-goal or return the mean.

                Args:
                    obs: (batch, obs_dim) observations.
                    deterministic: If True, return mean sub-goal.

                Returns:
                    sub_goal: (batch, goal_dim) sampled sub-goal.
                    log_prob: (batch,) log probability.
                """
                mean, log_std = self.forward(obs)
                std = log_std.exp()
                if deterministic:
                    return mean, Normal(mean, std).log_prob(mean).sum(dim=-1)
                dist = Normal(mean, std)
                sub_goal = dist.rsample()
                log_prob = dist.log_prob(sub_goal).sum(dim=-1)
                return sub_goal, log_prob

            def log_prob(
                self, obs: torch.Tensor, sub_goal: torch.Tensor
            ) -> torch.Tensor:
                """Compute log prob of a sub-goal under current policy.

                Args:
                    obs: (batch, obs_dim) observations.
                    sub_goal: (batch, goal_dim) sub-goals to evaluate.

                Returns:
                    log_prob: (batch,) log probabilities.
                """
                mean, log_std = self.forward(obs)
                std = log_std.exp()
                return Normal(mean, std).log_prob(sub_goal).sum(dim=-1)

        return HighLevelActor(obs_dim, goal_dim, hidden_dim).to(self.device if hasattr(self, 'device') else torch.device('cpu'))

    # ──────────────────────────────────────────
    # Sub-goal management
    # ──────────────────────────────────────────

    def _update_subgoals(self, obs: np.ndarray, deterministic: bool = False) -> torch.Tensor:
        """Generate new sub-goals using the high-level policy.

        Called every H steps. The high-level policy observes the
        current state and outputs a desired sub-goal for each agent.

        Args:
            obs: (n_agents, obs_dim) current observations.
            deterministic: [Fix-P1] 评估时（deterministic=True）取子目标均值，
                避免随机采样导致评估结果波动；原实现无条件随机采样。

        Returns:
            sub_goals: (n_agents, act_dim) new sub-goals.
        """
        with torch.no_grad():
            obs_t = torch.FloatTensor(obs).to(self.device)
            sub_goals, _ = self.high_actor.get_action(obs_t, deterministic=deterministic)
        self._current_subgoals = sub_goals
        self._subgoal_age = 0
        return sub_goals

    def _compute_subgoal_tracking_error(
        self, obs: np.ndarray, sub_goals: torch.Tensor
    ) -> np.ndarray:
        """Compute dense tracking error reward for low-level policy.

        The tracking error is the negative distance between the
        agent's current velocity and the sub-goal velocity.
        This provides a dense reward signal for the low-level
        controller to learn sub-goal tracking.

        Args:
            obs: (n_agents, obs_dim) current observations.
            sub_goals: (n_agents, act_dim) current sub-goals.

        Returns:
            tracking_rewards: (n_agents,) per-agent tracking rewards.
        """
        n = obs.shape[0]
        tracking_rewards = np.zeros(n, dtype=np.float32)

        sub_goals_np = sub_goals.cpu().numpy() if isinstance(sub_goals, torch.Tensor) else sub_goals

        for i in range(n):
            # Extract current velocity from observation (if available)
            if self.obs_dim >= 6:
                current_vel = obs[i, 4:6]  # assuming [pos, goal, vel, ...]
            else:
                current_vel = np.zeros(2)

            # Tracking error: negative squared distance to sub-goal
            error = np.linalg.norm(current_vel - sub_goals_np[i, :2]) ** 2
            tracking_rewards[i] = -error  # closer to sub-goal = higher reward

        return tracking_rewards

    # ──────────────────────────────────────────
    # CBF-QP safety filtering
    # ──────────────────────────────────────────

    def _apply_cbf_safety_filter(
        self,
        nominal_actions: torch.Tensor,
        obs: np.ndarray,
        neighbors: np.ndarray,
    ) -> torch.Tensor:
        """Apply CBF-QP safety filter to nominal actions.

        Uses a hand-crafted CBF based on pairwise agent distances:
            h_i(s) = min_{j≠i} ||p_i - p_j||^2 - d_safe^2

        The CBF-QP solver finds the closest safe action to the
        nominal action while ensuring h_i >= 0.

        Args:
            nominal_actions: (1, n_agents, act_dim) nominal actions.
            obs: (n_agents, obs_dim) observations.
            neighbors: (n_agents, max_neighbors) neighbor indices.

        Returns:
            safe_actions: (1, n_agents, act_dim) CBF-filtered actions.
        """
        positions = obs[:, :self.pos_dim] if obs.shape[1] >= self.pos_dim \
            else np.zeros((self.n_agents, self.pos_dim))

        # Compute base CBF: h = min_j ||p_i - p_j||^2 - d_safe^2
        diff = positions[:, None, :] - positions[None, :, :]
        dist_sq = np.sum(diff ** 2, axis=-1)
        np.fill_diagonal(dist_sq, np.inf)
        h_base = np.min(dist_sq, axis=1) - self.safety_distance ** 2

        h_val = torch.FloatTensor(h_base).to(self.device).unsqueeze(0)

        # Lie derivative along drift (Lf_h = 0 for static CBF)
        dh_f = torch.zeros_like(h_val)

        # Lie derivative along input (Lg_h = ∂h/∂p_i)
        dh_g = torch.zeros(self.n_agents, self.act_dim, device=self.device)
        for i in range(self.n_agents):
            valid = neighbors[i][neighbors[i] >= 0]
            if len(valid) > 0:
                n_pos = positions[valid]
                d = positions[i] - n_pos
                d_sq = np.sum(d ** 2, axis=-1)
                closest = np.argmin(d_sq)
                ad = min(self.act_dim, d.shape[-1])
                dh_g[i, :ad] = torch.FloatTensor(2.0 * d[closest, :ad]).to(self.device)

        dh_g_batch = dh_g.unsqueeze(0)

        # Class-K function: α(h) = 0.5 * h (linear)
        alpha_h = (0.5 * h_val).clamp(min=0.0)

        # Solve QP
        safe_actions, slack = self.cbf_qp.solve(
            nominal_actions, h_val, dh_f, dh_g_batch, alpha_h
        )
        return safe_actions

    # ──────────────────────────────────────────
    # High-level policy update
    # ──────────────────────────────────────────

    def _update_high_level(
        self,
        obs_batch: torch.Tensor,
        sub_goals_batch: torch.Tensor,
        high_rewards: torch.Tensor,
        high_dones: torch.Tensor,
        high_global_states: Optional[torch.Tensor] = None,
    ) -> Dict[str, float]:
        """Update high-level policy using sub-goal-level rewards.

        Uses sparse rewards: +1 when sub-goal is reached, 0 otherwise.
        PPO update with GAE on the high-level timescale.

        [Fix-P1] 修复原实现的两个问题：
          1. 高层 ratio 无效：原实现把"低层 actor 的 rollout log_prob"当作高层
             策略的旧 log_prob，两个不同策略的密度比较在数学上无意义。现在在
             更新前用高层 actor 参数快照计算旧 log_prob，得到合法 PPO ratio
             r(θ) = π_θ(a)/π_θ_old(a)。
          2. GAE bootstrap 错误：原实现把"低层 critic 的 values"当作高层 GAE
             的基线，却用该基线去更新高层 critic，目标与网络不一致。现在高层
             GAE 的值基线由高层 critic 自身计算。

        Args:
            obs_batch: (T_high, n_agents, obs_dim) high-level observations.
            sub_goals_batch: (T_high, n_agents, act_dim) sub-goals taken.
            high_rewards: (T_high,) high-level rewards.
            high_dones: (T_high,) high-level done flags.

        Returns:
            metrics: Dict with high-level loss info.
        """
        H = obs_batch.shape[0]
        obs_flat = obs_batch.reshape(-1, self.obs_dim)  # (H*N, obs_dim)
        sub_goals_flat = sub_goals_batch.reshape(-1, self.act_dim)  # (H*N, act_dim)

        # GAE for high-level - value baseline from the high-level critic itself
        if high_global_states is not None:
            high_global = high_global_states
            with torch.no_grad():
                high_values = self.high_critic(high_global).squeeze(-1)  # (H,)
                next_val = self.high_critic(high_global[-1:]).detach()   # (1, 1)
        else:
            high_values = torch.zeros(H, device=self.device)
            next_val = torch.zeros(1, device=self.device)
            high_global = None

        # Ensure proper shapes: (H, 1) for GAE
        hr = high_rewards.reshape(H, 1) if high_rewards.dim() == 1 else high_rewards
        hv = high_values.reshape(H, 1) if high_values.dim() == 1 else high_values
        hd = high_dones.reshape(H, 1) if high_dones.dim() == 1 else high_dones

        advantages, returns = compute_gae(
            hr, hv, hd, self.gamma, self.gae_lambda, next_val,
        )
        advantages = compute_advantages(advantages)
        adv_flat = advantages.squeeze(-1).unsqueeze(1).expand(H, self.n_agents).reshape(-1)  # (H*N,)

        # PPO update for high-level actor
        # 用更新前参数快照计算旧 log_prob，得到合法 ratio（见 docstring Fix-P1）
        with torch.no_grad():
            old_lp_flat = self.high_actor.log_prob(obs_flat, sub_goals_flat)  # (H*N,)
        new_lp = self.high_actor.log_prob(obs_flat, sub_goals_flat)
        ratio = torch.exp(new_lp - old_lp_flat)
        surr1 = ratio * adv_flat
        surr2 = torch.clamp(ratio, 1 - self.clip_eps, 1 + self.clip_eps) * adv_flat
        high_policy_loss = -torch.min(surr1, surr2).mean()

        self.high_actor_optim.zero_grad()
        high_policy_loss.backward()
        nn.utils.clip_grad_norm_(self.high_actor.parameters(), self.max_grad_norm)
        self.high_actor_optim.step()

        # High-level critic update
        if high_global is not None:
            v_pred = self.high_critic(high_global).squeeze(-1)
        else:
            v_pred = torch.zeros(H, device=self.device)
        high_value_loss = nn.functional.mse_loss(v_pred, returns.detach().reshape(-1))
        self.high_critic_optim.zero_grad()
        high_value_loss.backward()
        self.high_critic_optim.step()

        return {
            "high_policy_loss": high_policy_loss.item(),
            "high_value_loss": high_value_loss.item(),
        }

    # ──────────────────────────────────────────
    # Low-level policy update
    # ──────────────────────────────────────────

    def _update_low_level_simple(
        self,
        obs_agents: torch.Tensor,
        sub_goals: torch.Tensor,
        actions_agents: torch.Tensor,
        old_log_probs: torch.Tensor,
        rewards: torch.Tensor,
        values: torch.Tensor,
        dones: torch.Tensor,
        states: torch.Tensor,
        next_states: torch.Tensor,
        T: int,
    ) -> Dict[str, float]:
        """Simplified low-level update using per-step GAE and global states."""
        # Augment obs with sub-goals: (T, N, obs_dim+act_dim)
        obs_aug = torch.cat([obs_agents, sub_goals], dim=-1)
        obs_flat = obs_aug.reshape(-1, self.obs_dim + self.act_dim)
        actions_flat = actions_agents.reshape(-1, self.act_dim)

        # GAE using per-step data and global critic
        rewards_2d = rewards.unsqueeze(-1)  # (T, 1)
        values_2d = values.unsqueeze(-1)    # (T, 1)
        dones_2d = dones.unsqueeze(-1)      # (T, 1)
        next_val = self.low_critic(next_states)[-1:].detach()  # (1, 1)
        advantages, returns = compute_gae(
            rewards_2d, values_2d, dones_2d, self.gamma, self.gae_lambda, next_val
        )
        advantages = compute_advantages(advantages)

        # Per-agent log probs
        new_lp_agents, _ = self.low_actor.get_log_prob(obs_flat, actions_flat)
        old_lp_expanded = old_log_probs.unsqueeze(-1).expand(T, self.n_agents).reshape(-1)
        ratio = torch.exp(new_lp_agents - old_lp_expanded)
        adv_expanded = advantages.expand(T, self.n_agents).reshape(-1)
        surr1 = ratio * adv_expanded
        surr2 = torch.clamp(ratio, 1 - self.clip_eps, 1 + self.clip_eps) * adv_expanded
        low_policy_loss = -torch.min(surr1, surr2).mean()

        self.low_actor_optim.zero_grad()
        low_policy_loss.backward()
        nn.utils.clip_grad_norm_(self.low_actor.parameters(), self.max_grad_norm)
        self.low_actor_optim.step()

        # Low-level critic update
        v_pred = self.low_critic(states).squeeze(-1)
        low_value_loss = nn.functional.mse_loss(v_pred, returns.detach().reshape(-1))
        self.low_critic_optim.zero_grad()
        low_value_loss.backward()
        self.low_critic_optim.step()

        return {
            "low_policy_loss": low_policy_loss.item(),
            "low_value_loss": low_value_loss.item(),
        }

    # [Fix-P2] 已删除死代码 _update_low_level：update() 仅调用
    # _update_low_level_simple，旧方法从未被调用且存在形状不一致问题。

    # ──────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────

    def select_action(
        self, obs: np.ndarray, neighbors: np.ndarray,
        global_state: np.ndarray, deterministic: bool = False,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Hierarchical action selection.

        Every H steps: high-level policy generates new sub-goals.
        Every step: low-level policy tracks sub-goals + CBF-QP filter.

        Args:
            obs: (n_agents, obs_dim) observations.
            neighbors: (n_agents, max_neighbors) neighbor indices.
            global_state: (state_dim,) global state.
            deterministic: Whether to use deterministic actions.

        Returns:
            actions: (n_agents, act_dim) safe actions.
            info: Dict with value, log_prob, sub_goal info.
        """
        # High-level: update sub-goals every H steps
        # [Fix-P1] 评估时（deterministic=True）子目标也取均值，避免随机采样
        if self._current_subgoals is None or self._subgoal_age >= self.horizon:
            self._update_subgoals(obs, deterministic=deterministic)

        sub_goals = self._current_subgoals

        # Low-level: compute action conditioned on sub-goal
        with torch.no_grad():
            obs_t = torch.FloatTensor(obs).to(self.device)
            # Augment observation with sub-goal
            obs_aug = torch.cat([obs_t, sub_goals], dim=-1)
            # Low-level policy outputs nominal action
            a_nom, log_prob, _entropy = self.low_actor.get_action(obs_aug, deterministic=deterministic)

            # CBF-QP safety filter
            a_nom_batch = a_nom.unsqueeze(0)
            safe_actions = self._apply_cbf_safety_filter(a_nom_batch, obs, neighbors)
            actions = safe_actions.squeeze(0).cpu().numpy()

            # Value estimate
            state_t = torch.FloatTensor(global_state).to(self.device).unsqueeze(0)
            value = self.low_critic(state_t).squeeze().item()

        self._subgoal_age += 1

        info = {
            "value": value,
            "log_prob": log_prob.cpu().numpy(),
            "sub_goal": sub_goals.cpu().numpy(),
            "sub_goal_age": self._subgoal_age,
        }
        return actions, info

    def update(self, transitions: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """Update both high-level and low-level policies.

        The update procedure:
          1. Low-level: standard PPO update using dense tracking rewards
          2. High-level: PPO update using sparse sub-goal rewards
             (only at every H-th step)

        Args:
            transitions: Dict of batched transition tensors.

        Returns:
            metrics: Combined metrics from both levels.
        """
        batch = {k: v.to(self.device) for k, v in transitions.items()}

        obs_batch = batch["obs"]  # (T, n_agents * obs_dim)
        actions_batch = batch["actions"]
        states = batch["global_states"]        # (T, state_dim)
        next_states = batch["next_global_states"]  # (T, state_dim)
        T = states.shape[0]
        # [Fix-P0] trainer 按 per-agent 存储 log_probs：(T, n_agents)。
        # 原实现按 (T, 1) 使用并直接 reshape(T)，numel 不匹配会崩溃；
        # 现在先 reshape 为 (T, n_agents) 再按 agent 取均值 → (T,)。
        old_log_probs = batch["log_probs"]  # (T, n_agents)
        old_log_probs_step = (
            old_log_probs.reshape(T, self.n_agents).mean(dim=1)
            if old_log_probs.numel() == T * self.n_agents
            else old_log_probs.reshape(T)
        )  # (T,)
        rewards = batch["rewards"]  # (T, 1) summed
        values = batch["values"]    # (T,)
        dones = batch["dones"]      # (T, 1)

        # Reshape to per-agent format for obs/actions
        obs_agents = obs_batch.reshape(T, self.n_agents, self.obs_dim)
        actions_agents = actions_batch.reshape(T, self.n_agents, self.act_dim)

        # Per-step data for GAE (use global states for critic)
        rewards_step = rewards.reshape(T)        # (T,)
        values_step = values.reshape(T)          # (T,)
        dones_step = dones.reshape(T)            # (T,)

        # Generate sub-goals for each timestep (for low-level training)
        with torch.no_grad():
            obs_flat = obs_agents.reshape(-1, self.obs_dim)
            sub_goals_all, _ = self.high_actor.get_action(obs_flat, deterministic=True)
            sub_goals_all = sub_goals_all.reshape(T, self.n_agents, self.act_dim)

        # Low-level update using per-step GAE
        low_metrics = self._update_low_level_simple(
            obs_agents, sub_goals_all, actions_agents,
            old_log_probs_step, rewards_step, values_step, dones_step,
            states, next_states, T
        )

        # High-level update (every H steps — subsample)
        high_indices = list(range(0, T, self.horizon))
        if len(high_indices) > 1:
            high_obs = obs_agents[high_indices]  # (H, n_agents, obs_dim)
            high_sub_goals = sub_goals_all[high_indices]
            # High-level reward: sum of step rewards over horizon
            high_rewards = torch.zeros(len(high_indices), device=self.device)
            for k, idx in enumerate(high_indices):
                end_idx = min(idx + self.horizon, T)
                high_rewards[k] = rewards_step[idx:end_idx].sum()
            high_dones = dones_step[high_indices]  # (H,)

            high_metrics = self._update_high_level(
                high_obs, high_sub_goals, high_rewards, high_dones,
                high_global_states=states[high_indices]
            )
        else:
            high_metrics = {"high_policy_loss": 0.0, "high_value_loss": 0.0}

        self.iteration += 1
        return {**low_metrics, **high_metrics}

    # [Fix-P1] save/load：保存高/低层 actor-critic + 优化器 + iteration。
    def save(self, path: str) -> None:
        """Save HMARL-CBF checkpoint with all networks and optimiser states.

        Args:
            path: Checkpoint file path.
        """
        torch.save({
            "high_actor": self.high_actor.state_dict(),
            "high_critic": self.high_critic.state_dict(),
            "low_actor": self.low_actor.state_dict(),
            "low_critic": self.low_critic.state_dict(),
            "high_actor_optimizer": self.high_actor_optim.state_dict(),
            "high_critic_optimizer": self.high_critic_optim.state_dict(),
            "low_actor_optimizer": self.low_actor_optim.state_dict(),
            "low_critic_optimizer": self.low_critic_optim.state_dict(),
            "iteration": self.iteration,
        }, path)

    def load(self, path: str) -> None:
        """Load HMARL-CBF checkpoint from file.

        Args:
            path: Checkpoint file path.
        """
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.high_actor.load_state_dict(ckpt["high_actor"])
        self.high_critic.load_state_dict(ckpt["high_critic"])
        self.low_actor.load_state_dict(ckpt["low_actor"])
        self.low_critic.load_state_dict(ckpt["low_critic"])
        if "high_actor_optimizer" in ckpt:
            self.high_actor_optim.load_state_dict(ckpt["high_actor_optimizer"])
        if "high_critic_optimizer" in ckpt:
            self.high_critic_optim.load_state_dict(ckpt["high_critic_optimizer"])
        if "low_actor_optimizer" in ckpt:
            self.low_actor_optim.load_state_dict(ckpt["low_actor_optimizer"])
        if "low_critic_optimizer" in ckpt:
            self.low_critic_optim.load_state_dict(ckpt["low_critic_optimizer"])
        self.iteration = ckpt.get("iteration", self.iteration)

    def evaluate(self, env, n_episodes: int = 10) -> Dict[str, float]:
        """Evaluate HMARL-CBF agent over multiple episodes.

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
            # Reset sub-goal state
            self._current_subgoals = None
            self._subgoal_age = self.horizon  # force sub-goal update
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
