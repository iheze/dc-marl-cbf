"""
MADDPG baseline agent.

Multi-Agent Deep Deterministic Policy Gradient (MADDPG).
Centralised critic + decentralised actors, no safety constraints.

Key enhancements over basic implementation:
  - Ornstein-Uhlenbeck (OU) noise process for temporally-correlated exploration
  - Full experience replay buffer with uniform sampling
  - Gradient clipping for training stability
  - Warmup phase with random action collection
  - Polyak averaging (soft target updates)
  - Per-agent actor networks with shared centralised critic

MADDPG uses the "centralised training, decentralised execution" paradigm:
  - During training: critic has access to all agents' obs and actions
  - During execution: each actor only needs its own observation

Paper reference: Section 5 (Baselines) — standard multi-agent RL
without safety constraints (no CBF-QP filter).

Reference:
    Lowe, R., et al. (2017). Multi-agent actor-critic for mixed
    cooperative-competitive environments. NeurIPS 2017.
"""
from __future__ import annotations

import time
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from typing import Dict, Tuple, Any, List, Optional

from ..config import TrainConfig
from ..utils import ReplayBuffer, soft_update


# ──────────────────────────────────────────────
# Ornstein-Uhlenbeck noise process
# ──────────────────────────────────────────────

class OUNoise:
    """Ornstein-Uhlenbeck process for temporally-correlated exploration.

    The OU process generates noise with temporal correlation, which is
    beneficial for exploration in continuous control tasks:
        dx = θ(μ - x)dt + σdW

    where:
        θ: mean reversion rate (how quickly noise reverts to mean)
        μ: long-run mean (typically 0)
        σ: volatility (noise magnitude)
        dW: Wiener process (Gaussian noise)

    The discrete update is:
        x_{t+1} = x_t + θ(μ - x_t) + σ * N(0, 1)

    This produces smoother exploration than independent Gaussian noise,
    helping agents discover temporally-extended strategies.

    Args:
        action_dim: Dimension of the action space.
        theta: Mean reversion rate (default: 0.15).
        mu: Long-run mean (default: 0.0).
        sigma: Volatility / noise scale (default: 0.2).
        dt: Time step scale (default: 1e-2).
    """

    def __init__(
        self,
        action_dim: int,
        theta: float = 0.15,
        mu: float = 0.0,
        sigma: float = 0.2,
        dt: float = 1e-2,
    ) -> None:
        self.action_dim = action_dim
        self.theta = theta
        self.mu = mu
        self.sigma = sigma
        self.dt = dt
        self.state = np.ones(action_dim, dtype=np.float32) * mu

    def reset(self) -> None:
        """Reset the OU process state to the mean."""
        self.state = np.ones(self.action_dim, dtype=np.float32) * self.mu

    def sample(self) -> np.ndarray:
        """Sample noise from the OU process.

        Returns:
            noise: (action_dim,) OU noise sample.
        """
        dx = self.theta * (self.mu - self.state) * self.dt + \
             self.sigma * np.sqrt(self.dt) * np.random.randn(self.action_dim)
        self.state = self.state + dx
        return self.state.copy()


# ──────────────────────────────────────────────
# Network architectures
# ──────────────────────────────────────────────

class _Actor(nn.Module):
    """Deterministic actor for MADDPG.

    Maps local observation to deterministic action:
        π_i(o_i) → a_i

    Architecture: 3-layer MLP with Tanh output.
    Layer normalisation for training stability.

    Args:
        obs_dim: Dimension of agent's local observation.
        act_dim: Dimension of the action space.
        hidden_dim: Hidden layer width (default: 128).
    """

    def __init__(self, obs_dim: int, act_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, act_dim),
            nn.Tanh(),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        """Xavier uniform init for hidden layers, small init for output."""
        for module in self.net.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        # Small init for output layer (last Linear is at index -2, before Tanh)
        nn.init.xavier_uniform_(self.net[-2].weight, gain=0.01)
        nn.init.zeros_(self.net[-2].bias)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """Compute deterministic action.

        Args:
            obs: (batch, obs_dim) local observations.

        Returns:
            action: (batch, act_dim) deterministic actions in [-1, 1].
        """
        return self.net(obs)


class _Critic(nn.Module):
    """Centralised critic for MADDPG.

    Takes joint observations and actions of ALL agents:
        Q(s, a_1, ..., a_N) → scalar value

    This centralised critic enables credit assignment in both
    cooperative and competitive settings.

    Architecture: 3-layer MLP processing concatenated (obs, actions).

    Args:
        n_agents: Number of agents.
        obs_dim: Per-agent observation dimension.
        act_dim: Per-agent action dimension.
        hidden_dim: Hidden layer width (default: 128).
    """

    def __init__(
        self, n_agents: int, obs_dim: int, act_dim: int, hidden_dim: int = 128
    ) -> None:
        super().__init__()
        input_dim = n_agents * (obs_dim + act_dim)
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 1),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        """Xavier uniform init for all layers."""
        for module in self.net.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        nn.init.xavier_uniform_(self.net[-1].weight, gain=0.01)

    def forward(
        self, joint_obs: torch.Tensor, joint_actions: torch.Tensor
    ) -> torch.Tensor:
        """Compute Q-value for joint (obs, actions).

        Args:
            joint_obs: (batch, n_agents * obs_dim) concatenated observations.
            joint_actions: (batch, n_agents * act_dim) concatenated actions.

        Returns:
            q_value: (batch, 1) scalar Q-value.
        """
        x = torch.cat([joint_obs, joint_actions], dim=-1)
        return self.net(x)


# ──────────────────────────────────────────────
# MADDPG Agent
# ──────────────────────────────────────────────

class MADDPGAgent:
    """Multi-Agent DDPG baseline (no safety constraints).

    Each agent has its own actor; a single centralised critic conditions
    on all agents' observations and actions. Exploration is driven by
    OU noise for temporally-correlated action perturbations.

    Training procedure:
      1. Warmup phase: collect transitions with random actions
      2. Sample mini-batches from replay buffer
      3. Update critic with TD target from target networks
      4. Update actor with deterministic policy gradient
      5. Soft-update target networks via Polyak averaging

    Key differences from DC-MARL-CBF:
      - No CBF-QP safety filter
      - No GNN-based agent interaction modeling
      - No dual decomposition for constraints
      - Off-policy (vs on-policy for DC-MARL-CBF)

    Args:
        env: Environment instance.
        config: TrainConfig.
    """

    # [Fix-P3] 训练超参数默认值抽出为类常量并加注释，避免魔法数字散落
    TAU: float = 0.005            # Polyak 软更新系数（目标网络更新速率）
    BATCH_SIZE: int = 256         # 回放缓冲采样的 mini-batch 大小
    WARMUP_STEPS: int = 1000      # 回放预热步数：buffer 不足此值时跳过梯度更新
    NOISE_DECAY: float = 0.995    # OU 噪声每 episode 衰减率
    NOISE_MIN: float = 0.05       # 噪声下限（保持一定探索）

    def __init__(self, env, config: TrainConfig) -> None:
        self.env = env
        self.config = config
        self.device = torch.device(config.device)
        self.n_agents = env.n_agents
        self.obs_dim = env.obs_dim
        self.act_dim = env.act_dim
        self.name = "maddpg"

        # [Fix-P1] 位置维度：env.positions 列数（grid2d/warehouse/mujoco=2, uav3d=3）。
        # 此前 evaluate() 硬编码 obs[:, :2]，UAV3D 的 z 轴被截断。
        if hasattr(env, "positions") and env.positions.shape[1] in (2, 3):
            self.pos_dim = env.positions.shape[1]
        else:
            self.pos_dim = 2 if env.obs_dim < 8 else 3

        h = config.gnn_hidden_dim

        # ── Per-agent actors + targets ──
        self.actors = nn.ModuleList([
            _Actor(self.obs_dim, self.act_dim, h) for _ in range(self.n_agents)
        ]).to(self.device)
        self.target_actors = nn.ModuleList([
            _Actor(self.obs_dim, self.act_dim, h) for _ in range(self.n_agents)
        ]).to(self.device)

        # ── Centralised critic + target ──
        self.critic = _Critic(self.n_agents, self.obs_dim, self.act_dim, h).to(self.device)
        self.target_critic = _Critic(self.n_agents, self.obs_dim, self.act_dim, h).to(self.device)

        # Copy params to targets
        for a, ta in zip(self.actors, self.target_actors):
            ta.load_state_dict(a.state_dict())
        self.target_critic.load_state_dict(self.critic.state_dict())

        # Optimizers
        self.actor_optim = optim.Adam(self.actors.parameters(), lr=config.policy_lr)
        self.critic_optim = optim.Adam(self.critic.parameters(), lr=config.value_lr)

        # Exploration noise (OU process per agent)
        self.ou_noise = [
            OUNoise(self.act_dim, theta=0.15, mu=0.0, sigma=0.2)
            for _ in range(self.n_agents)
        ]

        # Replay buffer
        self.buffer = ReplayBuffer(capacity=100_000)

        # Training hyperparameters
        self.gamma = config.discount_factor
        # [Fix-P3] 默认值统一由类常量提供（保留实例属性便于外部访问）
        self.tau = self.TAU                 # Polyak averaging coefficient
        self.batch_size = self.BATCH_SIZE   # mini-batch size for updates
        self.warmup_steps = self.WARMUP_STEPS  # 回放缓冲预热步数
        self.max_grad_norm = config.max_grad_norm
        self.noise_decay = self.NOISE_DECAY  # OU noise decay per episode
        self.noise_min = self.NOISE_MIN      # minimum noise scale

        self.iteration = 0
        self._noise_scale = 1.0       # current noise scale (decays over time)

    # ──────────────────────────────────────────
    # Action selection
    # ──────────────────────────────────────────

    def select_action(
        self, obs: np.ndarray, neighbors: np.ndarray,
        global_state: np.ndarray, deterministic: bool = False,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Select actions for all agents.

        During training (deterministic=False): adds OU noise for exploration.
        During evaluation (deterministic=True): uses pure actor output.

        Args:
            obs: (n_agents, obs_dim) observations.
            neighbors: (n_agents, max_neighbors) neighbor indices.
            global_state: (state_dim,) global state.
            deterministic: If True, no exploration noise.

        Returns:
            actions: (n_agents, act_dim) actions.
            info: Dict with value and log_prob (zeros for DDPG).
        """
        with torch.no_grad():
            obs_t = torch.FloatTensor(obs).to(self.device)
            actions = []
            for i, actor in enumerate(self.actors):
                a = actor(obs_t[i:i+1]).squeeze(0)
                if not deterministic:
                    # Add OU noise scaled by current noise level
                    noise = self.ou_noise[i].sample() * self._noise_scale
                    a = a + torch.FloatTensor(noise).to(self.device)
                    a = torch.clamp(a, -1.0, 1.0)  # clip to valid range
                actions.append(a)
            actions = torch.stack(actions).cpu().numpy()

        info = {"value": 0.0, "log_prob": np.zeros(self.n_agents)}
        return actions, info

    def decay_noise(self) -> None:
        """Decay exploration noise after each episode.

        Multiplicatively decays the OU noise scale:
            σ_k = σ_k * noise_decay
        with a minimum floor to maintain some exploration.
        """
        self._noise_scale = max(self.noise_min, self._noise_scale * self.noise_decay)
        for noise in self.ou_noise:
            noise.reset()

    # ──────────────────────────────────────────
    # Training update
    # ──────────────────────────────────────────

    def update(self, transitions: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """MADDPG training update (off-policy via experience replay).

        Procedure:
          1. Push the current rollout's transitions into the replay buffer
          2. Warmup: skip gradient updates until the buffer is warm
          3. Sample mini-batches from the replay buffer and update
          4. Soft-update target networks (Polyak averaging)
          5. Decay exploration noise (once per episode boundary)

        The critic loss is:
            L_critic = E[(Q(s, a) - y)^2]
            where y = r + γ(1-d) Q_target(s', a'_target)

        The actor loss is:
            L_actor = -E[Q(s, a_1, ..., π_i(o_i), ..., a_N)]

        Args:
            transitions: Dict of batched transition tensors
                (keys: obs/actions/rewards/next_obs/dones，可含 constraint_cost 等)。

        Returns:
            metrics: Dict with critic_loss, actor_loss, grad_norms.
        """
        # [Fix-P1] 经验回放接入：将本迭代 rollout 的每条 transition 写入 buffer。
        # 原实现从未调用 buffer.push/sample，update() 直接消费单条 rollout，
        # 使 batch_size/warmup_steps 完全失效，失去 off-policy 性质。
        obs = transitions["obs"]
        actions = transitions["actions"]
        rewards = transitions["rewards"]
        next_obs = transitions["next_obs"]
        dones = transitions["dones"]
        push_kwargs: Dict[str, torch.Tensor] = {}
        if "constraint_cost" in transitions:
            push_kwargs["constraint_cost"] = transitions["constraint_cost"]
        # [Fix-P2] 若训练流程提供了 truncated 掩码，一并存入 buffer，
        # 供 TD target 区分截断（truncated 按未终止处理）。
        if "truncated" in transitions:
            push_kwargs["truncated"] = transitions["truncated"]
        self.buffer.push(obs, actions, rewards, next_obs, dones, **push_kwargs)

        # [Fix-P1] 预热：buffer 未积累足够数据（warmup_steps）前跳过梯度更新，
        # 首次训练需先积累 warmup 数据
        if len(self.buffer) < self.warmup_steps:
            self.iteration += 1
            self.decay_noise()  # [Fix-P2] 噪声衰减在 episode/iteration 边界调用
            return {
                "critic_loss": 0.0,
                "actor_loss": 0.0,
                "actor_grad_norm": 0.0,
                "critic_grad_norm": 0.0,
                "noise_scale": self._noise_scale,
                "q_value_mean": 0.0,
                "buffer_size": len(self.buffer),
            }

        # [Fix-P1] 从 buffer 随机采样 mini-batch 训练：
        # 每 T 步的 rollout 对应 T//batch_size 次梯度更新（至少 1 次）
        n_updates = max(1, obs.shape[0] // self.batch_size)
        metrics: Dict[str, float] = {}
        for _ in range(n_updates):
            batch = self.buffer.sample(self.batch_size)
            batch = {k: v.to(self.device) for k, v in batch.items()}
            metrics = self._gradient_update(batch)

        self.iteration += 1
        # [Fix-P2] decay_noise 原无调用方：在 episode/iteration 边界调用
        self.decay_noise()
        metrics["noise_scale"] = self._noise_scale
        metrics["buffer_size"] = len(self.buffer)
        return metrics

    def _gradient_update(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """对单个 mini-batch 执行一次 critic + actor 梯度更新。

        [Fix-P1] 从原 update() 抽取的梯度更新逻辑，由 update() 对
        回放缓冲采样的 batch 调用，训练语义与原实现保持一致。

        Args:
            batch: Dict of batched transition tensors (sampled from buffer).

        Returns:
            metrics: Dict with critic_loss, actor_loss, grad_norms.
        """
        # Reshape to per-agent format: (B, n_agents, dim)
        obs_agents = batch["obs"].reshape(-1, self.n_agents, self.obs_dim)
        next_obs_agents = batch["next_obs"].reshape(-1, self.n_agents, self.obs_dim)
        act_agents = batch["actions"].reshape(-1, self.n_agents, self.act_dim)
        # Rewards are already mean-reduced across agents: (B, 1)
        rewards = batch["rewards"]
        if rewards.dim() == 1:
            rewards = rewards.unsqueeze(-1)
        dones = batch["dones"].reshape(-1, 1)

        B = obs_agents.shape[0]

        # ── Critic update ──
        joint_obs = obs_agents.reshape(B, -1)
        joint_act = act_agents.reshape(B, -1)
        q_pred = self.critic(joint_obs, joint_act)

        with torch.no_grad():
            # Target actions from target actors
            next_acts = torch.cat(
                [self.target_actors[i](next_obs_agents[:, i]) for i in range(self.n_agents)],
                dim=-1
            )
            next_joint_obs = next_obs_agents.reshape(B, -1)
            q_target = self.target_critic(next_joint_obs, next_acts)
            # [Fix-P2] 截断（truncated）时刻按未终止处理：
            #   - dones 为全 agent 与门（仅全部到达目标才置 1），(1 - dones) 正确关闭 bootstrap；
            #   - 若 transition 携带 truncated 掩码，truncated 步骤仍应 bootstrap（按未终止）。
            done_mask = (1 - dones)
            if "truncated" in batch:
                truncated = batch["truncated"].reshape(-1, 1).float()
                done_mask = done_mask * (1 - truncated)
            q_target = rewards + self.gamma * done_mask * q_target

        critic_loss = nn.functional.mse_loss(q_pred, q_target)
        self.critic_optim.zero_grad()
        critic_loss.backward()
        nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
        self.critic_optim.step()

        # ── Actor update ──
        # Each actor maximises Q by changing its action
        new_acts = []
        for i, actor in enumerate(self.actors):
            a_i = actor(obs_agents[:, i])
            new_acts.append(a_i)
        new_joint_act = torch.cat(new_acts, dim=-1)
        actor_loss = -self.critic(joint_obs, new_joint_act).mean()

        self.actor_optim.zero_grad()
        actor_loss.backward()
        nn.utils.clip_grad_norm_(self.actors.parameters(), self.max_grad_norm)
        self.actor_optim.step()

        # ── Target network soft update (Polyak averaging) ──
        for a, ta in zip(self.actors, self.target_actors):
            soft_update(ta, a, self.tau)
        soft_update(self.target_critic, self.critic, self.tau)

        # Compute gradient norms for logging
        actor_grad_norm = 0.0
        for p in self.actors.parameters():
            if p.grad is not None:
                actor_grad_norm += p.grad.norm().item() ** 2
        actor_grad_norm = actor_grad_norm ** 0.5

        critic_grad_norm = 0.0
        for p in self.critic.parameters():
            if p.grad is not None:
                critic_grad_norm += p.grad.norm().item() ** 2
        critic_grad_norm = critic_grad_norm ** 0.5

        return {
            "critic_loss": critic_loss.item(),
            "actor_loss": actor_loss.item(),
            "actor_grad_norm": actor_grad_norm,
            "critic_grad_norm": critic_grad_norm,
            "q_value_mean": q_pred.mean().item(),
        }

    # [Fix-P1] save/load：与 dcmarlcbf_agent.save/load 风格一致，
    # 保存网络 + 优化器 state_dict，供 trainer checkpoint 使用
    def save(self, path: str) -> None:
        """Save MADDPG checkpoint with all networks and optimiser states."""
        torch.save({
            "actors": [a.state_dict() for a in self.actors],
            "target_actors": [ta.state_dict() for ta in self.target_actors],
            "critic": self.critic.state_dict(),
            "target_critic": self.target_critic.state_dict(),
            "actor_optimizer": self.actor_optim.state_dict(),
            "critic_optimizer": self.critic_optim.state_dict(),
            "iteration": self.iteration,
        }, path)

    def load(self, path: str) -> None:
        """Load MADDPG checkpoint from file."""
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        for a, sd in zip(self.actors, ckpt["actors"]):
            a.load_state_dict(sd)
        for ta, sd in zip(self.target_actors, ckpt["target_actors"]):
            ta.load_state_dict(sd)
        self.critic.load_state_dict(ckpt["critic"])
        self.target_critic.load_state_dict(ckpt["target_critic"])
        self.actor_optim.load_state_dict(ckpt["actor_optimizer"])
        self.critic_optim.load_state_dict(ckpt["critic_optimizer"])
        self.iteration = ckpt.get("iteration", self.iteration)

    def evaluate(self, env, n_episodes: int = 10) -> Dict[str, float]:
        """Evaluate MADDPG agent over multiple episodes.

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
            # Reset noise for new episode
            for noise in self.ou_noise:
                noise.reset()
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
