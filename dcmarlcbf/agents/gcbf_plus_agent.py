"""
GCBF+ (Graph CBF Plus) baseline agent.

Complete Graph CBF implementation with learned dynamics model.

Key differences from DC-MARL-CBF:
  - No dual decomposition (global CBF, not per-agent)
  - Uses learned dynamics model f_θ(s, a) instead of true dynamics
  - No adaptive CBF correction mechanism
  - Simpler policy update (vanilla PPO, not dual-decomposed)

Architecture:
  1. LearnedDynamics: neural network approximating s_{t+1} = f_θ(s_t, a_t)
     with residual connections and physics-informed regularization
  2. GraphCBF: GNN encoding the global agent interaction graph,
     outputting a global safety scalar h(s)
  3. CBF-QP: uses learned dynamics to compute Lie derivatives
     and filter actions for safety

The learned dynamics model enables model-based safety verification
without requiring access to the true system dynamics.

Paper reference: Section 5 (Baselines) — graph CBF without dual
decomposition or adaptive correction.

Reference:
    Wang, X., et al. (2023). Graph CBF for multi-agent safety
    with learned dynamics models.
"""
from __future__ import annotations

import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from typing import Dict, Tuple, Any, List, Optional

from ..config import TrainConfig
from ..networks.gnn_cbf import GNNCBF
from ..networks.cbf_qp import CBFQPSolver
from ..networks.mappo import MAPPOActor, MAPPOCritic
from ..utils import compute_gae, compute_advantages, ReplayBuffer


class GCBFPlusAgent:
    """Graph CBF + learned dynamics baseline.

    Uses GNN-CBF for safety filtering with a learned dynamics model,
    but without the dual decomposition or adaptive CBF correction
    that DC-MARL-CBF provides.

    The key components are:
      1. Learned dynamics model f_θ(s, a) → s' (for Lie derivatives)
      2. GNN-based CBF h_θ(s) encoding global agent interactions
      3. PPO policy update (no dual variables)
      4. CBF condition loss for training the barrier function

    Args:
        env: Environment instance.
        config: TrainConfig.
    """

    def __init__(self, env, config: TrainConfig) -> None:
        self.env = env
        self.config = config
        self.device = torch.device(config.device)
        self.n_agents = env.n_agents
        self.obs_dim = env.obs_dim
        self.act_dim = env.act_dim
        self.state_dim = env.state_dim
        self.safety_distance = config.safety_distance
        self.name = "gcbf_plus"
        # [Fix-P1] 位置维度：从 env.positions 的列数获取（grid2d/mujoco=2, uav3d=3），
        # 比按 obs_dim 阈值推断更可靠（grid2d 的 obs 含邻居块 obs_dim≥8 但仍是 2D）。
        if hasattr(env, "positions") and env.positions.shape[1] in (2, 3):
            self.pos_dim = env.positions.shape[1]
        else:
            self.pos_dim = 2 if env.obs_dim < 8 else 3
        # 仅 grid2d/uav3d 的 obs 前缀为 [pos, vel, goal]，可安全切片速度；
        # mujoco_safe 的 obs 前缀为 [pos, heading, height]，切片会取到错误字段。
        _env_name = type(env).__name__.lower()
        self._use_vel_obs = any(k in _env_name for k in ("grid2d", "uav3d"))

        h = config.gnn_hidden_dim

        # ── Learned dynamics model ──
        # Input: state (state_dim) + action (n_agents * act_dim)
        # Output: next state (state_dim) or state delta Δs
        dyn_input_dim = self.state_dim + self.n_agents * self.act_dim
        self.dynamics_model = self._build_dynamics_model(
            dyn_input_dim, self.state_dim, hidden_dim=256
        )
        self.dynamics_optim = optim.Adam(self.dynamics_model.parameters(), lr=config.policy_lr)

        # ── GNN-CBF for safety ──
        # Encodes global agent interaction graph → scalar h(s)
        self.gnn_cbf = GNNCBF(
            obs_dim=self.obs_dim, edge_dim=config.gnn_edge_dim,
            n_heads=config.attention_heads, n_layers=config.gnn_layers,
            pos_dim=self.pos_dim,
        ).to(self.device)

        # ── Actor-Critic (standard PPO, no dual decomposition) ──
        self.actor = MAPPOActor(self.obs_dim, self.act_dim, h).to(self.device)
        self.critic = MAPPOCritic(self.state_dim, h).to(self.device)

        self.actor_optim = optim.Adam(self.actor.parameters(), lr=config.policy_lr)
        self.critic_optim = optim.Adam(self.critic.parameters(), lr=config.value_lr)
        self.gnn_cbf_optim = optim.Adam(self.gnn_cbf.parameters(), lr=config.policy_lr)

        # CBF-QP solver
        self.cbf_qp = CBFQPSolver(n_agents=self.n_agents, action_dim=self.act_dim)

        # Replay buffer for dynamics model training
        self.dynamics_buffer = ReplayBuffer(capacity=50_000)

        # RL hyperparameters
        self.gamma = config.discount_factor
        self.gae_lambda = config.gae_lambda
        self.clip_eps = config.trust_region_radius
        self.max_grad_norm = config.max_grad_norm

        # Training state
        self.iteration = 0
        self.dynamics_warmup = 100  # steps before using learned dynamics

    # ──────────────────────────────────────────
    # Learned dynamics model
    # ──────────────────────────────────────────

    def _build_dynamics_model(
        self, input_dim: int, output_dim: int, hidden_dim: int = 256
    ) -> nn.Module:
        """Build the learned dynamics model f_θ(s, a) → s'.

        Architecture: 3-layer MLP with residual connection.
        The network predicts the state change Δs = s_{t+1} - s_t,
        which is easier to learn than absolute next states.

        Physics-informed regularization encourages:
          - Smoothness: Lipschitz continuity of f_θ
          - Consistency: f_θ(s, 0) ≈ s (zero action → no change)

        Args:
            input_dim: Dimension of (state, action) input.
            output_dim: Dimension of state output.
            hidden_dim: Hidden layer width.

        Returns:
            Dynamics model module.
        """
        class LearnedDynamics(nn.Module):
            """Neural network dynamics model with residual connection.

            Predicts Δs = f_θ(s, a) such that s_{t+1} = s_t + Δs.
            The residual formulation makes it easier to learn near-identity
            dynamics and provides a natural prior that zero action → no change.
            """

            def __init__(self, input_dim: int, output_dim: int, hidden_dim: int):
                super().__init__()
                self.input_dim = input_dim
                self.output_dim = output_dim

                # Main network: (s, a) → Δs
                self.net = nn.Sequential(
                    nn.Linear(input_dim, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.ReLU(inplace=True),
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.ReLU(inplace=True),
                    nn.Linear(hidden_dim, hidden_dim // 2),
                    nn.ReLU(inplace=True),
                    nn.Linear(hidden_dim // 2, output_dim),
                )

                # Zero-init output so initial prediction is Δs ≈ 0
                # (i.e., s_{t+1} ≈ s_t, the identity prior)
                nn.init.zeros_(self.net[-1].weight)
                nn.init.zeros_(self.net[-1].bias)

            def forward(
                self, state: torch.Tensor, action: torch.Tensor
            ) -> torch.Tensor:
                """Predict next state: s_{t+1} = s_t + f_θ(s_t, a_t).

                Args:
                    state: (batch, state_dim) current state.
                    action: (batch, n_agents * act_dim) joint action.

                Returns:
                    next_state: (batch, state_dim) predicted next state.
                """
                sa = torch.cat([state, action], dim=-1)
                delta_s = self.net(sa)
                return state + delta_s

            def predict_delta(
                self, state: torch.Tensor, action: torch.Tensor
            ) -> torch.Tensor:
                """Predict state change Δs only (for loss computation).

                Args:
                    state: (batch, state_dim) current state.
                    action: (batch, n_agents * act_dim) joint action.

                Returns:
                    delta_s: (batch, state_dim) predicted state change.
                """
                sa = torch.cat([state, action], dim=-1)
                return self.net(sa)

        return LearnedDynamics(input_dim, output_dim, hidden_dim).to(self.device)

    # ──────────────────────────────────────────
    # Dynamics model training
    # ──────────────────────────────────────────

    def _train_dynamics(
        self,
        replay_buffer: Optional[ReplayBuffer] = None,
        n_epochs: int = 5,
        batch_size: int = 256,
    ) -> Dict[str, float]:
        """Train the learned dynamics model on collected transition data.

        Uses MSE loss on predicted vs actual next states:
            L_dyn = E[||s_{t+1} - f_θ(s_t, a_t)||^2]

        Additionally includes physics-informed regularization:
            L_phys = E[||f_θ(s, 0)||^2]  (zero action → no change)

        Args:
            replay_buffer: Buffer with transition data. If None, uses
                self.dynamics_buffer.
            n_epochs: Number of training epochs per batch.
            batch_size: Mini-batch size for training.

        Returns:
            metrics: Dict with dynamics loss values.
        """
        buffer = replay_buffer if replay_buffer is not None else self.dynamics_buffer
        if len(buffer) < batch_size:
            return {"dynamics_loss": 0.0, "dynamics_mse": 0.0}

        total_loss = 0.0
        total_mse = 0.0
        n_updates = 0

        for _ in range(n_epochs):
            batch = buffer.sample(min(batch_size, len(buffer)))
            states = batch["obs"].to(self.device)
            actions = batch["actions"].to(self.device)
            next_states = batch["next_obs"].to(self.device)

            # Ensure dimensions match
            if states.dim() == 1:
                states = states.unsqueeze(0)
                actions = actions.unsqueeze(0)
                next_states = next_states.unsqueeze(0)

            # Flatten to global state format if needed
            if states.shape[-1] != self.state_dim:
                states = states.reshape(-1, self.state_dim)
                next_states = next_states.reshape(-1, self.state_dim)
            if actions.shape[-1] != self.n_agents * self.act_dim:
                actions = actions.reshape(-1, self.n_agents * self.act_dim)

            # Predicted next state
            pred_next = self.dynamics_model(states, actions)

            # MSE loss: ||s_{t+1} - f_θ(s_t, a_t)||^2
            mse_loss = nn.functional.mse_loss(pred_next, next_states)

            # Physics-informed regularization: f_θ(s, 0) ≈ 0
            zero_actions = torch.zeros_like(actions)
            delta_zero = self.dynamics_model.predict_delta(states, zero_actions)
            phys_loss = (delta_zero ** 2).mean() * 0.01

            # Total dynamics loss
            dyn_loss = mse_loss + phys_loss

            self.dynamics_optim.zero_grad()
            dyn_loss.backward()
            nn.utils.clip_grad_norm_(self.dynamics_model.parameters(), self.max_grad_norm)
            self.dynamics_optim.step()

            total_loss += dyn_loss.item()
            total_mse += mse_loss.item()
            n_updates += 1

        return {
            "dynamics_loss": total_loss / max(n_updates, 1),
            "dynamics_mse": total_mse / max(n_updates, 1),
        }

    # ──────────────────────────────────────────
    # CBF condition loss
    # ──────────────────────────────────────────

    def _compute_cbf_loss(
        self,
        obs: torch.Tensor,
        next_obs: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute the CBF condition loss on real rollout transitions.

        [Fix-P1] 修复原实现的三个问题：
          1. 原实现 h_base 用常数 0.5 伪造，CBF 损失与真实安全距离无关；
             现在 h_base = min_j ||p_i - p_j||² - d_safe²（从 obs 位置计算）。
          2. 原实现邻居 obs 全为 0 且 mask 全 False，GNN 看不到任何邻居；
             现在使用全连接邻居图（其余所有 agent），并传入 pos/vel 使
             edge 特征真实参与（Eq.9）。
          3. 原实现 CBF 条件被拆成 h(s') 与 h(s) 两路不一致的近似；现在
             统一用同一 GNN 计算 h_θ(s) 与 h_θ(s')，直接施加
                 h_θ(s') >= h_θ(s) - α(h_θ(s))

        CBF 条件（等价形式）:
            L_cbf = E[max(0, -(h_θ(s') - h_θ(s) + α(h_θ(s))))²]

        Args:
            obs: (B, n_agents, obs_dim) current-step observations.
            next_obs: (B, n_agents, obs_dim) next-step observations.

        Returns:
            cbf_loss: Scalar CBF loss.
            metrics: Dict with loss components.
        """
        B, N, O = obs.shape
        M = N - 1  # fully-connected neighbor graph (all other agents)

        # Per-agent position / velocity blocks
        pos = obs[..., :self.pos_dim]                    # (B, N, pos_dim)
        next_pos = next_obs[..., :self.pos_dim]          # (B, N, pos_dim)
        if self._use_vel_obs:
            vel = obs[..., self.pos_dim:2 * self.pos_dim]
            next_vel = next_obs[..., self.pos_dim:2 * self.pos_dim]
        else:
            vel = next_vel = None

        # Fully-connected neighbor index matrix (N, M)
        idx = torch.arange(N, device=obs.device)
        neigh_idx = torch.stack([
            torch.cat([idx[:k], idx[k + 1:]]) for k in range(N)
        ])  # (N, M)
        # [Fix-P1] 展平(B*N)后每行的邻居节点索引（batch_major: 行 id = b*N + agent），
        # 供 gnn_cbf 启用真正的 L 层消息传递。
        neigh_idx_flat = (
            neigh_idx.unsqueeze(0)
            + (torch.arange(B, device=obs.device) * N).view(B, 1, 1)
        ).expand(B, N, M).reshape(B * N, M)

        # Gather neighbor observations / positions / velocities
        obs_neigh = obs[:, neigh_idx]                    # (B, N, M, O)
        pos_neigh = pos[:, neigh_idx]                    # (B, N, M, pos_dim)
        mask = torch.ones(B, N, M, dtype=torch.bool, device=obs.device)
        if vel is not None:
            vel_neigh = vel[:, neigh_idx]                # (B, N, M, pos_dim)
        else:
            vel_neigh = None

        def _h_theta(
            obs_cur: torch.Tensor,
            pos_cur: torch.Tensor,
            vel_cur: Optional[torch.Tensor],
        ) -> torch.Tensor:
            """h_θ = h_base + Δh for all agents in the batch."""
            # Flatten agent dim → GNN batch dim (B*N)
            obs_flat = obs_cur.reshape(-1, O)             # (B*N, O)
            obs_neigh_flat = obs_neigh.reshape(B * N, M, O)
            pos_flat = pos_cur.reshape(-1, self.pos_dim)  # (B*N, pos_dim)
            pos_neigh_flat = pos_neigh.reshape(B * N, M, self.pos_dim)
            if vel_cur is not None:
                vel_flat = vel_cur.reshape(-1, self.pos_dim)
                vel_neigh_flat = vel_neigh.reshape(B * N, M, self.pos_dim)
            else:
                vel_flat = vel_neigh_flat = None

            delta_h = self.gnn_cbf(
                obs_flat, obs_neigh_flat,
                neighbor_mask=mask.reshape(B * N, M),
                pos_i=pos_flat, pos_j=pos_neigh_flat,
                vel_i=vel_flat, vel_j=vel_neigh_flat,
                # [Fix-P1] 邻居节点索引 → L 层消息传递在 CBF 训练路径同样生效
                neighbor_indices=neigh_idx_flat,
            )  # (B*N, 1)

            # h_base = min_j ||p_i - p_j||² - d_safe²  (from real positions)
            diff = pos_cur[:, :, None, :] - pos_cur[:, None, :, :]   # (B, N, N, pos_dim)
            dist_sq = (diff ** 2).sum(dim=-1)                        # (B, N, N)
            diag = torch.eye(N, device=obs.device).bool()
            dist_sq = dist_sq.masked_fill(diag, float("inf"))
            h_base = dist_sq.min(dim=-1).values - self.safety_distance ** 2  # (B, N)

            h_theta = h_base.reshape(-1, 1) + delta_h               # (B*N, 1)
            return h_theta.reshape(B, N, 1)

        h_s = _h_theta(obs, pos, vel)                    # (B, N, 1)
        h_next = _h_theta(next_obs, next_pos, next_vel)  # (B, N, 1)

        # CBF condition: h(s') >= h(s) - α(h(s)), α(h) = 0.5·h (class-K)
        alpha_h = (0.5 * h_s).clamp(min=0.0)
        cbf_change = h_next - h_s + alpha_h
        violation = torch.clamp(-cbf_change, min=0.0)
        cbf_loss = (violation ** 2).mean()

        metrics = {
            "cbf_loss": cbf_loss.item(),
            "cbf_violation_mean": violation.mean().item(),
            "h_theta_mean": h_s.mean().item(),
        }
        return cbf_loss, metrics

    # ──────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────

    def select_action(
        self, obs: np.ndarray, neighbors: np.ndarray,
        global_state: np.ndarray, deterministic: bool = False,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Select action with GNN-CBF safety filtering.

        Pipeline:
          1. Actor outputs nominal action
          2. GNN-CBF computes adaptive barrier correction Δh
          3. CBF-QP filters nominal action for safety

        Args:
            obs: (n_agents, obs_dim) observations.
            neighbors: (n_agents, max_neighbors) neighbor indices.
            global_state: (state_dim,) global state.
            deterministic: Whether to use deterministic action.

        Returns:
            actions: (n_agents, act_dim) safe actions.
            info: Dict with value, log_prob, cbf info.
        """
        with torch.no_grad():
            obs_t = torch.FloatTensor(obs).to(self.device)
            state_t = torch.FloatTensor(global_state).to(self.device).unsqueeze(0)

            # Nominal action from policy
            action, log_prob, _entropy = self.actor.get_action(obs_t, deterministic=deterministic)

            # Base CBF: h_base = min_j ||p_i - p_j||^2 - d_safe^2
            positions = (
                obs[:, :self.pos_dim]
                if obs.shape[1] >= self.pos_dim
                else np.zeros((self.n_agents, self.pos_dim))
            )
            diff = positions[:, None, :] - positions[None, :, :]
            dist_sq = np.sum(diff ** 2, axis=-1)
            np.fill_diagonal(dist_sq, np.inf)
            h_base = np.min(dist_sq, axis=1) - self.safety_distance ** 2
            h_base_t = torch.FloatTensor(h_base).to(self.device).unsqueeze(1)

            # GNN-CBF correction (edge 特征由真实 Δp/Δv 计算，传入 pos/vel)
            max_neigh = neighbors.shape[1]
            obs_neigh = np.zeros((self.n_agents, max_neigh, self.obs_dim), dtype=np.float32)
            pos_neigh = np.zeros((self.n_agents, max_neigh, self.pos_dim), dtype=np.float32)
            vel_neigh = np.zeros((self.n_agents, max_neigh, self.pos_dim), dtype=np.float32)
            mask = np.zeros((self.n_agents, max_neigh), dtype=np.float32)
            for i in range(self.n_agents):
                for k, j in enumerate(neighbors[i]):
                    if j >= 0:
                        obs_neigh[i, k] = obs[j]
                        pos_neigh[i, k] = positions[j][:self.pos_dim]
                        if self._use_vel_obs:
                            vel_neigh[i, k] = obs[j][self.pos_dim:2 * self.pos_dim]
                        mask[i, k] = 1.0

            obs_neigh_t = torch.FloatTensor(obs_neigh).to(self.device)
            pos_i_t = torch.FloatTensor(positions[:, :self.pos_dim]).to(self.device)
            pos_j_t = torch.FloatTensor(pos_neigh).to(self.device)
            mask_t = torch.BoolTensor(mask > 0.5).to(self.device)
            if self._use_vel_obs:
                vel_i_t = torch.FloatTensor(obs[:, self.pos_dim:2 * self.pos_dim]).to(self.device)
                vel_j_t = torch.FloatTensor(vel_neigh).to(self.device)
            else:
                vel_i_t = vel_j_t = None
            delta_h = self.gnn_cbf(
                obs_t, obs_neigh_t, neighbor_mask=mask_t,
                pos_i=pos_i_t, pos_j=pos_j_t,
                vel_i=vel_i_t, vel_j=vel_j_t,
                # [Fix-P1] 邻居节点索引 → 启用真正的 L 层消息传递
                neighbor_indices=torch.LongTensor(neighbors).to(self.device),
            )
            h_theta = h_base_t + delta_h

            # CBF-QP Lie 导数
            # [Fix-P0] 修复伪造的 Lie 导数（原 dh_g=ones / dh_f=zeros）：
            #   - Lg_h = ∂h/∂p_i = 2(p_i - p_closest)（基 CBF 的解析梯度）；
            #   - Lf_h = h(s + f_θ(s,0)·dt) - h(s)（学习动力学模型的零动作漂移预测）。
            # 两者与学习动力学/几何真实相关，替代原先与状态无关的常数。
            a_nom = action.unsqueeze(0)
            h_val = h_theta.squeeze(-1).unsqueeze(0)
            dh_g = torch.zeros(self.n_agents, self.act_dim, device=self.device)
            for i in range(self.n_agents):
                valid = neighbors[i][neighbors[i] >= 0]
                if len(valid) > 0:
                    d = positions[i] - positions[valid]
                    d_sq = np.sum(d ** 2, axis=-1)
                    closest = valid[np.argmin(d_sq)]
                    ad = min(self.act_dim, self.pos_dim)
                    dh_g[i, :ad] = torch.FloatTensor(
                        2.0 * (positions[i][:ad] - positions[closest][:ad])
                    ).to(self.device)
            dh_g_batch = dh_g.unsqueeze(0)
            # Lf_h：用学习动力学模型预测零动作漂移后的 CBF 变化
            a_zero = torch.zeros(1, self.n_agents * self.act_dim, device=self.device)
            s_drift = self.dynamics_model(state_t, a_zero)  # (1, state_dim)
            pos_drift = s_drift[:, :self.n_agents * self.pos_dim].reshape(
                self.n_agents, self.pos_dim
            ).cpu().numpy()
            diff_d = pos_drift[:, None, :] - pos_drift[None, :, :]
            dist_d = np.sum(diff_d ** 2, axis=-1)
            np.fill_diagonal(dist_d, np.inf)
            h_base_drift = np.min(dist_d, axis=1) - self.safety_distance ** 2
            dh_f = torch.FloatTensor(h_base_drift - h_base).to(self.device).unsqueeze(0)

            alpha_h = (0.5 * h_val).clamp(min=0.0)

            a_star, slack = self.cbf_qp.solve(a_nom, h_val, dh_f, dh_g_batch, alpha_h)
            actions = a_star.squeeze(0).cpu().numpy()

            value = self.critic(state_t).squeeze().item()

        info = {
            "value": value,
            "log_prob": log_prob.cpu().numpy(),
            "h_theta_mean": h_theta.mean().item(),
            "slack_mean": slack.mean().item(),
        }
        return actions, info

    def update(self, transitions: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """Update policy, value function, GNN-CBF, and dynamics model.

        Update procedure:
          1. Store transitions in dynamics buffer
          2. Train dynamics model on collected data
          3. PPO policy update (no dual penalty)
          4. Critic update
          5. GNN-CBF update with CBF condition loss

        Args:
            transitions: Dict of batched transition tensors.

        Returns:
            metrics: Combined metrics from all updates.
        """
        batch = {k: v.to(self.device) for k, v in transitions.items()}

        # Use global states for critic
        states = batch["global_states"]          # (T, state_dim)
        next_states = batch["next_global_states"]  # (T, state_dim)
        T = states.shape[0]
        # Per-agent obs/actions for actor
        obs_agents = batch["obs"].reshape(T, self.n_agents, self.obs_dim)
        act_agents = batch["actions"].reshape(T, self.n_agents, self.act_dim)
        obs_flat = obs_agents.reshape(T * self.n_agents, self.obs_dim)
        actions_flat = act_agents.reshape(T * self.n_agents, self.act_dim)
        # [Fix-P0] trainer 按 per-agent 存储 log_probs：(T, n_agents)。
        # 原实现直接 reshape(-1) 得到 (T*n_agents,)，随后 new_log_probs 又
        # reshape 回 (T, n_agents) 再按 agent 取均值 → (T,)，两者形状不匹配，
        # ratio 广播到 advantages(T,) 时要么形状报错要么语义错误。
        # 现在统一先 reshape 为 (T, n_agents) 再按 agent 取均值 → (T,)。
        old_log_probs = (
            batch["log_probs"].reshape(T, self.n_agents).mean(dim=1)
            if batch["log_probs"].numel() == T * self.n_agents
            else batch["log_probs"].reshape(T)
        )  # (T,)
        rewards = batch["rewards"]   # (T, 1)
        values = batch["values"]     # (T,) or (T, 1)
        dones = batch["dones"]       # (T, 1)

        # Ensure consistent shapes for GAE
        if values.dim() == 1:
            values = values.unsqueeze(-1)
        if rewards.dim() == 1:
            rewards = rewards.unsqueeze(-1)
        if dones.dim() == 1:
            dones = dones.unsqueeze(-1)

        # GAE
        next_val_bootstrap = self.critic(next_states)[-1:].detach()
        advantages, returns = compute_gae(
            rewards, values, dones, self.gamma, self.gae_lambda, next_val_bootstrap
        )
        advantages = compute_advantages(advantages)

        # Policy update (standard PPO, no dual decomposition)
        new_log_probs_agents, _ = self.actor.get_log_prob(obs_flat, actions_flat)
        new_log_probs = new_log_probs_agents.reshape(T, self.n_agents).mean(dim=1)  # (T,)
        ratio = torch.exp(new_log_probs - old_log_probs)
        surr1 = ratio * advantages.reshape(-1)
        surr2 = torch.clamp(ratio, 1 - self.clip_eps, 1 + self.clip_eps) * advantages.reshape(-1)
        policy_loss = -torch.min(surr1, surr2).mean()

        self.actor_optim.zero_grad()
        policy_loss.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
        self.actor_optim.step()

        # Value update
        v_pred = self.critic(states).squeeze(-1)
        returns_target = returns.detach().reshape(-1)
        value_loss = nn.functional.mse_loss(v_pred, returns_target)
        self.critic_optim.zero_grad()
        value_loss.backward()
        self.critic_optim.step()

        # ── Dynamics model training ──
        # [Fix-P1] dynamics 模型从未收到训练数据：原实现从不往 dynamics_buffer
        # 写入数据，导致该模型保持零初始化（预测恒为 s'≈s），Lie 导数失真。
        # 现在把当前 rollout 的 global_state 转换写入 buffer（dynamics 模型输入
        # 是 state_dim + n_agents*act_dim；obs 可能含邻居块，不能当状态用），
        # 并定期用 MSE 训练。
        self.dynamics_buffer.push(
            obs=batch["global_states"], actions=batch["actions"],
            rewards=batch["rewards"], next_obs=batch["next_global_states"],
            dones=batch["dones"],
        )
        dyn_metrics = self._train_dynamics(n_epochs=3, batch_size=256)

        # ── GNN-CBF update with CBF condition loss ──
        # [Fix-P1] 原实现从 dynamics_buffer 采样做 CBF 训练（buffer 为空 → 死锁，
        # GNN 永不更新），且 CBF 损失使用伪造 h_base 与全零邻居。现在直接使用
        # 当前 rollout 的真实 obs/next_obs 施加 CBF 条件（见 _compute_cbf_loss）。
        constraint_cost = batch.get("constraint_cost", torch.zeros(1, device=self.device))
        cbf_loss_val = constraint_cost.mean().item()
        if T >= 4:
            next_obs_agents = batch["next_obs"].reshape(T, self.n_agents, self.obs_dim)
            cbf_loss, cbf_metrics = self._compute_cbf_loss(obs_agents, next_obs_agents)
            cbf_loss_val = cbf_loss.item()
            dyn_metrics = {**dyn_metrics, **cbf_metrics}
            self.gnn_cbf_optim.zero_grad()
            cbf_loss.backward()
            nn.utils.clip_grad_norm_(self.gnn_cbf.parameters(), self.max_grad_norm)
            self.gnn_cbf_optim.step()

        self.iteration += 1
        return {
            "policy_loss": policy_loss.item(),
            "value_loss": value_loss.item(),
            "cbf_loss": cbf_loss_val,
            "constraint_cost": constraint_cost.mean().item(),
            **dyn_metrics,
        }

    # [Fix-P1] save/load：保存各网络 + 优化器 + iteration，支持断点续训。
    def save(self, path: str) -> None:
        """Save GCBF+ checkpoint with all networks and optimiser states.

        Args:
            path: Checkpoint file path.
        """
        torch.save({
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "gnn_cbf": self.gnn_cbf.state_dict(),
            "dynamics_model": self.dynamics_model.state_dict(),
            "actor_optimizer": self.actor_optim.state_dict(),
            "critic_optimizer": self.critic_optim.state_dict(),
            "gnn_cbf_optimizer": self.gnn_cbf_optim.state_dict(),
            "dynamics_optimizer": self.dynamics_optim.state_dict(),
            "iteration": self.iteration,
        }, path)

    def load(self, path: str) -> None:
        """Load GCBF+ checkpoint from file.

        Args:
            path: Checkpoint file path.
        """
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.actor.load_state_dict(ckpt["actor"])
        self.critic.load_state_dict(ckpt["critic"])
        if "gnn_cbf" in ckpt:
            self.gnn_cbf.load_state_dict(ckpt["gnn_cbf"])
        if "dynamics_model" in ckpt:
            self.dynamics_model.load_state_dict(ckpt["dynamics_model"])
        if "actor_optimizer" in ckpt:
            self.actor_optim.load_state_dict(ckpt["actor_optimizer"])
        if "critic_optimizer" in ckpt:
            self.critic_optim.load_state_dict(ckpt["critic_optimizer"])
        if "gnn_cbf_optimizer" in ckpt:
            self.gnn_cbf_optim.load_state_dict(ckpt["gnn_cbf_optimizer"])
        if "dynamics_optimizer" in ckpt:
            self.dynamics_optim.load_state_dict(ckpt["dynamics_optimizer"])
        self.iteration = ckpt.get("iteration", self.iteration)

    def evaluate(self, env, n_episodes: int = 10) -> Dict[str, float]:
        """Evaluate GCBF+ agent over multiple episodes.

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
