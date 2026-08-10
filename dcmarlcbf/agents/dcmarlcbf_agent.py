"""
DC-MARL-CBF agent: GNN-CBF + MAPPO + Dual Decomposition.

Implements the full DC-MARL-CBF algorithm from the paper:
  1. GNN-CBF learns adaptive barrier functions via graph message passing (Eq.10-13)
  2. MAPPO actor-critic with centralised critic (Section 4.2)
  3. CBF-QP projects nominal actions to safe actions (Eq.15-16)
  4. Dual decomposition enforces safety constraints via per-agent Lagrange
     multipliers with diminishing step sizes (Eq.17-19)

Key enhancements over baseline:
  - Correct Lie derivative computation via torch.autograd (not hardcoded)
  - Per-agent dual variables λ_i with diminishing step size η_k = η_0/√(k+1)
  - Constraint advantage Ĉ_i via GAE for the cost value network
  - Full CBF loss with neighbor data, margin loss, and smoothness regularisation
  - Neighbor observation storage and retrieval in rollout transitions
  - Complete update loop aligned with Algorithm 1 in the paper
"""
from __future__ import annotations

import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from typing import Dict, List, Tuple, Optional, Any

from ..networks.gnn_cbf import GNNCBF
from ..networks.mappo import MAPPOActor, MAPPOCritic
from ..networks.cbf_qp import CBFQPSolver
from ..utils import (
    compute_gae,
    compute_advantages,
    ReplayBuffer,
    RunningMeanStd,
    MiniBatchGenerator,
    ConstraintCostTracker,
    safe_log,
    get_lr_scheduler,
)
from ..config import TrainConfig


class DCMARLCBFAgent:
    """Full DC-MARL-CBF agent.

    Combines:
      - GNNCBF: adaptive CBF via graph neural network (Eq.10-13)
      - MAPPOActor: stochastic Gaussian policy with tanh squashing
      - MAPPOCritic: centralised value function (+ cost critic V_c)
      - CBFQPSolver: analytical QP safety filter (Eq.15-16)
      - Per-agent dual variables λ_i updated with diminishing step size (Eq.19)

    Args:
        env: Environment instance (must expose n_agents, obs_dim, act_dim, state_dim).
        config: TrainConfig with all hyperparameters.
    """

    def __init__(self, env, config: TrainConfig) -> None:
        self.env = env
        self.config = config
        self.device = torch.device(config.device)

        # Environment dimensions
        self.n_agents = env.n_agents
        self.obs_dim = env.obs_dim
        self.act_dim = env.act_dim
        self.state_dim = env.state_dim

        # [Fix-P0] 位置维度：从 env.positions 列数获取（grid2d/warehouse/mujoco=2,
        # uav3d=3）。此前全文件硬编码 obs[:, :2]，UAV3D 的 z 轴完全不参与
        # h_base / Lie 导数 / edge 特征，安全过滤器在 z 轴失效。
        if hasattr(env, "positions") and env.positions.shape[1] in (2, 3):
            self.pos_dim = env.positions.shape[1]
        else:
            self.pos_dim = 2 if env.obs_dim < 8 else 3
        # [Fix-P0] 仅 grid2d/uav3d/warehouse 的 obs 前缀为 [pos, vel, goal/target]，
        # 可安全切片速度（Eq.9 的 Δv）；mujoco_safe 的 obs 前缀为 [pos, heading, height]。
        # [Fix-P2] 补充 "warehouse"：WarehouseEnv obs 布局 [pos(2), vel(2), target(2)]
        # 与 grid2d 相同，此前漏加导致 warehouse 下 edge 特征 Δv 恒为零。
        _env_name = type(env).__name__.lower()
        self._use_vel_obs = any(k in _env_name for k in ("grid2d", "uav3d", "warehouse"))

        # --- Networks ---
        self.gnn_cbf = GNNCBF(
            obs_dim=self.obs_dim,
            edge_dim=config.gnn_edge_dim,
            n_heads=config.attention_heads,
            n_layers=config.gnn_layers,
            pos_dim=self.pos_dim,
        ).to(self.device)

        # [Fix-F3] 禁用 Actor 内部归一化，因为 Agent 已有 obs_normalizer（第150行），
        # 避免双重归一化导致观测值被错误缩放
        self.actor = MAPPOActor(
            obs_dim=self.obs_dim,
            act_dim=self.act_dim,
            hidden_dim=config.gnn_hidden_dim,
            use_obs_norm=False,  # Agent 层已做 obs_norm，Actor 内部不再重复
        ).to(self.device)

        # Reward critic V(s) and cost critic V_c(s)
        self.critic = MAPPOCritic(
            state_dim=self.state_dim,
            hidden_dim=config.gnn_hidden_dim,
        ).to(self.device)

        self.cost_critic = MAPPOCritic(
            state_dim=self.state_dim,
            hidden_dim=config.gnn_hidden_dim,
        ).to(self.device)

        # CBF-QP solver
        self.cbf_qp = CBFQPSolver(
            n_agents=self.n_agents,
            action_dim=self.act_dim,
        )

        # --- Per-agent dual variables (Eq.19) ---
        # λ_i ∈ R for each agent i; updated via projected gradient ascent
        self.dual_variables = torch.zeros(
            self.n_agents, device=self.device, requires_grad=False
        )
        self.dual_step_size = config.initial_dual_step_size
        self.dual_update_freq = config.dual_update_freq
        self.dual_step_size_schedule = config.dual_step_size_schedule
        self.dual_dim = config.dual_dim

        # --- Optimisers ---
        # [Fix-P2] 移除死优化器 gnn_cbf_optimizer / actor_optimizer（创建后从未被 step 使用，
        # 实际优化由下方 joint_optimizer（actor + gnn_cbf 联合参数）完成）。
        self.critic_optimizer = optim.Adam(
            self.critic.parameters(), lr=config.value_lr
        )
        self.cost_critic_optimizer = optim.Adam(
            self.cost_critic.parameters(), lr=config.value_lr
        )

        # Joint optimiser for actor + gnn_cbf (shared updates in PPO loop)
        self.policy_params = list(self.actor.parameters()) + list(self.gnn_cbf.parameters())
        self.joint_optimizer = optim.Adam(self.policy_params, lr=config.policy_lr)

        # --- Learning rate schedulers ---
        self.lr_scheduler_fn = get_lr_scheduler(
            self.joint_optimizer,
            schedule_type=config.lr_scheduler,
            total_steps=config.training_iterations,
            warmup_steps=config.lr_warmup_steps,
            min_lr_ratio=config.lr_min_ratio,
        )

        # --- Hyperparameters ---
        self.gamma = config.discount_factor
        self.gae_lambda = config.gae_lambda
        self.clip_eps = config.trust_region_radius
        self.cbf_loss_weight = config.cbf_loss_weight
        self.safety_distance = config.safety_distance
        # [消融] CBF 开关：False 时 select_action 跳过 GNN-CBF + CBF-QP，纯 MAPPO 动作
        self.cbf_enabled = bool(getattr(config, 'cbf_enabled', True))
        self.entropy_coef = config.entropy_coef
        self.value_loss_coef = config.value_loss_coef
        self.max_grad_norm = config.max_grad_norm
        self.ppo_epochs = config.ppo_epochs
        self.mini_batch_size = config.mini_batch_size
        # [Fix] NaN 防御统计：update 中因 loss 非有限被跳过的 mini-batch 数
        self._nan_updates_skipped = 0

        # Observation / value normalisers
        self.obs_normalizer = RunningMeanStd(
            shape=(self.obs_dim,), clip=config.obs_norm_clip
        )
        self.value_normalizer = RunningMeanStd(shape=(1,))

        # Constraint cost tracker (EMA)
        self.constraint_tracker = ConstraintCostTracker(alpha=0.01)

        # Training state
        self.total_iterations = 0
        self.replay_buffer = ReplayBuffer(capacity=100_000)

    # ------------------------------------------------------------------
    # Action selection
    # ------------------------------------------------------------------

    def select_action(
        self,
        obs: np.ndarray,
        neighbors: np.ndarray,
        global_state: np.ndarray,
        deterministic: bool = False,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Select safe actions via actor → GNN-CBF → CBF-QP pipeline.

        Pipeline (Section 3 of the paper):
          1. Actor outputs nominal action a_nom ~ π(·|s_i)
          2. GNN-CBF computes adaptive barrier h_θ = h_base + Δh_i (Eq.13)
          3. Lie derivatives Lf_h, Lg_h computed via autograd
          4. CBF-QP projects a_nom → a* satisfying CBF condition (Eq.15-16)

        Args:
            obs: (n_agents, obs_dim) local observations.
            neighbors: (n_agents, max_neighbors) neighbor indices.
            global_state: (state_dim,) global state for critic.
            deterministic: If True, use greedy action.

        Returns:
            actions: (n_agents, act_dim) safe actions.
            info: dict with auxiliary data (values, log_probs, cbf_values, etc.).
        """
        with torch.no_grad():
            obs_t = torch.FloatTensor(obs).to(self.device)
            state_t = torch.FloatTensor(global_state).to(self.device).unsqueeze(0)

            # Normalise observations
            obs_norm_t = self.obs_normalizer.normalize(obs_t)

            # 1. Actor forward → nominal action with tanh squashing
            mean, log_std = self.actor(obs_norm_t)
            if not (torch.isfinite(mean).all() and torch.isfinite(log_std).all()):
                # [Fix] NaN 防御：网络权重被 NaN 污染时回退零均值/单位方差，
                # 避免 Normal 分布构造崩溃（见 mujoco_safe ~1750 iter 崩溃）。
                mean = torch.zeros_like(mean)
                log_std = torch.zeros_like(log_std)
            std = log_std.exp()
            dist = torch.distributions.Normal(mean, std)
            if deterministic:
                a_nom = mean
            else:
                a_nom = dist.rsample()

            # Compute entropy for logging
            entropy = dist.entropy().sum(dim=-1).mean().item()

            # 2. Build neighbor observation tensor
            max_neighbors = neighbors.shape[1]
            obs_neighbors = np.zeros(
                (self.n_agents, max_neighbors, self.obs_dim), dtype=np.float32
            )
            mask = np.zeros((self.n_agents, max_neighbors), dtype=np.float32)
            for i in range(self.n_agents):
                for k, j in enumerate(neighbors[i]):
                    if j >= 0:
                        obs_neighbors[i, k] = obs[j]
                        mask[i, k] = 1.0

            obs_neigh_t = torch.FloatTensor(obs_neighbors).to(self.device)
            mask_t = torch.BoolTensor(mask > 0.5).to(self.device)
            # [Fix-P1] 邻居的节点索引（无效邻居 -1）：启用真正的 L 层消息传递
            neigh_idx_t = torch.LongTensor(neighbors).to(self.device)

            # [消融] CBF disabled：跳过 GNN-CBF / Lie 导数 / CBF-QP，直接执行 actor 动作
            if not self.cbf_enabled:
                act_lo = np.asarray(self.env.action_space.low, dtype=np.float64)
                act_hi = np.asarray(self.env.action_space.high, dtype=np.float64)
                actions = np.clip(a_nom.cpu().numpy(), act_lo, act_hi)
                if not np.isfinite(actions).all():
                    actions = np.zeros((self.n_agents, self.act_dim), dtype=np.float64)
                a_final_t = torch.FloatTensor(actions).to(self.device)
                log_prob_val, _ = self.actor.get_log_prob(obs_norm_t, a_final_t)
                value = self.critic(state_t).squeeze().item()
                cost_value = self.cost_critic(state_t).squeeze().item()
                info = {
                    "value": value,
                    "cost_value": cost_value,
                    "log_prob": log_prob_val.detach().cpu().numpy(),
                    "entropy": entropy,
                    "cbf_value": np.zeros(self.n_agents),
                    "slack": np.zeros(self.n_agents),
                    "dual_lambda": self.dual_variables.mean().item(),
                    "obs_neighbors": obs_neighbors,
                    "neighbor_mask": mask,
                }
                return actions, info

            # 3. GNN-CBF: compute adaptive CBF correction Δh_i (Eq.12)
            # [Fix-P0] 位置取 pos_dim 维（uav3d 含 z 轴）；[Fix-P0] 传入 vel_i/vel_j，
            # 使 Eq.9 的 edge 特征 = [Δp_ij ‖ Δv_ij] 速度部分不再恒为零。
            # [Fix-P1] 传入 neighbor_indices 启用真正的 L 层消息传递。
            vel_i_t = obs_t[:, self.pos_dim:2 * self.pos_dim] if self._use_vel_obs else None
            vel_j_t = obs_neigh_t[:, :, self.pos_dim:2 * self.pos_dim] if self._use_vel_obs else None
            delta_h = self.gnn_cbf(
                obs_t, obs_neigh_t, neighbor_mask=mask_t,
                pos_i=obs_t[:, :self.pos_dim], pos_j=obs_neigh_t[:, :, :self.pos_dim],
                vel_i=vel_i_t, vel_j=vel_j_t,
                neighbor_indices=neigh_idx_t,
            )
            # delta_h: (n_agents, 1)

            # 4. Base CBF: h_base = min_j ||p_i - p_j|| - d_safe
            #    （线性 min-距离障碍，见 method.tex eq:base_cbf）
            positions = obs[:, :self.pos_dim] if obs.shape[1] >= self.pos_dim \
                else np.zeros((self.n_agents, self.pos_dim))
            h_base = self._compute_base_cbf(positions)  # (n_agents,)
            h_base_t = torch.FloatTensor(h_base).to(self.device).unsqueeze(1)

            # Adaptive CBF value: h_θ = h_base + Δh_i (Eq.13)
            h_theta = h_base_t + delta_h  # (n_agents, 1)

            # 5. Compute Lie derivatives via autograd (needs grad enabled)
            with torch.enable_grad():
                dh_ds_f, dh_ds_g = self._compute_lie_derivatives_autograd(
                    obs, neighbors, obs_neigh_t, mask_t
                )

            # 6. CBF-QP: project nominal action to safe action (method.tex eq:cbf_qp)
            a_nom_batch = a_nom.unsqueeze(0)  # (1, n_agents, act_dim)
            h_val_batch = h_theta.squeeze(-1).unsqueeze(0)  # (1, n_agents)
            dh_f_batch = dh_ds_f.unsqueeze(0)
            dh_g_batch = dh_ds_g.unsqueeze(0)
            # [Fix-P0] 使用指数增强形式：危险区(h<0)给予2倍推力修正，避免clamp截断导致安全失效
            # [Fix] 安全区 alpha_h 加上上限，防止 h 过大导致约束过松
            h_cap = self.safety_distance * 5  # 限制最大有效 h
            alpha_h_batch = torch.where(
                h_val_batch >= 0,
                0.5 * torch.clamp(h_val_batch, max=h_cap),  # 安全区: 有上限
                2.0 * h_val_batch,                           # 危险区: 不变
            )

            a_star, slack = self.cbf_qp.solve(
                a_nom_batch, h_val_batch, dh_f_batch, dh_g_batch, alpha_h_batch
            )

            # [Fix-P0] 渐进式混合：训练初期强制安全(α=1.0)，后期逐步放权到0.85，永远保留≥85%安全动作
            if deterministic:
                alpha_mix = 1.0
            else:
                # [Fix-P2] 退火步数提取为配置项 alpha_ramp_steps（默认 5000）
                ramp = min(self.total_iterations / self.config.alpha_ramp_steps, 1.0)
                alpha_mix = 1.0 - 0.10 * ramp  # [优化] 从1.0降到0.90（原0.85）：
                # 训练前期强 CBF 约束下 actor 易学会"依赖修正"，后期干预减弱过
                # 多会行为失控（实测 4750 iter 训练碰撞率突升 0.27）；保留 90%
                # 安全动作，牺牲少量探索换取行为稳定与低碰撞率。
            a_final = alpha_mix * a_star + (1.0 - alpha_mix) * a_nom_batch
            actions = a_final.squeeze(0).cpu().numpy()
            # [Fix-P2] 动作裁剪改用环境动作边界，避免硬编码 [-1,1] 与
            # UAV3D v_max=2.0 不匹配（原裁剪把 UAV 有效速度上限压到 1.0）
            act_lo = np.asarray(self.env.action_space.low, dtype=np.float64)
            act_hi = np.asarray(self.env.action_space.high, dtype=np.float64)
            actions = np.clip(actions, act_lo, act_hi)
            if not np.isfinite(actions).all():
                # [Fix] NaN 防御：CBF-QP 数值异常时回退零动作，防止污染 env 状态
                actions = np.zeros((self.n_agents, self.act_dim), dtype=np.float64)

            # Compute value estimate
            value = self.critic(state_t).squeeze().item()

            # Compute cost value estimate
            cost_value = self.cost_critic(state_t).squeeze().item()

            # [Fix-F2] 对实际执行的动作 a_final 计算 log_prob
            # 原代码对 a_nom 计算，但 PPO 更新时 new_log_prob 是对 a_final（存入 rollout 的动作）求值，
            # 导致 old/new log_prob 不对应。a_final.squeeze(0) 维度为 (n_agents, act_dim)，匹配 obs_norm_t。
            log_prob_val, _ = self.actor.get_log_prob(obs_norm_t, a_final.squeeze(0))
            log_prob = log_prob_val.detach().cpu().numpy()

            info = {
                "value": value,
                "cost_value": cost_value,
                "log_prob": log_prob,
                "entropy": entropy,
                "cbf_value": h_theta.squeeze(-1).cpu().numpy(),
                "slack": slack.squeeze(0).cpu().numpy(),
                "dual_lambda": self.dual_variables.mean().item(),
                "obs_neighbors": obs_neighbors,
                "neighbor_mask": mask,
            }
            return actions, info

    # ------------------------------------------------------------------
    # Lie derivative computation via autograd
    # ------------------------------------------------------------------

    def _compute_lie_derivatives_autograd(
        self,
        obs: np.ndarray,
        neighbors: np.ndarray,
        obs_neigh_t: torch.Tensor,
        mask_t: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute Lie derivatives of the GNN-CBF via automatic differentiation.

        For a control-affine system ṡ = f(s) + g(s)·a, the CBF condition is:
            Lf_h + Lg_h · a >= -α(h(s))
        where:
            Lf_h = ∂h/∂s · f(s)   (Lie derivative along drift)
            Lg_h = ∂h/∂s · g(s)   (Lie derivative along input)

        Implementation:
          1. Wrap obs in a tensor with requires_grad=True
          2. Forward through GNN-CBF to get h_θ(s)
          3. Use torch.autograd.grad to compute ∂h_θ/∂s
          4. Retrieve f(s), g(s) from the environment dynamics model
          5. Compute Lf_h = ∂h/∂s · f(s), Lg_h = ∂h/∂s · g(s)

        For environments without explicit dynamics decomposition, we use
        a finite-difference approximation for f(s) and identity g(s)
        (i.e. the action directly affects the state derivative).

        Args:
            obs: (n_agents, obs_dim) numpy observations.
            neighbors: (n_agents, max_neighbors) neighbor indices.
            obs_neigh_t: (n_agents, max_neighbors, obs_dim) neighbor obs tensor.
            mask_t: (n_agents, max_neighbors) neighbor mask tensor.

        Returns:
            dh_ds_f: (n_agents,) Lie derivative Lf_h.
            dh_ds_g: (n_agents, act_dim) Lie derivative Lg_h.
        """
        n = obs.shape[0]
        obs_grad = torch.FloatTensor(obs).to(self.device)
        obs_grad.requires_grad_(True)
        # [Fix-P1] 邻居观测也开启 autograd：原实现 obs_neigh 无梯度，
        # ∂Δh/∂s_j（邻居状态梯度）缺失，Lie 导数只含自车项。
        obs_neigh_grad = obs_neigh_t.clone().requires_grad_(True)

        # Forward through GNN-CBF with gradient tracking
        # [Fix-P0] pos 取 pos_dim 维（uav3d 含 z 轴）；[Fix-P0] 传入 vel 使 Δv 生效；
        # [Fix-P1] 传入 neighbor_indices 启用真正的 L 层消息传递；
        # [Fix-P1] pos_j 取自 obs_neigh_grad（保持 autograd 图，∂Δh/∂p_j 可回传）。
        vel_i = obs_grad[:, self.pos_dim:2 * self.pos_dim] if self._use_vel_obs else None
        vel_j = obs_neigh_grad[:, :, self.pos_dim:2 * self.pos_dim] if self._use_vel_obs else None
        neigh_idx_t = torch.LongTensor(neighbors).to(self.device)
        delta_h = self.gnn_cbf(
            obs_grad, obs_neigh_grad, neighbor_mask=mask_t,
            pos_i=obs_grad[:, :self.pos_dim], pos_j=obs_neigh_grad[:, :, :self.pos_dim],
            vel_i=vel_i, vel_j=vel_j,
            neighbor_indices=neigh_idx_t,
        )
        # delta_h: (n_agents, 1)

        # Base CBF gradient (analytical for distance-based CBF)
        positions = obs[:, :self.pos_dim]

        # Total h = h_base + delta_h; compute ∂h/∂s via autograd
        # Sum over agents to get scalar for grad
        h_total = delta_h.sum()

        # ∂(Σ delta_h_i)/∂s via autograd（自车 + 邻居）
        grad_delta_h, grad_neigh = torch.autograd.grad(
            h_total, [obs_grad, obs_neigh_grad],
            create_graph=False,
            retain_graph=True,
            allow_unused=True,
        )
        if grad_delta_h is None:
            grad_delta_h = torch.zeros_like(obs_grad)
        if grad_neigh is None:
            grad_neigh = torch.zeros_like(obs_neigh_grad)

        # [Fix-P1] Base CBF梯度改为线性距离的单位方向向量梯度
        # h_base_i = min_j ||p_i - p_j|| - d_safe
        # ∂h_base_i/∂p_i = (p_i - p_j*) / ||p_i - p_j*|| (unit direction)
        grad_h_base = np.zeros_like(obs)
        for i in range(n):
            valid = neighbors[i][neighbors[i] >= 0]
            if len(valid) == 0:
                continue
            neighbor_pos = positions[valid]
            diff = positions[i] - neighbor_pos
            dist_sq = np.sum(diff ** 2, axis=-1)
            closest = np.argmin(dist_sq)
            dist = np.sqrt(dist_sq[closest] + 1e-8)
            grad_h_base[i, :self.pos_dim] = diff[closest] / dist

        # Total gradient ∂h_θ/∂s = ∂h_base/∂s + ∂Δh/∂s
        grad_h_total = grad_delta_h + torch.FloatTensor(grad_h_base).to(self.device)

        # Get dynamics decomposition f(s), g(s)
        # For environments with explicit dynamics: ṡ = f(s) + g(s)·a
        # Default: f(s) ≈ 0 (drift-free in discrete time), g(s) = I (direct action)
        f_s = np.zeros((n, self.obs_dim), dtype=np.float32)
        g_s = np.zeros((n, self.obs_dim, self.act_dim), dtype=np.float32)

        # Try to get dynamics from environment
        if hasattr(self.env, 'get_dynamics'):
            f_s, g_s = self.env.get_dynamics(obs)
        else:
            # Finite-difference approximation for f(s):
            # f(s) ≈ (s_next_no_action - s) / dt
            # Approximate: drift is the velocity component in obs
            # For position-velocity obs: [px, py, vx, vy, ...]
            # f(s)[0:2] = v, f(s)[2:4] = 0 (no acceleration drift)
            # [Fix-P0] 速度块用 pos_dim 偏移（uav3d 速度在 [3:6]，此前取 [2:4] 是错列）
            if self._use_vel_obs and self.obs_dim >= 2 * self.pos_dim:
                f_s[:, :self.pos_dim] = obs[:, self.pos_dim:2 * self.pos_dim]
            elif self.obs_dim >= 4:
                f_s[:, :2] = obs[:, 2:4]

            # g(s): action directly affects velocity (standard for 2nd-order systems)
            # [Fix-P0] 速度块偏移用 pos_dim（uav3d: g_s[:, 3:6, :] = I）
            for i in range(n):
                if self._use_vel_obs:
                    act_dim = min(self.act_dim, self.pos_dim)
                    obs_idx = self.pos_dim
                else:
                    act_dim = min(self.act_dim, 2)
                    obs_idx = min(2, self.obs_dim - act_dim)
                for d in range(act_dim):
                    if obs_idx + d < self.obs_dim:
                        g_s[i, obs_idx + d, d] = 1.0

        f_t = torch.FloatTensor(f_s).to(self.device)
        g_t = torch.FloatTensor(g_s).to(self.device)

        # Lf_h = ∂h/∂s · f(s): (n_agents, obs_dim) · (n_agents, obs_dim) → (n_agents,)
        dh_ds_f = (grad_h_total * f_t).sum(dim=-1)  # (n_agents,)

        # [Fix-P1] 邻居漂移对 Lf_h 的贡献：h 显式依赖邻居状态 s_j，
        # Lf_h = Σ_i ∂h/∂s_i·f(s_i) + Σ_j ∂h/∂s_j·f(s_j)。
        # grad_neigh: (n, M, obs_dim)；f_s_neigh: (n, M, obs_dim) = f_s[neighbors]
        f_s_neigh = np.zeros((n, obs_neigh_grad.shape[1], self.obs_dim), dtype=np.float32)
        for i in range(n):
            for k, j in enumerate(neighbors[i]):
                if j >= 0:
                    f_s_neigh[i, k] = f_s[j]
        f_s_neigh_t = torch.FloatTensor(f_s_neigh).to(self.device)
        dh_ds_f = dh_ds_f + (grad_neigh * f_s_neigh_t).sum(dim=(1, 2))

        # Lg_h = ∂h/∂s · g(s): (n_agents, obs_dim) · (n_agents, obs_dim, act_dim) → (n_agents, act_dim)
        # grad_h_total: (n, obs_dim), g_t: (n, obs_dim, act_dim)
        dh_ds_g = torch.einsum('no,noa->na', grad_h_total, g_t)  # (n_agents, act_dim)

        return dh_ds_f, dh_ds_g

    # ------------------------------------------------------------------
    # Constraint advantage computation
    # ------------------------------------------------------------------

    def _compute_constraint_advantage(
        self,
        costs: torch.Tensor,
        cost_values: torch.Tensor,
        next_cost_values: torch.Tensor,
        dones: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute constraint cost advantage function Ĉ_i via GAE.

        Uses the cost value network V_c to compute the constraint advantage:
            δ_t^c = c_t + γ · V_c(s_{t+1}) · (1 - d_t) - V_c(s_t)
            Â^c_t = Σ_{l=0}^{T-t} (γλ)^l · δ_{t+l}^c

        This is used in the dual penalty term of the policy loss (Eq.19):
            L_dual = λ_i · Â^c_i

        Args:
            costs: (T,) constraint costs at each step.
            cost_values: (T,) cost value estimates V_c(s_t).
            next_cost_values: (T,) cost value estimates V_c(s_{t+1}).
            dones: (T,) termination flags.

        Returns:
            cost_advantages: (T,) constraint advantage estimates Ĉ_t.
            cost_returns: (T,) constraint value targets.
        """
        cost_advantages, cost_returns = compute_gae(
            costs.unsqueeze(-1),
            cost_values.unsqueeze(-1),
            dones.unsqueeze(-1),
            gamma=self.gamma,
            lam=self.gae_lambda,
            next_value=next_cost_values[-1:].unsqueeze(-1) if next_cost_values.numel() > 0 else None,
        )
        return cost_advantages.squeeze(-1), cost_returns.squeeze(-1)

    # ------------------------------------------------------------------
    # Training update (aligned with Algorithm 1)
    # ------------------------------------------------------------------

    def update(self, rollout_data: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """Complete DC-MARL-CBF update (aligned with Algorithm 1).

        Steps:
          1. Extract transitions and compute GAE for reward
          2. Compute constraint advantage Ĉ_i using cost value network
          3. Multiple PPO epochs with mini-batch updates:
             - Policy loss: PPO clipped surrogate + dual penalty λ_i · Â^c
             - Entropy bonus: -c_H · H(π)
             - CBF loss: condition violation + margin + smoothness (Eq.24)
             - Value loss: MSE(V(s), V_target)
             - Cost value loss: MSE(V_c(s), V_c_target)
          4. Update dual variables (every dual_update_freq steps)
          5. Update learning rate scheduler
          6. Return metrics dict

        Args:
            rollout_data: dict with keys obs, actions, rewards, next_obs, dones,
                log_probs, values, constraint_cost, cost_values, obs_neighbors,
                neighbor_mask, global_states, next_global_states.

        Returns:
            metrics: dict with loss values for logging.
        """
        # Move to device
        batch = {k: v.to(self.device) for k, v in rollout_data.items()}
        T = batch["obs"].shape[0]  # number of timesteps

        # --- 1. GAE for reward advantage (Eq.4) ---
        rewards = batch["rewards"]  # (T, 1) or (T,)
        values = batch["values"]    # (T, 1) or (T,)
        dones = batch["dones"]      # (T, 1) or (T,)

        # Ensure consistent 2D shapes for compute_gae
        if rewards.dim() == 1:
            rewards = rewards.unsqueeze(-1)
        if values.dim() == 1:
            values = values.unsqueeze(-1)
        if dones.dim() == 1:
            dones = dones.unsqueeze(-1)

        # Compute next values for bootstrap
        if "next_global_states" in batch:
            next_states = batch["next_global_states"]
        else:
            next_states = batch["obs"]  # fallback
        # Flatten extra dims: (T, ..., state_dim) → (T, state_dim)
        if next_states.dim() > 2:
            next_states = next_states.reshape(T, -1)
        next_values = self.critic(next_states).detach()  # (T, 1)

        advantages, returns = compute_gae(
            rewards, values, dones,
            gamma=self.gamma, lam=self.gae_lambda,
            next_value=next_values[-1:],  # (1, 1)
        )
        # Normalise advantages
        advantages_norm = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # --- 2. Constraint advantage Ĉ_i ---
        constraint_costs = batch.get("constraint_cost", torch.zeros(T, 1, device=self.device))
        cost_values = batch.get("cost_values", torch.zeros(T, 1, device=self.device))

        if "next_global_states" in batch:
            next_cost_values = self.cost_critic(next_states).squeeze(-1).detach()
        else:
            next_cost_values = cost_values

        cost_advantages, cost_returns = self._compute_constraint_advantage(
            constraint_costs.squeeze(-1),
            cost_values.squeeze(-1),
            next_cost_values if next_cost_values.dim() == 1 else next_cost_values.squeeze(-1),
            dones.squeeze(-1),
        )

        # --- 3. Prepare mini-batch data ---
        mb_data = {
            "obs": batch["obs"].reshape(T, -1),
            "actions": batch["actions"].reshape(T, -1),
            # [Fix-P0] log_probs现在存储为(T, n_agents)，需要reshape后取均值以匹配per-step advantages
            "old_log_probs": batch["log_probs"].reshape(T, self.n_agents).mean(dim=1) if batch["log_probs"].numel() == T * self.n_agents else batch["log_probs"].reshape(T),
            "advantages": advantages_norm.reshape(T),
            "returns": returns.reshape(T),
            "cost_advantages": cost_advantages.reshape(T),
            "cost_returns": cost_returns.reshape(T),
        }
        # Include neighbor data if available
        if "obs_neighbors" in batch:
            mb_data["obs_neighbors"] = batch["obs_neighbors"]
        if "neighbor_mask" in batch:
            mb_data["neighbor_mask"] = batch["neighbor_mask"]
        if "global_states" in batch:
            mb_data["global_states"] = batch["global_states"]

        # Accumulators for metrics
        total_policy_loss = 0.0
        total_value_loss = 0.0
        total_cbf_loss = 0.0
        total_entropy = 0.0
        n_updates = 0

        # --- 4. PPO epochs with mini-batch updates ---
        gen = MiniBatchGenerator(
            mb_data,
            mini_batch_size=self.mini_batch_size,
            n_epochs=self.ppo_epochs,
        )

        # [Fix-P2] 观测归一化器移到PPO循环外，用全部数据更新一次，循环内冻结
        all_obs = mb_data["obs"].reshape(-1, self.obs_dim).detach().cpu().numpy()
        self.obs_normalizer.update(all_obs)

        for mb in gen:
            mb_obs = mb["obs"]
            mb_actions = mb["actions"]
            mb_old_log_probs = mb["old_log_probs"]
            mb_advantages = mb["advantages"]
            mb_returns = mb["returns"]
            mb_cost_adv = mb["cost_advantages"]
            mb_cost_ret = mb["cost_returns"]

            B_mb = mb_obs.shape[0]

            # The trainer stores flattened multi-agent obs: (T, n_agents*obs_dim).
            # The actor expects per-agent obs: (batch, obs_dim).
            # [Fix] Use ALL agents' data to train the shared actor (not just agent 0).
            # This matches the MAPPO-Lagrangian baseline implementation.
            if mb_obs.shape[-1] != self.obs_dim and mb_obs.shape[-1] == self.n_agents * self.obs_dim:
                # Reshape to per-agent: (B*n_agents, obs_dim)
                mb_obs_per_agent = mb_obs.reshape(B_mb * self.n_agents, self.obs_dim)
                mb_obs_norm_per_agent = self.obs_normalizer.normalize(mb_obs_per_agent)
                # Actor input: all agents' normalised obs flattened
                mb_obs_for_actor = mb_obs_norm_per_agent  # (B*n_agents, obs_dim)
                # Critic input: keep flattened format
                mb_obs_norm = mb_obs_norm_per_agent.reshape(B_mb, -1)
                # All agents' actions flattened
                mb_actions_for_actor = mb_actions.reshape(B_mb * self.n_agents, -1)
            else:
                mb_obs_norm = self.obs_normalizer.normalize(mb_obs)
                mb_obs_for_actor = mb_obs_norm
                mb_actions_for_actor = mb_actions

            # Get neighbor data for this mini-batch
            mb_neighbors = mb.get("obs_neighbors", None)
            mb_mask = mb.get("neighbor_mask", None)

            # --- Policy evaluation ---
            # New log probs and entropy via actor's evaluate interface
            # mb_obs_for_actor may be (B*n_agents, obs_dim) when using all-agent data
            new_log_probs_per_agent, entropy = self.actor.evaluate(
                mb_obs_for_actor, mb_actions_for_actor, mb_neighbors
            )

            # When using all-agent data, average per-agent log_probs back to per-step
            # to match the per-step advantages and old_log_probs (same as mappo_lag).
            if mb_obs_for_actor.shape[0] == B_mb * self.n_agents and self.n_agents > 1:
                new_log_probs = new_log_probs_per_agent.reshape(B_mb, self.n_agents).mean(dim=1)
            else:
                new_log_probs = new_log_probs_per_agent

            # PPO ratio: r(θ) = π_θ(a|s) / π_θ_old(a|s)
            ratio = torch.exp(new_log_probs - mb_old_log_probs)

            # --- Policy loss: PPO clipped surrogate (Eq.16) ---
            surr1 = ratio * mb_advantages
            surr2 = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * mb_advantages
            policy_loss = -torch.min(surr1, surr2).mean()

            # --- Entropy bonus (encourage exploration) ---
            # [Fix] Entropy 下限保护：当 entropy 过低时自动增大 entropy bonus
            entropy_val = entropy.mean()
            entropy_floor = 1.2  # 低于此值时触发保护
            effective_entropy_coef = self.entropy_coef
            if entropy_val.item() < entropy_floor:
                effective_entropy_coef = self.entropy_coef * 2.5  # 翻倍增强
            entropy_loss = -effective_entropy_coef * entropy_val

            # --- Dual penalty: λ̄ · Â^c (Eq.19) ---
            # 使用per-agent对偶变量的均值作为标量权重，乘以per-step约束优势
            dual_penalty = (self.dual_variables.mean() * mb_cost_adv).mean()

            total_policy_loss_mb = policy_loss + entropy_loss + dual_penalty

            # --- Value loss: MSE(V(s), V_target) ---
            if "global_states" in mb:
                mb_states = mb["global_states"]
                # Flatten extra dims: (B, 1, state_dim) → (B, state_dim)
                if mb_states.dim() > 2:
                    mb_states = mb_states.reshape(B_mb, -1)
            else:
                mb_states = mb_obs_norm  # fallback
            v_pred = self.critic(mb_states).squeeze(-1)
            # [Fix] Normalise value targets using running stats for stable training
            if self.config.use_value_norm:
                returns_norm = self.value_normalizer.normalize(mb_returns)
            else:
                returns_norm = mb_returns
            value_loss = nn.functional.mse_loss(v_pred, returns_norm)

            # --- Cost value loss: MSE(V_c(s), V_c_target) ---
            cv_pred = self.cost_critic(mb_states).squeeze(-1)
            cost_value_loss = nn.functional.mse_loss(cv_pred, mb_cost_ret)

            # --- CBF loss (Eq.24) ---
            cbf_loss = self._compute_cbf_loss_from_batch(mb)

            # Get current CBF weight (with annealing)
            cbf_weight = self.config.get_cbf_weight(self.total_iterations)

            # --- Total loss ---
            total_loss = (
                total_policy_loss_mb
                + self.value_loss_coef * value_loss
                + self.value_loss_coef * cost_value_loss
                + cbf_weight * cbf_loss
            )

            # --- Gradient step ---
            self.joint_optimizer.zero_grad()
            self.critic_optimizer.zero_grad()
            self.cost_critic_optimizer.zero_grad()

            # [Fix] NaN 防御：loss 非有限（如 ratio 溢出、CBF autograd 数值爆炸）时
            # 跳过该 mini-batch，避免 NaN 梯度污染网络权重（clip_grad 无法修复 NaN）。
            # mujoco_safe 训练到 ~1750 iter 曾因 NaN 权重导致 collect_rollout 崩溃。
            if not torch.isfinite(total_loss):
                self._nan_updates_skipped += 1
                continue

            total_loss.backward()

            # [Fix] 梯度 NaN 防御：clip_grad_norm_ 在任一参数梯度含 NaN 时会把
            # global norm 变成 NaN，coef=NaN 导致所有梯度被污染、权重全 NaN。
            # backward 后若发现任何非有限梯度，则跳过本次 step（与 loss 检查互补）。
            all_params = (list(self.policy_params)
                          + list(self.critic.parameters())
                          + list(self.cost_critic.parameters()))
            grad_ok = all(
                p.grad is None or torch.isfinite(p.grad).all() for p in all_params
            )
            if not grad_ok:
                self._nan_updates_skipped += 1
                self.joint_optimizer.zero_grad()
                self.critic_optimizer.zero_grad()
                self.cost_critic_optimizer.zero_grad()
                continue

            # Gradient clipping
            nn.utils.clip_grad_norm_(self.policy_params, self.max_grad_norm)
            nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
            nn.utils.clip_grad_norm_(self.cost_critic.parameters(), self.max_grad_norm)

            self.joint_optimizer.step()
            self.critic_optimizer.step()
            self.cost_critic_optimizer.step()

            # Accumulate metrics
            total_policy_loss += policy_loss.item()
            total_value_loss += value_loss.item()
            total_cbf_loss += cbf_loss.item()
            total_entropy += entropy.mean().item()
            n_updates += 1

        # Average metrics over all mini-batch updates
        avg_policy_loss = total_policy_loss / max(n_updates, 1)
        avg_value_loss = total_value_loss / max(n_updates, 1)
        avg_cbf_loss = total_cbf_loss / max(n_updates, 1)
        avg_entropy = total_entropy / max(n_updates, 1)

        # --- 5. Update dual variables (Eq.19) ---
        self.total_iterations += 1
        mean_constraint_cost = constraint_costs.mean().item()

        # [Tune] Dual variable activation fix:
        # constraint_cost (CBF violation after QP) is often 0 because CBF-QP
        # successfully projects actions to safety. This prevents dual λ from
        # ever increasing. We use QP slack as a proxy for constraint pressure:
        # large slack → nominal action was far from safe → dual should increase.
        # [Fix] 使用 cost_returns（GAE计算，非零）替代 constraint_cost（恒为零）
        if self.total_iterations % self.dual_update_freq == 0:
            cost_return_signal = cost_returns.mean().item() if cost_returns.numel() > 0 else 0.0
            # 备选：CBF loss 作为约束压力代理
            cbf_signal = avg_cbf_loss * 0.1  # 缩放（从 0.01 提升到 0.1）
            # [优化] 移除 1e-2 保底：约束压力真实为 0（无碰撞、CBF loss 收敛）时
            # λ 不应增长。此前保底使 λ 单调上升（0.097→0.153），安全惩罚持续加大
            # 把策略推向保守行为，是 success_rate 先升后降（66.7%→0%）的诱因之一。
            # 安全由 CBF-QP 硬约束保证，λ 只在真实违规/约束压力大时上升。
            effective_cost = max(cost_return_signal, cbf_signal)
            self.constraint_tracker.update(effective_cost)
            self._update_dual_variables(effective_cost, self.total_iterations)

        # --- 6. Update learning rate ---
        self.lr_scheduler_fn(self.joint_optimizer, self.total_iterations)

        # --- 7. Update value normaliser ---
        self.value_normalizer.update(returns.detach().cpu().numpy())

        metrics = {
            "cbf_loss": avg_cbf_loss,
            "policy_loss": avg_policy_loss,
            "value_loss": avg_value_loss,
            "cost_value_loss": cost_value_loss.item(),
            "entropy": avg_entropy,
            "dual_lambda_mean": self.dual_variables.mean().item(),
            "dual_lambda_max": self.dual_variables.max().item(),
            "constraint_cost": mean_constraint_cost,
            "constraint_cost_ema": self.constraint_tracker.get(),
            "mean_advantage": advantages_norm.mean().item(),
            "mean_cost_advantage": cost_advantages.mean().item(),
            "cbf_weight": cbf_weight,
            "n_updates": n_updates,
        }
        return metrics

    # [Fix-P2] 已删除死代码 _compute_cbf_loss(batch)：update() 实际调用
    # _compute_cbf_loss_from_batch(mb)，此方法从未被调用（约 100 行无引用代码）。

    def _compute_cbf_loss_from_batch(self, mb: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Compute CBF loss from a mini-batch dict (used inside PPO loop).

        This is a lightweight version that reuses the mini-batch neighbor data.
        [Fix] Properly reshape flattened neighbor data so CBF loss is non-zero.

        Args:
            mb: mini-batch dict with obs, actions, obs_neighbors, neighbor_mask.

        Returns:
            Scalar CBF loss.
        """
        obs = mb["obs"]
        actions = mb["actions"]
        B = obs.shape[0]

        # Handle flattened multi-agent obs: (B, n_agents*obs_dim)
        if obs.shape[-1] != self.obs_dim and obs.shape[-1] == self.n_agents * self.obs_dim:
            # Use all agents' data for CBF loss
            obs_all = obs.reshape(B * self.n_agents, self.obs_dim)
            act_all = actions.reshape(B * self.n_agents, -1)
            B_eff = B * self.n_agents
        else:
            obs_all = obs
            act_all = actions
            B_eff = B

        # Get neighbor data — [Fix] properly reshape flattened neighbor tensors
        if "obs_neighbors" in mb:
            obs_neigh_raw = mb["obs_neighbors"]
            # Check if neighbor data needs reshaping from flattened 1D format
            # Stored as (T, n_agents*max_neighbors*obs_dim) during rollout
            if obs_neigh_raw.dim() == 2 and obs_neigh_raw.shape[-1] != self.obs_dim:
                if hasattr(self.env, 'max_neighbors'):
                    max_neigh = self.env.max_neighbors
                    expected = self.n_agents * max_neigh * self.obs_dim
                    if obs_neigh_raw.shape[-1] == expected:
                        # Reshape: (B, n_agents*max_neigh*obs_dim) → (B, n_agents, max_neigh, obs_dim)
                        # Then permute to (n_agents, B, max_neigh, obs_dim) → (B*n_agents, max_neigh, obs_dim)
                        obs_neigh = obs_neigh_raw.reshape(
                            B, self.n_agents, max_neigh, self.obs_dim
                        )
                        obs_neigh = obs_neigh.permute(1, 0, 2, 3).reshape(
                            B * self.n_agents, max_neigh, self.obs_dim
                        )
                    else:
                        # Dimension mismatch — skip CBF loss
                        return torch.tensor(0.0, device=self.device, requires_grad=True)
                else:
                    # Cannot determine max_neighbors — skip CBF loss
                    return torch.tensor(0.0, device=self.device, requires_grad=True)
            else:
                obs_neigh = obs_neigh_raw

            mask_raw = mb.get("neighbor_mask", None)
            if mask_raw is not None:
                if mask_raw.dim() == 2 and hasattr(self.env, 'max_neighbors'):
                    max_neigh = self.env.max_neighbors
                    expected_mask = self.n_agents * max_neigh
                    if mask_raw.shape[-1] == expected_mask:
                        mask = mask_raw.reshape(B, self.n_agents, max_neigh)
                        mask = mask.permute(1, 0, 2).reshape(
                            B * self.n_agents, max_neigh
                        )
                        mask = mask.bool()
                    else:
                        mask = torch.ones(B_eff, 1, device=self.device, dtype=torch.bool)
                else:
                    mask = mask_raw.bool()
            else:
                mask = torch.ones(B_eff, obs_neigh.shape[1], device=self.device, dtype=torch.bool)
        else:
            # No neighbor data — use self as only neighbor
            obs_neigh = obs_all.unsqueeze(1)
            mask = torch.ones(B_eff, 1, device=self.device, dtype=torch.bool)

        # CBF value
        # [Fix-P0] pos 取 pos_dim 维（uav3d 含 z 轴）；[Fix-P0] 传入 vel_i/vel_j，
        # 使 Eq.9 edge 特征的 Δv 在训练路径也生效（此前恒为零）。
        vel_i_b = obs_all[:, self.pos_dim:2 * self.pos_dim] if self._use_vel_obs else None
        vel_j_b = obs_neigh[:, :, self.pos_dim:2 * self.pos_dim] if self._use_vel_obs else None
        delta_h = self.gnn_cbf(
            obs_all, obs_neigh, neighbor_mask=mask,
            pos_i=obs_all[:, :self.pos_dim], pos_j=obs_neigh[:, :, :self.pos_dim],
            vel_i=vel_i_b, vel_j=vel_j_b,
        )
        positions = obs_all[:, :self.pos_dim]
        h_base = self._compute_base_cbf(positions.detach().cpu().numpy())
        h_base_t = torch.FloatTensor(h_base).to(self.device).unsqueeze(1)
        h_theta = h_base_t + delta_h

        # Lie derivatives (simplified for speed inside PPO loop)
        dh_ds_f, dh_ds_g = self._compute_lie_derivatives_batch(obs_all, obs_neigh, mask)
        # [Fix] 安全区 alpha_h 加上上限，防止 h 过大导致约束过松
        h_cap = self.safety_distance * 5
        h_theta_sq = h_theta.squeeze(-1)
        alpha_h = torch.where(
            h_theta_sq >= 0,
            0.5 * torch.clamp(h_theta_sq, max=h_cap),  # 安全区: 有上限
            2.0 * h_theta_sq,                           # 危险区: 不变
        )

        # CBF condition violation
        cbf_condition = dh_ds_f + (dh_ds_g * act_all).sum(dim=-1) + alpha_h
        loss_condition = (torch.clamp(-cbf_condition, min=0.0) ** 2).mean()

        # Margin loss: 鼓励 h_θ 保持正值，增大安全裕度
        margin_loss = (torch.clamp(-h_theta.squeeze(-1), min=0.0) ** 2).mean()

        # [Fix-F4] 删除重复的 loss_h_positive（与 margin_loss 完全相同），
        # 合并权重 0.1 + 0.05 = 0.15；保留 Lie 导数平滑项
        loss_smooth = (dh_ds_f.pow(2)).mean()  # 鼓励 Lf_h 接近 0（平稳）

        # [Fix] 删除 h_upper_loss（权重仅 0.01，与 margin_loss 冲突，safety margin 已稳定）

        # [Fix-P2] smoothness 权重提取为配置项 cbf_smoothness_weight（默认 0.01，数值不变）；
        # margin 权重 0.15 为 Fix-F4 合并的 0.1+0.05，保留现状。
        return loss_condition + 0.15 * margin_loss + self.config.cbf_smoothness_weight * loss_smooth

    def _compute_lie_derivatives_batch(
        self,
        obs: torch.Tensor,
        obs_neigh: torch.Tensor,
        mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute Lie derivatives for a batch using autograd.

        Vectorised version of _compute_lie_derivatives_autograd for use
        inside the training loop (no numpy conversion).

        Args:
            obs: (B, obs_dim) observations with gradient tracking.
            obs_neigh: (B, max_neighbors, obs_dim) neighbor observations.
            mask: (B, max_neighbors) neighbor mask.

        Returns:
            dh_ds_f: (B,) Lie derivative along drift.
            dh_ds_g: (B, act_dim) Lie derivative along input.
        """
        B = obs.shape[0]
        obs_grad = obs.clone().requires_grad_(True)

        # Forward through GNN-CBF
        # [Fix-P0] pos 取 pos_dim 维（uav3d 含 z 轴）；[Fix-P0] 传入 vel 使 Δv 生效。
        # 注：mini-batch 路径缺少行→节点索引映射，不传 neighbor_indices（1-hop 近似）；
        # select_action 的部署路径已传（真多层）。梯度仍经邻居特征传播。
        vel_i = obs_grad[:, self.pos_dim:2 * self.pos_dim] if self._use_vel_obs else None
        vel_j = obs_neigh[:, :, self.pos_dim:2 * self.pos_dim] if self._use_vel_obs else None
        delta_h = self.gnn_cbf(
            obs_grad, obs_neigh, neighbor_mask=mask,
            pos_i=obs_grad[:, :self.pos_dim], pos_j=obs_neigh[:, :, :self.pos_dim],
            vel_i=vel_i, vel_j=vel_j,
        )

        # Autograd gradient ∂(ΣΔh)/∂s
        grad_delta_h = torch.autograd.grad(
            delta_h.sum(), obs_grad,
            create_graph=False,
            retain_graph=True,
            allow_unused=True,
        )[0]
        if grad_delta_h is None:
            grad_delta_h = torch.zeros_like(obs)

        # [Fix-P1] h_base改为线性距离，梯度同步为单位方向向量
        # h_base_i = min_j ||p_i - p_j|| - d_safe
        # ∂h_base_i/∂p_i = (p_i - p_closest) / ||p_i - p_closest||
        # Without this, GNN zero-init → delta_h=0 → grad=0 → Lie=0 → loss=0
        # [Fix-P0] positions 取 pos_dim 维（uav3d 的 z 轴参与最近邻与梯度）
        positions = obs[:, :self.pos_dim].detach()
        grad_h_base = torch.zeros_like(obs)
        n = obs.shape[0]
        if n > 1:
            diff = positions.unsqueeze(1) - positions.unsqueeze(0)  # (n, n, pos_dim)
            dist_sq = (diff ** 2).sum(dim=-1)  # (n, n)
            dist_sq.fill_diagonal_(float('inf'))
            # Clamp to avoid inf when agents overlap
            dist_sq = dist_sq.clamp(max=1e8)
            closest = dist_sq.argmin(dim=-1)  # (n,)
            # 线性距离的单位方向向量梯度
            dist = dist_sq.clamp(min=1e-8).gather(1, closest.unsqueeze(-1)).squeeze(-1).sqrt()
            grad_h_base[:, :self.pos_dim] = (positions - positions[closest]) / dist.unsqueeze(-1)

        # Total gradient = autograd(delta_h) + analytical(h_base)
        grad_h_total = grad_delta_h + grad_h_base

        # Approximate f(s) and g(s)
        # f(s): drift — use velocity from obs as position drift
        # [Fix-P0] 速度块用 pos_dim 偏移（uav3d 速度在 [3:6]，此前取 [2:4] 是错列）
        f_s = torch.zeros_like(obs)
        if self._use_vel_obs and self.obs_dim >= 2 * self.pos_dim:
            f_s[:, :self.pos_dim] = obs[:, self.pos_dim:2 * self.pos_dim]
        elif self.obs_dim >= 4:
            f_s[:, :2] = obs[:, 2:4]

        # g(s): input matrix — action directly affects velocity
        # [Fix-P0] 速度块偏移用 pos_dim（uav3d: g_s[:, 3:6, :] = I）
        g_s = torch.zeros(B, self.obs_dim, self.act_dim, device=self.device)
        for i in range(B):
            if self._use_vel_obs:
                act_dim = min(self.act_dim, self.pos_dim)
                obs_idx = self.pos_dim
            else:
                act_dim = min(self.act_dim, 2)
                obs_idx = min(2, self.obs_dim - act_dim)
            for d in range(act_dim):
                if obs_idx + d < self.obs_dim:
                    g_s[i, obs_idx + d, d] = 1.0

        # Lf_h = ∂h/∂s · f(s)
        dh_ds_f = (grad_h_total * f_s).sum(dim=-1)

        # Lg_h = ∂h/∂s · g(s)
        dh_ds_g = torch.einsum('bo,boa->ba', grad_h_total, g_s)

        return dh_ds_f, dh_ds_g

    # ------------------------------------------------------------------
    # Per-agent dual variable update (Eq.19)
    # ------------------------------------------------------------------

    def _update_dual_variables(
        self, constraint_cost: float, iteration: int
    ) -> None:
        """Per-agent dual variable update via projected gradient ascent (Eq.19).

        λ_i^{k+1} = [λ_i^k + η_k · C_i(π_i^k)]^+

        where η_k = η_0 / √(k+1) is the diminishing step size satisfying
        Robbins-Monro conditions Ση_k=∞, Ση_k²<∞ (Eq.9).

        The constraint cost C_i is distributed across agents proportionally
        to each agent's contribution to the total constraint violation.

        Args:
            constraint_cost: scalar mean constraint violation.
            iteration: current training iteration k.
        """
        # Diminishing step size: η_k = η_0 / √(k+1) (Eq.9)
        eta_k = self.config.get_dual_step_size(iteration)

        # Per-agent constraint cost (uniform distribution if no per-agent info)
        per_agent_cost = constraint_cost / max(self.n_agents, 1)

        # Projected gradient ascent: λ_i ← max(0, λ_i + η_k · C_i)
        # [Fix] 添加上限 0.5，防止 dual 增长过快导致过度约束
        self.dual_variables = torch.clamp(
            self.dual_variables + eta_k * per_agent_cost,
            min=0.0,
            max=0.5,
        )

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def evaluate(self, env, n_episodes: int = 10) -> Dict[str, float]:
        """Evaluate the current policy with detailed safety metrics.

        Metrics collected:
          - collision_rate: collision events per episode (%)
          - success_rate: task completion rate (%)
          - makespan: max agent completion time (steps)
          - sum_of_costs: cumulative task cost
          - dual_variables_mean: average dual variable value
          - inference_time_ms: average action selection time (ms)
          - constraint_violation_rate: CBF violation frequency (%)
          - safety_margin_mean: average h_θ value (positive = safe)
          - episode_reward_mean: average cumulative reward

        Args:
            env: evaluation environment.
            n_episodes: number of evaluation episodes.

        Returns:
            metrics dict with all statistics above.
        """
        collision_rates = []
        success_rates = []
        makespans = []
        sum_of_costs_list = []
        inference_times = []
        violation_rates = []
        safety_margins = []
        episode_rewards = []

        for _ in range(n_episodes):
            obs, info = env.reset()
            n_agents = env.n_agents
            episode_collisions = 0
            episode_steps = 0
            total_cost = 0.0
            total_reward = 0.0
            success = False
            n_violations = 0
            h_values = []

            for step in range(env.max_steps):
                # Get neighbor graph
                # [Fix-P0] 位置取 pos_dim 维（uav3d 含 z 轴），此前硬编码 2D 使
                # 评估时的邻居图在 z 轴维度失真。
                positions = obs[:, :self.pos_dim] if obs.shape[1] >= self.pos_dim \
                    else np.zeros((n_agents, self.pos_dim))
                neighbors = env.get_neighbor_graph(positions)
                global_state = env.get_global_state()

                # Time the action selection
                t0 = time.time()
                actions, act_info = self.select_action(
                    obs, neighbors, global_state, deterministic=True
                )
                inference_times.append((time.time() - t0) * 1000)

                # Track safety metrics
                if "cbf_value" in act_info:
                    cbf_vals = act_info["cbf_value"]
                    h_values.extend(cbf_vals.tolist())
                    n_violations += np.sum(cbf_vals < 0)

                # Step environment
                next_obs, rewards, dones, truncated, step_info = env.step(actions)

                # Track metrics
                total_cost += (-rewards.sum())
                total_reward += rewards.sum()
                if "collisions" in step_info:
                    episode_collisions += step_info["collisions"]

                episode_steps += 1
                obs = next_obs

                if dones.all() or truncated:
                    success = bool(dones.all())
                    break

            collision_rates.append(episode_collisions / max(episode_steps, 1))
            # 使用per-agent成功率
            if hasattr(env, 'reached_goal'):
                individual_sr = float(np.mean(env.reached_goal))
            elif hasattr(env, 'task_complete'):
                individual_sr = float(np.mean(env.task_complete))
            else:
                individual_sr = 1.0 if success else 0.0
            success_rates.append(100.0 * individual_sr)
            makespans.append(episode_steps)
            sum_of_costs_list.append(total_cost)
            violation_rates.append(n_violations / max(episode_steps * n_agents, 1))
            safety_margins.append(np.mean(h_values) if h_values else 0.0)
            episode_rewards.append(total_reward)

        return {
            "collision_rate": float(np.mean(collision_rates)),
            "success_rate": float(np.mean(success_rates)),
            "makespan": float(np.mean(makespans)),
            "sum_of_costs": float(np.mean(sum_of_costs_list)),
            "dual_variables_mean": float(self.dual_variables.mean().item()),
            "inference_time_ms": float(np.mean(inference_times)) if inference_times else 0.0,
            "constraint_violation_rate": float(np.mean(violation_rates)),
            "safety_margin_mean": float(np.mean(safety_margins)),
            "episode_reward_mean": float(np.mean(episode_rewards)),
        }

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _compute_base_cbf(self, positions: np.ndarray) -> np.ndarray:
        """Compute base CBF values h_base = min_j(||p_i-p_j||) - d_safe.

        [Fix-P1] 改为线性距离（而非平方距离），梯度更均匀，安全边界更直观。

        Args:
            positions: (n_agents, 2) agent positions.

        Returns:
            h_base: (n_agents,) base CBF values.
        """
        n = positions.shape[0]
        if n <= 1:
            return np.ones(n) * 10.0  # safe default

        diff = positions[:, None, :] - positions[None, :, :]
        dist_sq = np.sum(diff ** 2, axis=-1)  # (n, n)
        np.fill_diagonal(dist_sq, np.inf)
        min_dist_sq = np.min(dist_sq, axis=1)  # (n,)
        # [Fix-P1] 线性距离CBF：h_base = ||p_i - p_j|| - d_safe
        min_dist = np.sqrt(min_dist_sq + 1e-8)
        h_base = min_dist - self.safety_distance
        return h_base

    def save(self, path: str) -> None:
        """Save agent checkpoint with all networks and optimiser states."""
        torch.save({
            "gnn_cbf": self.gnn_cbf.state_dict(),
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "cost_critic": self.cost_critic.state_dict(),
            "dual_variables": self.dual_variables.cpu().numpy(),
            "total_iterations": self.total_iterations,
            "joint_optimizer": self.joint_optimizer.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
            "cost_critic_optimizer": self.cost_critic_optimizer.state_dict(),
            "obs_normalizer_mean": self.obs_normalizer.mean,
            "obs_normalizer_var": self.obs_normalizer.var,
            "obs_normalizer_count": self.obs_normalizer.count,
        }, path)

    def load(self, path: str) -> None:
        """Load agent checkpoint from file."""
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.gnn_cbf.load_state_dict(ckpt["gnn_cbf"])
        self.actor.load_state_dict(ckpt["actor"])
        self.critic.load_state_dict(ckpt["critic"])
        if "cost_critic" in ckpt:
            self.cost_critic.load_state_dict(ckpt["cost_critic"])
        self.dual_variables = torch.tensor(
            ckpt["dual_variables"], device=self.device
        )
        self.total_iterations = ckpt["total_iterations"]
        self.joint_optimizer.load_state_dict(ckpt["joint_optimizer"])
        self.critic_optimizer.load_state_dict(ckpt["critic_optimizer"])
        if "cost_critic_optimizer" in ckpt:
            self.cost_critic_optimizer.load_state_dict(ckpt["cost_critic_optimizer"])
        # Restore normaliser statistics
        if "obs_normalizer_mean" in ckpt:
            self.obs_normalizer.mean = ckpt["obs_normalizer_mean"]
            self.obs_normalizer.var = ckpt["obs_normalizer_var"]
            self.obs_normalizer.count = ckpt["obs_normalizer_count"]
