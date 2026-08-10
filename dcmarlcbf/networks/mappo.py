"""
MAPPO Actor-Critic networks for DC-MARL-CBF.

Provides:
  - ``MAPPOActor``  – stochastic Gaussian policy with tanh squashing
  - ``MAPPOCritic`` – centralised value function with value normalisation

These implement the actor-critic backbone used in the MAPPO algorithm
within the DC-MARL-CBF framework (Section 4.2-4.3 of the paper).

Key features:
  - Orthogonal initialisation (gain=√2 for hidden, gain=0.01 for output)
  - Optional observation / value normalisation via RunningMeanStd
  - Tanh squashing for bounded action spaces with log_prob correction
  - Entropy computation for exploration bonus
  - Optional GNN encoder for neighbor-aware policies
  - Value clipping for stable training

References:
  - Section 4.2: MAPPO actor-critic architecture
  - Section 4.3: CBF-QP integration with learned policies
  - Huang et al. (2021): The MAPPO paper
  - Haarnoja et al. (2018): SAC tanh squashing
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal
from typing import Tuple, Optional, Dict

# Import utility components
from ..utils import RunningMeanStd, orthogonal_init


# ──────────────────────────────────────────────
# MAPPO Actor Network
# ──────────────────────────────────────────────

class MAPPOActor(nn.Module):
    """Enhanced MAPPO Actor network with tanh squashing.

    Architecture (Section 4.2 of the paper):
        1. [Optional] Observation normalisation via RunningMeanStd
        2. 3-layer MLP (hidden_dim=128) + tanh activation
        3. [Optional] GNN encoder for neighbor information aggregation
        4. Gaussian policy head: mean + log_std
        5. Tanh squashing: a = tanh(mean + std * ε) * action_scale
        6. Corrected log_prob: log π(a|s) includes tanh Jacobian term

    The tanh squashing ensures actions are bounded in [-action_scale, action_scale],
    which is critical for safe control.  The log_prob correction accounts for the
    change of variables under the tanh transformation:
        log π_tanh(a|s) = log π_gauss(u|s) - Σ log(1 - tanh(u)² + ε)
    where u is the pre-tanh Gaussian sample and a = tanh(u) * scale.

    Args:
        obs_dim: Dimension of each agent's local observation.
        act_dim: Dimension of the action space.
        hidden_dim: Hidden layer width (default: 128, per Table 2).
        log_std_init: Initial value for log standard deviation (default: -0.5).
        log_std_min: Minimum log_std to prevent degenerate policies (default: -5.0).
        log_std_max: Maximum log_std to prevent overly stochastic policies (default: 2.0).
        action_scale: Scale factor for tanh-squashed actions (default: 1.0).
        use_obs_norm: Whether to normalise observations (default: True).
        use_gnn: Whether to use a GNN encoder for neighbor features (default: False).
        gnn_hidden_dim: Hidden dim for GNN if used (default: 128).
        gnn_n_heads: Number of attention heads for GNN (default: 4).
        dropout: Dropout rate for regularisation (default: 0.0).
    """

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden_dim: int = 128,
        log_std_init: float = -0.5,
        log_std_min: float = -5.0,
        log_std_max: float = 2.0,
        action_scale: float = 1.0,
        use_obs_norm: bool = True,
        use_gnn: bool = False,
        gnn_hidden_dim: int = 128,
        gnn_n_heads: int = 4,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.hidden_dim = hidden_dim
        self.action_scale = action_scale
        self.log_std_min = log_std_min
        self.log_std_max = log_std_max
        self.use_obs_norm = use_obs_norm
        self.use_gnn = use_gnn

        # --- Observation normalisation (Section 4.2) ---
        if use_obs_norm:
            self.obs_norm = RunningMeanStd(shape=(obs_dim,), clip=10.0)
        else:
            self.obs_norm = None

        # --- Feature extraction trunk ---
        # 3-layer MLP with tanh activation (Section 4.2, Table 2)
        # Orthogonal init with gain=√2 for tanh networks
        self.fc1 = nn.Linear(obs_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, hidden_dim)

        # Optional dropout for regularisation
        self.dropout = nn.Dropout(dropout) if dropout > 0 else None

        # --- Optional GNN encoder for neighbor information ---
        # When use_gnn=True, a lightweight GNN encodes neighbor observations
        # and the resulting embedding is concatenated with the trunk output.
        if use_gnn:
            self.gnn_fc = nn.Sequential(
                nn.Linear(obs_dim, gnn_hidden_dim),
                nn.Tanh(),
                nn.Linear(gnn_hidden_dim, gnn_hidden_dim),
            )
            # After GNN, project neighbor info to hidden_dim
            self.gnn_proj = nn.Linear(gnn_hidden_dim, hidden_dim)
            # Trunk output after GNN fusion
            trunk_out_dim = hidden_dim * 2
        else:
            self.gnn_fc = None
            self.gnn_proj = None
            trunk_out_dim = hidden_dim

        # --- Policy head: Gaussian mean ---
        self.mean_head = nn.Linear(trunk_out_dim, act_dim)

        # --- Learnable log standard deviation (state-independent) ---
        # State-independent log_std is standard in PPO/MAPPO implementations
        self.log_std = nn.Parameter(
            torch.full((act_dim,), log_std_init), requires_grad=True
        )

        # --- Orthogonal initialisation ---
        # gain=√2 for hidden layers (optimal for tanh activation)
        # gain=0.01 for output layer (small initial actions)
        self._init_weights()

    def _init_weights(self) -> None:
        """Orthogonal initialisation following MAPPO convention.

        Hidden layers: orthogonal with gain=√2 (for tanh activations).
        Output layers: orthogonal with gain=0.01 (small initial outputs).
        """
        orthogonal_init(self.fc1, gain=math.sqrt(2))
        orthogonal_init(self.fc2, gain=math.sqrt(2))
        orthogonal_init(self.fc3, gain=math.sqrt(2))
        orthogonal_init(self.mean_head, gain=0.01)

        if self.gnn_fc is not None:
            for layer in self.gnn_fc:
                if isinstance(layer, nn.Linear):
                    orthogonal_init(layer, gain=math.sqrt(2))
            orthogonal_init(self.gnn_proj, gain=math.sqrt(2))

    def _extract_features(
        self,
        obs: torch.Tensor,
        neighbors: Optional[torch.Tensor] = None,
        update_stats: bool = True,
    ) -> torch.Tensor:
        """Extract features from observations (and optional neighbor info).

        Args:
            obs: (batch, obs_dim) agent local observations.
            neighbors: (batch, max_neighbors, obs_dim) optional neighbor obs.
            update_stats: If True, update obs_norm running statistics with obs
                (仅数据收集阶段应为 True，见 forward 说明).

        Returns:
            features: (batch, trunk_out_dim) extracted feature vector.
        """
        # Optional observation normalisation
        # [Fix-P2] 统计更新仅限数据收集阶段（update_stats=True）：PPO 多 epoch
        # 更新期同一批 obs 会被反复前向，若每次前向都更新统计量，归一化口径会在
        # epoch 之间漂移。get_action（收集）传 True，get_log_prob/evaluate（更新）传 False。
        if self.obs_norm is not None and self.training and update_stats:
            obs_np = obs.detach().cpu().numpy()
            self.obs_norm.update(obs_np)

        if self.obs_norm is not None:
            x = self.obs_norm.normalize(obs)
        else:
            x = obs

        # 3-layer MLP with tanh activation (Section 4.2)
        x = torch.tanh(self.fc1(x))
        if self.dropout is not None:
            x = self.dropout(x)
        x = torch.tanh(self.fc2(x))
        if self.dropout is not None:
            x = self.dropout(x)
        x = torch.tanh(self.fc3(x))

        # Optional GNN neighbor encoding
        if self.use_gnn and neighbors is not None:
            B, M, _ = neighbors.shape
            # Encode each neighbor's observation
            # Normalise neighbor observations if using obs_norm
            if self.obs_norm is not None:
                neighbors_flat = neighbors.reshape(-1, self.obs_dim)
                neighbors_norm = self.obs_norm.normalize(neighbors_flat)
                neighbors_flat = neighbors_norm
            else:
                neighbors_flat = neighbors.reshape(-1, self.obs_dim)

            # GNN encoding of neighbors
            neighbor_feat = self.gnn_fc(neighbors_flat)  # (B*M, gnn_hidden)
            neighbor_feat = neighbor_feat.reshape(B, M, -1)

            # Mean pooling over neighbors (simple aggregation)
            neighbor_agg = neighbor_feat.mean(dim=1)  # (B, gnn_hidden)
            neighbor_proj = self.gnn_proj(neighbor_agg)  # (B, hidden_dim)

            # Concatenate trunk features with neighbor features
            x = torch.cat([x, neighbor_proj], dim=-1)  # (B, 2*hidden_dim)

        return x

    def forward(
        self,
        obs: torch.Tensor,
        neighbors: Optional[torch.Tensor] = None,
        update_stats: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute the Gaussian policy parameters (mean, log_std).

        Args:
            obs: (batch, obs_dim) agent local observations.
            neighbors: (batch, max_neighbors, obs_dim) optional neighbor obs.
            update_stats: [Fix-P2] 是否用本批 obs 更新 obs_norm 统计量。
                数据收集（get_action）为 True；PPO 多 epoch 更新期（get_log_prob/
                evaluate）应传 False，避免同一批 obs 反复更新统计导致归一化口径漂移。
                默认 True 保持直接调用 forward 的既有行为。

        Returns:
            mean: (batch, act_dim) mean of the Gaussian before tanh.
            log_std: (act_dim,) clamped learnable log standard deviation.
        """
        features = self._extract_features(obs, neighbors, update_stats=update_stats)
        mean = self.mean_head(features)
        log_std = torch.clamp(self.log_std, self.log_std_min, self.log_std_max)
        return mean, log_std

    def get_action(
        self,
        obs: torch.Tensor,
        neighbors: Optional[torch.Tensor] = None,
        deterministic: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample an action with tanh squashing and compute log_prob.

        Implements the reparameterised policy with tanh squashing:
            u = mean + std * ε,  ε ~ N(0, I)       (reparameterisation)
            a = tanh(u) * action_scale              (squashing)
            log π(a|s) = log N(u; mean, std) - Σ log(1 - tanh(u)² + ε)
                                                    (change of variables)

        Args:
            obs: (batch, obs_dim) agent observations.
            neighbors: (batch, max_neighbors, obs_dim) optional neighbor obs.
            deterministic: If True, return the mean action (no sampling).

        Returns:
            action: (batch, act_dim) tanh-squashed action scaled by action_scale.
            log_prob: (batch,) log probability with tanh correction.
            entropy: (batch,) entropy of the Gaussian (before tanh).
        """
        # [Fix-P2] 数据收集阶段更新 obs_norm 统计量（与更新期 get_log_prob 区分）
        mean, log_std = self.forward(obs, neighbors, update_stats=True)
        std = log_std.exp()

        if deterministic:
            # For evaluation: use mean directly
            u = mean
            action = torch.tanh(u) * self.action_scale
            # [Fix-P3] 语义说明：deterministic 模式取高斯均值作为动作，此时 log_prob
            # 是“最可能动作”处的密度值（mode 密度），并非随机采样的真实概率分布；
            # 仅供评估/对比参考，不应作为 PPO 的 old_log_prob 使用。
            log_prob_gaussian = Normal(mean, std).log_prob(u).sum(dim=-1)
            # Tanh correction
            log_prob = log_prob_gaussian - self._tanh_log_prob_correction(u)
            # Entropy of Gaussian (no tanh effect for deterministic)
            entropy = Normal(mean, std).entropy().sum(dim=-1)
        else:
            # Reparameterised sampling
            dist = Normal(mean, std)
            u = dist.rsample()  # reparameterised sample (allows backprop)
            action = torch.tanh(u) * self.action_scale

            # Log prob with tanh correction (Haarnoja et al., 2018)
            log_prob_gaussian = dist.log_prob(u).sum(dim=-1)
            log_prob = log_prob_gaussian - self._tanh_log_prob_correction(u)

            # Entropy of the Gaussian distribution
            entropy = dist.entropy().sum(dim=-1)

        return action, log_prob, entropy

    def get_log_prob(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        neighbors: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Evaluate log probability of given actions under the current policy.

        Inverses the tanh squashing to recover the pre-tanh Gaussian sample:
            u = atanh(a / action_scale)
            log π(a|s) = log N(u; mean, std) - Σ log(1 - tanh(u)² + ε)

        Args:
            obs: (batch, obs_dim) observations.
            actions: (batch, act_dim) tanh-squashed actions to evaluate.
            neighbors: (batch, max_neighbors, obs_dim) optional neighbor obs.

        Returns:
            log_prob: (batch,) log probabilities with tanh correction.
            entropy: (batch,) entropy of the Gaussian distribution.
        """
        # [Fix-P2] 更新期不更新 obs_norm 统计量（与 get_action 的数据收集阶段区分）
        mean, log_std = self.forward(obs, neighbors, update_stats=False)
        std = log_std.exp()

        # Inverse tanh to recover pre-squashing action
        # u = atanh(a / scale), with clipping for numerical stability
        u = actions / self.action_scale
        u = torch.clamp(u, -0.999, 0.999)  # avoid atanh infinity
        u = torch.atanh(u)

        # Gaussian log prob
        dist = Normal(mean, std)
        log_prob_gaussian = dist.log_prob(u).sum(dim=-1)

        # Tanh Jacobian correction
        log_prob = log_prob_gaussian - self._tanh_log_prob_correction(u)

        # Entropy
        entropy = dist.entropy().sum(dim=-1)

        return log_prob, entropy

    def evaluate(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        neighbors: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Evaluate actions: return log_prob and entropy for PPO update.

        This is the main interface used during PPO training to compute
        the policy ratio r(θ) = π_θ(a|s) / π_θ_old(a|s) and entropy bonus.

        Args:
            obs: (batch, obs_dim) observations.
            actions: (batch, act_dim) actions from the old policy.
            neighbors: (batch, max_neighbors, obs_dim) optional neighbor obs.

        Returns:
            log_prob: (batch,) log probabilities under current policy.
            entropy: (batch,) entropy for the entropy bonus term.
        """
        return self.get_log_prob(obs, actions, neighbors)

    @staticmethod
    def _tanh_log_prob_correction(u: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        """Compute the tanh squashing log-probability correction term.

        When applying tanh squashing a = tanh(u), the log probability
        changes according to the Jacobian of the transformation:
            log π_tanh(a) = log π_gauss(u) - Σ_i log(1 - tanh(u_i)² + ε)

        This is derived from the change-of-variables formula for densities.
        See Haarnoja et al. (2018), Appendix C.

        Args:
            u: (batch, act_dim) pre-tanh Gaussian samples.
            eps: Small constant for numerical stability.

        Returns:
            correction: (batch,) sum of log(1 - tanh(u)² + eps) over action dims.
        """
        # 1 - tanh(u)² = 1 / cosh(u)², but computed directly for stability
        tanh_u_sq = torch.tanh(u) ** 2
        correction = torch.log(1.0 - tanh_u_sq + eps).sum(dim=-1)
        return correction


# ──────────────────────────────────────────────
# MAPPO Critic Network
# ──────────────────────────────────────────────

class MAPPOCritic(nn.Module):
    """Enhanced centralised MAPPO Critic network.

    Architecture (Section 4.2-4.3 of the paper):
        1. Input: global state (all agents' obs concatenated + optional joint actions)
        2. [Optional] Value normalisation via RunningMeanStd
        3. 3-layer MLP (hidden_dim=512, larger than actor per MAPPO convention)
        4. Value head: output scalar V(s)
        5. [Optional] Value clipping to prevent value estimate explosion

    In MAPPO, the critic is centralised: it has access to the full global
    state during training (but not during execution).  This enables learning
    a more accurate value function that accounts for all agents' behaviours.

    The critic is typically larger than the actor (512 vs 128 hidden dim)
    because it needs to model the joint value function over the full state space.

    Args:
        state_dim: Dimension of the global state vector.
        hidden_dim: Hidden layer width (default: 512, larger than actor).
        use_value_norm: Whether to normalise value estimates (default: True).
        value_clip: If set, clip value estimates to [-value_clip, value_clip].
        use_joint_actions: Whether to concatenate joint actions to the state.
        joint_act_dim: Total dimension of joint actions (if use_joint_actions).
        dropout: Dropout rate for regularisation (default: 0.0).
    """

    def __init__(
        self,
        state_dim: int,
        hidden_dim: int = 512,
        use_value_norm: bool = True,
        value_clip: Optional[float] = None,
        use_joint_actions: bool = False,
        joint_act_dim: int = 0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.hidden_dim = hidden_dim
        self.use_value_norm = use_value_norm
        self.value_clip = value_clip
        self.use_joint_actions = use_joint_actions

        # --- Value normalisation ---
        if use_value_norm:
            self.value_norm = RunningMeanStd(shape=(1,), clip=10.0)
        else:
            self.value_norm = None

        # --- Input dimension ---
        input_dim = state_dim
        if use_joint_actions:
            input_dim += joint_act_dim

        # --- 3-layer MLP (larger than actor, per MAPPO convention) ---
        # Orthogonal init with gain=√2 for hidden layers
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, hidden_dim)

        # Optional dropout
        self.dropout = nn.Dropout(dropout) if dropout > 0 else None

        # --- Value head ---
        self.value_head = nn.Linear(hidden_dim, 1)

        # --- Orthogonal initialisation ---
        self._init_weights()

    def _init_weights(self) -> None:
        """Orthogonal initialisation.

        Hidden layers: gain=√2 (for tanh/relu activations).
        Output layer: gain=0.01 (small initial value estimates).
        """
        orthogonal_init(self.fc1, gain=math.sqrt(2))
        orthogonal_init(self.fc2, gain=math.sqrt(2))
        orthogonal_init(self.fc3, gain=math.sqrt(2))
        orthogonal_init(self.value_head, gain=0.01)

    def forward(
        self,
        state: torch.Tensor,
        joint_actions: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute the value estimate V(s).

        Args:
            state: (batch, state_dim) global state vector.
                In MAPPO, this is typically all agents' observations concatenated.
            joint_actions: (batch, joint_act_dim) optional joint action vector.
                When provided, concatenated to the state for action-conditional
                value estimation (useful during training).

        Returns:
            value: (batch, 1) scalar value estimate V(s).
        """
        # Optional: concatenate joint actions to state
        if self.use_joint_actions and joint_actions is not None:
            x = torch.cat([state, joint_actions], dim=-1)
        else:
            x = state

        # 3-layer MLP with tanh activation
        x = torch.tanh(self.fc1(x))
        if self.dropout is not None:
            x = self.dropout(x)
        x = torch.tanh(self.fc2(x))
        if self.dropout is not None:
            x = self.dropout(x)
        x = torch.tanh(self.fc3(x))

        # Value head
        value = self.value_head(x)  # (batch, 1)

        # [Fix-P1] value 归一化：训练模式下对 value_head 输出做 normalize，使价值
        # 损失与归一化回报（由 update_value_norm 维护的统计量）在同一尺度；
        # get_value() 再对归一化值 denormalize 还原原始尺度。
        # 统计量未更新（count 保持初始值 1e-8）时 normalize 近似恒等，与修复前一致。
        if self.training and self.value_norm is not None and self.value_norm.count > 1.0:
            value = self.value_norm.normalize(value)

        # Optional value clipping to prevent explosion
        if self.value_clip is not None:
            value = torch.clamp(value, -self.value_clip, self.value_clip)

        return value

    def get_value(
        self,
        state: torch.Tensor,
        joint_actions: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Get value estimate without gradient (for data collection).

        This is a convenience wrapper around forward() that detaches
        the output and optionally denormalises it.

        Args:
            state: (batch, state_dim) global state vector.
            joint_actions: (batch, joint_act_dim) optional joint actions.

        Returns:
            value: (batch, 1) value estimate (detached from computation graph).
        """
        with torch.no_grad():
            value = self.forward(state, joint_actions)
            # [Fix-P1] forward() 已输出归一化价值（训练模式且统计量可用时），
            # 此处 denormalize 还原原始价值尺度，供 GAE/回报计算使用。
            # 修复前：forward() 从不归一化，此处却对“未归一化”输出做
            # denormalize，只要统计量偏离初始值（mean=0,var=1）价值估计就错误。
            if self.value_norm is not None:
                value = self.value_norm.denormalize(value)
        return value

    def update_value_norm(self, values: torch.Tensor) -> None:
        """Update the running statistics for value normalisation.

        Called during training to keep track of the value distribution.

        Args:
            values: (batch, 1) value targets to update statistics with.
        """
        if self.value_norm is not None:
            values_np = values.detach().cpu().numpy()
            self.value_norm.update(values_np)

    def normalize_value(self, value: torch.Tensor) -> torch.Tensor:
        """Normalise value estimates using running statistics.

        Args:
            value: (batch, 1) raw value estimates.

        Returns:
            Normalised values.
        """
        if self.value_norm is not None:
            return self.value_norm.normalize(value)
        return value
