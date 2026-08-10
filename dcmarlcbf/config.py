"""
Centralised hyperparameter configuration for DC-MARL-CBF.

Aligns with Table 2 in the paper.  Provides:
  - ``TrainConfig`` dataclass with all hyperparameters
  - ``EnvConfig`` dataclass for per-environment settings
  - ``parse_args()`` for CLI overrides
  - ``config_from_args()`` convenience constructor

Key references to the paper:
  - Table 2: main hyperparameters and default values
  - Section 3.3: dual decomposition parameters (dual_dim, step size schedule)
  - Section 4.1: GNN architecture (gnn_layers, attention_heads, neighbor_type)
  - Section 4.2: MAPPO parameters (ppo_epochs, mini_batch_size, entropy_coef)
  - Section 4.3: CBF loss (cbf_loss_weight, annealing)
  - Section 5.1: early stopping and learning rate schedules
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field, asdict
from typing import Dict, Any, Optional, List


# ──────────────────────────────────────────────
# Environment configs
# ──────────────────────────────────────────────

@dataclass
class EnvConfig:
    """Configuration for a single environment.

    Attributes:
        n_agents_range: (min, max) number of agents for random sampling.
        workspace_size: Side length of the square workspace (metres).
        obs_dim: Dimension of each agent's local observation vector.
        act_dim: Dimension of the continuous action space.
        max_steps: Maximum episodes steps before truncation.
        safety_radius: Minimum safe separation distance d_safe (Eq.7).
    """
    n_agents_range: tuple  # (min, max)
    workspace_size: float
    obs_dim: int
    act_dim: int
    max_steps: int
    safety_radius: float


ENV_CONFIGS: Dict[str, EnvConfig] = {
    "navigation_small": EnvConfig(
        n_agents_range=(3, 5),
        workspace_size=10.0,
        obs_dim=8,
        act_dim=2,
        max_steps=100,
        safety_radius=0.3,
    ),
    "navigation_medium": EnvConfig(
        n_agents_range=(5, 10),
        workspace_size=20.0,
        obs_dim=12,
        act_dim=2,
        max_steps=200,
        safety_radius=0.3,
    ),
    "navigation_large": EnvConfig(
        n_agents_range=(10, 20),
        workspace_size=40.0,
        obs_dim=16,
        act_dim=2,
        max_steps=300,
        safety_radius=0.3,
    ),
    "formation": EnvConfig(
        n_agents_range=(4, 8),
        workspace_size=15.0,
        obs_dim=10,
        act_dim=2,
        max_steps=150,
        safety_radius=0.4,
    ),
    "warehouse": EnvConfig(
        n_agents_range=(8, 16),
        workspace_size=30.0,
        obs_dim=14,
        act_dim=2,
        max_steps=250,
        safety_radius=0.35,
    ),
    "uav3d": EnvConfig(
        n_agents_range=(4, 8),
        workspace_size=50.0,
        obs_dim=18,
        act_dim=3,
        max_steps=200,
        safety_radius=0.5,
    ),
}

DEFAULT_ENV: str = "navigation_medium"


# ──────────────────────────────────────────────
# Main training config
# ──────────────────────────────────────────────

@dataclass
class TrainConfig:
    """All hyperparameters for DC-MARL-CBF training (Table 2).

    Fields are grouped by category for readability.  Every field has a
    sensible default that matches the paper; use ``parse_args()`` to
    override from the command line.

    Paper cross-references:
        - Section 3.3 / Eq.(8)-(9): dual decomposition (dual_dim, step size)
        - Section 4.1 / Eq.(10)-(13): GNN architecture
        - Section 4.2: MAPPO actor-critic (ppo_epochs, mini_batch, entropy)
        - Section 4.3 / Eq.(14): CBF loss weight & annealing
        - Section 5.1: training schedule (lr_scheduler, early stopping)
    """

    # --- Environment ---
    env: str = DEFAULT_ENV
    seed: int = 42
    n_seeds: int = 5

    # --- GNN / Attention (Section 4.1, Eq.10-13) ---
    gnn_layers: int = 3                     # L in Eq.(10)-(11), number of message-passing layers
    gnn_hidden_dim: int = 128               # hidden dim for GNN node features (used by other agents)
    gnn_edge_dim: int = 8                   # edge dim for GNN-CBF attention (Eq.9)
    attention_heads: int = 4                # number of attention heads in GAT
    gnn_neighbor_radius: int = 2            # κ (kappa) – neighbor graph radius

    # --- Neighbor graph topology (Section 4.1) ---
    # 'distance': connect agents within gnn_neighbor_radius metres
    # 'khop': connect agents within khop_value hops in the k-nearest graph
    neighbor_type: str = "khop"             # 'distance' or 'khop'
    khop_value: int = 2                     # κ value for khop graph construction

    # --- Optimisation (Table 2) ---
    policy_lr: float = 3e-4                 # π network learning rate
    value_lr: float = 5e-4                  # critic V network learning rate [Tune: 1e-3→5e-4, reduce value explosion]
    cbf_loss_weight: float = 1.0            # β in Eq.(14), weight for CBF feasibility loss
    cbf_loss_annealing: bool = True         # whether to anneal β over training
    cbf_annealing_start: float = 0.1        # β start value when annealing
    cbf_annealing_end: float = 1.0          # β final value after annealing
    cbf_annealing_steps: int = 10000        # [优化] β 退火步数 100000→10000：原值与训练量
                                            # (5000 iter) 严重不匹配，训练全程 β≈0.145，
                                            # CBF loss 几乎未生效；现训练中期 β 即达 ~0.55，
                                            # 让 gnn-CBF 学习真正参与训练，提升安全性（低碰撞率）。
    batch_size_episodes: int = 32           # number of episodes per batch
    training_iterations: int = 10 ** 6      # total training iterations

    # --- RL core (Section 4.2, PPO) ---
    trust_region_radius: float = 0.2        # ε_clip for PPO clipping [Fix: was 0.01, too small]
    discount_factor: float = 0.99           # γ, discount factor
    gae_lambda: float = 0.95               # λ for GAE(λ) advantage estimation

    # --- PPO specifics (Section 4.2) ---
    ppo_epochs: int = 4                     # number of PPO update epochs per rollout
    mini_batch_size: int = 256              # size of each mini-batch for PPO updates
    entropy_coef: float = 0.1               # entropy bonus coefficient c_H [Tune: 0.02→0.05→0.1, prevent entropy collapse]
    value_loss_coef: float = 0.5            # value function loss coefficient c_V
    max_grad_norm: float = 0.5              # gradient clipping threshold

    # --- Dual decomposition (Section 3.3, Eq.8-9) ---
    dual_dim: int = 4                       # dim of per-agent dual variable λ_i ∈ R^{dual_dim}
                                            # each agent has independent λ_i vector
    dual_update_freq: int = 5               # K, update dual every K steps [Fix: 10→5, more responsive dual updates]
    initial_dual_step_size: float = 0.5     # η_0, initial dual ascent step size [Fix: 0.1→0.5, stronger dual signal]
    dual_step_size_schedule: str = "diminishing"  # 'constant' or 'diminishing'
                                                  # diminishing: η_k = η_0 / √(k+1) (Eq.9)

    # --- CBF-QP (Section 3.2, Eq.5-7) ---
    cbf_qp_horizon: int = 1                 # H_QP, QP look-ahead horizon
    safety_distance: float = 0.5            # d_safe in Eq.(7), minimum safe distance

    # --- CBF 训练细节（[Fix-P2] 魔法数字提取为配置项） ---
    cbf_enabled: bool = True                # 消融开关：False 时跳过 GNN-CBF + CBF-QP，纯 MAPPO 策略
    alpha_ramp_steps: int = 5000            # select_action 中安全动作混合比例 α 的退火步数
    cbf_margin_weight: float = 0.1          # CBF margin loss 权重（Eq.24 中 β_margin）
    cbf_smoothness_weight: float = 0.01     # CBF smoothness 正则权重（Eq.24 中 γ_smooth）

    # --- Observation / Value normalisation (Section 4.2) ---
    use_obs_norm: bool = True               # normalise observations using RunningMeanStd
    use_value_norm: bool = True             # normalise value estimates using RunningMeanStd
    obs_norm_clip: float = 10.0             # clip normalised observations to [-clip, clip]

    # --- Learning rate schedule (Section 5.1) ---
    lr_scheduler: str = "cosine"            # 'constant', 'cosine', or 'linear_decay'
    lr_warmup_steps: int = 2000             # linear warmup steps [Tune: 1000→2000, more stable early training]
    lr_min_ratio: float = 0.01              # minimum lr ratio at end of schedule

    # --- Early stopping (Section 5.1) ---
    early_stopping_patience: int = 100      # stop if no improvement for N eval periods [Tune: 50→100, was stopping at iter 1010]
    early_stopping_metric: str = "success_rate"  # [Tune: safety_rate→success_rate, directly optimise task success]
    early_stopping_min_delta: float = 0.5   # [Tune: 0.001→0.5, require meaningful SR improvement to reset patience]
    early_stopping_min_iterations: int = 5000  # [Tune] minimum iterations before early stopping can trigger

    # --- Logging / misc ---
    log_interval: int = 50                  # log every N iterations [Fix: was 100, more frequent]
    save_interval: int = 10000              # save checkpoint every N iterations
    eval_interval: int = 200                # evaluate policy every N iterations
    n_eval_episodes: int = 10               # number of episodes per evaluation
    log_dir: str = "./logs"                 # directory for logs and checkpoints
    device: str = "auto"                    # 'auto', 'cpu', or 'cuda'

    # --- Curriculum learning ---
    use_curriculum: bool = True             # whether to enable curriculum difficulty
    curriculum_stages: List[Dict[str, Any]] = field(default_factory=lambda: [
        {"start_iteration": 0,    "difficulty": 0.2},   # stage 1: easy
        {"start_iteration": 500,  "difficulty": 0.4},   # stage 2: medium
        {"start_iteration": 1000, "difficulty": 0.5},   # stage 3: hard
    ])

    # --- Populated at runtime ---
    env_config: Optional[EnvConfig] = field(default=None, repr=False)

    def __post_init__(self) -> None:
        """Resolve env_config and device."""
        if self.env_config is None:
            self.env_config = get_env_config(self.env)
        if self.device == "auto":
            try:
                import torch
                self.device = "cuda" if torch.cuda.is_available() else "cpu"
            except ImportError:
                self.device = "cpu"

    def to_dict(self) -> Dict[str, Any]:
        """Serialise to a flat dictionary (excludes nested env_config)."""
        d = asdict(self)
        d.pop("env_config", None)
        return d

    @property
    def dual_step_size_fn(self) -> str:
        """Return a human-readable description of the dual step size schedule.

        The diminishing step size follows Eq.(9):
            η_k = η_0 / √(k + 1)
        which guarantees Σ η_k = ∞ and Σ η_k² < ∞ (Robbins-Monro conditions).
        """
        if self.dual_step_size_schedule == "diminishing":
            return f"η_k = {self.initial_dual_step_size} / √(k+1)"
        return f"η_k = {self.initial_dual_step_size} (constant)"

    def get_cbf_weight(self, current_step: int) -> float:
        """Compute the current CBF loss weight β with optional annealing.

        Implements linear annealing from cbf_annealing_start to cbf_annealing_end
        over cbf_annealing_steps, as commonly used to gradually enforce safety.

        Args:
            current_step: current training iteration.

        Returns:
            Current value of β (cbf_loss_weight).
        """
        if not self.cbf_loss_annealing:
            return self.cbf_loss_weight
        progress = min(current_step / max(self.cbf_annealing_steps, 1), 1.0)
        return self.cbf_annealing_start + (
            self.cbf_annealing_end - self.cbf_annealing_start
        ) * progress

    def get_dual_step_size(self, iteration: int) -> float:
        """Compute the dual step size η_k at a given iteration.

        Supports two schedules:
          - 'constant': η_k = η_0 for all k
          - 'diminishing': η_k = η_0 / √(k+1), satisfying Robbins-Monro
            conditions Ση_k=∞, Ση_k²<∞ (Eq.9 in the paper).

        Args:
            iteration: current dual update iteration k.

        Returns:
            Step size η_k for this iteration.
        """
        if self.dual_step_size_schedule == "diminishing":
            # Eq.(9): diminishing step size（指数从 0.3 改回 0.5，加快衰减防止 dual 增长过快）
            return self.initial_dual_step_size / ((iteration + 1) ** 0.5)
        return self.initial_dual_step_size

    def get_curriculum_difficulty(self, iteration: int) -> float:
        """Return the curriculum difficulty for a given training iteration.

        The difficulty ramps linearly according to ``curriculum_stages``.
        Between stages the difficulty is linearly interpolated.
        After the last stage the difficulty stays at the final value.

        Args:
            iteration: current training iteration.

        Returns:
            difficulty: float in [0, 1].
        """
        if not self.use_curriculum or not self.curriculum_stages:
            return 0.5  # default full difficulty

        stages = sorted(self.curriculum_stages, key=lambda s: s["start_iteration"])

        # Before first stage
        if iteration <= stages[0]["start_iteration"]:
            return stages[0]["difficulty"]

        # After last stage
        if iteration >= stages[-1]["start_iteration"]:
            return stages[-1]["difficulty"]

        # Interpolate between stages
        for i in range(len(stages) - 1):
            s0 = stages[i]["start_iteration"]
            s1 = stages[i + 1]["start_iteration"]
            if s0 <= iteration < s1:
                t = (iteration - s0) / max(s1 - s0, 1)
                d0 = stages[i]["difficulty"]
                d1 = stages[i + 1]["difficulty"]
                return d0 + t * (d1 - d0)

        return stages[-1]["difficulty"]


# ──────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────

def get_env_config(env_name: str) -> EnvConfig:
    """Return the ``EnvConfig`` for a given environment name."""
    if env_name not in ENV_CONFIGS:
        raise ValueError(
            f"Unknown environment '{env_name}'. "
            f"Available: {list(ENV_CONFIGS.keys())}"
        )
    return ENV_CONFIGS[env_name]


def parse_args(argv: Optional[list] = None) -> argparse.Namespace:
    """Parse command-line arguments, overriding any hyperparameter.

    Returns:
        argparse.Namespace with all fields from ``TrainConfig``.
    """
    parser = argparse.ArgumentParser(
        description="DC-MARL-CBF: Dual-Constrained Multi-Agent RL "
                    "with Control Barrier Functions",
    )
    # --- Environment ---
    parser.add_argument("--env", type=str, default=DEFAULT_ENV,
                        choices=list(ENV_CONFIGS.keys()),
                        help="Environment name (default: %(default)s)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed (default: 42)")
    parser.add_argument("--n-seeds", type=int, default=5,
                        help="Number of seeds to run (default: %(default)s)")

    # --- GNN (Section 4.1) ---
    parser.add_argument("--gnn-layers", type=int, default=3,
                        help="Number of GNN message-passing layers L")
    parser.add_argument("--gnn-hidden-dim", type=int, default=128,
                        help="Hidden dimension for GNN layers")
    # [Fix-P1] 补充新增配置项的 CLI 参数：gnn_edge_dim 此前只能改 dataclass
    parser.add_argument("--gnn-edge-dim", type=int, default=8,
                        help="Edge feature dimension for GNN-CBF attention (Eq.9)")
    parser.add_argument("--attention-heads", type=int, default=4,
                        help="Number of attention heads in GAT")
    parser.add_argument("--gnn-neighbor-radius", type=int, default=2,
                        help="κ neighbor radius")

    # --- Neighbor graph ---
    parser.add_argument("--neighbor-type", type=str, default="khop",
                        choices=["distance", "khop"],
                        help="Neighbor graph type: 'distance' or 'khop'")
    parser.add_argument("--khop-value", type=int, default=2,
                        help="κ-hop value for khop neighbor graph")

    # --- Optimisation ---
    parser.add_argument("--policy-lr", type=float, default=3e-4)
    # [Fix] default 与 TrainConfig.value_lr=5e-4 保持一致
    parser.add_argument("--value-lr", type=float, default=5e-4,
                        help="Critic V network learning rate (default: 5e-4)")
    parser.add_argument("--cbf-loss-weight", type=float, default=1.0,
                        help="β: CBF loss weight (Eq.14)")
    parser.add_argument("--cbf-loss-annealing", action="store_true", default=True,
                        help="Enable CBF loss weight annealing")
    parser.add_argument("--no-cbf-annealing", dest="cbf_loss_annealing",
                        action="store_false", help="Disable CBF loss annealing")
    parser.add_argument("--batch-size", type=int, default=32,
                        dest="batch_size_episodes",
                        help="Number of episodes per batch")
    parser.add_argument("--training-iterations", type=int, default=10 ** 6)

    # --- RL core / PPO (Section 4.2) ---
    parser.add_argument("--discount-factor", type=float, default=0.99,
                        help="γ discount factor")
    parser.add_argument("--gae-lambda", type=float, default=0.95,
                        help="λ for GAE")
    parser.add_argument("--trust-region-radius", type=float, default=0.2,
                        help="ε_clip for PPO clipping")
    parser.add_argument("--ppo-epochs", type=int, default=4,
                        help="Number of PPO epochs per rollout")
    parser.add_argument("--mini-batch-size", type=int, default=256,
                        help="Mini-batch size for PPO updates")
    # [Fix-P1] 修复默认值不一致：TrainConfig.entropy_coef=0.1（已调优），
    # 原 CLI 默认 0.05 会静默覆盖 dataclass 值。
    parser.add_argument("--entropy-coef", type=float, default=0.1,
                        help="Entropy bonus coefficient c_H (default: 0.1)")
    parser.add_argument("--value-loss-coef", type=float, default=0.5,
                        help="Value loss coefficient c_V")
    parser.add_argument("--max-grad-norm", type=float, default=0.5,
                        help="Gradient clipping threshold")

    # --- CBF training (Eq.24 权重) ---
    # [Fix-P1] 补充新增配置项的 CLI 参数（此前只能改 dataclass）
    parser.add_argument("--alpha-ramp-steps", type=int, default=5000,
                        help="select_action 中安全动作混合比例 α 的退火步数")
    parser.add_argument("--cbf-margin-weight", type=float, default=0.1,
                        help="β_margin: CBF margin loss 权重（Eq.24）")
    parser.add_argument("--cbf-smoothness-weight", type=float, default=0.01,
                        help="γ_smooth: CBF smoothness 正则权重（Eq.24）")

    # --- Dual decomposition (Section 3.3, Eq.8-9) ---
    parser.add_argument("--dual-dim", type=int, default=4,
                        help="Dimension of per-agent dual variable λ_i")
    parser.add_argument("--dual-update-freq", type=int, default=5,
                        help="K: update dual every K steps")
    parser.add_argument("--dual-step-size", type=float, default=0.5,
                        dest="initial_dual_step_size",
                        help="η_0: initial dual step size")
    parser.add_argument("--dual-step-size-schedule", type=str, default="diminishing",
                        choices=["constant", "diminishing"],
                        help="Dual step size schedule type")

    # --- CBF-QP (Section 3.2) ---
    parser.add_argument("--cbf-qp-horizon", type=int, default=1)
    parser.add_argument("--safety-distance", type=float, default=0.5,
                        help="d_safe: minimum safe distance")

    # --- Normalisation ---
    parser.add_argument("--use-obs-norm", action="store_true", default=True,
                        help="Enable observation normalisation")
    parser.add_argument("--no-obs-norm", dest="use_obs_norm",
                        action="store_false", help="Disable observation normalisation")
    parser.add_argument("--use-value-norm", action="store_true", default=True,
                        help="Enable value normalisation")
    parser.add_argument("--no-value-norm", dest="use_value_norm",
                        action="store_false", help="Disable value normalisation")

    # --- Learning rate schedule ---
    parser.add_argument("--lr-scheduler", type=str, default="cosine",
                        choices=["constant", "cosine", "linear_decay"],
                        help="Learning rate schedule type")
    parser.add_argument("--lr-warmup-steps", type=int, default=2000,
                        help="Linear warmup steps")

    # --- Early stopping ---
    parser.add_argument("--early-stopping-patience", type=int, default=100,
                        help="Early stopping patience (eval periods)")
    parser.add_argument("--early-stopping-min-iterations", type=int, default=5000,
                        help="Minimum iterations before early stopping can trigger")

    # --- Logging / misc ---
    parser.add_argument("--log-interval", type=int, default=50,
                        help="Log every N iterations")
    parser.add_argument("--save-interval", type=int, default=10000,
                        help="Save checkpoint every N iterations")
    parser.add_argument("--eval-interval", type=int, default=200,
                        help="Evaluate every N iterations")
    parser.add_argument("--log-dir", type=str, default="./logs",
                        help="Directory for logs and checkpoints")
    parser.add_argument("--device", type=str, default="auto",
                        choices=["auto", "cpu", "cuda"],
                        help="Device to use")

    return parser.parse_args(argv)


def config_from_args(args: argparse.Namespace) -> TrainConfig:
    """Build a ``TrainConfig`` from parsed CLI arguments.

    Maps argparse's snake_case names to the dataclass fields.
    """
    return TrainConfig(**vars(args))
