"""
Utility functions and classes for DC-MARL-CBF training.

Provides:
  - ``compute_gae`` – Generalised Advantage Estimation (Schulman et al.)
  - ``compute_advantages`` – normalised advantage computation
  - ``ReplayBuffer`` – transition storage and sampling
  - ``RunningMeanStd`` – online observation / value normalisation
  - ``MiniBatchGenerator`` – PPO mini-batch sampling
  - ``ConstraintCostTracker`` – EMA constraint cost tracking
  - ``ActionScaler`` – action space rescaling
  - ``orthogonal_init`` – MAPPO-standard orthogonal initialisation
  - ``get_lr_scheduler`` – learning rate schedule factory
  - ``safe_log`` – numerically safe logarithm
  - Miscellaneous helpers
"""
from __future__ import annotations

import math
import torch
import numpy as np
import torch.nn as nn
from typing import Dict, List, Tuple, Optional, Iterator, Generator, Callable


# ──────────────────────────────────────────────
# GAE & advantages
# ──────────────────────────────────────────────

def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor,
    gamma: float = 0.99,
    lam: float = 0.95,
    next_value: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute Generalised Advantage Estimation (GAE-λ).

    Implements the recursive formula:
        δ_t = r_t + γ V(s_{t+1}) (1 - d_t) - V(s_t)
        A_t = Σ_{l=0}^{T-t} (γλ)^l δ_{t+l}

    Args:
        rewards: (T, N) per-step rewards (N = batch or n_agents).
        values: (T, N) value estimates V(s_t).
        dones: (T, N) termination flags (0 or 1).
        gamma: Discount factor γ.
        lam: GAE lambda λ.
        next_value: (N,) value of the final state V(s_{T+1}).
            If ``None``, assumed zero (episode ended).

    Returns:
        advantages: (T, N) GAE advantage estimates.
        returns: (T, N) value targets (advantages + values).
    """
    T = rewards.shape[0]
    advantages = torch.zeros_like(rewards)

    if next_value is None:
        next_value = torch.zeros_like(values[-1])

    gae_next = torch.zeros_like(rewards[-1])  # running gae from the back

    for t in reversed(range(T)):
        if t == T - 1:
            v_next = next_value
        else:
            v_next = values[t + 1]

        # TD error: δ_t = r_t + γ V(s_{t+1})(1-d_t) - V(s_t)
        delta = rewards[t] + gamma * v_next * (1.0 - dones[t]) - values[t]

        # GAE: A_t = δ_t + γλ(1-d_t) A_{t+1}
        gae_next = delta + gamma * lam * (1.0 - dones[t]) * gae_next
        advantages[t] = gae_next

    returns = advantages + values
    return advantages, returns


def compute_advantages(
    advantages: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Normalise advantages to zero mean and unit standard deviation.

    Args:
        advantages: arbitrary shape advantage tensor.
        eps: small constant for numerical stability.

    Returns:
        Normalised advantages with the same shape.
    """
    mean = advantages.mean()
    std = advantages.std()
    return (advantages - mean) / (std + eps)


# ──────────────────────────────────────────────
# Running Mean / Std for normalisation
# ──────────────────────────────────────────────

class RunningMeanStd:
    """Running mean and standard deviation for online normalisation.

    Maintains a Welford-style online accumulator for the first two moments
    of a stream of data.  Used for observation and value normalisation
    in MAPPO (Section 4.2 of the paper).

    The update rule follows Welford (1962):
        count += 1
        delta = x - mean
        mean += delta / count
        M2 += delta * (x - mean)
        var = M2 / count

    Args:
        shape: Shape of the data to normalise (e.g. (obs_dim,) or (1,)).
        epsilon: Initial variance floor to avoid division by zero.
        clip: If set, clip normalised values to [-clip, clip].
    """

    def __init__(
        self,
        shape: Tuple[int, ...] = (1,),
        epsilon: float = 1e-8,
        clip: float = 10.0,
    ) -> None:
        self.shape = shape
        self.epsilon = epsilon
        self.clip = clip

        # Running statistics (initialised to zero mean, unit variance)
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = epsilon  # small initial count for stability

    def update(self, x: np.ndarray) -> None:
        """Batch update running statistics with new data.

        Uses the parallel algorithm for combining statistics from two sets:
            count_A, mean_A, var_A  (existing)
            count_B, mean_B, var_B  (new batch)
            → combined count, mean, var

        Args:
            x: (batch, *shape) or (*shape,) array of new observations.
        """
        x = np.asarray(x, dtype=np.float64)
        if x.ndim == len(self.shape):
            x = x[np.newaxis, ...]  # add batch dim if needed

        batch_count = x.shape[0]
        batch_mean = x.mean(axis=0)
        batch_var = x.var(axis=0)

        # Parallel combination of running stats (Chan et al., 1979)
        delta = batch_mean - self.mean
        total_count = self.count + batch_count

        new_mean = self.mean + delta * batch_count / total_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + delta ** 2 * self.count * batch_count / total_count

        self.mean = new_mean
        self.var = m2 / total_count
        self.count = total_count

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        """Normalise input: (x - mean) / sqrt(var + eps), optionally clipped.

        Args:
            x: tensor of shape (..., *shape).

        Returns:
            Normalised tensor of the same shape.
        """
        mean_t = torch.tensor(self.mean, dtype=x.dtype, device=x.device)
        std_t = torch.sqrt(
            torch.tensor(self.var + self.epsilon, dtype=x.dtype, device=x.device)
        )
        x_norm = (x - mean_t) / std_t
        return torch.clamp(x_norm, -self.clip, self.clip)

    def denormalize(self, x_norm: torch.Tensor) -> torch.Tensor:
        """Reverse the normalisation: x = x_norm * std + mean.

        Args:
            x_norm: normalised tensor.

        Returns:
            De-normalised tensor of the same shape.
        """
        mean_t = torch.tensor(self.mean, dtype=x_norm.dtype, device=x_norm.device)
        std_t = torch.sqrt(
            torch.tensor(self.var + self.epsilon, dtype=x_norm.dtype, device=x_norm.device)
        )
        return x_norm * std_t + mean_t


# ──────────────────────────────────────────────
# Mini-batch generator for PPO
# ──────────────────────────────────────────────

class MiniBatchGenerator:
    """PPO mini-batch sampler for on-policy updates.

    Generates mini-batches from a rollout buffer for multiple PPO epochs.
    Each epoch produces a random permutation of the data split into
    equal-sized mini-batches (Section 4.2 of the paper).

    Usage::

        gen = MiniBatchGenerator(data, mini_batch_size=256, n_epochs=4)
        for batch in gen:
            obs, actions, old_log_probs, advantages, returns = batch

    Args:
        data: dict mapping field names to tensors, all sharing the same
              leading (sample) dimension.
        mini_batch_size: Number of samples per mini-batch.
        n_epochs: Number of PPO epochs to iterate over the data.
    """

    def __init__(
        self,
        data: Dict[str, torch.Tensor],
        mini_batch_size: int = 256,
        n_epochs: int = 4,
    ) -> None:
        self.data = data
        self.mini_batch_size = mini_batch_size
        self.n_epochs = n_epochs
        self.total_samples = next(iter(data.values())).shape[0]

    def __iter__(self) -> Generator[Dict[str, torch.Tensor], None, None]:
        """Yield mini-batches across all epochs.

        Yields:
            Dict mapping field names to mini-batch tensors.
            Keys include: 'obs', 'actions', 'old_log_probs', 'advantages',
            'returns', and optionally 'obs_neighbors' if present.
        """
        for _ in range(self.n_epochs):
            # Random permutation of indices
            perm = torch.randperm(self.total_samples)

            for start in range(0, self.total_samples, self.mini_batch_size):
                end = min(start + self.mini_batch_size, self.total_samples)
                idx = perm[start:end]

                batch = {}
                for key, tensor in self.data.items():
                    batch[key] = tensor[idx]

                yield batch


# ──────────────────────────────────────────────
# Constraint cost tracker (EMA)
# ──────────────────────────────────────────────

class ConstraintCostTracker:
    """Exponential moving average (EMA) tracker for constraint costs.

    Tracks the running average of CBF constraint violations using EMA:
        EMA_k = α * cost_k + (1 - α) * EMA_{k-1}

    This provides a smoothed estimate of constraint satisfaction,
    useful for monitoring safety during training (Section 5.1).

    Args:
        alpha: EMA smoothing factor in (0, 1].  Higher values give more
            weight to recent observations.  Default: 0.01.
    """

    def __init__(self, alpha: float = 0.01) -> None:
        self.alpha = alpha
        self._ema: float = 0.0
        self._count: int = 0
        self._max_cost: float = 0.0  # track worst-case violation

    def update(self, cost: float) -> None:
        """Update EMA with a new constraint cost observation.

        Args:
            cost: scalar constraint cost (e.g. CBF violation magnitude).
        """
        self._count += 1
        if self._count == 1:
            self._ema = cost
        else:
            self._ema = self.alpha * cost + (1.0 - self.alpha) * self._ema
        self._max_cost = max(self._max_cost, cost)

    def get(self) -> float:
        """Return the current EMA constraint cost.

        Returns:
            EMA value, or 0.0 if no updates have been made.
        """
        return self._ema

    def get_max(self) -> float:
        """Return the maximum constraint cost observed.

        Returns:
            Worst-case constraint violation.
        """
        return self._max_cost

    def reset(self) -> None:
        """Reset all tracking statistics."""
        self._ema = 0.0
        self._count = 0
        self._max_cost = 0.0


# ──────────────────────────────────────────────
# Action scaler
# ──────────────────────────────────────────────

class ActionScaler:
    """Action space scaler using running statistics.

    Maps actions from the network output (tanh-squashed to [-1, 1])
    back to the environment's action space range using learned
    running statistics of the action distribution.

    The scaling is:
        action_env = action_network * action_std + action_mean

    where action_mean and action_std are running statistics.

    Args:
        act_dim: Dimension of the action space.
        clip: Clip actions to [-clip, clip] before scaling.
    """

    def __init__(self, act_dim: int, clip: float = 1.0) -> None:
        self.act_dim = act_dim
        self.clip = clip
        self._running_mean = np.zeros(act_dim, dtype=np.float64)
        self._running_var = np.ones(act_dim, dtype=np.float64)
        self._count = 1e-4

    def update(self, actions: np.ndarray) -> None:
        """Update running statistics with new action samples.

        Args:
            actions: (batch, act_dim) array of actions from the environment.
        """
        actions = np.asarray(actions, dtype=np.float64)
        if actions.ndim == 1:
            actions = actions[np.newaxis, :]

        batch_count = actions.shape[0]
        batch_mean = actions.mean(axis=0)
        batch_var = actions.var(axis=0)

        delta = batch_mean - self._running_mean
        total_count = self._count + batch_count

        new_mean = self._running_mean + delta * batch_count / total_count
        m_a = self._running_var * self._count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + delta ** 2 * self._count * batch_count / total_count

        self._running_mean = new_mean
        self._running_var = m2 / total_count
        self._count = total_count

    def scale(self, action_network: torch.Tensor) -> torch.Tensor:
        """Scale network output to environment action range.

        Args:
            action_network: (batch, act_dim) raw network output (typically
                tanh-squashed to [-1, 1]).

        Returns:
            Scaled actions in the environment's action range.
        """
        # Clip to [-clip, clip]
        action_clipped = torch.clamp(action_network, -self.clip, self.clip)

        mean_t = torch.tensor(
            self._running_mean, dtype=action_clipped.dtype, device=action_clipped.device
        )
        std_t = torch.sqrt(
            torch.tensor(
                self._running_var + 1e-8,
                dtype=action_clipped.dtype,
                device=action_clipped.device,
            )
        )
        return action_clipped * std_t + mean_t

    def unscale(self, action_env: torch.Tensor) -> torch.Tensor:
        """Inverse scale: environment actions → network output range.

        Args:
            action_env: (batch, act_dim) actions in environment range.

        Returns:
            Actions mapped back to network output range.
        """
        mean_t = torch.tensor(
            self._running_mean, dtype=action_env.dtype, device=action_env.device
        )
        std_t = torch.sqrt(
            torch.tensor(
                self._running_var + 1e-8,
                dtype=action_env.dtype,
                device=action_env.device,
            )
        )
        return (action_env - mean_t) / std_t


# ──────────────────────────────────────────────
# Orthogonal initialisation
# ──────────────────────────────────────────────

def orthogonal_init(layer: nn.Module, gain: float = math.sqrt(2)) -> None:
    """Orthogonal initialisation – standard for MAPPO / PPO networks.

    Applies orthogonal initialization to ``nn.Linear`` and ``nn.LayerNorm``
    layers, following the convention from the original PPO implementation
    and MAPPO (Section 4.2 of the paper).

    For nn.Linear:
        - weight: orthogonal_ with given gain
        - bias: zeros

    For nn.LayerNorm:
        - weight: ones (scale)
        - bias: zeros (shift)

    Args:
        layer: A PyTorch module (nn.Linear or nn.LayerNorm).
        gain: Orthogonal gain factor. Use √2 for hidden layers (tanh/relu),
            0.01 or 1.0 for output layers.
    """
    if isinstance(layer, nn.Linear):
        nn.init.orthogonal_(layer.weight, gain=gain)
        if layer.bias is not None:
            nn.init.zeros_(layer.bias)
    elif isinstance(layer, nn.LayerNorm):
        nn.init.ones_(layer.weight)
        nn.init.zeros_(layer.bias)


# ──────────────────────────────────────────────
# Learning rate scheduler factory
# ──────────────────────────────────────────────

def get_lr_scheduler(
    optimizer: torch.optim.Optimizer,
    schedule_type: str = "cosine",
    total_steps: int = 1_000_000,
    warmup_steps: int = 0,
    min_lr_ratio: float = 0.01,
) -> Callable:
    """Create a learning rate schedule function.

    Supports three schedule types (Section 5.1 of the paper):
      - 'constant': no change, lr stays at initial value.
      - 'cosine': cosine annealing from initial lr to min_lr.
          lr_k = min_lr + 0.5 * (lr_0 - min_lr) * (1 + cos(π * k / T))
      - 'linear_decay': linear decay from initial lr to min_lr.
          lr_k = lr_0 * (1 - k/T) + min_lr * (k/T)

    All schedules support an optional linear warmup phase where lr
    increases linearly from 0 to lr_0 over warmup_steps.

    Args:
        optimizer: The PyTorch optimizer whose lr will be scheduled.
        schedule_type: One of 'constant', 'cosine', 'linear_decay'.
        total_steps: Total number of training steps T.
        warmup_steps: Number of linear warmup steps (lr 0 → lr_0).
        min_lr_ratio: Minimum lr as a fraction of initial lr.

    Returns:
        step_fn(optimizer, current_step): callable that updates the
        optimizer's learning rate in-place.

    Raises:
        ValueError: If schedule_type is not recognised.
    """
    initial_lrs = [group["lr"] for group in optimizer.param_groups]

    if schedule_type == "constant":
        def step_fn(opt: torch.optim.Optimizer, current_step: int) -> None:
            """No-op step function for constant schedule."""
            pass
        return step_fn

    elif schedule_type == "cosine":
        def step_fn(opt: torch.optim.Optimizer, current_step: int) -> None:
            """Cosine annealing with optional warmup."""
            for param_group, lr_init in zip(opt.param_groups, initial_lrs):
                min_lr = lr_init * min_lr_ratio

                if current_step < warmup_steps:
                    # Linear warmup: 0 → lr_init
                    lr = lr_init * (current_step / max(warmup_steps, 1))
                else:
                    # Cosine decay from lr_init to min_lr
                    progress = (current_step - warmup_steps) / max(
                        total_steps - warmup_steps, 1
                    )
                    progress = min(progress, 1.0)
                    lr = min_lr + 0.5 * (lr_init - min_lr) * (
                        1.0 + math.cos(math.pi * progress)
                    )
                param_group["lr"] = lr

        return step_fn

    elif schedule_type == "linear_decay":
        def step_fn(opt: torch.optim.Optimizer, current_step: int) -> None:
            """Linear decay with optional warmup."""
            for param_group, lr_init in zip(opt.param_groups, initial_lrs):
                min_lr = lr_init * min_lr_ratio

                if current_step < warmup_steps:
                    lr = lr_init * (current_step / max(warmup_steps, 1))
                else:
                    progress = (current_step - warmup_steps) / max(
                        total_steps - warmup_steps, 1
                    )
                    progress = min(progress, 1.0)
                    lr = lr_init * (1.0 - progress) + min_lr * progress
                param_group["lr"] = lr

        return step_fn

    else:
        raise ValueError(
            f"Unknown schedule_type '{schedule_type}'. "
            f"Choose from: 'constant', 'cosine', 'linear_decay'."
        )


# ──────────────────────────────────────────────
# Replay buffer
# ──────────────────────────────────────────────

class ReplayBuffer:
    """Simple on-policy replay buffer for storing and sampling transitions.

    Stores flat tensors keyed by field name.  Supports batch append and
    full-buffer sampling (typical for on-policy methods like PPO/MAPPO).

    Args:
        capacity: Maximum number of transitions to store.  When exceeded
            the oldest data is discarded (FIFO).
    """

    def __init__(self, capacity: int = 100_000) -> None:
        self.capacity = capacity
        self.data: Dict[str, torch.Tensor] = {}
        self._size: int = 0

    def push(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        rewards: torch.Tensor,
        next_obs: torch.Tensor,
        dones: torch.Tensor,
        constraint_cost: Optional[torch.Tensor] = None,
        **extra: torch.Tensor,
    ) -> None:
        """Store a batch of transitions.

        All tensors must share the same leading (batch) dimension.

        Args:
            obs: (B, obs_dim) observations.
            actions: (B, act_dim) actions taken.
            rewards: (B,) or (B, 1) rewards received.
            next_obs: (B, obs_dim) next-step observations.
            dones: (B,) or (B, 1) termination flags.
            constraint_cost: (B,) optional CBF constraint costs.
            **extra: additional tensors (e.g. log_probs, values).
        """
        batch = {
            "obs": obs,
            "actions": actions,
            "rewards": rewards,
            "next_obs": next_obs,
            "dones": dones,
        }
        if constraint_cost is not None:
            batch["constraint_cost"] = constraint_cost
        batch.update(extra)

        if not self.data:
            self.data = batch
        else:
            # [Fix-P2] 后续 push 出现首条 batch 没有的键时明确报错，
            # 避免新键被静默丢弃导致数据丢失（此前仅对已有键做 cat）
            for k, v in batch.items():
                if k in self.data:
                    self.data[k] = torch.cat([self.data[k], v], dim=0)
                else:
                    raise KeyError(
                        f"ReplayBuffer.push: key '{k}' is not present in the "
                        f"initial batch (keys: {sorted(self.data)}). All pushes "
                        f"to a buffer must use a consistent key set."
                    )

        self._size = self.data["obs"].shape[0]

        # Evict oldest if over capacity
        if self._size > self.capacity:
            excess = self._size - self.capacity
            for k in self.data:
                self.data[k] = self.data[k][excess:]
            self._size = self.capacity

    def sample(self, batch_size: int) -> Dict[str, torch.Tensor]:
        """Uniformly sample a mini-batch of transitions.

        Args:
            batch_size: number of transitions to sample.

        Returns:
            Dictionary mapping field names to sampled tensors.
        """
        indices = np.random.randint(0, self._size, size=batch_size)
        idx = torch.from_numpy(indices).long()
        return {k: v[idx] for k, v in self.data.items()}

    def get_all(self) -> Dict[str, torch.Tensor]:
        """Return all stored data (for on-policy full-batch updates)."""
        return self.data

    def clear(self) -> None:
        """Discard all stored data."""
        self.data.clear()
        self._size = 0

    def __len__(self) -> int:
        return self._size


# ──────────────────────────────────────────────
# Numerical helpers
# ──────────────────────────────────────────────

def safe_log(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Compute ``log(x)`` with a small clamp to avoid ``log(0)``.

    Args:
        x: input tensor (must be non-negative).
        eps: minimum value clamp.

    Returns:
        ``log(clamp(x, min=eps))``
    """
    return torch.log(torch.clamp(x, min=eps))


def explained_variance(y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
    """Compute the explained variance between predictions and targets.

    Useful metric for monitoring value-function fitting quality.

    Args:
        y_pred: predicted values.
        y_true: target values.

    Returns:
        Scalar explained variance ∈ (-∞, 1].  1 = perfect, 0 = mean predictor.
    """
    var_y = torch.var(y_true)
    return 1.0 - torch.var(y_true - y_pred) / (var_y + 1e-8)


def soft_update(target: nn.Module, source: nn.Module, tau: float) -> None:
    """Polyak averaging: target ← τ * source + (1 - τ) * target.

    Args:
        target: network to update (in-place).
        source: network providing new parameters.
        tau: interpolation factor in [0, 1].
    """
    for t_param, s_param in zip(target.parameters(), source.parameters()):
        t_param.data.copy_(tau * s_param.data + (1.0 - tau) * t_param.data)


def set_seed(seed: int) -> None:
    """Set random seeds for reproducibility across numpy, torch, and random.

    Args:
        seed: integer seed.
    """
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_entropy(log_probs: torch.Tensor) -> torch.Tensor:
    """Compute entropy from log probabilities.

    H = -Σ p(x) log p(x) = -Σ exp(log_p) * log_p

    Used for the entropy bonus in the PPO objective (Section 4.2):
        L_entropy = c_H * H(π)

    Args:
        log_probs: (batch, act_dim) per-dimension log probabilities.

    Returns:
        Scalar mean entropy across the batch.
    """
    probs = torch.exp(log_probs)
    entropy = -(probs * log_probs).sum(dim=-1).mean()
    return entropy
