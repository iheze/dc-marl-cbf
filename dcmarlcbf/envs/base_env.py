"""
Base safe multi-agent environment abstract base class.

All environments in the DC-MARL-CBF framework inherit from BaseSafeEnv,
which defines a unified interface for safe multi-agent reinforcement learning
compatible with the Gymnasium API.
"""

import numpy as np
from abc import ABC, abstractmethod
from typing import Optional, Tuple, Dict, Any, List
from collections import OrderedDict


class Box:
    """Lightweight Box space compatible with Gymnasium interface.

    Represents a bounded box in R^n with low/high limits.

    Attributes:
        low: Lower bound array.
        high: Upper bound array.
        shape: Shape tuple of the space.
        dtype: Data type of the space.
    """

    def __init__(
        self,
        low: float = -np.inf,
        high: float = np.inf,
        shape: Tuple[int, ...] = (1,),
        dtype: np.dtype = np.float64,
    ):
        self.shape = shape
        self.dtype = dtype
        self.low = np.full(shape, low, dtype=dtype)
        self.high = np.full(shape, high, dtype=dtype)

    def sample(self, rng: Optional[np.random.Generator] = None) -> np.ndarray:
        """Uniform random sample from the box space.

        Args:
            rng: Optional numpy random generator.

        Returns:
            sample: ``(shape,)`` random array within bounds.
        """
        if rng is None:
            rng = np.random.default_rng()
        return rng.uniform(self.low, self.high).astype(self.dtype)

    def contains(self, x: np.ndarray) -> bool:
        """Check if *x* lies within the box bounds.

        Args:
            x: Array to check.

        Returns:
            valid: True iff all elements are within [low, high].
        """
        return bool(np.all(x >= self.low) and np.all(x <= self.high))

    def __repr__(self) -> str:
        return f"Box({self.low.min()}, {self.high.max()}, shape={self.shape})"


class BaseSafeEnv(ABC):
    """Abstract base class for safe multi-agent environments.

    Provides a unified interface for multi-agent environments with safety
    constraints.  Every concrete environment must implement ``reset``,
    ``step``, ``get_global_state``, and ``render``.  The base class already
    supplies vectorised helpers for collision detection, constraint-violation
    computation, neighbour-graph construction, and reward shaping.

    The interface follows the Gymnasium convention:
        - ``observation_space`` and ``action_space`` describe per-agent spaces.
        - ``metadata`` stores rendering metadata.
        - ``render(mode='human')`` produces a visualisation.
        - ``seed(seed)`` and ``close()`` manage the RNG and resources.

    Attributes:
        n_agents: Number of agents in the environment.
        obs_dim: Dimensionality of each agent's local observation.
        act_dim: Dimensionality of each agent's action vector.
        state_dim: Dimensionality of the global state vector.
        safety_distance: Minimum allowed pairwise distance (d_safe).
        max_steps: Maximum episodes length before truncation.
        step_count: Current time-step within the episode.
        metadata: Dict with rendering and env metadata.
        observation_space: Per-agent observation Box space.
        action_space: Per-agent action Box space.
    """

    def __init__(
        self,
        n_agents: int,
        obs_dim: int,
        act_dim: int,
        state_dim: int,
        safety_distance: float = 0.5,
        max_steps: int = 200,
    ):
        self.n_agents = n_agents
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.state_dim = state_dim
        self.safety_distance = safety_distance
        self.max_steps = max_steps
        self.step_count = 0
        self._rng = np.random.default_rng()

        # ---- Gymnasium-compatible spaces ----
        self.observation_space: Box = Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float64
        )
        self.action_space: Box = Box(
            low=-1.0, high=1.0, shape=(act_dim,), dtype=np.float64
        )

        # ---- Metadata (Gymnasium convention) ----
        self.metadata: Dict[str, Any] = {
            "render_modes": ["human", "rgb_array", "ascii"],
            "render_fps": 10,
            "n_agents": n_agents,
            "safety_distance": safety_distance,
        }

        # ---- Reward shaping weights (overridable by subclasses) ----
        # [Fix] 更新默认值与各子类环境实际使用的值保持一致
        self._reward_weights: Dict[str, float] = {
            "goal": 50.0,               # 到达目标奖励
            "completion_bonus": 100.0,   # 完成 bonus
            "progress": 20.0,            # 进度奖励系数
            "collision": -10.0,          # 碰撞惩罚系数
            "time": -0.1,                # 每步时间惩罚
            "dense_dist": 1.0,           # 密集距离奖励系数
            "close_bonus": 5.0,          # 到达目标附近中间奖励
            "close_threshold": 1.5,      # 目标附近距离阈值
            "smooth": -0.001,            # 动作平滑惩罚系数
            "constraint_violation": -5.0,
        }

        # ---- Tracking for constraint violations across episode ----
        self._episode_violations: List[float] = []
        self._episode_collisions: List[int] = []

    # ------------------------------------------------------------------
    # Abstract interface
    # ------------------------------------------------------------------

    @abstractmethod
    def reset(self, seed: Optional[int] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Reset the environment and return initial observations.

        Args:
            seed: Optional random seed for reproducibility.

        Returns:
            obs: ndarray of shape ``(n_agents, obs_dim)``.
            info: Dictionary with auxiliary information (e.g. global state,
                  safety metadata).
        """

    @abstractmethod
    def step(
        self, actions: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, bool, Dict[str, Any]]:
        """Execute a joint action and advance the environment by one step.

        Args:
            actions: ndarray of shape ``(n_agents, act_dim)``.

        Returns:
            next_obs: ``(n_agents, obs_dim)`` next observations.
            rewards: ``(n_agents,)`` per-agent rewards.
            dones: ``(n_agents,)`` per-agent termination flags.
            truncated: Scalar flag indicating horizon truncation.
            infos: Dictionary with per-agent and global info.
        """

    @abstractmethod
    def get_global_state(self) -> np.ndarray:
        """Return the global state for the centralized critic.

        Returns:
            state: ndarray of shape ``(state_dim,)``.
        """

    @abstractmethod
    def render(self, mode: str = "human") -> Any:
        """Render the environment.

        Args:
            mode: Rendering mode.  Supported values:
                - ``'human'``: display via matplotlib (block=False).
                - ``'rgb_array'``: return an RGB uint8 array.
                - ``'ascii'``: return a text-based rendering string.

        Returns:
            Depending on mode: None (human), np.ndarray (rgb_array),
            or str (ascii).
        """

    # ------------------------------------------------------------------
    # Public seed / close (Gymnasium convention)
    # ------------------------------------------------------------------

    def seed(self, seed: Optional[int] = None) -> None:
        """Seed the internal RNG (public interface).

        Args:
            seed: Integer seed.  ``None`` is a no-op.
        """
        self._seed(seed)

    def close(self) -> None:
        """Clean up resources (e.g. matplotlib figures).

        Subclasses should call ``super().close()`` after their own cleanup.
        """
        if hasattr(self, "_render_window") and self._render_window is not None:
            try:
                import matplotlib.pyplot as plt
                plt.close(self._render_window)
            except Exception:
                pass
            self._render_window = None

    # ------------------------------------------------------------------
    # Safety helpers (vectorised, reusable across envs)
    # ------------------------------------------------------------------

    def check_collisions(
        self, positions: np.ndarray
    ) -> Tuple[np.ndarray, float]:
        """Check pairwise collisions given agent positions.

        Uses vectorised pairwise distance computation:
            d_{ij} = ||p_i - p_j||_2

        Args:
            positions: ``(n_agents, pos_dim)`` agent positions.

        Returns:
            collision_mask: ``(n_agents, n_agents)`` boolean array where
                ``collision_mask[i, j]`` is True iff agents *i* and *j*
                are within ``safety_distance``.
            min_distance: Scalar minimum pairwise distance.
        """
        # Pairwise squared distances  (n, n)
        diff = positions[:, None, :] - positions[None, :, :]
        dist_sq = np.sum(diff ** 2, axis=-1)
        np.fill_diagonal(dist_sq, np.inf)  # ignore self
        dist = np.sqrt(dist_sq)

        collision_mask = dist < self.safety_distance
        min_distance = float(np.min(dist)) if self.n_agents > 1 else float("inf")
        return collision_mask, min_distance

    def compute_constraint_violation(
        self, positions: np.ndarray
    ) -> np.ndarray:
        """Compute per-agent CBF constraint violation.

        The barrier function for the pair (i, j) is

            h_ij = ||p_i - p_j|| - d_safe

        and the constraint violation for agent *i* is

            c_i(s) = max(0, max_{j != i} (-h_ij(s)))

        Args:
            positions: ``(n_agents, pos_dim)`` agent positions.

        Returns:
            violations: ``(n_agents,)`` non-negative constraint violation
                for each agent.
        """
        diff = positions[:, None, :] - positions[None, :, :]
        dist_sq = np.sum(diff ** 2, axis=-1)  # (n, n)
        np.fill_diagonal(dist_sq, np.inf)

        # [Fix-F5] 改为线性距离 h_ij = ||p_i-p_j|| - d_safe，与 Agent 端保持一致
        # 原代码用平方距离 dist_sq - d_safe^2，量纲不匹配导致约束违反量计算错误
        dist = np.sqrt(dist_sq + 1e-8)  # (n, n)
        h_ij = dist - self.safety_distance  # (n, n)
        # For each agent i, find the worst-case (most negative) h_ij
        min_h = np.min(h_ij, axis=1)  # (n,)
        violations = np.maximum(0.0, -min_h)
        return violations

    def get_neighbor_graph(
        self,
        positions: np.ndarray,
        radius: Optional[float] = None,
        max_neighbors: int = 12,
    ) -> np.ndarray:
        """Build a kappa-hop neighbour graph for GNN message passing.

        For each agent the ``max_neighbors`` closest agents within
        ``radius`` are returned.  If fewer than ``max_neighbors`` agents
        are within range the remaining slots are filled with -1 (padding).

        Args:
            positions: ``(n_agents, pos_dim)`` agent positions.
            radius: Communication / sensing radius.  Defaults to
                ``3 * safety_distance``.
            max_neighbors: Maximum number of neighbours per agent.

        Returns:
            neighbors: ``(n_agents, max_neighbors)`` integer array of
                neighbour indices (-1 for padding).
        """
        if radius is None:
            radius = 3.0 * self.safety_distance

        diff = positions[:, None, :] - positions[None, :, :]
        dist = np.sqrt(np.sum(diff ** 2, axis=-1))  # (n, n)
        np.fill_diagonal(dist, np.inf)

        n = positions.shape[0]
        neighbors = np.full((n, max_neighbors), -1, dtype=np.int64)

        for i in range(n):
            within = np.where(dist[i] < radius)[0]
            if len(within) > 0:
                # Sort by distance and take closest
                sorted_idx = within[np.argsort(dist[i, within])]
                k = min(len(sorted_idx), max_neighbors)
                neighbors[i, :k] = sorted_idx[:k]

        return neighbors

    def get_kappa_hop_neighbors(
        self,
        positions: np.ndarray,
        kappa: int = 2,
        comm_radius: Optional[float] = None,
        max_neighbors: int = 12,
    ) -> np.ndarray:
        """Build a kappa-hop neighbour graph via BFS expansion.

        Starting from the 1-hop neighbours (within ``comm_radius``),
        iteratively expand the neighbour set up to ``kappa`` hops.

        Args:
            positions: ``(n_agents, pos_dim)`` agent positions.
            kappa: Number of BFS expansion hops (>= 1).
            comm_radius: 1-hop communication radius.
            max_neighbors: Maximum neighbours per agent in output.

        Returns:
            neighbors: ``(n_agents, max_neighbors)`` integer array.
        """
        if comm_radius is None:
            comm_radius = 3.0 * self.safety_distance

        n = positions.shape[0]
        diff = positions[:, None, :] - positions[None, :, :]
        dist = np.sqrt(np.sum(diff ** 2, axis=-1))
        np.fill_diagonal(dist, np.inf)

        # 1-hop adjacency sets
        adj: List[set] = []
        for i in range(n):
            adj.append(set(np.where(dist[i] < comm_radius)[0].tolist()))

        # BFS expansion to kappa hops
        reachable: List[set] = [set() for _ in range(n)]
        for i in range(n):
            frontier = set(adj[i])
            visited = set(adj[i])
            for _ in range(kappa - 1):
                next_frontier: set = set()
                for node in frontier:
                    for nb in adj[node]:
                        if nb not in visited and nb != i:
                            next_frontier.add(nb)
                            visited.add(nb)
                frontier = next_frontier
                if not frontier:
                    break
            reachable[i] = visited

        # Convert to padded array
        neighbors = np.full((n, max_neighbors), -1, dtype=np.int64)
        for i in range(n):
            if reachable[i]:
                sorted_nb = sorted(reachable[i], key=lambda j: dist[i, j])
                k = min(len(sorted_nb), max_neighbors)
                neighbors[i, :k] = sorted_nb[:k]

        return neighbors

    # ------------------------------------------------------------------
    # Reward shaping
    # ------------------------------------------------------------------

    def _compute_shaped_reward(
        self,
        goals: np.ndarray,
        prev_dist: np.ndarray,
        just_reached: np.ndarray,
        collided: np.ndarray,
        actions: np.ndarray,
        max_dist: float,
        prev_actions: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Compute common multi-component shaped reward for all environments.

        [Fix] 统一的奖励计算框架，包含以下组件：
          - 目标奖励 (goal reward)
          - 完成 bonus (completion bonus)
          - 进度奖励 (progress reward)
          - 碰撞惩罚 (collision penalty)
          - 时间惩罚 (time penalty)
          - 密集距离奖励 (dense distance reward)
          - 目标附近中间奖励 (close bonus)
          - 动作平滑惩罚 (smoothness penalty)

        子类环境调用此方法获取通用奖励，再添加环境特定项（如 uav3d 的
        altitude reward，warehouse 的 shelf penalty 等）。

        Args:
            goals: ``(n_agents, pos_dim)`` 目标位置。
            prev_dist: ``(n_agents,)`` 上一步到目标的距离。
            just_reached: ``(n_agents,)`` 布尔数组，本步刚到达目标。
            collided: ``(n_agents,)`` 布尔数组，本步发生碰撞。
            actions: ``(n_agents, act_dim)`` 当前动作。
            max_dist: 工作空间最大距离（用于归一化密集距离奖励）。
            prev_actions: ``(n_agents, act_dim)`` 上一步动作（用于平滑惩罚）。

        Returns:
            rewards: ``(n_agents,)`` 通用奖励值。
        """
        w = self._reward_weights
        n = self.n_agents

        # 当前到目标距离
        dist_to_goal = np.linalg.norm(goals - self.positions, axis=-1)
        new_dist = dist_to_goal
        dist_reduction = prev_dist - new_dist

        rewards = np.zeros(n, dtype=np.float64)

        # 1. 目标到达奖励
        rewards += w.get("goal", 50.0) * just_reached.astype(np.float64)

        # 2. 完成 bonus（与目标奖励叠加，鼓励 agent 完成目标）
        if just_reached.any():
            rewards += w.get("completion_bonus", 100.0) * just_reached.astype(np.float64)

        # 3. 进度奖励：到目标距离的减少量
        rewards += w.get("progress", 20.0) * dist_reduction

        # 4. 碰撞惩罚
        rewards += w.get("collision", -10.0) * collided.astype(np.float64)

        # 5. 时间惩罚（每步固定）
        rewards += w.get("time", -0.1)

        # 6. 密集目标距离奖励：引导 agent 向目标移动
        dense_reward = -w.get("dense_dist", 1.0) * (dist_to_goal / max(max_dist, 1e-8))
        rewards += dense_reward

        # 7. 到达目标附近中间奖励
        close_threshold = w.get("close_threshold", 1.5)
        close_to_goal = dist_to_goal < close_threshold
        rewards += w.get("close_bonus", 5.0) * close_to_goal.astype(np.float64) * (~just_reached).astype(np.float64)

        # 8. 动作平滑惩罚
        if prev_actions is not None:
            smooth_cost = w.get("smooth", -0.001) * np.sum(
                (actions - prev_actions) ** 2, axis=1
            )
            rewards += smooth_cost

        return rewards

    def _build_info(
        self,
        positions: np.ndarray,
        collided: np.ndarray,
        min_distance: float,
        violations: np.ndarray,
        extra: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Build a standardised info dictionary with safety metrics.

        Args:
            positions: Current agent positions.
            collided: Per-agent collision flags.
            min_distance: Minimum pairwise distance.
            violations: Per-agent constraint violations.
            extra: Additional key-value pairs to merge.

        Returns:
            info: Standardised info dict.
        """
        # Track episode-level stats
        self._episode_collisions.append(int(np.sum(collided)))
        self._episode_violations.append(float(np.sum(violations)))

        neighbor_counts = np.zeros(self.n_agents, dtype=np.int64)
        if self.n_agents > 1:
            diff = positions[:, None, :] - positions[None, :, :]
            dist = np.sqrt(np.sum(diff ** 2, axis=-1))
            np.fill_diagonal(dist, np.inf)
            neighbor_counts = np.sum(dist < 3.0 * self.safety_distance, axis=1)

        info: Dict[str, Any] = {
            "global_state": self.get_global_state(),
            "positions": positions.copy(),
            "collisions": collided.copy(),
            "n_collisions": int(np.sum(collided)),
            "min_distance": min_distance,
            "constraint_violations": violations,
            "max_violation": float(np.max(violations)),
            "mean_violation": float(np.mean(violations)),
            "neighbor_counts": neighbor_counts,
            "episode_collisions_total": sum(self._episode_collisions),
            "episode_violations_total": sum(self._episode_violations),
            "step": self.step_count,
        }
        if extra:
            info.update(extra)
        return info

    def _reset_episode_stats(self) -> None:
        """Reset episode-level tracking statistics."""
        self._episode_violations = []
        self._episode_collisions = []

    # ------------------------------------------------------------------
    # Internal seed (kept for backward compatibility)
    # ------------------------------------------------------------------

    def _seed(self, seed: Optional[int] = None) -> None:
        """Seed the internal RNG."""
        if seed is not None:
            self._rng = np.random.default_rng(seed)
