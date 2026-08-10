"""
Warehouse environment for DC-MARL-CBF.

Grid-based warehouse layout with corridors, intersections, and
pickup/delivery stations.  20-200 agents navigate the warehouse
to complete delivery tasks while avoiding collisions in narrow
corridors.

Features:
    - WarehouseLayout class: small/medium/large/custom layouts
    - TaskAllocator class: random/nearest/auction task assignment
    - Acceleration/deceleration dynamics with load influence
    - Corridor head-on collision detection and intersection priority
    - Matplotlib top-down rendering

Observation per agent: 4 + 2 + max_neighbors * 4
    [pos(2), vel(2), task_target(2), neighbor_rel(max_neighbors * 4)]
Action per agent: 2D velocity [vx, vy].
"""

import numpy as np
from typing import Optional, Tuple, Dict, Any, List

from .base_env import BaseSafeEnv


# ======================================================================
# Warehouse Layout
# ======================================================================

class WarehouseLayout:
    """Structured warehouse layout generator.

    Generates a grid mask (True = passable corridor, False = shelf)
    for different warehouse sizes and configurations.

    Supported presets:
        - ``'small'``:  20 x 15 grid, 3 corridor rows
        - ``'medium'``: 40 x 30 grid, 5 corridor rows
        - ``'large'``:  80 x 60 grid, 9 corridor rows
        - ``'custom'``: User-specified dimensions

    Attributes:
        width: Grid width in cells.
        height: Grid height in cells.
        mask: ``(height, width)`` boolean array (True = corridor).
        corridor_spacing: Distance between parallel corridors.
        corridor_width: Width of each corridor.
    """

    PRESETS = {
        "small":  {"width": 20, "height": 15, "corridor_spacing": 5, "corridor_width": 2},
        "medium": {"width": 40, "height": 30, "corridor_spacing": 6, "corridor_width": 2},
        "large":  {"width": 80, "height": 60, "corridor_spacing": 7, "corridor_width": 3},
    }

    def __init__(
        self,
        preset_or_width: Any = "medium",
        height: Optional[int] = None,
        corridor_spacing: int = 6,
        corridor_width: int = 2,
    ):
        """Initialise the warehouse layout.

        Args:
            preset_or_width: Either a preset name (``'small'``,
                ``'medium'``, ``'large'``) or an integer width for
                custom layout.
            height: Grid height (only for custom layout).
            corridor_spacing: Distance between parallel corridors.
            corridor_width: Width of each corridor.
        """
        if isinstance(preset_or_width, str) and preset_or_width in self.PRESETS:
            cfg = self.PRESETS[preset_or_width]
            self.width = cfg["width"]
            self.height = cfg["height"]
            self.corridor_spacing = cfg["corridor_spacing"]
            self.corridor_width = cfg["corridor_width"]
        else:
            self.width = int(preset_or_width)
            self.height = height or max(10, self.width // 2)
            self.corridor_spacing = corridor_spacing
            self.corridor_width = corridor_width

        self.mask = self._build_mask()

    def _build_mask(self) -> np.ndarray:
        """Build the warehouse grid mask.

        Horizontal and vertical corridors form a grid pattern;
        remaining cells are shelf zones (impassable).

        Returns:
            mask: ``(height, width)`` boolean array.
        """
        mask = np.zeros((self.height, self.width), dtype=bool)

        # Horizontal corridors
        for y_start in range(0, self.height, self.corridor_spacing):
            for dy in range(self.corridor_width):
                y = y_start + dy
                if y < self.height:
                    mask[y, :] = True

        # Vertical corridors
        for x_start in range(0, self.width, self.corridor_spacing):
            for dx in range(self.corridor_width):
                x = x_start + dx
                if x < self.width:
                    mask[:, x] = True

        return mask

    def get_intersections(self) -> np.ndarray:
        """Find grid cells where horizontal and vertical corridors cross.

        Returns:
            intersections: ``(M, 2)`` integer array of (y, x) coords.
        """
        h_rows: set = set()
        for y_start in range(0, self.height, self.corridor_spacing):
            for dy in range(self.corridor_width):
                y = y_start + dy
                if y < self.height:
                    h_rows.add(y)

        v_cols: set = set()
        for x_start in range(0, self.width, self.corridor_spacing):
            for dx in range(self.corridor_width):
                x = x_start + dx
                if x < self.width:
                    v_cols.add(x)

        cells = []
        for y in h_rows:
            for x in v_cols:
                cells.append([y, x])
        return np.array(cells, dtype=np.int64) if cells else np.empty((0, 2), dtype=np.int64)

    def get_corridor_cells(self) -> np.ndarray:
        """Return all passable corridor cell coordinates.

        Returns:
            cells: ``(M, 2)`` integer array of (y, x) coords.
        """
        return np.argwhere(self.mask)


# ======================================================================
# Task Allocator
# ======================================================================

class TaskAllocator:
    """Task allocation strategies for warehouse agents.

    Strategies:
        - ``'random'``: Uniformly random station assignment.
        - ``'nearest'``: Each agent is assigned its nearest unoccupied station.
        - ``'auction'``: Greedy auction-based assignment (minimises total
          distance).

    Attributes:
        strategy: Allocation strategy name.
    """

    def __init__(self, strategy: str = "random"):
        """Initialise the allocator.

        Args:
            strategy: One of ``'random'``, ``'nearest'``, ``'auction'``.
        """
        if strategy not in ("random", "nearest", "auction"):
            raise ValueError(f"Unknown strategy: {strategy}")
        self.strategy = strategy

    def allocate(
        self,
        agent_positions: np.ndarray,
        station_positions: np.ndarray,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Assign each agent to a station.

        Args:
            agent_positions: ``(n_agents, 2)`` agent positions.
            station_positions: ``(n_stations, 2)`` station positions.
            rng: Numpy random generator.

        Returns:
            targets: ``(n_agents, 2)`` target positions (one station per agent).
        """
        n_agents = agent_positions.shape[0]
        n_stations = station_positions.shape[0]

        if self.strategy == "random":
            indices = rng.integers(0, n_stations, size=n_agents)
            return station_positions[indices]

        elif self.strategy == "nearest":
            # Greedy nearest: each agent picks closest available station
            targets = np.zeros_like(agent_positions)
            available = list(range(n_stations))
            for i in range(n_agents):
                if not available:
                    available = list(range(n_stations))  # recycle
                dists = np.linalg.norm(
                    station_positions[available] - agent_positions[i], axis=1
                )
                best_local = int(np.argmin(dists))
                best_idx = available[best_local]
                targets[i] = station_positions[best_idx]
                available.remove(best_idx)
            return targets

        elif self.strategy == "auction":
            # Compute cost matrix (pairwise distances)
            n = min(n_agents, n_stations)
            cost = np.linalg.norm(
                agent_positions[:, None, :] - station_positions[None, :, :],
                axis=2,
            )
            # Greedy auction: iteratively assign lowest-cost pair
            assigned_agents = set()
            assigned_stations = set()
            targets = np.zeros_like(agent_positions)
            flat_order = np.argsort(cost, axis=None)
            for flat_idx in flat_order:
                ai = int(flat_idx // n_stations)
                si = int(flat_idx % n_stations)
                if ai not in assigned_agents and si not in assigned_stations:
                    targets[ai] = station_positions[si]
                    assigned_agents.add(ai)
                    assigned_stations.add(si)
                    if len(assigned_agents) >= n_agents:
                        break
            # Remaining agents get random stations
            for i in range(n_agents):
                if i not in assigned_agents:
                    targets[i] = station_positions[rng.integers(0, n_stations)]
            return targets

        return station_positions[rng.integers(0, n_stations, size=n_agents)]


# ======================================================================
# Warehouse Environment
# ======================================================================

class WarehouseEnv(BaseSafeEnv):
    """Grid-based Warehouse environment with rich features.

    The warehouse is a rectangular grid with a structured layout:
    - Horizontal and vertical **corridors** (wide enough for agents)
    - **Intersections** where corridors cross
    - **Shelf zones** (impassable) between corridors
    - **Stations** (pickup / delivery) located along corridors

    Agents spawn at random corridor cells and must navigate to their
    assigned station.  Collisions are especially penalised in narrow
    corridor segments.  Head-on collisions in corridors and intersection
    priority rules are modelled.

    Observation (per agent):
        [pos_x, pos_y, vel_x, vel_y, target_x, target_y,
         neighbor_rel(4) * max_neighbors]
        obs_dim = 4 + 2 + max_neighbors * 4

    Action (per agent):
        2D velocity [vx, vy] clipped to v_max.

    Reward:
        Multi-component: r = w_goal*r_task + w_progress*r_prog
                         + w_collision*r_coll + w_time*r_time
                         + w_shelf*r_shelf + w_smooth*r_smooth

    Args:
        n_agents: Number of agents (20-200).
        layout: Layout preset name or ``WarehouseLayout`` instance.
        grid_width: Warehouse width (custom layout only).
        grid_height: Warehouse height (custom layout only).
        n_stations: Number of pickup/delivery stations.
        max_neighbors: Maximum neighbors in observation.
        safety_distance: Minimum pairwise distance (in grid units).
        max_steps: Maximum episode length.
        v_max: Maximum agent speed (cells per step).
        dt: Simulation time step.
        station_threshold: Distance to station for task completion.
        task_strategy: Task allocation strategy.
        load_factor: Mass multiplier when carrying load (affects dynamics).
        corridor_collision_penalty: Extra penalty for head-on corridor collision.
        intersection_priority: Whether to enforce intersection priority rules.
        reward_weights: Dict overriding default reward component weights.
    """

    # [Fix-P2] 魔法数字收编为类常量（附来源说明）
    #   - ACCEL_LIMIT_FACTOR：最大加速度限制 = 2.0 * v_max（每个 dt 内速度变化上限）
    #   - INTERSECTION_DIST_FACTOR：交叉口冲突判定距离 = 1.5 * safety_distance
    #   - SHELF_PENALTY：进入货架（不可通行）区域惩罚 -5.0
    #   - INTERSECTION_PENALTY：交叉口未让行（右侧优先规则）惩罚 -2.0
    ACCEL_LIMIT_FACTOR = 2.0
    INTERSECTION_DIST_FACTOR = 1.5
    SHELF_PENALTY = -5.0
    INTERSECTION_PENALTY = -2.0

    def __init__(
        self,
        n_agents: int = 50,
        layout: Any = "medium",
        grid_width: int = 40,
        grid_height: int = 30,
        n_stations: int = 10,
        max_neighbors: int = 12,
        safety_distance: float = 0.8,
        max_steps: int = 500,
        v_max: float = 1.0,
        dt: float = 0.2,
        station_threshold: float = 1.5,
        task_strategy: str = "random",
        load_factor: float = 1.3,
        corridor_collision_penalty: float = -15.0,
        intersection_priority: bool = True,
        reward_weights: Optional[Dict[str, float]] = None,
    ):
        # Build layout
        if isinstance(layout, WarehouseLayout):
            self.layout = layout
        elif isinstance(layout, str) and layout in WarehouseLayout.PRESETS:
            self.layout = WarehouseLayout(layout)
        else:
            self.layout = WarehouseLayout(layout, height=grid_height)

        self.grid_width = self.layout.width
        self.grid_height = self.layout.height
        self.n_stations = n_stations
        self.max_neighbors = max_neighbors
        self.v_max = v_max
        self.dt = dt
        self.station_threshold = station_threshold
        self.task_allocator = TaskAllocator(task_strategy)
        self.load_factor = load_factor
        self.corridor_collision_penalty = corridor_collision_penalty
        self.intersection_priority = intersection_priority

        obs_dim = 4 + 2 + max_neighbors * 4
        act_dim = 2
        state_dim = n_agents * 6  # pos(2) + vel(2) + target(2)

        super().__init__(
            n_agents=n_agents,
            obs_dim=obs_dim,
            act_dim=act_dim,
            state_dim=state_dim,
            safety_distance=safety_distance,
            max_steps=max_steps,
        )

        # Override reward weights for warehouse navigation
        self._reward_weights.update({
            "goal": 80.0,            # 到达站点奖励
            "completion_bonus": 150.0,  # 完成 bonus
            "progress": 25.0,        # 进度奖励系数
            "dense_dist": 5.0,       # 密集距离奖励系数（仓库空间较大需增强）
            "close_bonus": 15.0,     # 站点附近中间奖励
            "close_threshold": 3.0,  # 站点附近距离阈值（网格环境适当放大）
            "collision": -15.0,      # 碰撞惩罚（走廊碰撞严重）
        })

        # Override reward weights
        if reward_weights is not None:
            self._reward_weights.update(reward_weights)

        # Build warehouse grid mask
        self.grid_mask = self.layout.mask

        # Station positions (in continuous coords, cell centres)
        self.station_positions = np.zeros((n_stations, 2), dtype=np.float64)

        # Runtime state
        self.positions = np.zeros((n_agents, 2), dtype=np.float64)
        self.velocities = np.zeros((n_agents, 2), dtype=np.float64)
        self.targets = np.zeros((n_agents, 2), dtype=np.float64)
        self.task_complete = np.zeros(n_agents, dtype=bool)
        self._prev_actions = np.zeros((n_agents, act_dim), dtype=np.float64)
        self._carrying_load = np.zeros(n_agents, dtype=bool)

        # Rendering
        self._render_window = None

        # Action space
        self.action_space.high[:] = v_max
        self.action_space.low[:] = -v_max

    # ------------------------------------------------------------------
    # Reset
    # ------------------------------------------------------------------

    def reset(
        self, seed: Optional[int] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Reset environment and return initial observations.

        Args:
            seed: Optional random seed.

        Returns:
            obs: ``(n_agents, obs_dim)`` initial observations.
            info: Auxiliary dictionary.
        """
        self._seed(seed)
        self._reset_episode_stats()
        self.step_count = 0
        self.task_complete[:] = False
        self._prev_actions[:] = 0.0
        self._carrying_load[:] = False

        # Place stations at corridor intersections
        self._place_stations()

        # Place agents on corridor cells
        self.positions = self._place_on_corridors(self.n_agents)
        self.velocities = np.zeros((self.n_agents, 2), dtype=np.float64)

        # Assign targets via task allocator
        self.targets = self.task_allocator.allocate(
            self.positions, self.station_positions, self._rng
        )

        obs = self._get_obs()
        info = {
            "global_state": self.get_global_state(),
            "positions": self.positions.copy(),
            "targets": self.targets.copy(),
            "station_positions": self.station_positions.copy(),
            "grid_mask": self.grid_mask.copy(),
            "layout": f"{self.grid_width}x{self.grid_height}",
        }
        return obs, info

    # ------------------------------------------------------------------
    # Step
    # ------------------------------------------------------------------

    def step(
        self, actions: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, bool, Dict[str, Any]]:
        """Execute joint action and advance one step.

        Applies acceleration/deceleration dynamics, load effects,
        shelf collision blocking, head-on corridor collision detection,
        and intersection priority rules.

        Args:
            actions: ``(n_agents, 2)`` velocity commands.

        Returns:
            next_obs, rewards, dones, truncated, infos.
        """
        actions = np.clip(actions, -self.v_max, self.v_max)
        self.step_count += 1
        prev_positions = self.positions.copy()
        prev_dist = np.linalg.norm(self.targets - self.positions, axis=1)

        # --- Acceleration / deceleration dynamics ---
        # Agents with load have reduced max speed: v_eff = v_max / load_factor
        effective_vmax = np.where(
            self._carrying_load,
            self.v_max / self.load_factor,
            self.v_max,
        )
        # Smooth velocity transition (acceleration limit)
        accel_limit = 2.0 * self.v_max  # max acceleration per step
        delta_v = actions - self.velocities
        delta_norm = np.linalg.norm(delta_v, axis=1, keepdims=True)
        delta_norm = np.where(delta_norm < 1e-8, 1.0, delta_norm)
        delta_v = np.where(
            delta_norm > accel_limit * self.dt,
            delta_v / delta_norm * accel_limit * self.dt,
            delta_v,
        )
        self.velocities = self.velocities + delta_v
        # Clip to effective max speed
        speed = np.linalg.norm(self.velocities, axis=1, keepdims=True)
        speed = np.where(speed < 1e-8, 1.0, speed)
        self.velocities = np.where(
            speed > effective_vmax[:, None],
            self.velocities / speed * effective_vmax[:, None],
            self.velocities,
        )

        # --- Update positions ---
        new_positions = self.positions + self.velocities * self.dt

        # Check shelf collisions (continuous → grid cell lookup)
        grid_x = np.clip(np.floor(new_positions[:, 0]).astype(int), 0, self.grid_width - 1)
        grid_y = np.clip(np.floor(new_positions[:, 1]).astype(int), 0, self.grid_height - 1)
        on_shelf = ~self.grid_mask[grid_y, grid_x]

        # Block movement into shelf cells
        new_positions[on_shelf] = self.positions[on_shelf]
        self.velocities[on_shelf] = 0.0

        # Clamp to workspace
        new_positions[:, 0] = np.clip(new_positions[:, 0], 0, self.grid_width - 0.01)
        new_positions[:, 1] = np.clip(new_positions[:, 1], 0, self.grid_height - 0.01)
        self.positions = new_positions

        # --- Agent-agent collisions (vectorized) ---
        collision_mask, min_dist = self.check_collisions(self.positions)
        collided = np.any(collision_mask, axis=1)

        # --- Head-on corridor collision detection ---
        head_on = self._detect_headon_collisions(collision_mask)

        # --- Intersection priority ---
        intersection_penalty = np.zeros(self.n_agents, dtype=np.float64)
        if self.intersection_priority:
            intersection_penalty = self._intersection_priority_check()

        # --- Task completion ---
        target_dist = np.linalg.norm(self.targets - self.positions, axis=1)
        just_completed = (~self.task_complete) & (target_dist < self.station_threshold)
        self.task_complete |= just_completed

        # Mark agents as carrying load after completing a task
        self._carrying_load |= just_completed

        # --- Multi-component rewards ---
        # [Fix] 调用基类通用奖励计算框架，消除重复代码
        max_dist = np.sqrt(self.grid_width**2 + self.grid_height**2)  # 仓库对角线最大距离
        rewards = self._compute_shaped_reward(
            goals=self.targets,
            prev_dist=prev_dist,
            just_reached=just_completed,
            collided=collided,
            actions=actions,
            max_dist=max_dist,
            prev_actions=self._prev_actions,
        )
        # --- Warehouse 环境特定奖励项 ---
        # Shelf penalty (进入货架区域惩罚)
        rewards += self.SHELF_PENALTY * on_shelf.astype(np.float64)
        # Head-on corridor collision extra penalty
        rewards += self.corridor_collision_penalty * head_on.astype(np.float64)
        # Intersection priority penalty
        rewards += intersection_penalty

        self._prev_actions = actions.copy()

        dones = self.task_complete.copy()
        truncated = self.step_count >= self.max_steps

        # --- Info ---
        violations = self.compute_constraint_violation(self.positions)
        neighbor_counts = np.zeros(self.n_agents, dtype=np.int64)
        if self.n_agents > 1:
            diff_p = self.positions[:, None, :] - self.positions[None, :, :]
            dist_p = np.sqrt(np.sum(diff_p ** 2, axis=-1))
            np.fill_diagonal(dist_p, np.inf)
            neighbor_counts = np.sum(dist_p < 3.0 * self.safety_distance, axis=1)

        infos: Dict[str, Any] = {
            "global_state": self.get_global_state(),
            "positions": self.positions.copy(),
            "velocities": self.velocities.copy(),
            "collisions": collided.copy(),
            "head_on_collisions": head_on.copy(),
            "n_collisions": int(np.sum(collided)),
            "min_distance": min_dist,
            "constraint_violations": violations,
            "max_violation": float(np.max(violations)),
            "mean_violation": float(np.mean(violations)),
            "task_complete": self.task_complete.copy(),
            "completion_rate": float(np.mean(self.task_complete)),
            "on_shelf": on_shelf.copy(),
            "neighbor_counts": neighbor_counts,
            "carrying_load": self._carrying_load.copy(),
            "step": self.step_count,
        }

        obs = self._get_obs()
        return obs, rewards, dones, truncated, infos

    # ------------------------------------------------------------------
    # Global state
    # ------------------------------------------------------------------

    def get_global_state(self) -> np.ndarray:
        """Return global state: [pos, vel, target] for all agents.

        Returns:
            state: ``(state_dim,)`` flat array.
        """
        return np.concatenate(
            [self.positions, self.velocities, self.targets], axis=1
        ).flatten()

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------

    def render(self, mode: str = "human") -> Any:
        """Render top-down warehouse view using matplotlib.

        Args:
            mode: ``'human'``, ``'rgb_array'``, or ``'ascii'``.

        Returns:
            None (human), np.ndarray (rgb_array), or str (ascii).
        """
        if mode == "ascii":
            return self._render_ascii()

        try:
            import matplotlib
            if mode == "rgb_array":
                matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            from matplotlib.patches import Rectangle
        except ImportError:
            return self._render_ascii()

        if self._render_window is None:
            # [Fix-P1] 持久保存 subplots 解包出的真实 Axes（self._ax）。
            # 原代码从 self._render_window.axes 取 AxesStack 容器，随后
            # ax.clear()/set_xlim()/add_patch() 会抛 AttributeError 崩溃。
            self._render_window, self._ax = plt.subplots(1, 1, figsize=(8, 6))
            # set_window_title 需经 canvas.manager 调用（部分后端/版本的
            # canvas 无该方法），此处做兼容处理，避免渲染时崩溃。
            mgr = getattr(self._render_window.canvas, "manager", None)
            if mgr is not None and hasattr(mgr, "set_window_title"):
                mgr.set_window_title("WarehouseEnv")

        ax = self._ax
        ax.clear()
        ax.set_xlim(0, self.grid_width)
        ax.set_ylim(0, self.grid_height)
        ax.set_aspect("equal")
        ax.set_title(f"Warehouse  step={self.step_count}  "
                     f"agents={self.n_agents}  "
                     f"completed={int(np.sum(self.task_complete))}")

        # Draw shelves (non-passable cells)
        for y in range(self.grid_height):
            for x in range(self.grid_width):
                if not self.grid_mask[y, x]:
                    ax.add_patch(Rectangle(
                        (x, y), 1, 1, color="lightgray", zorder=0,
                    ))

        # Stations
        for s in range(self.n_stations):
            ax.plot(
                self.station_positions[s, 0], self.station_positions[s, 1],
                marker="s", color="green", markersize=10, zorder=3,
            )

        # Agents
        colors = [
            "orange" if self.task_complete[i] else "blue"
            for i in range(self.n_agents)
        ]
        ax.scatter(
            self.positions[:, 0], self.positions[:, 1],
            c=colors, s=25, zorder=4, edgecolors="black", linewidths=0.3,
        )

        # Target lines
        for i in range(self.n_agents):
            if not self.task_complete[i]:
                ax.plot(
                    [self.positions[i, 0], self.targets[i, 0]],
                    [self.positions[i, 1], self.targets[i, 1]],
                    "r--", alpha=0.3, linewidth=0.5, zorder=2,
                )

        if mode == "rgb_array":
            # [Fix-P1] 用现代 API 获取像素缓冲：tostring_rgb 在新版 matplotlib
            # 中已移除（FigureCanvasAgg 无该方法），改用 buffer_rgba 后去掉 alpha。
            self._render_window.canvas.draw()
            w, h = self._render_window.canvas.get_width_height()
            buf = np.asarray(self._render_window.canvas.buffer_rgba())
            return buf.reshape(h, w, 4)[:, :, :3].copy()

        # [Fix-P1] Figure.show() 不接受 block 参数，改用 plt.show(block=False)
        self._render_window.canvas.draw_idle()
        plt.show(block=False)
        return None

    def _render_ascii(self) -> str:
        """Return a simple ASCII rendering of the warehouse."""
        grid = []
        for y in range(self.grid_height):
            row = []
            for x in range(self.grid_width):
                if not self.grid_mask[y, x]:
                    row.append("#")  # shelf
                else:
                    row.append(".")  # corridor
            grid.append(row)

        # Mark stations
        for s in range(self.n_stations):
            sx, sy = int(self.station_positions[s, 0]), int(
                self.station_positions[s, 1]
            )
            if 0 <= sx < self.grid_width and 0 <= sy < self.grid_height:
                grid[sy][sx] = "S"

        # Mark agents
        for i in range(self.n_agents):
            ax_x, ay_y = int(self.positions[i, 0]), int(self.positions[i, 1])
            if 0 <= ax_x < self.grid_width and 0 <= ay_y < self.grid_height:
                if grid[ay_y][ax_x] == ".":
                    grid[ay_y][ax_x] = "A"

        return "\n".join("".join(row) for row in reversed(grid))

    # ------------------------------------------------------------------
    # Observation
    # ------------------------------------------------------------------

    def _get_obs(self) -> np.ndarray:
        """Build per-agent observations.

        Returns:
            obs: ``(n_agents, obs_dim)`` array.
        """
        n = self.n_agents
        neighbors = self.get_neighbor_graph(
            self.positions,
            radius=3.0 * self.safety_distance,
            max_neighbors=self.max_neighbors,
        )

        obs = np.zeros((n, self.obs_dim), dtype=np.float64)
        obs[:, 0:2] = self.positions
        obs[:, 2:4] = self.velocities
        obs[:, 4:6] = self.targets

        for i in range(n):
            offset = 6
            for k in range(self.max_neighbors):
                j = neighbors[i, k]
                if j >= 0:
                    rel_pos = self.positions[j] - self.positions[i]
                    rel_vel = self.velocities[j] - self.velocities[i]
                    obs[i, offset:offset + 2] = rel_pos
                    obs[i, offset + 2:offset + 4] = rel_vel
                offset += 4

        return obs

    # ------------------------------------------------------------------
    # Placement helpers
    # ------------------------------------------------------------------

    def _place_stations(self) -> None:
        """Place stations at corridor intersections or along corridors."""
        intersections = self.layout.get_intersections()
        if len(intersections) >= self.n_stations:
            idx = self._rng.choice(len(intersections), self.n_stations, replace=False)
            self.station_positions = intersections[idx].astype(np.float64) + 0.5
        else:
            corridor_cells = self.layout.get_corridor_cells()
            if len(corridor_cells) >= self.n_stations:
                idx = self._rng.choice(
                    len(corridor_cells), self.n_stations, replace=False
                )
                self.station_positions = corridor_cells[idx].astype(np.float64) + 0.5
            else:
                self.station_positions = self._rng.uniform(
                    [1.0, 1.0],
                    [self.grid_width - 1.0, self.grid_height - 1.0],
                    size=(self.n_stations, 2),
                )

    def _place_on_corridors(self, n: int, max_attempts: int = 5000) -> np.ndarray:
        """Randomly place agents on passable corridor cells.

        Args:
            n: Number of agents.
            max_attempts: Max rejection-sampling iterations per agent.

        Returns:
            positions: ``(n, 2)`` continuous positions (cell centres + jitter).
        """
        corridor_cells = self.layout.get_corridor_cells()  # (M, 2) -> (y, x)
        n_cells = len(corridor_cells)

        if n_cells == 0:
            return np.column_stack([
                self._rng.uniform(0, self.grid_width, n),
                self._rng.uniform(0, self.grid_height, n),
            ])

        positions = np.zeros((n, 2), dtype=np.float64)
        for i in range(n):
            placed = False
            for _ in range(max_attempts):
                idx = self._rng.integers(0, n_cells)
                cell = corridor_cells[idx]  # (y, x)
                candidate = cell[::-1].astype(np.float64) + self._rng.uniform(
                    0.2, 0.8, size=2
                )  # (x, y) + jitter
                if i > 0:
                    dists = np.linalg.norm(positions[:i] - candidate, axis=1)
                    if np.any(dists < self.safety_distance):
                        continue
                positions[i] = candidate
                placed = True
                break
            if not placed:
                idx = self._rng.integers(0, n_cells)
                cell = corridor_cells[idx]
                positions[i] = cell[::-1].astype(np.float64) + 0.5

        return positions

    # ------------------------------------------------------------------
    # Corridor / intersection helpers
    # ------------------------------------------------------------------

    def _detect_headon_collisions(
        self, collision_mask: np.ndarray
    ) -> np.ndarray:
        """Detect head-on collisions in narrow corridors.

        A head-on collision occurs when two agents moving in roughly
        opposite directions end up within ``safety_distance``.

        Args:
            collision_mask: ``(n, n)`` boolean collision matrix.

        Returns:
            head_on: ``(n_agents,)`` boolean flags.
        """
        head_on = np.zeros(self.n_agents, dtype=bool)
        if self.n_agents < 2:
            return head_on

        for i in range(self.n_agents):
            for j in range(i + 1, self.n_agents):
                if not collision_mask[i, j]:
                    continue
                # Check if agents are moving in opposite directions
                vi = self.velocities[i]
                vj = self.velocities[j]
                vi_norm = np.linalg.norm(vi)
                vj_norm = np.linalg.norm(vj)
                if vi_norm < 1e-6 or vj_norm < 1e-6:
                    continue
                cos_angle = np.dot(vi, vj) / (vi_norm * vj_norm)
                # Opposite direction: cos_angle < -0.5 (angle > 120°)
                if cos_angle < -0.5:
                    head_on[i] = True
                    head_on[j] = True
        return head_on

    def _intersection_priority_check(self) -> np.ndarray:
        """Check intersection priority violations.

        At intersections, agents coming from the right have priority.
        An agent that enters an intersection cell while another agent
        is already there (and arrived first) receives a penalty.

        Returns:
            penalties: ``(n_agents,)`` penalty values (negative).
        """
        penalties = np.zeros(self.n_agents, dtype=np.float64)
        intersections = self.layout.get_intersections()
        if len(intersections) == 0:
            return penalties

        # Check which agents are on intersection cells
        grid_x = np.floor(self.positions[:, 0]).astype(int)
        grid_y = np.floor(self.positions[:, 1]).astype(int)
        grid_x = np.clip(grid_x, 0, self.grid_width - 1)
        grid_y = np.clip(grid_y, 0, self.grid_height - 1)

        on_intersection = np.zeros(self.n_agents, dtype=bool)
        for idx in range(len(intersections)):
            iy, ix = intersections[idx]
            on_intersection |= (grid_y == iy) & (grid_x == ix)

        # Among agents on intersections, check for conflicts
        agents_on = np.where(on_intersection)[0]
        if len(agents_on) < 2:
            return penalties

        for ii in range(len(agents_on)):
            for jj in range(ii + 1, len(agents_on)):
                ai, aj = agents_on[ii], agents_on[jj]
                dist = np.linalg.norm(self.positions[ai] - self.positions[aj])
                if dist < self.safety_distance * self.INTERSECTION_DIST_FACTOR:
                    # Right-of-way rule: agent with larger x has priority
                    if self.positions[ai, 0] < self.positions[aj, 0]:
                        penalties[ai] = self.INTERSECTION_PENALTY  # violation
                    else:
                        penalties[aj] = self.INTERSECTION_PENALTY

        return penalties
