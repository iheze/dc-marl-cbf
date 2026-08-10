"""
2D Grid Navigation environment for DC-MARL-CBF.

Agents navigate in a 2D workspace with circular obstacles.
Supports single-integrator, unicycle, and double-integrator dynamics models.
Features multiple obstacle patterns, dynamic obstacles, multi-component
rewards, matplotlib rendering, kappa-hop neighbor graphs, and curriculum
learning via a difficulty parameter.
"""

import numpy as np
from typing import Optional, Tuple, Dict, Any, List
from collections import deque

from .base_env import BaseSafeEnv


class Grid2DEnv(BaseSafeEnv):
    """2D Grid Navigation environment with rich features.

    Agents navigate in a 2D workspace [0, W] x [0, W] with circular
    obstacles.  Each agent has a random start and goal position and must
    reach its goal while avoiding collisions with other agents and
    obstacles.

    Observation (per agent):
        [pos_x, pos_y, vel_x, vel_y, goal_x, goal_y,
         neighbor_rel_pos_x, neighbor_rel_pos_y,
         neighbor_rel_vel_x, neighbor_rel_vel_y, ...]
        obs_dim = 4 + 2 + max_neighbors * 4

    Action (per agent):
        2D velocity [vx, vy] clipped to v_max (single/double integrator)
        or [linear_vel, angular_vel] for unicycle.

    Reward (multi-component):
        r = w1*r_goal + w2*r_progress + w3*r_collision + w4*r_time + w5*r_smooth

    Args:
        n_agents: Number of agents (10-100).
        workspace_size: Side length of the square workspace.
        n_obstacles: Number of circular obstacles.
        max_neighbors: Maximum neighbors in observation.
        dynamics: ``'single_integrator'``, ``'unicycle'``, or
            ``'double_integrator'``.
        safety_distance: Minimum pairwise distance (d_safe).
        max_steps: Maximum episode length.
        v_max: Maximum speed for each agent.
        omega_max: Maximum angular velocity (unicycle only).
        dt: Simulation time step.
        goal_threshold: Distance threshold for reaching goal.
        obstacle_radius: Radius of each circular obstacle.
        comm_radius: Communication radius for neighbor graph.
        obstacle_mode: Obstacle placement pattern:
            ``'random'``, ``'clustered'``, ``'corridor'``, ``'maze'``.
        dynamic_obstacles: Number of moving obstacles (0 to disable).
        dynamic_obs_speed: Speed of dynamic obstacles.
        difficulty: Curriculum difficulty in [0, 1].  Controls obstacle
            density, agent count scaling, and workspace cluttering.
        reward_weights: Dict overriding default reward component weights.
    """

    def __init__(
        self,
        n_agents: int = 50,
        workspace_size: float = 10.0,
        n_obstacles: int = 10,
        max_neighbors: int = 12,
        dynamics: str = "single_integrator",
        safety_distance: float = 0.5,
        max_steps: int = 200,
        v_max: float = 1.0,
        omega_max: float = 1.5,
        dt: float = 0.1,
        goal_threshold: float = 0.3,
        obstacle_radius: float = 0.5,
        comm_radius: Optional[float] = None,
        obstacle_mode: str = "random",
        dynamic_obstacles: int = 0,
        dynamic_obs_speed: float = 0.5,
        difficulty: float = 0.5,
        reward_weights: Optional[Dict[str, float]] = None,
    ):
        self.workspace_size = workspace_size
        self.n_obstacles = n_obstacles
        self.max_neighbors = max_neighbors
        self.dynamics = dynamics
        self.v_max = v_max
        self.omega_max = omega_max
        self.dt = dt
        self.goal_threshold = goal_threshold
        self.obstacle_radius = obstacle_radius
        self.comm_radius = comm_radius or 3.0 * safety_distance
        self.obstacle_mode = obstacle_mode
        self.n_dynamic_obs = dynamic_obstacles
        self.dynamic_obs_speed = dynamic_obs_speed
        self.difficulty = np.clip(difficulty, 0.0, 1.0)

        pos_dim = 2
        vel_dim = 2
        obs_dim = 4 + 2 + max_neighbors * 4  # pos(2)+vel(2)+goal(2)+neighbors
        act_dim = 2
        # Global state: all agent positions + velocities + goals
        state_dim = n_agents * (pos_dim + vel_dim + 2)

        super().__init__(
            n_agents=n_agents,
            obs_dim=obs_dim,
            act_dim=act_dim,
            state_dim=state_dim,
            safety_distance=safety_distance,
            max_steps=max_steps,
        )

        # Override reward weights if provided
        if reward_weights is not None:
            self._reward_weights.update(reward_weights)

        # Runtime state
        self.positions = np.zeros((n_agents, 2), dtype=np.float64)
        self.velocities = np.zeros((n_agents, 2), dtype=np.float64)
        self.goals = np.zeros((n_agents, 2), dtype=np.float64)
        self.obstacle_positions = np.zeros((n_obstacles, 2), dtype=np.float64)
        self.obstacle_radii = np.zeros(n_obstacles, dtype=np.float64)
        self.reached_goal = np.zeros(n_agents, dtype=bool)
        self._prev_actions = np.zeros((n_agents, act_dim), dtype=np.float64)

        # Unicycle headings
        self.headings = np.zeros(n_agents, dtype=np.float64)

        # Double-integrator acceleration state
        self._accel = np.zeros((n_agents, 2), dtype=np.float64)

        # Dynamic obstacles
        self.dynamic_obs_pos = np.zeros((max(dynamic_obstacles, 1), 2), dtype=np.float64)
        self.dynamic_obs_vel = np.zeros((max(dynamic_obstacles, 1), 2), dtype=np.float64)

        # Rendering
        self._render_window = None

        # Action space bounds
        self.action_space.high[:] = v_max
        self.action_space.low[:] = -v_max

    # ------------------------------------------------------------------
    # Reset
    # ------------------------------------------------------------------

    def reset(
        self, seed: Optional[int] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Reset the environment and return initial observations.

        Places agents, goals, and obstacles according to the selected
        obstacle mode and difficulty level.

        Args:
            seed: Optional random seed.

        Returns:
            obs: ``(n_agents, obs_dim)`` initial observations.
            info: Auxiliary dictionary.
        """
        self._seed(seed)
        self._reset_episode_stats()
        self.step_count = 0
        self.reached_goal[:] = False
        self._prev_actions[:] = 0.0
        self._accel[:] = 0.0

        W = self.workspace_size
        margin = self.obstacle_radius + self.safety_distance

        # Effective obstacle count scaled by difficulty
        eff_n_obs = max(1, int(self.n_obstacles * (0.3 + 0.7 * self.difficulty)))

        # --- Place obstacles by mode ---
        self._place_obstacles(eff_n_obs, margin)

        # --- Place agents (no overlap with obstacles or other agents) ---
        self.positions = self._place_entities(
            self.n_agents, margin=margin, min_sep=self.safety_distance
        )

        # --- Place goals ---
        self.goals = self._place_entities(
            self.n_agents, margin=margin, min_sep=self.goal_threshold * 2
        )

        self.velocities = np.zeros((self.n_agents, 2), dtype=np.float64)
        self.headings = self._rng.uniform(
            -np.pi, np.pi, size=self.n_agents
        )

        # --- Dynamic obstacles ---
        if self.n_dynamic_obs > 0:
            self.dynamic_obs_pos = self._rng.uniform(
                margin, W - margin, size=(self.n_dynamic_obs, 2)
            )
            angles = self._rng.uniform(0, 2 * np.pi, size=self.n_dynamic_obs)
            self.dynamic_obs_vel = self.dynamic_obs_speed * np.stack(
                [np.cos(angles), np.sin(angles)], axis=1
            )

        obs = self._get_obs()
        info = {
            "global_state": self.get_global_state(),
            "positions": self.positions.copy(),
            "goals": self.goals.copy(),
            "obstacle_positions": self.obstacle_positions[:eff_n_obs].copy(),
            "obstacle_radii": self.obstacle_radii[:eff_n_obs].copy(),
            "difficulty": self.difficulty,
            "dynamics": self.dynamics,
            "obstacle_mode": self.obstacle_mode,
        }
        return obs, info

    # ------------------------------------------------------------------
    # Step
    # ------------------------------------------------------------------

    def step(
        self, actions: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, bool, Dict[str, Any]]:
        """Execute joint action and advance one step.

        Args:
            actions: ``(n_agents, 2)`` desired velocities or
                ``[linear_vel, angular_vel]`` for unicycle.

        Returns:
            next_obs, rewards, dones, truncated, infos.
        """
        actions = np.clip(actions, -self.v_max, self.v_max)
        self.step_count += 1
        prev_positions = self.positions.copy()
        prev_dist = np.linalg.norm(self.goals - self.positions, axis=1)

        # --- Update dynamic obstacles ---
        if self.n_dynamic_obs > 0:
            self.dynamic_obs_pos += self.dynamic_obs_vel * self.dt
            # Bounce off walls
            for d in range(2):
                lo, hi = 0.0, self.workspace_size
                out_lo = self.dynamic_obs_pos[:, d] < lo
                out_hi = self.dynamic_obs_pos[:, d] > hi
                self.dynamic_obs_vel[out_lo, d] = np.abs(self.dynamic_obs_vel[out_lo, d])
                self.dynamic_obs_vel[out_hi, d] = -np.abs(self.dynamic_obs_vel[out_hi, d])
                self.dynamic_obs_pos[:, d] = np.clip(
                    self.dynamic_obs_pos[:, d], lo, hi
                )

        # --- Apply dynamics ---
        if self.dynamics == "single_integrator":
            # p_{t+1} = p_t + v_t * dt,  v_t = action_t
            self.velocities = actions
            self.positions = self.positions + self.velocities * self.dt

        elif self.dynamics == "unicycle":
            # Unicycle kinematic model:
            #   theta_{t+1} = theta_t + omega * dt
            #   v = clip(action[0], -v_max, v_max)
            #   p_{t+1} = p_t + [v*cos(theta), v*sin(theta)] * dt
            self.headings += np.clip(actions[:, 1], -self.omega_max, self.omega_max) * self.dt
            speed = np.clip(actions[:, 0], -self.v_max, self.v_max)
            self.velocities = np.stack(
                [speed * np.cos(self.headings), speed * np.sin(self.headings)], axis=1
            )
            self.positions = self.positions + self.velocities * self.dt

        elif self.dynamics == "double_integrator":
            # Double integrator:
            #   a_t = action_t  (acceleration command)
            #   v_{t+1} = v_t + a_t * dt  (clipped to v_max)
            #   p_{t+1} = p_t + v_{t+1} * dt
            self._accel = actions
            self.velocities = self.velocities + self._accel * self.dt
            # Velocity magnitude clipping
            speed = np.linalg.norm(self.velocities, axis=1, keepdims=True)
            speed = np.where(speed < 1e-8, 1.0, speed)
            self.velocities = np.where(
                speed > self.v_max,
                self.velocities / speed * self.v_max,
                self.velocities,
            )
            self.positions = self.positions + self.velocities * self.dt
        else:
            raise ValueError(f"Unknown dynamics: {self.dynamics}")

        # --- Clamp to workspace ---
        self.positions = np.clip(self.positions, 0.0, self.workspace_size)

        # --- Collision detection (vectorized) ---
        # Agent-agent collisions
        collision_mask, min_dist_agent = self.check_collisions(self.positions)
        agent_collisions = np.any(collision_mask, axis=1)  # (n_agents,)

        # Agent-obstacle collisions
        eff_n = self._effective_obstacle_count()
        if eff_n > 0:
            obs_diff = self.positions[:, None, :] - self.obstacle_positions[None, :eff_n, :]
            obs_dist = np.linalg.norm(obs_diff, axis=-1)  # (n_agents, eff_n)
            obs_collisions = np.any(
                obs_dist < (self.safety_distance / 2 + self.obstacle_radii[:eff_n])[None, :],
                axis=1,
            )
        else:
            obs_collisions = np.zeros(self.n_agents, dtype=bool)

        # Agent-dynamic obstacle collisions
        if self.n_dynamic_obs > 0:
            dyn_diff = self.positions[:, None, :] - self.dynamic_obs_pos[None, :, :]
            dyn_dist = np.linalg.norm(dyn_diff, axis=-1)
            dyn_collisions = np.any(dyn_dist < self.safety_distance, axis=1)
        else:
            dyn_collisions = np.zeros(self.n_agents, dtype=bool)

        collided = agent_collisions | obs_collisions | dyn_collisions

        # --- Goal reaching ---
        goal_dist = np.linalg.norm(self.goals - self.positions, axis=1)
        just_reached = (~self.reached_goal) & (goal_dist < self.goal_threshold)
        self.reached_goal |= just_reached

        # --- Multi-component reward ---
        # [Fix] 调用基类通用奖励计算框架，消除重复代码
        max_dist = np.sqrt(self.workspace_size**2 * 2)  # 对角线最大距离
        rewards = self._compute_shaped_reward(
            goals=self.goals,
            prev_dist=prev_dist,
            just_reached=just_reached,
            collided=collided,
            actions=actions,
            max_dist=max_dist,
            prev_actions=self._prev_actions,
        )

        self._prev_actions = actions.copy()

        # --- Done flags ---
        dones = self.reached_goal.copy()
        truncated = self.step_count >= self.max_steps

        # --- Info ---
        violations = self.compute_constraint_violation(self.positions)
        neighbor_counts = np.zeros(self.n_agents, dtype=np.int64)
        if self.n_agents > 1:
            diff_p = self.positions[:, None, :] - self.positions[None, :, :]
            dist_p = np.sqrt(np.sum(diff_p ** 2, axis=-1))
            np.fill_diagonal(dist_p, np.inf)
            neighbor_counts = np.sum(dist_p < self.comm_radius, axis=1)

        infos: Dict[str, Any] = {
            "global_state": self.get_global_state(),
            "positions": self.positions.copy(),
            "velocities": self.velocities.copy(),
            "collisions": collided.copy(),
            "agent_collisions": agent_collisions.copy(),
            "obstacle_collisions": obs_collisions.copy(),
            "dynamic_collisions": dyn_collisions.copy(),
            "n_collisions": int(np.sum(collided)),
            "min_distance": min_dist_agent,
            "constraint_violations": violations,
            "max_violation": float(np.max(violations)),
            "mean_violation": float(np.mean(violations)),
            "goal_reached": self.reached_goal.copy(),
            "success_rate": float(np.mean(self.reached_goal)),
            "neighbor_counts": neighbor_counts,
            "step": self.step_count,
            "reward_components": {
                "goal": just_reached.astype(np.float64).copy(),
                "collision": collided.astype(np.float64).copy(),
            },
        }

        obs = self._get_obs()
        return obs, rewards, dones, truncated, infos

    # ------------------------------------------------------------------
    # Global state
    # ------------------------------------------------------------------

    def get_global_state(self) -> np.ndarray:
        """Return global state: concatenated [pos, vel, goal] for all agents.

        Returns:
            state: ``(state_dim,)`` flat array.
        """
        return np.concatenate(
            [self.positions, self.velocities, self.goals], axis=1
        ).flatten()

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------

    def render(self, mode: str = "human") -> Any:
        """Render the environment using matplotlib.

        Args:
            mode: ``'human'`` opens a live window; ``'rgb_array'`` returns
                a uint8 array; ``'ascii'`` returns a text rendering.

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
            from matplotlib.patches import Circle
        except ImportError:
            return self._render_ascii()

        W = self.workspace_size
        if self._render_window is None:
            self._render_window, ax = plt.subplots(1, 1, figsize=(6, 6))
            self._render_window.canvas.set_window_title("Grid2DEnv")

        ax = self._render_window.axes
        ax.clear()
        ax.set_xlim(0, W)
        ax.set_ylim(0, W)
        ax.set_aspect("equal")
        ax.set_title(f"Grid2D  step={self.step_count}  agents={self.n_agents}")

        # Obstacles
        eff_n = self._effective_obstacle_count()
        for o in range(eff_n):
            circ = Circle(
                self.obstacle_positions[o], self.obstacle_radii[o],
                color="gray", alpha=0.6, zorder=1,
            )
            ax.add_patch(circ)

        # Dynamic obstacles
        if self.n_dynamic_obs > 0:
            for d in range(self.n_dynamic_obs):
                circ = Circle(
                    self.dynamic_obs_pos[d], self.obstacle_radius * 0.7,
                    color="orange", alpha=0.7, zorder=2,
                )
                ax.add_patch(circ)

        # Goals
        for i in range(self.n_agents):
            ax.plot(
                self.goals[i, 0], self.goals[i, 1],
                marker="*", color="gold", markersize=8, zorder=3,
            )

        # Agents
        colors = ["red" if self.reached_goal[i] else "blue" for i in range(self.n_agents)]
        ax.scatter(
            self.positions[:, 0], self.positions[:, 1],
            c=colors, s=30, zorder=4, edgecolors="black", linewidths=0.5,
        )

        # Velocity arrows
        ax.quiver(
            self.positions[:, 0], self.positions[:, 1],
            self.velocities[:, 0], self.velocities[:, 1],
            scale=20, color="green", alpha=0.6, zorder=5,
        )

        if mode == "rgb_array":
            self._render_window.canvas.draw()
            w, h = self._render_window.canvas.get_width_height()
            buf = np.frombuffer(self._render_window.canvas.tostring_rgb(), dtype=np.uint8)
            return buf.reshape(h, w, 3)

        # human mode
        self._render_window.canvas.draw_idle()
        self._render_window.show(block=False)
        return None

    def _render_ascii(self) -> str:
        """Return a simple ASCII rendering of the environment."""
        W = int(self.workspace_size)
        grid = [["." for _ in range(W + 1)] for _ in range(W + 1)]

        eff_n = self._effective_obstacle_count()
        for o in range(eff_n):
            ox, oy = int(self.obstacle_positions[o, 0]), int(
                self.obstacle_positions[o, 1]
            )
            if 0 <= ox <= W and 0 <= oy <= W:
                grid[oy][ox] = "O"

        for i in range(self.n_agents):
            ax, ay = int(self.positions[i, 0]), int(self.positions[i, 1])
            if 0 <= ax <= W and 0 <= ay <= W:
                grid[ay][ax] = "A"

        for i in range(self.n_agents):
            gx, gy = int(self.goals[i, 0]), int(self.goals[i, 1])
            if 0 <= gx <= W and 0 <= gy <= W and grid[gy][gx] == ".":
                grid[gy][gx] = "G"

        lines = ["".join(row) for row in reversed(grid)]
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Observation helper
    # ------------------------------------------------------------------

    def _get_obs(self) -> np.ndarray:
        """Build per-agent observations.

        Returns:
            obs: ``(n_agents, obs_dim)`` array.
        """
        n = self.n_agents
        neighbors = self.get_neighbor_graph(
            self.positions,
            radius=self.comm_radius,
            max_neighbors=self.max_neighbors,
        )

        obs = np.zeros((n, self.obs_dim), dtype=np.float64)
        # [pos(2), vel(2), goal(2), neighbors(max_neighbors*4)]
        obs[:, 0:2] = self.positions
        obs[:, 2:4] = self.velocities
        obs[:, 4:6] = self.goals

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
    # Obstacle placement by mode
    # ------------------------------------------------------------------

    def _place_obstacles(self, n_obs: int, margin: float) -> None:
        """Place obstacles according to the selected obstacle mode.

        Supported modes:
            - ``'random'``: Uniformly random placement.
            - ``'clustered'``: Obstacles form clusters (Gaussian blobs).
            - ``'corridor'``: Obstacles form walls with gaps.
            - ``'maze'``: Recursive subdivision creating maze-like walls.

        Args:
            n_obs: Number of obstacles to place.
            margin: Minimum distance from workspace boundary.
        """
        W = self.workspace_size
        self.obstacle_radii[:] = self.obstacle_radius

        if self.obstacle_mode == "random":
            self.obstacle_positions = self._rng.uniform(
                margin, W - margin, size=(self.n_obstacles, 2)
            )

        elif self.obstacle_mode == "clustered":
            # Generate cluster centres then scatter obstacles around them
            n_clusters = max(1, n_obs // 4)
            centres = self._rng.uniform(margin, W - margin, size=(n_clusters, 2))
            self.obstacle_positions = np.zeros((self.n_obstacles, 2))
            for i in range(self.n_obstacles):
                c = centres[i % n_clusters]
                self.obstacle_positions[i] = c + self._rng.normal(0, 0.8, size=2)
            self.obstacle_positions = np.clip(
                self.obstacle_positions, margin, W - margin
            )

        elif self.obstacle_mode == "corridor":
            # Place obstacles in horizontal walls with gaps
            self.obstacle_positions = np.zeros((self.n_obstacles, 2))
            n_walls = max(1, n_obs // 5)
            per_wall = max(1, self.n_obstacles // n_walls)
            idx = 0
            for w in range(n_walls):
                y = (w + 1) * W / (n_walls + 1)
                gap_start = self._rng.uniform(W * 0.3, W * 0.6)
                gap_width = 2.0  # gap size for agents to pass
                for j in range(per_wall):
                    if idx >= self.n_obstacles:
                        break
                    x = self._rng.uniform(margin, W - margin)
                    # Skip if in gap region
                    if abs(x - gap_start) < gap_width:
                        x = gap_start + gap_width + self._rng.uniform(0.5, 1.5)
                    self.obstacle_positions[idx] = [
                        np.clip(x, margin, W - margin),
                        np.clip(y + self._rng.normal(0, 0.2), margin, W - margin),
                    ]
                    idx += 1
            # Fill remaining randomly
            while idx < self.n_obstacles:
                self.obstacle_positions[idx] = self._rng.uniform(
                    margin, W - margin, size=2
                )
                idx += 1

        elif self.obstacle_mode == "maze":
            # Simple maze: place L-shaped wall segments
            self.obstacle_positions = np.zeros((self.n_obstacles, 2))
            idx = 0
            n_segments = max(1, n_obs // 3)
            for s in range(n_segments):
                cx = self._rng.uniform(2.0, W - 2.0)
                cy = self._rng.uniform(2.0, W - 2.0)
                horizontal = self._rng.random() > 0.5
                length = self._rng.uniform(1.5, 4.0)
                for j in range(3):
                    if idx >= self.n_obstacles:
                        break
                    offset = (j - 1) * self.obstacle_radius * 2.2
                    if horizontal:
                        self.obstacle_positions[idx] = [
                            np.clip(cx + offset, margin, W - margin),
                            np.clip(cy, margin, W - margin),
                        ]
                    else:
                        self.obstacle_positions[idx] = [
                            np.clip(cx, margin, W - margin),
                            np.clip(cy + offset, margin, W - margin),
                        ]
                    idx += 1
            while idx < self.n_obstacles:
                self.obstacle_positions[idx] = self._rng.uniform(
                    margin, W - margin, size=2
                )
                idx += 1
        else:
            raise ValueError(f"Unknown obstacle_mode: {self.obstacle_mode}")

    def _effective_obstacle_count(self) -> int:
        """Return the number of active obstacles based on difficulty."""
        return max(1, int(self.n_obstacles * (0.3 + 0.7 * self.difficulty)))

    # ------------------------------------------------------------------
    # Placement helper
    # ------------------------------------------------------------------

    def _place_entities(
        self,
        n: int,
        margin: float = 0.5,
        min_sep: float = 0.5,
        max_attempts: int = 1000,
    ) -> np.ndarray:
        """Randomly place *n* entities without overlap.

        Uses rejection sampling.  Falls back to random placement if
        ``max_attempts`` is exceeded (for very crowded scenarios).

        Args:
            n: Number of entities to place.
            margin: Minimum distance from workspace boundary.
            min_sep: Minimum pairwise separation.
            max_attempts: Max rejection-sampling iterations per entity.

        Returns:
            positions: ``(n, 2)`` array.
        """
        W = self.workspace_size
        positions = np.zeros((n, 2), dtype=np.float64)

        # Combine obstacle positions for collision checking during placement
        eff_n = self._effective_obstacle_count()
        existing = self.obstacle_positions[:eff_n]

        for i in range(n):
            placed = False
            for _ in range(max_attempts):
                candidate = self._rng.uniform(margin, W - margin, size=2)
                # Check against already-placed entities
                if i > 0:
                    dists = np.linalg.norm(positions[:i] - candidate, axis=1)
                    if np.any(dists < min_sep):
                        continue
                # Check against obstacles
                if eff_n > 0:
                    obs_dists = np.linalg.norm(existing - candidate, axis=1)
                    if np.any(obs_dists < (self.obstacle_radius + min_sep)):
                        continue
                positions[i] = candidate
                placed = True
                break
            if not placed:
                # Fallback: just place randomly
                positions[i] = self._rng.uniform(margin, W - margin, size=2)

        return positions
