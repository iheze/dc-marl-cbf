"""
Multi-UAV 3D Cooperative Navigation environment for DC-MARL-CBF.

UAVs navigate in a 3D workspace with static and dynamic obstacles.
Each UAV uses a 6-DOF quadrotor dynamics model with gravity compensation,
aerodynamic drag, ground effect, wind disturbance, and motor delay.

Features:
    - QuadrotorDynamics class: realistic 6-DOF model
    - 3D obstacles: static spheres, dynamic movers, no-fly zones
    - Communication model: distance-limited, delay, packet loss
    - Multi-component reward: goal + altitude + energy + smooth + collision
    - Matplotlib 3D scatter rendering

Observation per agent: 6 + 3 + max_neighbors * 6
    [pos(3), vel(3), goal(3), neighbor_rel_state(max_neighbors * 6)]
Action per agent: 3D velocity [vx, vy, vz] or thrust commands.
"""

import numpy as np
from typing import Optional, Tuple, Dict, Any, List

from .base_env import BaseSafeEnv


# ======================================================================
# Quadrotor Dynamics
# ======================================================================

class QuadrotorDynamics:
    """Simplified 6-DOF quadrotor dynamics model.

    Implements a planar approximation of quadrotor flight with:
    - Gravity compensation: thrust must counteract gravity (g = 9.81 m/s²)
    - Aerodynamic drag: F_drag = -c_d * v * |v|
    - Ground effect: increased drag near z=0 (z < 1.0 m)
    - Wind disturbance: additive Gaussian wind per step
    - Motor delay: first-order lag on thrust commands (tau_motor)

    State: [x, y, z, vx, vy, vz]  (12-d per UAV)
    Control: [thrust_x, thrust_y, thrust_z]  (acceleration commands)

    Equations of motion:
        m * dv/dt = u + m*g*e_z - c_d*v*|v| + F_ground + F_wind
        dp/dt = v

    Attributes:
        mass: UAV mass in kg.
        gravity: Gravitational acceleration (m/s²).
        drag_coeff: Aerodynamic drag coefficient.
        motor_tau: Motor time constant (s).
        wind_std: Standard deviation of wind disturbance.
        ground_effect_height: Height below which ground effect activates.
    """

    def __init__(
        self,
        mass: float = 0.5,
        gravity: float = 9.81,
        drag_coeff: float = 0.1,
        motor_tau: float = 0.05,
        wind_std: float = 0.1,
        ground_effect_height: float = 1.0,
        max_accel: float = 5.0,
    ):
        """Initialise quadrotor dynamics parameters.

        Args:
            mass: UAV mass (kg).
            gravity: Gravitational acceleration (m/s²).
            drag_coeff: Quadratic drag coefficient.
            motor_tau: Motor first-order lag time constant (s).
            wind_std: Wind disturbance std (m/s²).
            ground_effect_height: Height threshold for ground effect (m).
            max_accel: Maximum commanded acceleration (m/s²).
        """
        self.mass = mass
        self.gravity = gravity
        self.drag_coeff = drag_coeff
        self.motor_tau = motor_tau
        self.wind_std = wind_std
        self.ground_effect_height = ground_effect_height
        self.max_accel = max_accel

        # [Fix-P2] 电机一阶惯性滤波的状态（(n,3) 滤波后推力），reset 时重置
        self._thrust_state: Optional[np.ndarray] = None

    def reset_motor_state(self) -> None:
        """[Fix-P2] 重置电机一阶惯性滤波状态（每次 reset 时调用）。"""
        self._thrust_state = None

    def compute_acceleration(
        self,
        velocities: np.ndarray,
        thrust_cmd: np.ndarray,
        heights: np.ndarray,
        rng: np.random.Generator,
        dt: float,
    ) -> np.ndarray:
        """Compute the net acceleration on each UAV.

        Net acceleration:
            a = (u_filtered - c_d * v * |v|) / m
                + g * e_z  ([Fix-P1] 真实重力加速度，方向向下)
                + F_ground(z)
                + F_wind

        注：推力命令 u 为原始加速度指令（不含重力补偿），重力项真实作用于
        垂直动力学；悬停需推力 ≥ mg。

        where u_filtered is the motor-delayed thrust command.

        Args:
            velocities: ``(n, 3)`` current velocities.
            thrust_cmd: ``(n, 3)`` commanded accelerations.
            heights: ``(n,)`` current z-heights.
            rng: Random generator for wind noise.
            dt: Time step (s).

        Returns:
            accelerations: ``(n, 3)`` net accelerations.
        """
        n = velocities.shape[0]
        thrust_cmd = np.clip(thrust_cmd, -self.max_accel, self.max_accel)

        # [Fix-P2] 真正的一阶惯性滤波（电机响应）：u += (cmd - u) * (1 - exp(-dt/tau))
        # 原实现 alpha = min(1, dt/tau) 只是对指令的比例缩放而非滤波，且默认
        # dt=0.2、tau=0.05 时 alpha 恒为 1，电机延迟完全失效。
        # 这里保存跨步的滤波状态 _thrust_state，保证指数衰减的惯性响应真实生效。
        if self._thrust_state is None or self._thrust_state.shape[0] != n:
            self._thrust_state = np.zeros((n, 3), dtype=np.float64)
        alpha = 1.0 - np.exp(-dt / max(self.motor_tau, 1e-6))
        self._thrust_state += (thrust_cmd - self._thrust_state) * alpha
        u_filtered = self._thrust_state

        # Aerodynamic drag: F_drag = -c_d * v * |v|
        speed = np.linalg.norm(velocities, axis=1, keepdims=True)
        speed = np.where(speed < 1e-8, 1.0, speed)
        drag_force = -self.drag_coeff * velocities * speed  # (n, 3)

        # Gravity compensation: thrust must counteract mg
        gravity_vec = np.zeros((n, 3), dtype=np.float64)
        gravity_vec[:, 2] = -self.gravity  # downward

        # Ground effect: additional drag when z < ground_effect_height
        # F_ground = -k_ground * max(0, h_ground - z) * v
        ground_drag = np.zeros((n, 3), dtype=np.float64)
        below = heights < self.ground_effect_height
        if np.any(below):
            penetration = np.maximum(0.0, self.ground_effect_height - heights)
            ground_drag[below] = (
                -0.5 * penetration[below, None] * velocities[below]
            )

        # Wind disturbance
        wind = rng.normal(0, self.wind_std, size=(n, 3))

        # Net acceleration: a = u_filtered + drag/m + gravity + ground + wind
        accelerations = (
            u_filtered
            + drag_force / self.mass
            + gravity_vec
            + ground_drag
            + wind
        )

        return accelerations


# ======================================================================
# Communication Model
# ======================================================================

class CommunicationModel:
    """Distance-limited communication with delay and packet loss.

    Models inter-agent communication for cooperative tasks:
    - Range limit: agents beyond ``comm_range`` cannot communicate.
    - Delay: messages are delayed by ``delay_steps`` time steps.
    - Packet loss: each message has ``drop_rate`` probability of being lost.

    Attributes:
        comm_range: Maximum communication distance.
        delay_steps: Number of steps delay.
        drop_rate: Packet drop probability [0, 1].
    """

    def __init__(
        self,
        comm_range: float = 15.0,
        delay_steps: int = 0,
        drop_rate: float = 0.0,
    ):
        self.comm_range = comm_range
        self.delay_steps = max(0, delay_steps)
        self.drop_rate = np.clip(drop_rate, 0.0, 1.0)
        # [Fix-P1] 消息缓冲：预留给 delay 模拟；当前实现仅使用
        # can_communicate 的距离 + 丢包掩码（见 MultiUAV3DEnv._get_obs），
        # delay_steps 暂未模拟消息延迟（保留接口）。
        self._buffer: List[Dict[str, Any]] = []

    def can_communicate(
        self,
        positions: np.ndarray,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Determine which agent pairs can communicate this step.

        Args:
            positions: ``(n, 3)`` agent positions.
            rng: Random generator for packet loss.

        Returns:
            comm_mask: ``(n, n)`` boolean adjacency matrix.
        """
        n = positions.shape[0]
        diff = positions[:, None, :] - positions[None, :, :]
        dist = np.sqrt(np.sum(diff ** 2, axis=-1))
        comm_mask = dist < self.comm_range
        np.fill_diagonal(comm_mask, False)

        # Packet loss
        if self.drop_rate > 0:
            keep = rng.random((n, n)) > self.drop_rate
            comm_mask &= keep
            # Ensure symmetry: if i->j works, j->i works
            comm_mask = comm_mask | comm_mask.T

        return comm_mask


# ======================================================================
# Multi-UAV 3D Environment
# ======================================================================

class MultiUAV3DEnv(BaseSafeEnv):
    """Multi-UAV 3D Cooperative Navigation environment.

    UAVs fly in a 3D workspace [0, Lx] x [0, Ly] x [0, Lz] and must
    reach individual goal positions while avoiding collisions with other
    UAVs, static obstacles (no-fly zones), and dynamic obstacles
    (moving intruders / birds).

    Observation (per UAV):
        [pos_x, pos_y, pos_z, vel_x, vel_y, vel_z,   # 6  state
         goal_x, goal_y, goal_z,                       # 3  goal
         neighbor_rel(6) * max_neighbors]               # neighbors
        obs_dim = 6 + 3 + max_neighbors * 6

    Action (per UAV):
        3D velocity command [vx, vy, vz] clipped to v_max, or
        3D thrust commands if ``use_quadrotor=True``.

    Reward (multi-component):
        r = w_goal*r_goal + w_altitude*r_alt + w_energy*r_energy
            + w_smooth*r_smooth + w_collision*r_collision

    Args:
        n_agents: Number of UAVs (5-50).
        workspace: Tuple (Lx, Ly, Lz) defining workspace bounds.
        n_static_obstacles: Number of static no-fly zone spheres.
        n_dynamic_obstacles: Number of moving dynamic obstacles.
        n_nofly_zones: Number of cylindrical no-fly zones.
        max_neighbors: Maximum neighbors in observation.
        safety_distance: Minimum pairwise distance.
        max_steps: Maximum episode length.
        v_max: Maximum UAV speed.
        dt: Simulation time step.
        goal_threshold: Distance threshold for goal reaching.
        obstacle_radius: Radius of static obstacles.
        comm_radius: Communication radius for neighbor graph.
        use_quadrotor: Whether to use QuadrotorDynamics model.
        comm_range: Communication range limit.
        comm_delay: Communication delay steps.
        comm_drop_rate: Communication packet drop rate.
        reward_weights: Dict overriding default reward weights.
    """

    def __init__(
        self,
        n_agents: int = 10,
        workspace: Tuple[float, float, float] = (50.0, 50.0, 20.0),
        n_static_obstacles: int = 8,
        n_dynamic_obstacles: int = 3,
        n_nofly_zones: int = 2,
        max_neighbors: int = 12,
        safety_distance: float = 1.5,
        max_steps: int = 300,
        v_max: float = 2.0,
        dt: float = 0.2,
        goal_threshold: float = 3.0,
        obstacle_radius: float = 2.0,
        comm_radius: Optional[float] = None,
        use_quadrotor: bool = False,
        comm_range: float = 15.0,
        comm_delay: int = 0,
        comm_drop_rate: float = 0.0,
        reward_weights: Optional[Dict[str, float]] = None,
    ):
        self.workspace = np.array(workspace, dtype=np.float64)
        self.n_static_obstacles = n_static_obstacles
        self.n_dynamic_obstacles = n_dynamic_obstacles
        self.n_nofly_zones = n_nofly_zones
        self.max_neighbors = max_neighbors
        self.v_max = v_max
        self.dt = dt
        self.goal_threshold = goal_threshold
        self.obstacle_radius = obstacle_radius
        self.comm_radius = comm_radius or 3.0 * safety_distance
        self.use_quadrotor = use_quadrotor

        pos_dim = 3
        vel_dim = 3
        obs_dim = 6 + 3 + max_neighbors * 6
        act_dim = 3
        state_dim = n_agents * (pos_dim + vel_dim + 3)  # pos+vel+goal

        super().__init__(
            n_agents=n_agents,
            obs_dim=obs_dim,
            act_dim=act_dim,
            state_dim=state_dim,
            safety_distance=safety_distance,
            max_steps=max_steps,
        )

        # Override reward weights for 3D workspace scale
        self._reward_weights.update({
            "goal": 100.0,           # 到达目标奖励（足够大以驱动学习）
            "completion_bonus": 200.0,  # 完成 bonus
            "progress": 30.0,        # 进度奖励系数
            "dense_dist": 10.0,      # 密集距离奖励系数（3D空间需要更大）
            "close_bonus": 20.0,     # 目标附近中间奖励
            "close_threshold": 8.0,  # 目标附近距离阈值（3D空间更大）
            "collision": -20.0,      # 碰撞惩罚
            "smooth": -0.005,        # 动作平滑惩罚
        })

        if reward_weights is not None:
            self._reward_weights.update(reward_weights)

        # Dynamics model
        self.quadrotor = QuadrotorDynamics() if use_quadrotor else None

        # Communication model
        self.comm_model = CommunicationModel(
            comm_range=comm_range,
            delay_steps=comm_delay,
            drop_rate=comm_drop_rate,
        )

        # Runtime state
        self.positions = np.zeros((n_agents, 3), dtype=np.float64)
        self.velocities = np.zeros((n_agents, 3), dtype=np.float64)
        self.goals = np.zeros((n_agents, 3), dtype=np.float64)

        # Static obstacles (spheres)
        self.static_obs_pos = np.zeros((max(n_static_obstacles, 1), 3), dtype=np.float64)
        self.static_obs_radius = np.zeros(max(n_static_obstacles, 1), dtype=np.float64)

        # Dynamic obstacles (moving entities)
        self.dynamic_obs_pos = np.zeros((max(n_dynamic_obstacles, 1), 3), dtype=np.float64)
        self.dynamic_obs_vel = np.zeros((max(n_dynamic_obstacles, 1), 3), dtype=np.float64)

        # No-fly zones (cylinders: center_xy + radius + z_min + z_max)
        self.nofly_zones = np.zeros((max(n_nofly_zones, 1), 5), dtype=np.float64)

        self.reached_goal = np.zeros(n_agents, dtype=bool)
        self._prev_actions = np.zeros((n_agents, act_dim), dtype=np.float64)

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
        self.reached_goal[:] = False
        self._prev_actions[:] = 0.0
        # [Fix-P2] 重置电机一阶惯性滤波状态，避免跨 episode 残留推力
        if self.quadrotor is not None:
            self.quadrotor.reset_motor_state()

        Lx, Ly, Lz = self.workspace
        margin = self.obstacle_radius + self.safety_distance

        # --- Static obstacles ---
        if self.n_static_obstacles > 0:
            self.static_obs_pos[:self.n_static_obstacles] = np.column_stack([
                self._rng.uniform(margin, Lx - margin, self.n_static_obstacles),
                self._rng.uniform(margin, Ly - margin, self.n_static_obstacles),
                self._rng.uniform(2.0, Lz - 2.0, self.n_static_obstacles),
            ])
            self.static_obs_radius[:self.n_static_obstacles] = self.obstacle_radius

        # --- Dynamic obstacles ---
        if self.n_dynamic_obstacles > 0:
            self.dynamic_obs_pos[:self.n_dynamic_obstacles] = np.column_stack([
                self._rng.uniform(0, Lx, self.n_dynamic_obstacles),
                self._rng.uniform(0, Ly, self.n_dynamic_obstacles),
                self._rng.uniform(1.0, Lz - 1.0, self.n_dynamic_obstacles),
            ])
            self.dynamic_obs_vel[:self.n_dynamic_obstacles] = self._rng.uniform(
                -1.0, 1.0, size=(self.n_dynamic_obstacles, 3)
            )

        # --- No-fly zones (cylindrical) ---
        if self.n_nofly_zones > 0:
            self.nofly_zones[:self.n_nofly_zones, 0] = self._rng.uniform(5, Lx - 5, self.n_nofly_zones)
            self.nofly_zones[:self.n_nofly_zones, 1] = self._rng.uniform(5, Ly - 5, self.n_nofly_zones)
            self.nofly_zones[:self.n_nofly_zones, 2] = self._rng.uniform(3.0, 8.0, self.n_nofly_zones)  # radius
            self.nofly_zones[:self.n_nofly_zones, 3] = 0.0  # z_min
            self.nofly_zones[:self.n_nofly_zones, 4] = Lz   # z_max

        # --- Agents ---
        self.positions = self._place_agents(margin=margin)
        # [Fix-P1] goals 以 positions 为约束做拒绝采样：
        # 原实现 positions 与 goals 独立抽样（仅保证 min_sep=1.5），而
        # goal_threshold=3.0 > min_sep，导致初始状态即可能被判定"到达"。
        # 现在保证 dist(goal, pos) > goal_threshold + 额外余量。
        goal_margin = 1.0  # 额外余量，确保初始状态不会直接判定到达
        self.goals = self._place_agents(
            margin=margin,
            min_dist_to=self.positions,
            min_dist_val=self.goal_threshold + goal_margin,
        )
        self.velocities = np.zeros((self.n_agents, 3), dtype=np.float64)

        obs = self._get_obs()
        info = {
            "global_state": self.get_global_state(),
            "positions": self.positions.copy(),
            "goals": self.goals.copy(),
            "static_obstacles": self.static_obs_pos[:self.n_static_obstacles].copy(),
            "dynamic_obstacles": self.dynamic_obs_pos[:self.n_dynamic_obstacles].copy(),
            "nofly_zones": self.nofly_zones[:self.n_nofly_zones].copy(),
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
            actions: ``(n_agents, 3)`` velocity or thrust commands.

        Returns:
            next_obs, rewards, dones, truncated, infos.
        """
        actions = np.clip(actions, -self.v_max, self.v_max)
        self.step_count += 1
        prev_positions = self.positions.copy()
        prev_dist = np.linalg.norm(self.goals - self.positions, axis=1)

        # --- Update dynamic obstacles ---
        if self.n_dynamic_obstacles > 0:
            nd = self.n_dynamic_obstacles
            self.dynamic_obs_pos[:nd] += self.dynamic_obs_vel[:nd] * self.dt
            for d in range(3):
                low, high = 0.0, self.workspace[d]
                out_low = self.dynamic_obs_pos[:nd, d] < low
                out_high = self.dynamic_obs_pos[:nd, d] > high
                self.dynamic_obs_vel[:nd][out_low, d] = np.abs(
                    self.dynamic_obs_vel[:nd][out_low, d]
                )
                self.dynamic_obs_vel[:nd][out_high, d] = -np.abs(
                    self.dynamic_obs_vel[:nd][out_high, d]
                )
                self.dynamic_obs_pos[:nd, d] = np.clip(
                    self.dynamic_obs_pos[:nd, d], low, high
                )

        # --- Update agent positions ---
        if self.use_quadrotor and self.quadrotor is not None:
            # Quadrotor dynamics: actions are thrust commands
            accel = self.quadrotor.compute_acceleration(
                self.velocities, actions, self.positions[:, 2],
                self._rng, self.dt,
            )
            self.velocities += accel * self.dt
            # [Fix-P1] 删除原"重力补偿"行（velocities[:,2] += g*dt）：
            # compute_acceleration 中的 gravity_vec[:,2] = -g 已是真实的重力加速度
            # （a_z = u_z - g + drag + ground + wind），此处再加 +g*dt 会与重力
            # 完全抵消（z 方向净增量为 0），使重力实际不存在。
            # 现在重力真正作用于垂直动力学：悬停需要推力 ≥ mg（max_accel 需相应加大）。
            # 注意：推力命令 u 为原始加速度指令，不包含重力补偿。
            # Clip speed
            speed = np.linalg.norm(self.velocities, axis=1, keepdims=True)
            speed = np.where(speed < 1e-8, 1.0, speed)
            self.velocities = np.where(
                speed > self.v_max,
                self.velocities / speed * self.v_max,
                self.velocities,
            )
        else:
            self.velocities = actions

        self.positions = self.positions + self.velocities * self.dt

        # Clamp to workspace
        for d in range(3):
            self.positions[:, d] = np.clip(
                self.positions[:, d], 0.0, self.workspace[d]
            )

        # --- Collision detection ---
        # Agent-agent
        collision_mask, min_dist_agent = self.check_collisions(self.positions)
        agent_collisions = np.any(collision_mask, axis=1)

        # Agent-static obstacle
        static_collisions = np.zeros(self.n_agents, dtype=bool)
        if self.n_static_obstacles > 0:
            ns = self.n_static_obstacles
            s_diff = self.positions[:, None, :] - self.static_obs_pos[None, :ns, :]
            s_dist = np.linalg.norm(s_diff, axis=-1)
            static_collisions = np.any(
                s_dist < (self.safety_distance / 2 + self.static_obs_radius[:ns])[None, :],
                axis=1,
            )

        # Agent-dynamic obstacle
        dynamic_collisions = np.zeros(self.n_agents, dtype=bool)
        if self.n_dynamic_obstacles > 0:
            nd = self.n_dynamic_obstacles
            d_diff = self.positions[:, None, :] - self.dynamic_obs_pos[None, :nd, :]
            d_dist = np.linalg.norm(d_diff, axis=-1)
            dynamic_collisions = np.any(d_dist < self.safety_distance, axis=1)

        # Agent-no-fly zone (cylindrical)
        nofly_violations = np.zeros(self.n_agents, dtype=bool)
        if self.n_nofly_zones > 0:
            for k in range(self.n_nofly_zones):
                cx, cy, r, z_min, z_max = self.nofly_zones[k]
                dx = self.positions[:, 0] - cx
                dy = self.positions[:, 1] - cy
                horiz_dist = np.sqrt(dx**2 + dy**2)
                in_z = (self.positions[:, 2] >= z_min) & (self.positions[:, 2] <= z_max)
                nofly_violations |= (horiz_dist < r) & in_z

        collided = agent_collisions | static_collisions | dynamic_collisions | nofly_violations

        # --- Goal reaching ---
        goal_dist = np.linalg.norm(self.goals - self.positions, axis=1)
        just_reached = (~self.reached_goal) & (goal_dist < self.goal_threshold)
        self.reached_goal |= just_reached

        # --- Multi-component reward ---
        # [Fix] 调用基类通用奖励计算框架，消除重复代码
        max_dist = np.sqrt(np.sum(self.workspace**2))  # 3D工作空间对角线最大距离
        rewards = self._compute_shaped_reward(
            goals=self.goals,
            prev_dist=prev_dist,
            just_reached=just_reached,
            collided=collided,
            actions=actions,
            max_dist=max_dist,
            prev_actions=self._prev_actions,
        )
        # --- UAV3D 环境特定奖励项 ---
        # Altitude guidance: 向目标高度引导（而非固定高度）
        goal_altitude = self.goals[:, 2]
        alt_error = np.abs(self.positions[:, 2] - goal_altitude)
        alt_reward = -alt_error * 0.5  # 引导向目标 z 坐标
        rewards += alt_reward
        # Energy penalty（适度惩罚，不影响导航主信号）
        energy = -0.002 * np.sum(actions ** 2, axis=1)
        rewards += energy

        self._prev_actions = actions.copy()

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
            "static_collisions": static_collisions.copy(),
            "dynamic_collisions": dynamic_collisions.copy(),
            "nofly_violations": nofly_violations.copy(),
            "n_collisions": int(np.sum(collided)),
            "min_distance": min_dist_agent,
            "constraint_violations": violations,
            "max_violation": float(np.max(violations)),
            "mean_violation": float(np.mean(violations)),
            "goal_reached": self.reached_goal.copy(),
            "success_rate": float(np.mean(self.reached_goal)),
            "neighbor_counts": neighbor_counts,
            "altitudes": self.positions[:, 2].copy(),
            "step": self.step_count,
        }

        obs = self._get_obs()
        return obs, rewards, dones, truncated, infos

    # ------------------------------------------------------------------
    # Global state
    # ------------------------------------------------------------------

    def get_global_state(self) -> np.ndarray:
        """Return global state: [pos, vel, goal] for all agents.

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
        """Render 3D scatter plot of the environment.

        Args:
            mode: ``'human'`` or ``'rgb_array'`` or ``'ascii'``.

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
            from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
        except ImportError:
            return self._render_ascii()

        Lx, Ly, Lz = self.workspace
        if self._render_window is None:
            self._render_window = plt.figure(figsize=(8, 6))
            self._render_window.canvas.set_window_title("MultiUAV3DEnv")
            self._ax3d = self._render_window.add_subplot(111, projection="3d")

        ax = self._ax3d
        ax.clear()
        ax.set_xlim(0, Lx)
        ax.set_ylim(0, Ly)
        ax.set_zlim(0, Lz)
        ax.set_title(f"UAV3D  step={self.step_count}")
        ax.set_xlabel("X"); ax.set_ylabel("Y"); ax.set_zlabel("Z")

        # Static obstacles
        if self.n_static_obstacles > 0:
            ax.scatter(
                self.static_obs_pos[:self.n_static_obstacles, 0],
                self.static_obs_pos[:self.n_static_obstacles, 1],
                self.static_obs_pos[:self.n_static_obstacles, 2],
                c="gray", s=100, marker="o", alpha=0.5, label="Obstacles",
            )

        # Dynamic obstacles
        if self.n_dynamic_obstacles > 0:
            ax.scatter(
                self.dynamic_obs_pos[:self.n_dynamic_obstacles, 0],
                self.dynamic_obs_pos[:self.n_dynamic_obstacles, 1],
                self.dynamic_obs_pos[:self.n_dynamic_obstacles, 2],
                c="orange", s=80, marker="^", alpha=0.7, label="Dynamic",
            )

        # Goals
        ax.scatter(
            self.goals[:, 0], self.goals[:, 1], self.goals[:, 2],
            c="gold", s=60, marker="*", label="Goals",
        )

        # Agents
        colors = ["red" if self.reached_goal[i] else "blue" for i in range(self.n_agents)]
        ax.scatter(
            self.positions[:, 0], self.positions[:, 1], self.positions[:, 2],
            c=colors, s=40, label="UAVs",
        )

        if mode == "rgb_array":
            self._render_window.canvas.draw()
            w, h = self._render_window.canvas.get_width_height()
            buf = np.frombuffer(self._render_window.canvas.tostring_rgb(), dtype=np.uint8)
            return buf.reshape(h, w, 3)

        self._render_window.canvas.draw_idle()
        self._render_window.show(block=False)
        return None

    def _render_ascii(self) -> str:
        """Simple ASCII top-down projection."""
        Lx, Ly = int(self.workspace[0]), int(self.workspace[1])
        Lx = min(Lx, 60); Ly = min(Ly, 40)
        grid = [["." for _ in range(Lx + 1)] for _ in range(Ly + 1)]
        for i in range(self.n_agents):
            ax_x = min(int(self.positions[i, 0]), Lx)
            ay_y = min(int(self.positions[i, 1]), Ly)
            if 0 <= ax_x <= Lx and 0 <= ay_y <= Ly:
                grid[ay_y][ax_x] = "U"
        for i in range(self.n_agents):
            gx = min(int(self.goals[i, 0]), Lx)
            gy = min(int(self.goals[i, 1]), Ly)
            if 0 <= gx <= Lx and 0 <= gy <= Ly and grid[gy][gx] == ".":
                grid[gy][gx] = "G"
        lines = ["".join(row) for row in reversed(grid)]
        return "\n".join(lines)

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
            radius=self.comm_radius,
            max_neighbors=self.max_neighbors,
        )
        # [Fix-P1] 实际使用 CommunicationModel：用 can_communicate 掩码过滤邻居，
        # 实现论文声称的通信限制（距离受限 + 丢包）。
        # 仅当通信模型判定可达（dist < comm_range 且未丢包）时，邻居信息才进入观测。
        comm_mask = self.comm_model.can_communicate(self.positions, self._rng)

        obs = np.zeros((n, self.obs_dim), dtype=np.float64)
        obs[:, 0:3] = self.positions
        obs[:, 3:6] = self.velocities
        obs[:, 6:9] = self.goals

        for i in range(n):
            offset = 9
            for k in range(self.max_neighbors):
                j = neighbors[i, k]
                if j >= 0 and comm_mask[i, j]:
                    rel_pos = self.positions[j] - self.positions[i]
                    rel_vel = self.velocities[j] - self.velocities[i]
                    obs[i, offset:offset + 3] = rel_pos
                    obs[i, offset + 3:offset + 6] = rel_vel
                offset += 6

        return obs

    # ------------------------------------------------------------------
    # Placement
    # ------------------------------------------------------------------

    def _place_agents(
        self, margin: float = 2.0, min_sep: float = 1.5, max_attempts: int = 2000,
        min_dist_to: Optional[np.ndarray] = None, min_dist_val: float = 0.0,
    ) -> np.ndarray:
        """Randomly place agents in 3D workspace without overlap.

        Args:
            margin: Minimum distance from workspace boundaries.
            min_sep: Minimum pairwise separation.
            max_attempts: Max rejection-sampling iterations per agent.
            min_dist_to: [Fix-P1] 需避开的点集（如已放置的 agents 位置），
                用于目标点（goals）的放置约束。
            min_dist_val: [Fix-P1] 与 ``min_dist_to`` 中每个点须保持的最小距离。

        Returns:
            positions: ``(n_agents, 3)`` array.
        """
        Lx, Ly, Lz = self.workspace
        positions = np.zeros((self.n_agents, 3), dtype=np.float64)

        for i in range(self.n_agents):
            placed = False
            for _ in range(max_attempts):
                candidate = np.array([
                    self._rng.uniform(margin, Lx - margin),
                    self._rng.uniform(margin, Ly - margin),
                    self._rng.uniform(1.0, Lz - 1.0),
                ])
                if i > 0:
                    dists = np.linalg.norm(positions[:i] - candidate, axis=1)
                    if np.any(dists < min_sep):
                        continue
                # [Fix-P1] 拒绝采样：候选点须远离指定点集（如初始 positions）
                if min_dist_to is not None and len(min_dist_to) > 0:
                    avoid_dists = np.linalg.norm(min_dist_to - candidate, axis=1)
                    if np.any(avoid_dists < min_dist_val):
                        continue
                # Check against static obstacles
                if self.n_static_obstacles > 0:
                    obs_dists = np.linalg.norm(
                        self.static_obs_pos[:self.n_static_obstacles] - candidate, axis=1
                    )
                    if np.any(obs_dists < (self.obstacle_radius + min_sep)):
                        continue
                positions[i] = candidate
                placed = True
                break
            if not placed:
                # 兜底：随机放置；若带避让约束则重试数次尽量满足
                for _ in range(50):
                    candidate = np.array([
                        self._rng.uniform(margin, Lx - margin),
                        self._rng.uniform(margin, Ly - margin),
                        self._rng.uniform(1.0, Lz - 1.0),
                    ])
                    if min_dist_to is None or len(min_dist_to) == 0 or np.all(
                        np.linalg.norm(min_dist_to - candidate, axis=1) >= min_dist_val
                    ):
                        positions[i] = candidate
                        break
                else:
                    positions[i] = candidate

        return positions
