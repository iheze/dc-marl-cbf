"""
Simplified Safe Multi-Agent MuJoCo-style environment for DC-MARL-CBF.

No MuJoCo engine required — uses simplified 2D/3D dynamics that approximate
the behaviour of standard MuJoCo environments.  Multiple agents must
cooperatively navigate toward goals while maintaining pairwise safety
distances.

Features:
    - SimulatedContactDynamics: spring-damper contact, Coulomb friction
    - Multiple morphologies: halfcheetah_2, ant_4, walker_2, swimmer_3
    - Safety constraints: pairwise distance, joint limits, velocity, contact force
    - Cooperative rewards: synchronisation, formation, velocity matching

Observation per agent: 27-dim (matches MuJoCo Ant-v4).
Action per agent:      8-dim  (joint torques, matches MuJoCo Ant-v4).
"""

import numpy as np
from typing import Optional, Tuple, Dict, Any, List

from .base_env import BaseSafeEnv


# ======================================================================
# Simulated Contact Dynamics
# ======================================================================

class SimulatedContactDynamics:
    """Spring-damper contact dynamics with Coulomb friction.

    Approximates rigid-body contact using a compliant (spring-damper) model:
        F_contact = -k * penetration - c * v_normal
        F_friction = -mu * |F_contact| * sign(v_tangent)

    where:
        k = contact stiffness (N/m)
        c = contact damping (Ns/m)
        mu = Coulomb friction coefficient
        penetration = overlap depth between bodies
        v_normal = relative velocity along contact normal
        v_tangent = relative velocity along contact tangent

    Attributes:
        stiffness: Contact spring stiffness.
        damping: Contact damping coefficient.
        friction: Coulomb friction coefficient.
    """

    def __init__(
        self,
        stiffness: float = 1000.0,
        damping: float = 50.0,
        friction: float = 0.5,
    ):
        """Initialise contact dynamics parameters.

        Args:
            stiffness: Spring stiffness k (N/m).
            damping: Damping coefficient c (Ns/m).
            friction: Coulomb friction coefficient mu.
        """
        self.stiffness = stiffness
        self.damping = damping
        self.friction = friction

    def compute_contact_force(
        self,
        pos_i: np.ndarray,
        pos_j: np.ndarray,
        vel_i: np.ndarray,
        vel_j: np.ndarray,
        body_radius: float = 0.3,
    ) -> Tuple[np.ndarray, float]:
        """Compute contact force between two bodies.

        Args:
            pos_i: ``(pos_dim,)`` position of body i.
            pos_j: ``(pos_dim,)`` position of body j.
            vel_i: ``(pos_dim,)`` velocity of body i.
            vel_j: ``(pos_dim,)`` velocity of body j.
            body_radius: Radius of each body (for contact detection).

        Returns:
            force: ``(pos_dim,)`` contact force on body i.
            penetration: Scalar overlap depth (0 if no contact).
        """
        diff = pos_i - pos_j
        dist = np.linalg.norm(diff)
        min_dist = 2.0 * body_radius

        if dist >= min_dist or dist < 1e-8:
            return np.zeros_like(pos_i), 0.0

        # Contact normal (from j to i)
        normal = diff / dist
        penetration = min_dist - dist

        # Relative velocity
        rel_vel = vel_i - vel_j
        v_normal = np.dot(rel_vel, normal)
        v_tangent = rel_vel - v_normal * normal

        # Spring-damper contact force (along normal)
        # F_n = k * penetration - c * v_normal
        f_normal = (self.stiffness * penetration - self.damping * v_normal) * normal

        # Coulomb friction (along tangent)
        tangent_speed = np.linalg.norm(v_tangent)
        if tangent_speed > 1e-8:
            friction_force = (
                -self.friction * abs(self.stiffness * penetration)
                * v_tangent / tangent_speed
            )
        else:
            friction_force = np.zeros_like(pos_i)

        total_force = f_normal + friction_force
        return total_force, penetration


# ======================================================================
# Morphology Configurations
# ======================================================================

MORPHOLOGY_CONFIGS: Dict[str, Dict[str, Any]] = {
    "halfcheetah_2": {
        "n_legs": 2,
        "n_joints": 8,
        "joint_range": 1.5,
        "body_radius": 0.4,
        "forward_weight": 0.5,
        "lateral_weight": 0.1,
        "turn_weight": 0.05,
        "description": "Planar half-cheetah with 2 leg pairs",
    },
    "ant_4": {
        "n_legs": 4,
        "n_joints": 8,
        "joint_range": 1.2,
        "body_radius": 0.35,
        "forward_weight": 0.3,
        "lateral_weight": 0.1,
        "turn_weight": 0.05,
        "description": "Classic ant with 4 legs (8 actuators)",
    },
    "walker_2": {
        "n_legs": 2,
        "n_joints": 6,
        "joint_range": 1.0,
        "body_radius": 0.3,
        "forward_weight": 0.6,
        "lateral_weight": 0.05,
        "turn_weight": 0.02,
        "description": "Bipedal walker with 2 legs",
    },
    "swimmer_3": {
        "n_legs": 3,
        "n_joints": 6,
        "joint_range": 2.0,
        "body_radius": 0.25,
        "forward_weight": 0.4,
        "lateral_weight": 0.15,
        "turn_weight": 0.08,
        "description": "3-segment swimmer in viscous medium",
    },
}


# ======================================================================
# Safe Multi-Agent Locomotion Environment
# ======================================================================

class SafeMultiAgentAntEnv(BaseSafeEnv):
    """Simplified safe multi-agent locomotion environment.

    Supports multiple agent morphologies (halfcheetah, ant, walker, swimmer).
    Each agent has simplified planar dynamics with joint-level control.
    Agents must cooperatively navigate toward goals while maintaining
    pairwise safety distances.

    Observation layout (27-d per agent):
        [0:2]   torso (x, y) position
        [2:3]   torso heading (theta)
        [3:4]   torso height (z, simplified)
        [4:7]   torso linear/angular velocity (vx, vy, omega)
        [7:15]  8 joint angles
        [15:23] 8 joint angular velocities
        [23:25] goal relative position (dx, dy)
        [25:27] contact flags (left/right foot contact proxy)

    Action (8-d per agent):
        Joint torques clipped to [-1, 1].

    Safety constraints:
        - Pairwise distance >= safety_distance
        - Joint angles within [-joint_range, joint_range]
        - Velocity magnitude <= v_max
        - Contact force <= f_max

    Cooperative rewards:
        - Forward progress toward goal
        - Synchronisation: reward for matching gait patterns
        - Formation: reward for maintaining desired formation shape
        - Velocity matching: reward for matching neighbour velocities

    Args:
        n_agents: Number of cooperating agents (default 4).
        morphology: Agent body type (see ``MORPHOLOGY_CONFIGS``).
        workspace_size: Side length of the square arena.
        safety_distance: Minimum pairwise distance.
        max_steps: Maximum episode length.
        dt: Simulation time step.
        goal_radius: Radius within which the goal is considered reached.
        contact_stiffness: Contact spring stiffness.
        contact_damping: Contact damping coefficient.
        contact_friction: Coulomb friction coefficient.
        cooperative_mode: ``'none'``, ``'sync'``, ``'formation'``, ``'vel_match'``.
        formation_center: Desired formation centre (for formation mode).
        formation_radius: Desired formation radius (for formation mode).
        reward_weights: Dict overriding default reward component weights.
    """

    # Observation / action dimensionalities matching MuJoCo Ant-v4
    OBS_DIM = 27
    ACT_DIM = 8
    N_JOINTS = 8

    def __init__(
        self,
        n_agents: int = 4,
        morphology: str = "ant_4",
        workspace_size: float = 20.0,
        safety_distance: float = 1.5,
        max_steps: int = 500,
        dt: float = 0.05,
        goal_radius: float = 1.0,
        contact_stiffness: float = 1000.0,
        contact_damping: float = 50.0,
        contact_friction: float = 0.5,
        cooperative_mode: str = "none",
        formation_center: Optional[Tuple[float, float]] = None,
        formation_radius: float = 3.0,
        reward_weights: Optional[Dict[str, float]] = None,
    ):
        state_dim = n_agents * (2 + 1 + 1 + 3 + self.N_JOINTS + self.N_JOINTS + 2 + 2)

        super().__init__(
            n_agents=n_agents,
            obs_dim=self.OBS_DIM,
            act_dim=self.ACT_DIM,
            state_dim=state_dim,
            safety_distance=safety_distance,
            max_steps=max_steps,
        )

        # Morphology config
        if morphology not in MORPHOLOGY_CONFIGS:
            raise ValueError(
                f"Unknown morphology: {morphology}. "
                f"Available: {list(MORPHOLOGY_CONFIGS.keys())}"
            )
        self.morphology = morphology
        self.morph_cfg = MORPHOLOGY_CONFIGS[morphology]
        self.n_joints = min(self.morph_cfg["n_joints"], self.N_JOINTS)
        self.joint_range = self.morph_cfg["joint_range"]
        self.body_radius = self.morph_cfg["body_radius"]

        self.workspace_size = workspace_size
        # [Fix-P3] 对称 workspace 标记：位置范围 [-W, W]（非 grid2d/warehouse 的 [0, W]）。
        # 供 CBS 网格离散化识别坐标原点，避免负坐标目标被裁剪到网格角点。
        self.position_origin = -self.workspace_size
        self.dt = dt
        self.goal_radius = goal_radius
        self.cooperative_mode = cooperative_mode
        self.formation_center = formation_center
        self.formation_radius = formation_radius
        # [Fix-P3] 记录用户是否显式指定 formation_center（显式指定则保持固定）
        self._formation_center_fixed = formation_center is not None

        if reward_weights is not None:
            self._reward_weights.update(reward_weights)

        # Contact dynamics
        self.contact_dynamics = SimulatedContactDynamics(
            stiffness=contact_stiffness,
            damping=contact_damping,
            friction=contact_friction,
        )

        # Runtime state arrays
        self.positions = np.zeros((n_agents, 2), dtype=np.float64)
        self.headings = np.zeros(n_agents, dtype=np.float64)
        self.heights = np.ones(n_agents, dtype=np.float64) * 0.5
        self.torso_vel = np.zeros((n_agents, 3), dtype=np.float64)  # vx, vy, omega
        self.joint_angles = np.zeros((n_agents, self.N_JOINTS), dtype=np.float64)
        self.joint_vels = np.zeros((n_agents, self.N_JOINTS), dtype=np.float64)
        self.contact = np.zeros((n_agents, 2), dtype=np.float64)
        self.goals = np.zeros((n_agents, 2), dtype=np.float64)
        # [Fix-P2] 删除死代码 self._prev_actions（从未被读取）
        self.contact_forces = np.zeros(n_agents, dtype=np.float64)

        # Rendering
        self._render_window = None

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
            obs: ``(n_agents, 27)`` initial observations.
            info: Auxiliary dictionary.
        """
        self._seed(seed)
        self._reset_episode_stats()
        self.step_count = 0

        W = self.workspace_size
        # Scatter agents near the origin region
        self.positions = self._rng.uniform(-2.0, 2.0, size=(self.n_agents, 2))
        self.headings = self._rng.uniform(-np.pi, np.pi, size=self.n_agents)
        self.heights[:] = 0.5
        self.torso_vel[:] = 0.0
        self.joint_angles[:] = 0.0
        self.joint_vels[:] = 0.0
        self.contact[:] = 0.0
        self.contact_forces[:] = 0.0

        # Shared goal far from start
        goal_dir = self._rng.uniform(0, 2 * np.pi)
        goal_dist = W * 0.4
        goal_center = np.array([goal_dist * np.cos(goal_dir),
                                goal_dist * np.sin(goal_dir)])
        self.goals = goal_center[None, :] + self._rng.normal(
            0, 0.5, size=(self.n_agents, 2)
        )

        # [Fix-P3] 每次 reset 根据当前 goals 重新计算 formation 中心
        # 原实现仅首次 reset 设置一次（formation_center is None 时），后续
        # reset 中 goals 变化后中心不再更新；现改为每次 reset 重算（用户
        # 显式指定的 formation_center 除外，保持固定）。
        if self.cooperative_mode == "formation" and not self._formation_center_fixed:
            self.formation_center = tuple(np.mean(self.goals, axis=0).tolist())

        obs = self._get_obs()
        info = {
            "global_state": self.get_global_state(),
            "positions": self.positions.copy(),
            "goals": self.goals.copy(),
            "morphology": self.morphology,
            "cooperative_mode": self.cooperative_mode,
        }
        return obs, info

    # ------------------------------------------------------------------
    # Step
    # ------------------------------------------------------------------

    def step(
        self, actions: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, bool, Dict[str, Any]]:
        """Execute joint actions and advance one step.

        Applies simplified locomotion dynamics, contact forces, joint
        limits, and computes cooperative rewards.

        Args:
            actions: ``(n_agents, 8)`` joint torques in [-1, 1].

        Returns:
            next_obs, rewards, dones, truncated, infos.
        """
        actions = np.clip(actions, -1.0, 1.0)
        self.step_count += 1

        prev_positions = self.positions.copy()

        # --- Simplified dynamics ---
        # Joint velocities evolve with torques + damping
        # dv/dt = (tau - c*v) / I  (simplified as: dv += (tau - c*v) * dt)
        damping = 0.2
        self.joint_vels += (actions - damping * self.joint_vels) * self.dt
        self.joint_angles += self.joint_vels * self.dt
        # Clip joint angles to morphology-specific range
        self.joint_angles = np.clip(self.joint_angles, -self.joint_range, self.joint_range)

        # Joint torque limit violation penalty
        joint_violations = np.sum(
            np.abs(self.joint_angles) > self.joint_range * 0.95, axis=1
        ).astype(np.float64)

        # Forward speed from gait pattern
        # Leg pairs: [0,1] front-left, [2,3] front-right,
        #            [4,5] back-left,  [6,7] back-right
        fw = self.morph_cfg["forward_weight"]
        lw = self.morph_cfg["lateral_weight"]
        tw = self.morph_cfg["turn_weight"]

        front_leg_vel = self.joint_vels[:, 0] + self.joint_vels[:, 2]
        back_leg_vel = self.joint_vels[:, 4] + self.joint_vels[:, 6]

        forward_speed = fw * (front_leg_vel + 0.5 * back_leg_vel)
        lateral_speed = lw * (
            (self.joint_vels[:, 0] - self.joint_vels[:, 2])
            + (self.joint_vels[:, 4] - self.joint_vels[:, 6])
        )
        turn_rate = tw * (front_leg_vel - back_leg_vel)

        # Update heading
        self.headings += turn_rate * self.dt

        # Update position in world frame
        cos_h = np.cos(self.headings)
        sin_h = np.sin(self.headings)
        self.positions[:, 0] += (forward_speed * cos_h - lateral_speed * sin_h) * self.dt
        self.positions[:, 1] += (forward_speed * sin_h + lateral_speed * cos_h) * self.dt

        # Update torso velocity state
        self.torso_vel[:, 0] = forward_speed
        self.torso_vel[:, 1] = lateral_speed
        self.torso_vel[:, 2] = turn_rate

        # Height oscillates slightly (simplified)
        self.heights = 0.5 + 0.05 * np.sin(self.joint_angles[:, 0])

        # Contact proxy (non-zero when leg angle is extreme)
        self.contact[:, 0] = (np.abs(self.joint_angles[:, 0]) > 0.8).astype(np.float64)
        self.contact[:, 1] = (np.abs(self.joint_angles[:, 4]) > 0.8).astype(np.float64)

        # --- Contact forces between agents ---
        self.contact_forces[:] = 0.0
        if self.n_agents > 1:
            for i in range(self.n_agents):
                for j in range(i + 1, self.n_agents):
                    force, pen = self.contact_dynamics.compute_contact_force(
                        self.positions[i], self.positions[j],
                        self.torso_vel[i, :2], self.torso_vel[j, :2],
                        body_radius=self.body_radius,
                    )
                    if pen > 0:
                        # [Fix-P3] 简化接触响应：以微小位置扰动近似接触力效果。
                        # 注：弹簧-阻尼接触力可达数百 N，直接按 F/m 积分会破坏
                        # 简化的运动学模型（数值不稳定），故取 0.001 缩放因子仅作
                        # 微小位置修正——这是对真实接触动力学的显式简化近似。
                        self.positions[i] += force * self.dt * 0.001
                        self.positions[j] -= force * self.dt * 0.001
                        self.contact_forces[i] += np.linalg.norm(force)
                        self.contact_forces[j] += np.linalg.norm(force)

        # Clamp to workspace (soft boundary)
        W = self.workspace_size
        self.positions = np.clip(self.positions, -W, W)

        # --- Collisions ---
        collision_mask, min_dist = self.check_collisions(self.positions)
        collided = np.any(collision_mask, axis=1)

        # --- Rewards ---
        # 1. Forward progress toward goal
        goal_vec = self.goals - self.positions
        goal_dist = np.linalg.norm(goal_vec, axis=1)
        prev_goal_dist = np.linalg.norm(self.goals - prev_positions, axis=1)
        progress_reward = (prev_goal_dist - goal_dist) * 5.0

        # 2. Goal reached bonus
        goal_reached = goal_dist < self.goal_radius
        goal_bonus = 20.0 * goal_reached.astype(np.float64)

        # 3. Collision penalty
        collision_penalty = -10.0 * collided.astype(np.float64)

        # 4. Energy penalty (discourage large actions)
        energy_penalty = -0.01 * np.sum(actions ** 2, axis=1)

        # 5. Survival bonus
        survival = 0.5

        # 6. Contact force penalty
        contact_penalty = -0.001 * self.contact_forces

        # 7. Joint violation penalty
        joint_penalty = -1.0 * joint_violations

        # 8. Cooperative rewards
        coop_reward = np.zeros(self.n_agents, dtype=np.float64)
        if self.cooperative_mode == "sync":
            coop_reward = self._sync_reward()
        elif self.cooperative_mode == "formation":
            coop_reward = self._formation_reward()
        elif self.cooperative_mode == "vel_match":
            coop_reward = self._velocity_matching_reward()

        rewards = (
            progress_reward + goal_bonus + collision_penalty
            + energy_penalty + survival + contact_penalty
            + joint_penalty + coop_reward
        )

        dones = goal_reached
        truncated = self.step_count >= self.max_steps

        # --- Info ---
        violations = self.compute_constraint_violation(self.positions)

        # [Fix-P2] 速度约束上限改为动力学可达值（原 v_max=5.0 高于理论上限，
        # 导致 vel_violations 恒为 0、约束形同虚设）
        # 推导：稳态关节速度上限 ≈ max_action / damping = 1.0 / 0.2 = 5.0；
        #       前向速度理论上限 = fw * (2 前腿 + 0.5*2 后腿) * 5 = fw * 15；
        # 取理论上限的 90% 作为可达约束上限，保证学习过程中可触发速度违反。
        speed = np.linalg.norm(self.torso_vel[:, :2], axis=1)
        max_joint_vel = 1.0 / damping
        v_max = 0.9 * self.morph_cfg["forward_weight"] * 3.0 * max_joint_vel
        vel_violations = np.maximum(0.0, speed - v_max)

        # Contact force constraint violations
        f_max = 100.0
        force_violations = np.maximum(0.0, self.contact_forces - f_max)

        infos: Dict[str, Any] = {
            "global_state": self.get_global_state(),
            "positions": self.positions.copy(),
            "collisions": collided.copy(),
            "n_collisions": int(np.sum(collided)),
            "min_distance": min_dist,
            "constraint_violations": violations,
            "max_violation": float(np.max(violations)),
            "mean_violation": float(np.mean(violations)),
            "goal_distances": goal_dist,
            "contact_forces": self.contact_forces.copy(),
            "velocity_violations": vel_violations,
            "force_violations": force_violations,
            "joint_violations": joint_violations,
            "cooperative_reward": coop_reward,
            "step": self.step_count,
        }

        obs = self._get_obs()
        return obs, rewards, dones, truncated, infos

    # ------------------------------------------------------------------
    # Global state
    # ------------------------------------------------------------------

    def get_global_state(self) -> np.ndarray:
        """Return flat global state for centralized critic.

        Returns:
            state: ``(state_dim,)`` array.
        """
        parts = [
            self.positions,
            self.headings[:, None],
            self.heights[:, None],
            self.torso_vel,
            self.joint_angles,
            self.joint_vels,
            self.contact,
            self.goals,
        ]
        return np.concatenate(parts, axis=1).flatten()

    # ------------------------------------------------------------------
    # Observation
    # ------------------------------------------------------------------

    def _get_obs(self) -> np.ndarray:
        """Build per-agent 27-dim observations.

        Returns:
            obs: ``(n_agents, 27)`` array.
        """
        n = self.n_agents
        obs = np.zeros((n, self.OBS_DIM), dtype=np.float64)
        obs[:, 0:2] = self.positions
        obs[:, 2:3] = self.headings[:, None]
        obs[:, 3:4] = self.heights[:, None]
        obs[:, 4:7] = self.torso_vel
        obs[:, 7:15] = self.joint_angles
        obs[:, 15:23] = self.joint_vels
        # Goal relative position
        obs[:, 23:25] = self.goals - self.positions
        obs[:, 25:27] = self.contact
        return obs

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------

    def render(self, mode: str = "human") -> Any:
        """Render the multi-agent locomotion arena.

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
            from matplotlib.patches import Circle, FancyArrowPatch
        except ImportError:
            return self._render_ascii()

        W = self.workspace_size
        if self._render_window is None:
            # [Fix-P1] 持久保存 subplots 解包出的真实 Axes（self._ax）。
            # 原代码从 self._render_window.axes 取 AxesStack 容器，随后
            # ax.clear()/set_xlim()/add_patch() 会抛 AttributeError 崩溃。
            self._render_window, self._ax = plt.subplots(1, 1, figsize=(6, 6))
            # set_window_title 需经 canvas.manager 调用（部分后端/版本的
            # canvas 无该方法），此处做兼容处理，避免渲染时崩溃。
            mgr = getattr(self._render_window.canvas, "manager", None)
            if mgr is not None and hasattr(mgr, "set_window_title"):
                mgr.set_window_title(f"SafeMultiAgent ({self.morphology})")

        ax = self._ax
        ax.clear()
        ax.set_xlim(-W, W)
        ax.set_ylim(-W, W)
        ax.set_aspect("equal")
        ax.set_title(
            f"{self.morphology}  step={self.step_count}  "
            f"mode={self.cooperative_mode}"
        )

        # Goals
        for i in range(self.n_agents):
            ax.plot(
                self.goals[i, 0], self.goals[i, 1],
                marker="*", color="gold", markersize=12, zorder=3,
            )

        # Agents (circles with heading arrows)
        for i in range(self.n_agents):
            circ = Circle(
                self.positions[i], self.body_radius,
                color="blue", alpha=0.7, zorder=4,
            )
            ax.add_patch(circ)
            # Heading arrow
            dx = 0.5 * np.cos(self.headings[i])
            dy = 0.5 * np.sin(self.headings[i])
            ax.annotate(
                "", xy=(self.positions[i, 0] + dx, self.positions[i, 1] + dy),
                xytext=self.positions[i],
                arrowprops=dict(arrowstyle="->", color="red", lw=1.5),
            )

        # Safety circles
        for i in range(self.n_agents):
            circ = Circle(
                self.positions[i], self.safety_distance / 2,
                fill=False, edgecolor="red", linestyle="--", alpha=0.3, zorder=2,
            )
            ax.add_patch(circ)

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
        """Simple ASCII rendering."""
        W = int(self.workspace_size)
        W = min(W, 40)
        grid = [["." for _ in range(2 * W + 1)] for _ in range(2 * W + 1)]
        for i in range(self.n_agents):
            ax_x = int(self.positions[i, 0]) + W
            ay_y = int(self.positions[i, 1]) + W
            if 0 <= ax_x <= 2 * W and 0 <= ay_y <= 2 * W:
                grid[ay_y][ax_x] = "A"
        for i in range(self.n_agents):
            gx = int(self.goals[i, 0]) + W
            gy = int(self.goals[i, 1]) + W
            if 0 <= gx <= 2 * W and 0 <= gy <= 2 * W and grid[gy][gx] == ".":
                grid[gy][gx] = "G"
        lines = ["".join(row) for row in reversed(grid)]
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Cooperative rewards
    # ------------------------------------------------------------------

    def _sync_reward(self) -> np.ndarray:
        """Synchronisation reward: reward for matching gait patterns.

        Computes the pairwise similarity of joint velocity patterns:
            r_sync_i = (1/(N-1)) * sum_{j!=i} cos(angle(vel_i, vel_j))

        Returns:
            rewards: ``(n_agents,)`` synchronisation reward.
        """
        if self.n_agents < 2:
            return np.zeros(self.n_agents, dtype=np.float64)

        rewards = np.zeros(self.n_agents, dtype=np.float64)
        for i in range(self.n_agents):
            vi = self.joint_vels[i]
            vi_norm = np.linalg.norm(vi)
            if vi_norm < 1e-8:
                continue
            for j in range(self.n_agents):
                if i == j:
                    continue
                vj = self.joint_vels[j]
                vj_norm = np.linalg.norm(vj)
                if vj_norm < 1e-8:
                    continue
                cos_sim = np.dot(vi, vj) / (vi_norm * vj_norm)
                rewards[i] += cos_sim
            rewards[i] /= (self.n_agents - 1)

        return 0.5 * rewards

    def _formation_reward(self) -> np.ndarray:
        """Formation reward: reward for maintaining desired formation shape.

        Each agent should be at ``formation_radius`` from the formation centre.
            r_form_i = -|dist(centre, agent) - formation_radius|

        Returns:
            rewards: ``(n_agents,)`` formation reward.
        """
        if self.formation_center is None:
            return np.zeros(self.n_agents, dtype=np.float64)

        centre = np.array(self.formation_center)
        dists = np.linalg.norm(self.positions - centre[None, :], axis=1)
        return -2.0 * np.abs(dists - self.formation_radius)

    def _velocity_matching_reward(self) -> np.ndarray:
        """Velocity matching reward: reward for matching neighbour velocities.

        For each agent, penalise deviation from the mean neighbour velocity:
            r_vel_i = -||v_i - mean(v_j for j in neighbors)||^2

        Returns:
            rewards: ``(n_agents,)`` velocity matching reward.
        """
        if self.n_agents < 2:
            return np.zeros(self.n_agents, dtype=np.float64)

        mean_vel = np.mean(self.torso_vel[:, :2], axis=0, keepdims=True)  # (1, 2)
        diff = self.torso_vel[:, :2] - mean_vel
        return -0.5 * np.sum(diff ** 2, axis=1)
