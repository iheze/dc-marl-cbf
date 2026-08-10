"""
CBS (Conflict-Based Search) baseline agent.

Complete two-level CBS implementation for multi-agent pathfinding (MAPF).

CBS is an optimal MAPF solver (Sharon et al., 2015):
  - Low level: A* single-agent path planning with constraints
  - High level: Conflict Tree search and constraint generation

In the DC-MARL-CBF paper, CBS serves as a baseline providing optimal
(or best-found under timeout) solutions for comparison.

Reference:
    Sharon, G., Stern, R., Felner, A., & Sturtevant, N. (2015).
    Conflict-based search for optimal multi-agent pathfinding.
    Artificial Intelligence, 219, 40-66.
"""
from __future__ import annotations

import time
import heapq
import numpy as np
import torch
from typing import Dict, Tuple, Optional, Any, List, Set, FrozenSet
from dataclasses import dataclass, field

from ..config import TrainConfig


# ──────────────────────────────────────────────
# Data structures for CBS
# ──────────────────────────────────────────────

@dataclass(frozen=True)
class Constraint:
    """A single CBS constraint.

    Attributes:
        agent_id: The agent being constrained.
        x: Grid x-coordinate of the constrained location.
        y: Grid y-coordinate of the constrained location.
        t: Time step at which the constraint applies.
        constraint_type: 'vertex' (forbid position at time) or
            'edge' (forbid traversal between positions at time).
        x2: For edge constraints, the second position x-coordinate.
        y2: For edge constraints, the second position y-coordinate.
    """
    agent_id: int
    x: int
    y: int
    t: int
    constraint_type: str = "vertex"
    x2: int = -1
    y2: int = -1


@dataclass
class Conflict:
    """A detected conflict between two agent paths.

    Attributes:
        conflict_type: 'vertex' or 'edge'.
        agent_i: First agent involved.
        agent_j: Second agent involved.
        x: Conflict location x (grid).
        y: Conflict location y (grid).
        t: Time step of conflict.
        x2: For edge conflicts, second position x.
        y2: For edge conflicts, second position y.
    """
    conflict_type: str
    agent_i: int
    agent_j: int
    x: int
    y: int
    t: int
    x2: int = -1
    y2: int = -1


@dataclass(order=True)
class ConstraintTreeNode:
    """Node in the CBS constraint tree.

    The priority queue orders by total cost (sum-of-costs), enabling
    optimal search. Each node stores:
      - The cumulative constraint set
      - Individual agent paths satisfying those constraints
      - The total solution cost

    Attributes (ordered by cost for heap):
        cost: Sum-of-costs of all agent paths.
        makespan: Maximum path length across agents.
        constraints: Set of active constraints at this node.
        paths: Dict mapping agent_id → list of (x, y) positions.
        parent: Parent node reference (None for root).
    """
    cost: float
    makespan: int = 0
    constraints: FrozenSet[Constraint] = field(default_factory=frozenset)
    paths: Dict[int, List[Tuple[int, int]]] = field(default_factory=dict)
    parent: Optional[Any] = field(default=None, compare=False)


class CBSAgent:
    """Complete Conflict-Based Search implementation.

    CBS is a two-level optimal MAPF solver:
      - Low level: constrained A* search per agent in (x, y, t) space
      - High level: conflict tree exploration with constraint branching

    Grid discretisation converts continuous observations to a grid,
    and CBS solutions are mapped back to continuous actions for
    fair comparison with learning-based methods.

    Paper reference: Section 5 (Baselines) — provides optimal solution
    cost benchmarks (sum-of-costs, makespan) for evaluation.

    Args:
        env: Environment instance.
        config: TrainConfig.
        grid_size: Number of grid cells per axis for discretisation.
        timeout: Maximum planning time in seconds (CBS is exponential).
        max_nodes: 冲突树最大扩展节点数。CBS 最坏情况指数级（如共享目标
            场景下多 agent 收敛到同一区域），节点上限保证单次求解
            有界（替代纯 wall-clock timeout，避免每次调用白等 timeout）。
        max_t: A* 最大时间步（路径长度上限）。
    """

    # [Fix-P1] 周期性重规划间隔（步数）：CBS 求解开销大，每 25 步重规划一次
    REPLAN_INTERVAL: int = 25

    def __init__(
        self,
        env,
        config: TrainConfig,
        grid_size: int = 20,
        timeout: float = 5.0,
        max_nodes: int = 400,
        max_t: int = 120,
    ) -> None:
        self.env = env
        self.config = config
        self.n_agents = env.n_agents
        self.obs_dim = env.obs_dim
        self.act_dim = env.act_dim
        self.safety_distance = config.safety_distance
        self.name = "cbs"

        # [Fix-P1] 位置维度：env.positions 列数（grid2d/warehouse/mujoco=2, uav3d=3）。
        # 此前 evaluate() 硬编码 obs[:, :2]，UAV3D 的 z 轴被截断。
        if hasattr(env, "positions") and env.positions.shape[1] in (2, 3):
            self.pos_dim = env.positions.shape[1]
        else:
            self.pos_dim = 2 if env.obs_dim < 8 else 3

        # Grid discretisation parameters
        self.grid_size = grid_size
        self.timeout = timeout
        self.max_nodes = max_nodes
        self.max_t = max_t

        # [Fix-P2] workspace 尺寸推断：优先取 env 实例的实际边界，
        # 避免 config.env_config 与真实环境不一致导致 cell_size 错误
        # （如 run_experiments.py 中 grid2d 使用 workspace_size=15.0，
        #   而 config 的默认/其他环境 workspace_size 可能不同）。
        env_ws = getattr(self.env, 'workspace_size', None)
        cfg_ws = getattr(getattr(config, 'env_config', None), 'workspace_size', None)
        if env_ws is not None and float(env_ws) > 0:
            self.workspace_size = float(env_ws)
        elif cfg_ws is not None:
            self.workspace_size = float(cfg_ws)
        else:
            self.workspace_size = 20.0
        if cfg_ws is not None and abs(float(cfg_ws) - self.workspace_size) > 1e-6:
            print(f"[CBS] 警告: config.env_config.workspace_size={cfg_ws} "
                  f"与 env.workspace_size={self.workspace_size} 不一致，以 env 为准。")

        # [Fix-P3] 坐标原点自适应：mujoco_safe 使用对称 workspace [-W, W]
        # （负坐标合法），grid2d/warehouse/uav3d 使用 [0, W]。
        # 此前固定按 [0, W] 映射，mujoco_safe 的负坐标目标（如 (-3,-8)）
        # 被 np.clip 裁剪到网格角点 (0,0) → 路径=起点 → 蚂蚁原地不动。
        origin = getattr(self.env, 'position_origin', None)
        if origin is not None:
            self.pos_origin = float(origin)
            self.pos_span = 2.0 * self.workspace_size
        else:
            self.pos_origin = 0.0
            self.pos_span = self.workspace_size

        self.cell_size = self.pos_span / self.grid_size

        # Motion primitives: 5-connected grid (4 cardinal + wait)
        self.actions_grid = [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)]

        # Cache for planning results (replan only when needed)
        self._cached_paths: Dict[int, List[Tuple[int, int]]] = {}
        self._cached_step: int = -1
        # [Fix-P1] 缓存最近一次规划时的目标，用于检测目标变化触发重规划
        self._cached_goals: List[Tuple[int, int]] = []

    # ──────────────────────────────────────────
    # Grid discretisation
    # ──────────────────────────────────────────

    def _continuous_to_grid(self, pos: np.ndarray) -> Tuple[int, int]:
        """Convert continuous position to grid coordinates.

        Args:
            pos: (2,) continuous position [x, y] in workspace.

        Returns:
            (gx, gy): Integer grid cell indices.
        """
        gx = int(np.clip(
            (pos[0] - self.pos_origin) / self.cell_size, 0, self.grid_size - 1))
        gy = int(np.clip(
            (pos[1] - self.pos_origin) / self.cell_size, 0, self.grid_size - 1))
        return gx, gy

    def _grid_to_continuous(self, gx: int, gy: int) -> np.ndarray:
        """Convert grid coordinates back to continuous position.

        Args:
            gx: Grid x-coordinate.
            gy: Grid y-coordinate.

        Returns:
            (2,) continuous position at cell centre.
        """
        cx = self.pos_origin + (gx + 0.5) * self.cell_size
        cy = self.pos_origin + (gy + 0.5) * self.cell_size
        return np.array([cx, cy], dtype=np.float32)

    # ──────────────────────────────────────────
    # Low-level: Constrained A* search
    # ──────────────────────────────────────────

    def _manhattan_heuristic(
        self, pos: Tuple[int, int], goal: Tuple[int, int]
    ) -> int:
        """Manhattan distance heuristic for A*.

        Admissible and consistent for grid worlds with 4-connected motion.

        Args:
            pos: Current grid position (x, y).
            goal: Goal grid position (x, y).

        Returns:
            Integer Manhattan distance.
        """
        return abs(pos[0] - goal[0]) + abs(pos[1] - goal[1])

    def _a_star_search(
        self,
        agent_id: int,
        start: Tuple[int, int],
        goal: Tuple[int, int],
        constraints: FrozenSet[Constraint],
        max_t: int = 200,
    ) -> Optional[List[Tuple[int, int]]]:
        """Constrained A* search in (x, y, t) state space.

        States are (x, y, t) tuples. The agent can move in 4 cardinal
        directions or wait in place. Constraints forbid specific
        (position, time) combinations (vertex) or edge traversals.

        Args:
            agent_id: The agent to plan for.
            start: (gx, gy) start grid position.
            goal: (gx, gy) goal grid position.
            constraints: Set of Constraint objects to respect.
            max_t: Maximum time horizon for the search.

        Returns:
            List of (x, y) grid positions forming the path, or None
            if no path exists within the time horizon.
        """
        # Build constraint lookup for O(1) checking
        vertex_constraints: Set[Tuple[int, int, int]] = set()
        edge_constraints: Set[Tuple[int, int, int, int, int]] = set()
        for c in constraints:
            if c.agent_id != agent_id:
                continue
            if c.constraint_type == "vertex":
                vertex_constraints.add((c.x, c.y, c.t))
            elif c.constraint_type == "edge":
                edge_constraints.add((c.x, c.y, c.x2, c.y2, c.t))

        # A* data structures
        # State: (x, y, t)
        # Priority queue: (f_cost, counter, x, y, t)
        counter = 0
        open_list: List[Tuple[int, int, int, int, int]] = []
        h0 = self._manhattan_heuristic(start, goal)
        heapq.heappush(open_list, (h0, counter, start[0], start[1], 0))

        # Came-from for path reconstruction
        came_from: Dict[Tuple[int, int, int], Tuple[int, int, int]] = {}
        g_score: Dict[Tuple[int, int, int], int] = {(start[0], start[1], 0): 0}

        while open_list:
            f, _, cx, cy, ct = heapq.heappop(open_list)

            # Goal check: reached goal and can stay there
            if (cx, cy) == goal:
                # Check that agent can remain at goal (no future vertex constraint)
                can_stay = True
                for future_t in range(ct + 1, max_t + 1):
                    if (cx, cy, future_t) in vertex_constraints:
                        can_stay = False
                        break
                if can_stay:
                    # Reconstruct path
                    path = [(cx, cy)]
                    state = (cx, cy, ct)
                    while state in came_from:
                        prev = came_from[state]
                        path.append((prev[0], prev[1]))
                        state = prev
                    path.reverse()
                    return path

            # Time limit
            if ct >= max_t:
                continue

            # Expand neighbours (5 actions: 4 moves + wait)
            for dx, dy in self.actions_grid:
                nx, ny, nt = cx + dx, cy + dy, ct + 1

                # Grid bounds check
                if not (0 <= nx < self.grid_size and 0 <= ny < self.grid_size):
                    continue

                # Vertex constraint check
                if (nx, ny, nt) in vertex_constraints:
                    continue

                # Edge constraint check (swap detection)
                if (cx, cy, nx, ny, nt) in edge_constraints:
                    continue

                # Cost update
                new_g = g_score[(cx, cy, ct)] + 1
                state_key = (nx, ny, nt)

                if new_g < g_score.get(state_key, float('inf')):
                    g_score[state_key] = new_g
                    came_from[state_key] = (cx, cy, ct)
                    f_new = new_g + self._manhattan_heuristic((nx, ny), goal)
                    counter += 1
                    heapq.heappush(open_list, (f_new, counter, nx, ny, nt))

        return None  # No path found

    # ──────────────────────────────────────────
    # High-level: Conflict detection
    # ──────────────────────────────────────────

    def _detect_conflicts(
        self, paths: Dict[int, List[Tuple[int, int]]]
    ) -> Optional[Conflict]:
        """Detect the first conflict in a set of agent paths.

        Checks for two types of conflicts:
          1. Vertex conflict: two agents occupy the same cell at the
             same time step.
          2. Edge conflict: two agents traverse the same edge in
             opposite directions at the same time step (swap).

        Args:
            paths: Dict mapping agent_id → list of (x, y) positions.

        Returns:
            First Conflict detected, or None if no conflicts exist.
        """
        agent_ids = sorted(paths.keys())
        max_len = max(len(p) for p in paths.values()) if paths else 0

        for t in range(max_len):
            # Build position lookup at time t for each agent
            pos_at_t: Dict[int, Tuple[int, int]] = {}
            for aid in agent_ids:
                path = paths[aid]
                # If path is shorter than t, agent stays at its last position
                idx = min(t, len(path) - 1)
                pos_at_t[aid] = path[idx]

            # Check vertex conflicts
            position_map: Dict[Tuple[int, int], int] = {}
            for aid in agent_ids:
                pos = pos_at_t[aid]
                if pos in position_map:
                    other = position_map[pos]
                    return Conflict(
                        conflict_type="vertex",
                        agent_i=other,
                        agent_j=aid,
                        x=pos[0], y=pos[1], t=t,
                    )
                position_map[pos] = aid

            # Check edge conflicts (swaps)
            if t > 0:
                prev_pos: Dict[int, Tuple[int, int]] = {}
                for aid in agent_ids:
                    path = paths[aid]
                    idx = min(t - 1, len(path) - 1)
                    prev_pos[aid] = path[idx]

                for i_idx in range(len(agent_ids)):
                    for j_idx in range(i_idx + 1, len(agent_ids)):
                        ai, aj = agent_ids[i_idx], agent_ids[j_idx]
                        # Swap: ai was at aj's current pos and vice versa
                        if (pos_at_t[ai] == prev_pos[aj]
                                and pos_at_t[aj] == prev_pos[ai]):
                            return Conflict(
                                conflict_type="edge",
                                agent_i=ai,
                                agent_j=aj,
                                x=prev_pos[ai][0], y=prev_pos[ai][1],
                                x2=pos_at_t[ai][0], y2=pos_at_t[ai][1],
                                t=t,
                            )

        return None

    # ──────────────────────────────────────────
    # CBS main loop
    # ──────────────────────────────────────────

    def _solve(
        self,
        starts: List[Tuple[int, int]],
        goals: List[Tuple[int, int]],
    ) -> Tuple[Optional[Dict[int, List[Tuple[int, int]]]], float, bool]:
        """CBS two-level search main loop.

        Algorithm:
          1. Initialise root node (no constraints, each agent plans
             independently via A*).
          2. Pop lowest-cost node from the open list.
          3. Detect conflicts in the current solution.
          4. If no conflicts → return optimal solution.
          5. If conflict found → branch into two child nodes, each
             adding one constraint to one of the conflicting agents.
          6. For each child, re-plan the constrained agent's path.
          7. Insert valid children into the open list.
          8. Repeat until solution found or timeout.

        Args:
            starts: List of (gx, gy) start positions per agent.
            goals: List of (gx, gy) goal positions per agent.

        Returns:
            paths: Dict[agent_id → List[(x, y)]] or None on timeout.
            cost: Sum-of-costs of the solution (0 if None).
            timed_out: Whether the search timed out.
        """
        n = len(starts)
        t_start = time.time()
        max_t = self.max_t  # maximum path length for A*

        # Root node: no constraints, independent A* for each agent
        root_paths: Dict[int, List[Tuple[int, int]]] = {}
        root_cost = 0.0
        for i in range(n):
            path = self._a_star_search(i, starts[i], goals[i], frozenset(), max_t)
            if path is None:
                return None, 0.0, False  # Unreachable goal
            root_paths[i] = path
            root_cost += len(path) - 1  # path cost = number of steps

        root = ConstraintTreeNode(
            cost=root_cost,
            makespan=max(len(p) for p in root_paths.values()),
            constraints=frozenset(),
            paths=root_paths,
        )

        # Open list: min-heap by cost
        open_heap: List[Tuple[float, int, ConstraintTreeNode]] = []
        counter = 0
        heapq.heappush(open_heap, (root.cost, counter, root))

        best_solution = None
        best_cost = float('inf')
        nodes_expanded = 0

        while open_heap:
            # [Fix-P2] 节点上限：CBS 最坏情况指数级（共享目标场景会爆炸），
            # 节点上限比纯 wall-clock timeout 更能保证单次求解有界。
            # 超限时返回已找到的最佳（冲突最少）解。
            if nodes_expanded >= self.max_nodes:
                if best_solution is not None:
                    return best_solution, best_cost, True
                return None, 0.0, True

            # Timeout check
            if time.time() - t_start > self.timeout:
                timed_out = True
                # Return best solution found so far
                if best_solution is not None:
                    return best_solution, best_cost, timed_out
                return None, 0.0, timed_out

            _, _, current = heapq.heappop(open_heap)
            nodes_expanded += 1

            # Conflict detection
            conflict = self._detect_conflicts(current.paths)

            if conflict is None:
                # No conflicts → optimal solution found
                return current.paths, current.cost, False

            # Track best solution (fewest conflicts)
            if current.cost < best_cost:
                best_cost = current.cost
                best_solution = dict(current.paths)

            # Branch on conflict: create two child nodes
            for agent_id, other_agent in [
                (conflict.agent_i, conflict.agent_j),
                (conflict.agent_j, conflict.agent_i),
            ]:
                # Create new constraint
                if conflict.conflict_type == "vertex":
                    new_constraint = Constraint(
                        agent_id=agent_id,
                        x=conflict.x, y=conflict.y,
                        t=conflict.t,
                        constraint_type="vertex",
                    )
                else:  # edge conflict
                    # Constrain agent_id from moving to the conflict location
                    if agent_id == conflict.agent_i:
                        new_constraint = Constraint(
                            agent_id=agent_id,
                            x=conflict.x, y=conflict.y,
                            t=conflict.t,
                            x2=conflict.x2, y2=conflict.y2,
                            constraint_type="edge",
                        )
                    else:
                        new_constraint = Constraint(
                            agent_id=agent_id,
                            x=conflict.x2, y=conflict.y2,
                            t=conflict.t,
                            x2=conflict.x, y2=conflict.y,
                            constraint_type="edge",
                        )

                child_constraints = current.constraints | {new_constraint}

                # Re-plan for the constrained agent
                new_path = self._a_star_search(
                    agent_id, starts[agent_id], goals[agent_id],
                    child_constraints, max_t,
                )

                if new_path is None:
                    continue  # Pruned: no feasible path under constraints

                # Build child paths
                child_paths = dict(current.paths)
                child_paths[agent_id] = new_path

                # Compute child cost
                child_cost = sum(len(p) - 1 for p in child_paths.values())
                child_makespan = max(len(p) for p in child_paths.values())

                child = ConstraintTreeNode(
                    cost=child_cost,
                    makespan=child_makespan,
                    constraints=child_constraints,
                    paths=child_paths,
                    parent=current,
                )

                counter += 1
                heapq.heappush(open_heap, (child.cost, counter, child))

        # Open list exhausted without finding conflict-free solution
        if best_solution is not None:
            return best_solution, best_cost, True
        return None, 0.0, True

    # ──────────────────────────────────────────
    # Path cost metrics
    # ──────────────────────────────────────────

    @staticmethod
    def _compute_sum_of_costs(
        paths: Dict[int, List[Tuple[int, int]]]
    ) -> float:
        """Compute sum-of-costs metric for a solution.

        Sum-of-costs = Σ_i (len(path_i) - 1), i.e. total number of
        time steps across all agents.

        Args:
            paths: Agent paths.

        Returns:
            Sum-of-costs value.
        """
        return sum(len(p) - 1 for p in paths.values())

    @staticmethod
    def _compute_makespan(
        paths: Dict[int, List[Tuple[int, int]]]
    ) -> int:
        """Compute makespan metric for a solution.

        Makespan = max_i len(path_i), i.e. the time when the last
        agent reaches its goal.

        Args:
            paths: Agent paths.

        Returns:
            Makespan value.
        """
        return max(len(p) for p in paths.values()) if paths else 0

    # ──────────────────────────────────────────
    # Interface: continuous ↔ discrete
    # ──────────────────────────────────────────

    def _discrete_path_to_continuous_actions(
        self,
        paths: Dict[int, List[Tuple[int, int]]],
        obs: np.ndarray,
        step: int,
    ) -> np.ndarray:
        """Convert CBS discrete grid paths to continuous actions.

        For each agent, looks up the next waypoint in the planned
        path and computes a continuous velocity action toward it.
        If the path is exhausted, outputs a zero action (stop).

        Args:
            paths: CBS solution paths per agent.
            obs: (n_agents, obs_dim) current observations.
            step: Current environment time step（仅为接口兼容保留，
                路径索引由当前位置匹配得到，见 [Fix-P2]）。

        Returns:
            actions: (n_agents, act_dim) continuous actions.
        """
        n = obs.shape[0]
        actions = np.zeros((n, self.act_dim), dtype=np.float32)

        # [Fix-P4] 扭矩控制环境（mujoco_safe，act_dim>3）：跳过网格路径跟随，
        # 直接朝连续目标直线归航。原因：环境关节速度一阶滞后（时间常数 ~100 步），
        # 而 CBS 网格路径为 5-connected L 形，每 25 步重规划方向突变，agent 转向
        # 始终追不上（实测 0.007 rad/step），沿弧线飞离目标。mujoco_safe 无静态
        # 障碍物，直线归航即可达目标；CBS 规划仍执行（成本指标保留）。
        if self.act_dim > 3:
            env_goals = getattr(self.env, 'goals', None)
            if env_goals is not None and env_goals.shape[1] >= 2:
                goal_r = getattr(self.env, 'goal_radius', 1.0)
                stop_r = max(goal_r * 0.5, 0.3)
                for i in range(n):
                    goal_pos = np.asarray(env_goals[i][:2], dtype=np.float64)
                    pos = obs[i, :2] if self.obs_dim >= 2 else np.zeros(2)
                    to_goal = goal_pos - pos
                    dist_g = np.linalg.norm(to_goal)
                    if dist_g > stop_r:
                        direction = to_goal / dist_g
                        # [Fix-P6] 接近目标提前减速：关节动力学时间常数 ~100 步，
                        # 全速（稳态 4.05 m/s）冲入 stop 区后刹车也要 ~100 步才生效，
                        # 动量漂移会超出 goal_radius。dist<20 时速度线性降至 0，
                        # 使 agent 在减速区自然停下，残余动量小、刹车可靠。
                        # （decel 分母 6→20 为 _bench_sweep.py 扫描最佳值，到达率 0.531）
                        decel_speed = min(dist_g, 1.5) * min(1.0, dist_g / 20.0)
                        actions[i] = self._torque_actions(
                            direction,
                            obs[i, 2] if self.obs_dim >= 3 else 0.0,
                            decel_speed,
                            obs[i, 5] if self.obs_dim > 5 else 0.0,
                        )
                    else:
                        # [Fix-P5] 到达停止：必须刹车抵消关节动量残留。实测
                        # a=0 停止后 joint_vels 残留动量仍使 pos 漂移出 goal_radius，
                        # 重新追逐时 err≈π 需 180° 转向（~150 步），500 步耗尽。
                        # 逐关节临界阻尼刹车：tau = -0.2*jv（与 env 阻尼系数一致，
                        # 使 jv 指数衰减到 0 而不反转）。obs[15:23]=joint_vels。
                        jv = obs[i, 15:23] if self.obs_dim >= 23 else np.zeros(8)
                        if np.any(np.abs(jv) > 0.05):
                            brake = np.clip(-0.2 * jv, -1.0, 1.0)
                            actions[i][0] = float(brake[0])
                            actions[i][2] = float(brake[2])
                            actions[i][4] = float(brake[4])
                            actions[i][6] = float(brake[6])
                return actions

        for i in range(n):
            if i not in paths:
                continue
            path = paths[i]
            # Get current position from observation
            pos = obs[i, :2] if self.obs_dim >= 2 else np.zeros(2)
            current_grid = self._continuous_to_grid(pos)

            # [Fix-P2] 按当前网格位置匹配路径上最近点作为 path_idx：
            # 原实现用全局步数索引 min(step, len(path)-1)，一旦执行偏离计划
            # （连续动力学/噪声）即失效；且已计算的 current_grid 从未被使用。
            path_idx = 0
            best_dist = float('inf')
            for k, wp in enumerate(path):
                d = abs(wp[0] - current_grid[0]) + abs(wp[1] - current_grid[1])
                if d < best_dist:
                    best_dist, path_idx = d, k

            # Look ahead to next waypoint
            next_idx = min(path_idx + 1, len(path) - 1)
            if next_idx == path_idx:
                # 已到路径终点：直接朝连续目标归航（网格路径只到目标单元，
                # 单元中心可能距真实目标 >1 unit，直接归航可收尾）。
                env_goals = getattr(self.env, 'goals', None)
                goal_pos = None
                if env_goals is not None and env_goals.shape[1] >= 2:
                    goal_pos = np.asarray(env_goals[i][:2], dtype=np.float64)
                if goal_pos is not None:
                    to_goal = goal_pos - pos
                    dist_g = np.linalg.norm(to_goal)
                    goal_r = getattr(self.env, 'goal_radius', 1.0)
                    if dist_g > max(goal_r * 0.5, 0.3):
                        direction = to_goal / dist_g
                        if self.act_dim > 3:
                            # omega = obs[i,5]（torso_vel[2]，角速度），PD 阻尼项
                            actions[i] = self._torque_actions(
                                direction, obs[i, 2] if self.obs_dim >= 3 else 0.0,
                                min(dist_g, 1.5),
                                obs[i, 5] if self.obs_dim > 5 else 0.0,
                            )
                        else:
                            actions[i, :min(2, self.act_dim)] = (
                                direction * min(dist_g, 0.5))[:self.act_dim]
                        continue
                # 已到达目标附近 → 停止
                actions[i] = 0.0
                continue

            # [Fix-P3] 远眺 waypoint：网格路径为 5-connected（L 形），若只取
            # path_idx+1，agent 每到一个网格角点就要转向 90°，连续动力学下
            # 频繁追方向突变 → 振荡。向前取至少 LOOKAHEAD_CELLS 个 cell 外的
            # waypoint（最多到终点），方向更平滑；已接近终点时仍取末点。
            LOOKAHEAD_CELLS = 3
            target_grid = path[min(path_idx + LOOKAHEAD_CELLS, len(path) - 1)]
            if (target_grid == path[path_idx]) or (
                path_idx + LOOKAHEAD_CELLS >= len(path) - 1
            ):
                target_grid = path[-1]
            target_pos = self._grid_to_continuous(target_grid[0], target_grid[1])

            # Compute proportional control toward target
            direction = target_pos - pos
            dist = np.linalg.norm(direction)
            if dist > 1e-6:
                if self.act_dim > 3:
                    # [Fix-P3] 扭矩控制环境（mujoco_safe，act_dim=8）：速度上限提高
                    # （扭矩稳态速度 = fw*jv，1.0 才能覆盖 ~10 单位的workspace距离）
                    speed = min(dist, 1.5)
                else:
                    speed = min(dist, 0.5)  # max speed for direct-velocity envs
                direction = direction / dist
                if self.act_dim > 3:
                    # [Fix-P3] 扭矩控制环境（mujoco_safe，act_dim=8）：
                    # 直接设置 actions[:, :2] 只能驱动关节 0/1，其中关节 1 不参与
                    # 速度计算，且无法控制转向 → 蚂蚁沿初始随机朝向直行、无法到达
                    # 目标（success_rate=0）。
                    # 这里将期望速度分解为机身坐标系 forward/turn，反解关节力矩
                    # （见 _torque_actions 推导）。
                    actions[i] = self._torque_actions(
                        direction, obs[i, 2] if self.obs_dim >= 3 else 0.0,
                        speed,
                        obs[i, 5] if self.obs_dim > 5 else 0.0,
                    )
                else:
                    actions[i, :min(2, self.act_dim)] = (direction * speed)[:self.act_dim]

        return actions

    def _torque_actions(self, dir_vec: np.ndarray, heading: float,
                        speed: float, omega: float = 0.0) -> np.ndarray:
        """将期望运动方向映射为扭矩控制环境的关节力矩。

        Args:
            dir_vec: (2,) 期望运动方向的单位向量。
            heading: 当前机体朝向角（弧度）。
            speed: 期望速度大小。
            omega: 当前机体角速度（torso_vel[2]），PD 阻尼项输入。

        Returns:
            actions: (act_dim,) 关节力矩（[-1, 1] 裁剪）。
        """
        morph_cfg = getattr(self.env, 'morph_cfg', None) or {}
        damping = 0.2  # 与 env.step 中的阻尼系数一致

        cos_h, sin_h = np.cos(heading), np.sin(heading)
        # signed 航向误差：dir 相对 heading 的夹角（>0 表示朝向超前于目标方向）
        err = float(np.arctan2(
            dir_vec[0] * sin_h - dir_vec[1] * cos_h,
            dir_vec[0] * cos_h + dir_vec[1] * sin_h,
        ))
        # 前向分量：仅朝向目标时驱动（反向时只转向不倒退）
        fwd = float(dir_vec[0] * cos_h + dir_vec[1] * sin_h)

        # PD 转向控制：turn_rate = tw*((jv0+jv2)-(jv4+jv6))，正 → heading 增大。
        #   Δ = t_front - t_back；err>0（超前）→ 需 Δ<0。
        #   PD: Δ = -(Kp*err + Kd*omega)。omega（obs[i,5]=torso_vel[2]）为角速度
        #   阻尼项。jv 一阶滞后（时间常数 ~100 步）使命令力矩到实际 turn_rate
        #   存在大延迟，且 delta 受 clip ±1 限制（稳态 turn_rate=0.5*delta）。
        #   Kp 饱和加快转向；Kd 抑制 overshoot 极限环。
        Kp, Kd = 2.5, 0.8
        delta = -(Kp * err + Kd * omega)
        # [Fix-P5] 硬门控：|err|>0.6 rad 时完全不前进（t_drive=0），先转向收敛。
        # 此前用 max(fwd,0) 软门控，err=60° 时仍以 0.45 前进，转向同时位置大幅
        # 位移，目标方向持续变化 → 永远追不上。先转后走可显著减少弧线飞行。
        fwd_gate = 1.0 if fwd > np.cos(0.6) else 0.0
        t_drive = 0.9 * min(speed / 1.5, 1.0) * fwd_gate

        t_front = t_drive + 0.5 * delta
        t_back = t_drive - 0.5 * delta

        actions = np.zeros(self.act_dim, dtype=np.float32)
        # 对称分配：关节 0/2 前腿，关节 4/6 后腿（其余关节不参与速度计算）
        actions[0] = actions[2] = float(np.clip(t_front, -1.0, 1.0))
        actions[4] = actions[6] = float(np.clip(t_back, -1.0, 1.0))
        return actions

    # ──────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────

    def select_action(
        self,
        obs: np.ndarray,
        neighbors: np.ndarray,
        global_state: np.ndarray,
        deterministic: bool = True,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Plan actions via CBS two-level search.

        Extracts start/goal positions from observations, discretises
        to grid, runs CBS, and converts the resulting paths back to
        continuous actions.

        CBS is replanned periodically (every 10 steps) or when the
        number of agents changes. Between replans, cached paths are
        followed.

        Args:
            obs: (n_agents, obs_dim) observations. 实际布局为
                [pos_x, pos_y, vel_x, vel_y, goal_x, goal_y, ...]
                （见 grid2d.py _get_obs），故 goal 取 obs[:, 4:6]。
            neighbors: (n_agents, max_neighbors) neighbor indices.
            global_state: (state_dim,) global state.
            deterministic: Always True for CBS (no stochasticity).

        Returns:
            actions: (n_agents, act_dim) planned actions.
            info: Auxiliary dict with planning metrics.
        """
        n_agents = obs.shape[0]

        # Extract starts and goals from observations
        # [Fix-P2] 目标提取改为环境自适应：grid2d/warehouse 布局
        # [pos(2), vel(2), goal(2)]（goal 在 obs[4:6]）；mujoco_safe 布局
        # [pos(2), heading, height, torso_vel(3), joint(8+8), goal_rel(2), contact(2)]
        # —— obs[4:6] 是 torso_vel 而非 goal，原实现目标错误导致 A*/CBS 每次超时。
        # 优先从 env.goals 直接取绝对目标（前 2 维），避免 obs 布局猜测。
        starts: List[Tuple[int, int]] = []
        goals: List[Tuple[int, int]] = []
        env_goals = getattr(self.env, 'goals', None)
        for i in range(n_agents):
            start_pos = obs[i, :2] if self.obs_dim >= 2 else np.zeros(2)
            if env_goals is not None and env_goals.shape[1] >= 2:
                goal_pos = np.asarray(env_goals[i][:2], dtype=np.float64)
            elif self.obs_dim >= 6:
                goal_pos = obs[i, 4:6]
            else:
                goal_pos = start_pos  # No goal info → stay in place

            starts.append(self._continuous_to_grid(start_pos))
            goals.append(self._continuous_to_grid(goal_pos))

        # [Fix-P1] 重规划条件：首次调用 / agent 数量变化 / 周期性重规划 /
        # 目标变化。原实现只有前两者（_cached_step 单调递增），
        # docstring 声称的"每 10 步重规划"从未生效。
        should_replan = (
            self._cached_step < 0
            or n_agents != len(self._cached_paths)
            or (self._cached_step > 0 and self._cached_step % self.REPLAN_INTERVAL == 0)
            or goals != self._cached_goals
        )
        if should_replan:
            paths, cost, timed_out = self._solve(starts, goals)
            if paths is not None:
                self._cached_paths = paths
            else:
                # Fallback: greedy navigation without conflict resolution
                self._cached_paths = {}
                for i in range(n_agents):
                    path = self._a_star_search(
                        i, starts[i], goals[i], frozenset(), max_t=self.max_t
                    )
                    if path is not None:
                        self._cached_paths[i] = path
            self._cached_step = 0
            # [Fix-P1] 记录目标，用于下一轮目标变化检测
            self._cached_goals = goals

        # Convert discrete paths to continuous actions
        actions = self._discrete_path_to_continuous_actions(
            self._cached_paths, obs, self._cached_step
        )
        self._cached_step += 1

        # Compute path metrics for logging
        sum_costs = self._compute_sum_of_costs(self._cached_paths) if self._cached_paths else 0.0
        makespan = self._compute_makespan(self._cached_paths) if self._cached_paths else 0

        info = {
            "value": 0.0,
            "log_prob": np.zeros(n_agents),
            "cbs_sum_of_costs": sum_costs,
            "cbs_makespan": makespan,
            "cbs_n_paths": len(self._cached_paths),
        }
        return actions, info

    def train(self) -> None:
        """CBS has no training phase (pure search)."""
        pass

    def update(self, transitions) -> Dict[str, float]:
        """CBS has no update phase.

        Returns:
            Empty metrics dict.
        """
        return {}

    # [Fix-P1] save/load：CBS 为纯搜索算法、无网络权重，保存/恢复
    # 路径缓存与网格离散化参数即可，使 trainer 的 checkpoint 接口
    # 对 CBS 同样可用。
    def save(self, path: str) -> None:
        """Save CBS state (path cache and discretisation parameters).

        CBS 无网络权重，这里保存路径缓存与网格参数（与 trainer 的
        agent.save(path) 接口保持一致）。
        """
        torch.save({
            "cached_paths": {
                str(k): [list(p) for p in v] for k, v in self._cached_paths.items()
            },
            "cached_step": self._cached_step,
            "cached_goals": [list(g) for g in self._cached_goals],
            "workspace_size": self.workspace_size,
            "cell_size": self.cell_size,
            "grid_size": self.grid_size,
            "pos_origin": self.pos_origin,
            "pos_span": self.pos_span,
        }, path)

    def load(self, path: str) -> None:
        """Load CBS state from checkpoint file."""
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        cached = ckpt.get("cached_paths", {})
        self._cached_paths = {
            int(k): [tuple(p) for p in v] for k, v in cached.items()
        }
        self._cached_goals = [tuple(g) for g in ckpt.get("cached_goals", [])]
        self._cached_step = ckpt.get("cached_step", -1)
        self.workspace_size = ckpt.get("workspace_size", self.workspace_size)
        self.cell_size = ckpt.get("cell_size", self.cell_size)
        self.grid_size = ckpt.get("grid_size", self.grid_size)
        self.pos_origin = ckpt.get("pos_origin", getattr(self, "pos_origin", 0.0))
        self.pos_span = ckpt.get("pos_span", getattr(self, "pos_span", self.workspace_size))

    def evaluate(self, env, n_episodes: int = 10) -> Dict[str, float]:
        """Evaluate CBS agent over multiple episodes.

        Runs full episodes and collects standard metrics:
          - collision_rate: fraction of steps with collisions
          - success_rate: percentage of episodes with all agents reaching goals
          - makespan: average episode length
          - sum_of_costs: average cumulative cost
          - inference_time_ms: average planning time per step

        Args:
            env: Evaluation environment.
            n_episodes: Number of evaluation episodes.

        Returns:
            Dict of metric name → value.
        """
        collision_rates = []
        success_rates = []
        makespans = []
        sum_of_costs_list = []
        inference_times = []

        for _ in range(n_episodes):
            obs, info = env.reset()
            n_agents = env.n_agents
            ep_collisions = 0
            ep_steps = 0
            total_cost = 0.0
            success = False

            # Reset CBS cache for new episode
            self._cached_paths = {}
            self._cached_step = -1
            self._cached_goals = []

            for step in range(env.max_steps):
                positions = obs[:, :self.pos_dim] if obs.shape[1] >= self.pos_dim \
                    else np.zeros((n_agents, self.pos_dim))
                neighbors = env.get_neighbor_graph(positions)
                global_state = env.get_global_state()

                t0 = time.time()
                actions, act_info = self.select_action(obs, neighbors, global_state)
                inference_times.append((time.time() - t0) * 1000)

                next_obs, rewards, dones, truncated, step_info = env.step(actions)
                total_cost += (-rewards.sum())
                if "collisions" in step_info:
                    ep_collisions += step_info["collisions"]

                ep_steps += 1
                obs = next_obs
                if dones.all() or truncated:
                    success = bool(dones.all())
                    break

            collision_rates.append(ep_collisions / max(ep_steps, 1))
            # 使用per-agent成功率
            if hasattr(env, 'reached_goal'):
                individual_sr = float(np.mean(env.reached_goal))
            elif hasattr(env, 'task_complete'):
                individual_sr = float(np.mean(env.task_complete))
            else:
                individual_sr = 1.0 if success else 0.0
            success_rates.append(100.0 * individual_sr)
            makespans.append(ep_steps)
            sum_of_costs_list.append(total_cost)

        return {
            "collision_rate": float(np.mean(collision_rates)),
            "success_rate": float(np.mean(success_rates)),
            "makespan": float(np.mean(makespans)),
            "sum_of_costs": float(np.mean(sum_of_costs_list)),
            "inference_time_ms": float(np.mean(inference_times)) if inference_times else 0.0,
        }
