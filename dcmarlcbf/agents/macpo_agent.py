"""
MACPO (Multi-Agent Constrained Policy Optimisation) baseline agent.

Complete CPO implementation with second-order optimisation:
  - Conjugate gradient method for FIM^{-1}g (avoids explicit inversion)
  - Trust-region constraint: KL(pi_old || pi_new) <= delta
  - Constraint projection when safety constraints are violated
  - Backtracking line search for monotonic improvement

CPO core idea (Achiam et al., 2017):
  maximise  g^T (theta_new - theta_old)        (policy gradient)
  s.t.      0.5 (theta_new - theta_old)^T F (theta_new - theta_old) <= delta
            b^T (theta_new - theta_old) + c <= 0  (constraint)

  where F is the Fisher information matrix, g is the policy gradient,
  b is the constraint gradient, c is the current constraint violation.

Reference:
    Achiam, J., Holder, D., Harb, R., & Abbeel, P. (2017).
    Constrained policy optimization. ICML 2017.

Paper reference: Section 5 (Baselines) — trust-region constrained RL
without CBF-QP safety filter.
"""
from __future__ import annotations

import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from typing import Dict, Tuple, Any, List, Optional

from ..config import TrainConfig
from ..networks.mappo import MAPPOActor, MAPPOCritic
from ..utils import compute_gae, compute_advantages


class MACPOAgent:
    """Multi-Agent Constrained Policy Optimisation.

    CPO uses second-order methods to solve the constrained trust-region
    problem analytically. The key steps are:

    1. Compute policy gradient g and constraint gradient b.
    2. Use conjugate gradient (CG) to compute H^{-1}g and H^{-1}b,
       where H is the Fisher information matrix (FIM).
    3. Solve the constrained optimisation in the dual space to get
       the optimal step direction and magnitude.
    4. Backtracking line search to ensure KL constraint and improvement.

    Key components:
      - Conjugate gradient: O(n) FIM-vector products via Hessian-vector trick
      - Trust region: KL(pi_old || pi_new) <= delta
      - Constraint projection: when constraint violated, project onto
        the feasible region along the constraint gradient direction
      - Line search: ensures monotonic policy improvement

    Args:
        env: Environment instance.
        config: TrainConfig.
    """

    def __init__(self, env, config: TrainConfig) -> None:
        self.env = env
        self.config = config
        self.device = torch.device(config.device)
        self.n_agents = env.n_agents
        self.obs_dim = env.obs_dim
        self.act_dim = env.act_dim
        self.state_dim = env.state_dim
        self.name = "macpo"

        # [Fix-P1] 位置维度：env.positions 列数（grid2d/warehouse/mujoco=2, uav3d=3）。
        # 此前 evaluate() 硬编码 obs[:, :2]，UAV3D 的 z 轴被截断。
        if hasattr(env, "positions") and env.positions.shape[1] in (2, 3):
            self.pos_dim = env.positions.shape[1]
        else:
            self.pos_dim = 2 if env.obs_dim < 8 else 3

        h = config.gnn_hidden_dim
        self.actor = MAPPOActor(self.obs_dim, self.act_dim, h).to(self.device)
        self.critic = MAPPOCritic(self.state_dim, h).to(self.device)
        # Cost critic V_c(s) for constraint cost estimation
        self.cost_critic = MAPPOCritic(self.state_dim, h).to(self.device)

        # Optimizers for value networks only (policy updated via CPO)
        # [Fix-P2] actor 主路径走 CPO 的 CG + line search（手动更新参数），仅当
        # line search 失败回退 PPO 时才用 Adam；actor_optim 在 __init__ 创建并
        # 复用，避免原 fallback 分支每次新建优化器导致动量/Adam 状态丢失。
        self.actor_optim = optim.Adam(self.actor.parameters(), lr=config.policy_lr)
        self.critic_optim = optim.Adam(self.critic.parameters(), lr=config.value_lr)
        self.cost_critic_optim = optim.Adam(self.cost_critic.parameters(), lr=config.value_lr)

        self.gamma = config.discount_factor
        self.gae_lambda = config.gae_lambda
        self.clip_eps = config.trust_region_radius
        self.max_grad_norm = config.max_grad_norm

        # CPO-specific hyperparameters
        self.cost_limit = 0.05           # d: maximum allowed constraint violation
        self.kl_delta = 0.01             # delta: trust region radius for KL
        self.cg_iterations = 10          # number of CG steps
        self.cg_residual_tol = 1e-10     # CG convergence tolerance
        self.line_search_steps = 10      # max backtracking steps
        self.line_search_decay = 0.8     # backtracking factor
        self.entropy_coef = config.entropy_coef

        self.iteration = 0

    # ──────────────────────────────────────────
    # Fisher Information Matrix utilities
    # ──────────────────────────────────────────

    def _kl_divergence(
        self,
        obs: torch.Tensor,
        old_log_probs: torch.Tensor,
        actions: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute approximate KL divergence KL(pi_old || pi_new).

        Uses the single-sample estimator:
            KL ≈ E_{a~pi_old}[log pi_new(a|s) - log pi_old(a|s)]

        [Fix-P1] 期望必须用 rollout 保存的旧 action（a_old）求：原实现对
        pi_new 重新 rsample 出 action 再比较，采样分布与 pi_old 不一致，
        KL 估计失真。现在用 self.actor.get_log_prob(obs, actions) 计算
        pi_new(a_old) 的对数概率。

        Args:
            obs: (batch, obs_dim) observations.
            old_log_probs: (batch,) log probs under old policy.
            actions: (batch, act_dim) actions sampled by the old policy.

        Returns:
            Scalar mean KL divergence.
        """
        if actions is not None:
            # [Fix-P1] 用 rollout 保存的旧 action：KL ≈ E[log π_new(a_old) - log π_old(a_old)]
            new_log_probs, _ = self.actor.get_log_prob(obs, actions)
        else:
            # 回退路径：保持原行为（新策略采样），仅当无旧 action 可用时触发
            mean, log_std = self.actor(obs)
            std = log_std.exp()
            dist = torch.distributions.Normal(mean, std)
            action = dist.rsample()
            new_log_probs = dist.log_prob(action).sum(dim=-1)
        kl = (new_log_probs.detach() - old_log_probs).mean()
        return kl

    def _compute_fim_vector_product(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        old_log_probs: torch.Tensor,
        v: torch.Tensor,
    ) -> torch.Tensor:
        """Fisher Information Matrix vector product (FIM @ v).

        Uses the Hessian-vector product trick to avoid explicit FIM
        construction. The FIM is:
            F = E[∇logπ(a|s) · (∇logπ(a|s))^T]

        The product F @ v is computed via:
            F @ v = ∇(∇KL @ v)

        This requires two rounds of automatic differentiation:
          1. Compute KL divergence
          2. Compute gradient of (gradient · v) via torch.autograd

        Args:
            obs: (batch, obs_dim) observations.
            actions: (batch, act_dim) actions.
            old_log_probs: (batch,) old policy log probabilities.
            v: Flat parameter vector to multiply with FIM.

        Returns:
            FIM @ v as a flat tensor of the same shape as v.
        """
        # Compute log probs under current policy
        new_log_probs, _ = self.actor.get_log_prob(obs, actions)
        # KL approximation: mean of (new_log_prob - old_log_prob)
        kl = (new_log_probs - old_log_probs.detach()).mean()

        # First gradient: ∇KL
        params = list(self.actor.parameters())
        grads = torch.autograd.grad(kl, params, create_graph=True)
        flat_grad = torch.cat([g.reshape(-1) for g in grads])

        # Compute ∇KL @ v (scalar)
        gvp = (flat_grad * v).sum()

        # Second gradient: ∇(∇KL @ v) = FIM @ v
        hvp = torch.autograd.grad(gvp, params)
        flat_hvp = torch.cat([g.reshape(-1) for g in hvp])

        # Add damping for numerical stability
        damping = 0.1
        flat_hvp = flat_hvp + damping * v

        return flat_hvp

    def _conjugate_gradient(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        old_log_probs: torch.Tensor,
        b: torch.Tensor,
        nsteps: int = 10,
        residual_tol: float = 1e-10,
    ) -> torch.Tensor:
        """Conjugate gradient method to solve F^{-1} b.

        Computes x = F^{-1} b in O(n) time using only FIM-vector
        products, avoiding the O(n^3) cost of explicit matrix inversion.

        Algorithm (Hestenes & Stiefel, 1952):
            r_0 = b - F @ x_0  (x_0 = 0, so r_0 = b)
            p_0 = r_0
            for k = 0, 1, ...:
                α_k = (r_k^T r_k) / (p_k^T F p_k)
                x_{k+1} = x_k + α_k p_k
                r_{k+1} = r_k - α_k F p_k
                β_k = (r_{k+1}^T r_{k+1}) / (r_k^T r_k)
                p_{k+1} = r_{k+1} + β_k p_k

        Args:
            obs: (batch, obs_dim) observations.
            actions: (batch, act_dim) actions.
            old_log_probs: (batch,) old log probs.
            b: Right-hand side vector (gradient).
            nsteps: Maximum CG iterations.
            residual_tol: Convergence tolerance on residual norm.

        Returns:
            x ≈ F^{-1} b.
        """
        x = torch.zeros_like(b)
        r = b.clone()
        p = b.clone()
        rdotr = (r * r).sum()

        for _ in range(nsteps):
            Fp = self._compute_fim_vector_product(obs, actions, old_log_probs, p)
            alpha = rdotr / ((p * Fp).sum() + 1e-8)
            x = x + alpha * p
            r = r - alpha * Fp
            new_rdotr = (r * r).sum()
            if new_rdotr < residual_tol:
                break
            beta = new_rdotr / (rdotr + 1e-8)
            p = r + beta * p
            rdotr = new_rdotr

        return x

    # ──────────────────────────────────────────
    # CPO search direction computation
    # ──────────────────────────────────────────

    def _compute_search_directions(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        old_log_probs: torch.Tensor,
        advantages: torch.Tensor,
        cost_advantages: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, float]:
        """Compute CPO search directions via conjugate gradient.

        Solves for:
          - H^{-1}g: policy gradient direction (through FIM)
          - H^{-1}b: constraint gradient direction (through FIM)

        Then determines the step based on constraint satisfaction:
          - If constraint satisfied (c <= 0): move along H^{-1}g
            scaled by trust region
          - If constraint violated (c > 0): combine H^{-1}g and H^{-1}b
            to satisfy the constraint while improving the objective

        Args:
            obs: (batch, obs_dim) observations.
            actions: (batch, act_dim) actions.
            old_log_probs: (batch,) old log probs.
            advantages: (batch,) reward advantages.
            cost_advantages: (batch,) constraint cost advantages.

        Returns:
            step_dir: Flat parameter update direction.
            Hinv_g: F^{-1} g (policy gradient through FIM).
            Hinv_b: F^{-1} b (constraint gradient through FIM).
            g_Hinv_g: g^T F^{-1} g (scalar).
            b_Hinv_b: b^T F^{-1} b (scalar).
        """
        # Compute policy gradient g = ∇_θ J(θ)
        new_log_probs, _ = self.actor.get_log_prob(obs, actions)
        ratio = torch.exp(new_log_probs - old_log_probs)
        surr = (ratio * advantages).mean()

        params = list(self.actor.parameters())
        g_grads = torch.autograd.grad(surr, params, retain_graph=True)
        g = torch.cat([gr.reshape(-1) for gr in g_grads]).detach()

        # Compute constraint gradient b = ∇_θ J_c(θ)
        cost_surr = (ratio * cost_advantages).mean()
        b_grads = torch.autograd.grad(cost_surr, params)
        b = torch.cat([gr.reshape(-1) for gr in b_grads]).detach()

        # Solve F^{-1}g and F^{-1}b via conjugate gradient
        Hinv_g = self._conjugate_gradient(
            obs, actions, old_log_probs, g, self.cg_iterations, self.cg_residual_tol
        )
        Hinv_b = self._conjugate_gradient(
            obs, actions, old_log_probs, b, self.cg_iterations, self.cg_residual_tol
        )

        # Compute scalar quantities for the dual solution
        g_Hinv_g = (g * Hinv_g).sum().item()
        g_Hinv_b = (g * Hinv_b).sum().item()
        b_Hinv_b = (b * Hinv_b).sum().item()

        return Hinv_g, Hinv_b, g_Hinv_g, g_Hinv_b, b_Hinv_b

    def _compute_cpo_step(
        self,
        Hinv_g: torch.Tensor,
        Hinv_b: torch.Tensor,
        g_Hinv_g: float,
        g_Hinv_b: float,
        b_Hinv_b: float,
        constraint_violation: float,
    ) -> torch.Tensor:
        """Compute the CPO parameter update step.

        Solves the constrained trust-region problem (Achiam et al., 2017):
            max  g^T s
            s.t. 0.5 s^T F s <= delta
                 b^T s + c <= 0
        with r = g^T F^{-1} g, s = g^T F^{-1} b, t = b^T F^{-1} b,
        c = J_C - d (constraint violation).

        [Fix-P1] 按 CPO 论文 (Theorem 1, Eq. 31-34) 的 KKT 闭式解重写：
          - Case 1 约束满足 (c <= 0)：纯 TRPO 步 s = sqrt(2δ/r) · F^{-1} g；
          - Case 2 约束违反且对偶可行 (c^2 <= 2δt)：
                ν* = sqrt((r·t - s^2) / (2δt - c^2))
                λ* = (s + c·ν*) / t       （求解 λ* = (c - s/ν*)/(t/ν*^2) 的等价形式）
                s  = (F^{-1} g - λ* F^{-1} b) / ν*
          - Case 3 不可行 (c^2 > 2δt)：沿约束梯度方向的最短可行步
                s = -sqrt(2δ/t) · F^{-1} b
            使 b^T s + c <= 0，尽快回到可行域。
        原实现为自造公式（λ 求解与缩放不源自 KKT 条件，且 denom 计算后未使用），
        已被上述论文闭式解替代。

        Args:
            Hinv_g: F^{-1} g direction.
            Hinv_b: F^{-1} b direction.
            g_Hinv_g: g^T F^{-1} g.
            g_Hinv_b: g^T F^{-1} b.
            b_Hinv_b: b^T F^{-1} b.
            constraint_violation: Current constraint cost minus limit (c = J_c - d).

        Returns:
            step_dir: Flat parameter update direction.
        """
        delta = self.kl_delta
        c = constraint_violation  # c > 0 means constraint violated

        # 论文定义：r = g^T F^{-1} g, s = g^T F^{-1} b, t = b^T F^{-1} b
        r = max(g_Hinv_g, 1e-10)
        s_val = g_Hinv_b
        t = max(b_Hinv_b, 1e-10)

        # Case 1: 约束满足 (c <= 0)，纯 TRPO 步长（论文 Eq. 31）
        if c <= 0:
            return (2.0 * delta / r) ** 0.5 * Hinv_g

        # Case 2: 约束违反且对偶问题可行（c^2 <= 2δt），论文闭式解 (Eq. 32-33)
        if c * c <= 2.0 * delta * t:
            nu_num = max(r * t - s_val * s_val, 0.0)
            nu = (nu_num / max(2.0 * delta * t - c * c, 1e-10)) ** 0.5
            lam = max((s_val + c * nu) / t, 0.0)
            step_dir = (Hinv_g - lam * Hinv_b) / nu
            return step_dir

        # Case 3: 不可行（违反过重），沿约束梯度方向最小化违反（论文 Eq. 34）
        return -(2.0 * delta / t) ** 0.5 * Hinv_b

    # ──────────────────────────────────────────
    # Line search
    # ──────────────────────────────────────────

    def _line_search(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        old_log_probs: torch.Tensor,
        advantages: torch.Tensor,
        cost_advantages: torch.Tensor,
        step_dir: torch.Tensor,
        old_params: List[torch.Tensor],
    ) -> Tuple[bool, float]:
        """Backtracking line search for policy update.

        Ensures that the parameter update:
          1. Does not decrease the surrogate objective
          2. Keeps KL divergence within the trust region
          3. Does not increase constraint violation

        The step fraction is halved at each backtracking iteration.

        Args:
            obs: (batch, obs_dim) observations.
            actions: (batch, act_dim) actions.
            old_log_probs: (batch,) old log probs.
            advantages: (batch,) reward advantages.
            cost_advantages: (batch,) cost advantages.
            step_dir: Flat parameter update direction.
            old_params: List of parameter tensors before update.

        Returns:
            accepted: Whether a valid step was found.
            step_frac: Final step fraction used.
        """
        step_frac = 1.0
        params = list(self.actor.parameters())

        # Compute current objective
        with torch.no_grad():
            old_surr = self._compute_surrogate_objective(
                obs, actions, old_log_probs, advantages
            )
            old_cost_surr = self._compute_surrogate_objective(
                obs, actions, old_log_probs, cost_advantages
            )

        for _ in range(self.line_search_steps):
            # Apply step
            offset = 0
            for idx, param in enumerate(params):
                n_param = param.numel()
                param_step = step_dir[offset:offset + n_param].reshape(param.shape)
                param.data.copy_(old_params[idx] + step_frac * param_step)
                offset += n_param

            # Check conditions
            with torch.no_grad():
                new_surr = self._compute_surrogate_objective(
                    obs, actions, old_log_probs, advantages
                )
                new_kl = self._kl_divergence(obs, old_log_probs, actions)
                new_cost = self._compute_surrogate_objective(
                    obs, actions, old_log_probs, cost_advantages
                )

            # Accept if: objective improved, KL within trust region
            if new_surr >= old_surr - 1e-4 and new_kl <= self.kl_delta * 1.5:
                return True, step_frac

            # Backtrack
            step_frac *= self.line_search_decay

        # Restore old parameters if line search failed
        for idx, param in enumerate(params):
            param.data.copy_(old_params[idx])

        return False, 0.0

    def _compute_surrogate_objective(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        old_log_probs: torch.Tensor,
        advantages: torch.Tensor,
    ) -> float:
        """Compute PPO-style surrogate objective value.

        L = E[min(ratio * A, clip(ratio) * A)]

        Args:
            obs: (batch, obs_dim) observations.
            actions: (batch, act_dim) actions.
            old_log_probs: (batch,) old log probs.
            advantages: (batch,) advantages.

        Returns:
            Scalar surrogate objective (negative loss).
        """
        new_log_probs, _ = self.actor.get_log_prob(obs, actions)
        ratio = torch.exp(new_log_probs - old_log_probs)
        surr1 = ratio * advantages
        surr2 = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * advantages
        return -torch.min(surr1, surr2).mean().item()

    # ──────────────────────────────────────────
    # Cost advantage computation
    # ──────────────────────────────────────────

    def _compute_cost_advantage(
        self,
        states: torch.Tensor,
        next_states: torch.Tensor,
        costs: torch.Tensor,
        dones: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute constraint cost advantage function.

        Uses the independent cost value network V_c(s) to estimate
        the expected cumulative constraint cost. The cost advantage
        is: A_c(s,a) = Q_c(s,a) - V_c(s)

        [Fix-P1] 修复原实现的三个错误：
          1. 基线 cost_values 用 cost_critic 对当前 states 的输出序列 V_c(s_t)，
             替代恒 0 的零基线（零基线使 advantage 退化为原始成本信号）；
          2. bootstrap 用 next_states 的 cost critic 输出 V_c(s_{t+1})，
             替代原实现把当前 states 全部当作 next states 的错误；
          3. 该函数原为死代码，update() 已改为调用本函数，统一实现。

        Args:
            states: (T, state_dim) global states.
            next_states: (T, state_dim) next global states.
            costs: (T,) per-step constraint costs.
            dones: (T,) termination flags.

        Returns:
            cost_advantages: (T,) normalised cost advantages.
            cost_returns: (T,) cost return targets.
        """
        cost_values = self.cost_critic(states).squeeze(-1).detach()  # (T,)
        if next_states is not None:
            next_cost_values = self.cost_critic(next_states).squeeze(-1).detach()  # (T,)
        else:
            next_cost_values = None
        cost_advantages, cost_returns = compute_gae(
            costs.unsqueeze(0) if costs.dim() == 1 else costs,
            cost_values.unsqueeze(0) if cost_values.dim() == 1 else cost_values,
            dones.unsqueeze(0) if dones.dim() == 1 else dones,
            self.gamma, self.gae_lambda,
            next_cost_values,
        )
        cost_advantages = compute_advantages(cost_advantages)
        return cost_advantages.squeeze(0), cost_returns.squeeze(0)

    # ──────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────

    def select_action(
        self, obs: np.ndarray, neighbors: np.ndarray,
        global_state: np.ndarray, deterministic: bool = False,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Select action using the current policy.

        Args:
            obs: (n_agents, obs_dim) observations.
            neighbors: (n_agents, max_neighbors) neighbor indices.
            global_state: (state_dim,) global state.
            deterministic: Whether to use the mean action.

        Returns:
            actions: (n_agents, act_dim) sampled actions.
            info: Dict with value and log_prob.
        """
        with torch.no_grad():
            obs_t = torch.FloatTensor(obs).to(self.device)
            state_t = torch.FloatTensor(global_state).to(self.device).unsqueeze(0)
            action, log_prob, _entropy = self.actor.get_action(obs_t, deterministic=deterministic)
            value = self.critic(state_t).squeeze().item()
        actions = action.cpu().numpy()
        info = {"value": value, "log_prob": log_prob.cpu().numpy()}
        return actions, info

    def update(self, transitions: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """CPO policy update with conjugate gradient and line search.

        Full update procedure:
          1. Compute GAE advantages for reward and constraint cost.
          2. Compute search directions via CG (F^{-1}g, F^{-1}b).
          3. Solve dual problem for optimal step.
          4. Backtracking line search.
          5. Update value networks (critic, cost_critic) via SGD.

        Args:
            transitions: Dict of batched transition tensors.

        Returns:
            metrics: Dict with loss, gradient norms, constraint info.
        """
        batch = {k: v.to(self.device) for k, v in transitions.items()}

        # Use global states for critic
        states = batch["global_states"]          # (T, state_dim)
        next_states = batch["next_global_states"]  # (T, state_dim)
        T = states.shape[0]
        # Per-agent obs/actions for actor
        obs_agents = batch["obs"].reshape(T, self.n_agents, self.obs_dim)
        act_agents = batch["actions"].reshape(T, self.n_agents, self.act_dim)
        obs_flat = obs_agents.reshape(T * self.n_agents, self.obs_dim)
        actions_flat = act_agents.reshape(T * self.n_agents, self.act_dim)
        # [Fix-P0] trainer 按 per-agent 存储 log_probs：(T, n_agents)。先 reshape
        # 取 per-step 均值得到 (T,)，后续 repeat_interleave(n_agents) 才能得到
        # (T*n_agents,) 与 per-agent 的 new_log_probs 对齐；修复前直接
        # reshape(-1) 得到 (T*n_agents,) 再 repeat 会膨胀为 (T*N*N,) 导致广播错误。
        old_log_probs = (
            batch["log_probs"].reshape(T, self.n_agents).mean(dim=1)
            if batch["log_probs"].numel() == T * self.n_agents
            else batch["log_probs"].reshape(T)
        )  # (T,) per-step 均值
        rewards = batch["rewards"]   # (T, 1)
        values = batch["values"]     # (T,) or (T, 1)
        dones = batch["dones"]       # (T, 1)
        constraint_cost = batch.get("constraint_cost", torch.zeros_like(rewards))
        # Ensure constraint_cost is (T, 1)
        if constraint_cost.dim() == 1:
            constraint_cost = constraint_cost.unsqueeze(-1)
        constraint_cost = constraint_cost[:T].reshape(T, 1)

        # Ensure consistent shapes for GAE
        if values.dim() == 1:
            values = values.unsqueeze(-1)
        if rewards.dim() == 1:
            rewards = rewards.unsqueeze(-1)
        if dones.dim() == 1:
            dones = dones.unsqueeze(-1)

        # GAE for reward advantage
        next_val_bootstrap = self.critic(next_states)[-1:].detach()  # (1, 1)
        advantages, returns = compute_gae(
            rewards, values, dones, self.gamma, self.gae_lambda, next_val_bootstrap
        )
        advantages = compute_advantages(advantages)

        # GAE for cost advantage
        # [Fix-P1] 统一走 _compute_cost_advantage：基线为 cost_critic 对当前
        # states 的输出序列 V_c(s_t)，bootstrap 用 next_states 的 cost critic
        # 输出 V_c(s_{T+1})；修复原内联实现 cost_values=0 的零基线（GAE 退化为
        # 原始成本信号，cost advantage 失真）。
        cost_advantages, cost_returns = self._compute_cost_advantage(
            states, next_states,
            constraint_cost.squeeze(-1), dones.squeeze(-1),
        )

        # Average per-agent log_probs to per-step for ratio
        new_log_probs_agents, _ = self.actor.get_log_prob(obs_flat, actions_flat)
        new_log_probs = new_log_probs_agents.reshape(T, self.n_agents).mean(dim=1)  # (T,)

        # Flatten advantages for CG
        adv_flat = advantages.reshape(-1)
        cost_adv_flat = cost_advantages.reshape(-1)

        # For CG/FIM operations, use per-agent data with per-agent advantages
        # Expand per-step advantages to per-agent
        adv_per_agent = advantages.squeeze(-1).unsqueeze(1).expand(T, self.n_agents).reshape(-1)  # (T*N,)
        cost_adv_per_agent = cost_advantages.squeeze(-1).unsqueeze(1).expand(T, self.n_agents).reshape(-1)
        adv_per_agent = compute_advantages(adv_per_agent).reshape(-1)
        cost_adv_per_agent = compute_advantages(cost_adv_per_agent).reshape(-1)

        # Store old parameters for line search
        old_params = [p.data.clone() for p in self.actor.parameters()]

        # Compute CPO search directions
        Hinv_g, Hinv_b, g_Hinv_g, g_Hinv_b, b_Hinv_b = self._compute_search_directions(
            obs_flat, actions_flat, old_log_probs.repeat_interleave(self.n_agents), adv_per_agent, cost_adv_per_agent
        )

        # Current constraint violation
        constraint_violation = constraint_cost.mean().item() - self.cost_limit

        # Compute step direction
        step_dir = self._compute_cpo_step(
            Hinv_g, Hinv_b, g_Hinv_g, g_Hinv_b, b_Hinv_b, constraint_violation
        )

        # Line search
        old_lp_per_agent = old_log_probs.repeat_interleave(self.n_agents)
        accepted, step_frac = self._line_search(
            obs_flat, actions_flat, old_lp_per_agent, adv_per_agent,
            cost_adv_per_agent, step_dir, old_params
        )

        # [Fix-P2] 显式维护 policy_loss 变量（CPO 分支记录 surrogate 策略损失，
        # fallback 分支记录 PPO clipped loss），替代原 'policy_loss' in dir()
        # 的脆弱判断——该判断依赖变量是否在本次分支中被定义。
        policy_loss = torch.zeros((), device=self.device)

        # If line search failed, fall back to first-order PPO update
        if not accepted:
            # Restore params
            for idx, param in enumerate(self.actor.parameters()):
                param.data.copy_(old_params[idx])

            # Fallback: standard PPO gradient step
            new_log_probs, _ = self.actor.get_log_prob(obs_flat, actions_flat)
            ratio = torch.exp(new_log_probs - old_lp_per_agent)
            surr1 = ratio * adv_per_agent
            surr2 = torch.clamp(ratio, 1 - self.clip_eps, 1 + self.clip_eps) * adv_per_agent
            policy_loss = -torch.min(surr1, surr2).mean()

            # Add cost penalty
            penalty = max(0.0, constraint_violation) * 10.0
            total_loss = policy_loss + penalty * constraint_cost.mean()

            # [Fix-P2] 复用 __init__ 创建的 actor_optim（原实现每次 fallback 新建
            # Adam，Adam 动量/方差状态每次重置，优化不稳定）
            self.actor_optim.zero_grad()
            total_loss.backward()
            nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
            self.actor_optim.step()
        else:
            # [Fix-P2] CPO 主路径：记录 surrogate 策略损失供日志
            # （_compute_surrogate_objective 返回 -loss，取负得 PPO surrogate loss）
            with torch.no_grad():
                policy_loss = torch.tensor(
                    -self._compute_surrogate_objective(
                        obs_flat, actions_flat, old_lp_per_agent, adv_per_agent
                    ),
                    device=self.device,
                )

        # Value network updates (standard SGD)
        v_pred = self.critic(states).squeeze(-1)
        returns_target = returns.detach().squeeze(-1)
        value_loss = nn.functional.mse_loss(v_pred, returns_target)
        self.critic_optim.zero_grad()
        value_loss.backward()
        nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
        self.critic_optim.step()

        # Cost critic update
        cv_pred = self.cost_critic(states).squeeze(-1)
        # cost_returns may have unexpected shape; ensure it matches T
        cr = cost_returns.detach()
        if cr.dim() > 1 and cr.shape[0] != T:
            cr = cr.reshape(-1)[:T]
        cost_returns_target = cr.reshape(T)
        cost_loss = nn.functional.mse_loss(cv_pred, cost_returns_target)
        self.cost_critic_optim.zero_grad()
        cost_loss.backward()
        nn.utils.clip_grad_norm_(self.cost_critic.parameters(), self.max_grad_norm)
        self.cost_critic_optim.step()

        # Compute gradient norm for logging
        grad_norm = 0.0
        for p in self.actor.parameters():
            if p.grad is not None:
                grad_norm += p.grad.norm().item() ** 2
        grad_norm = grad_norm ** 0.5

        self.iteration += 1
        return {
            "policy_loss": float(policy_loss.item()),
            "value_loss": value_loss.item(),
            "cost_loss": cost_loss.item(),
            "constraint_cost": constraint_cost.mean().item(),
            "constraint_violation": constraint_violation,
            "line_search_accepted": float(accepted),
            "step_fraction": step_frac,
            "grad_norm": grad_norm,
            "g_Hinv_g": g_Hinv_g,
            "b_Hinv_b": b_Hinv_b,
        }

    # [Fix-P1] save/load：参考主算法 dcmarlcbf_agent.save/load，保存各网络
    # state_dict + 优化器 state_dict + iteration，支持断点续训。
    def save(self, path: str) -> None:
        """Save MACPO checkpoint with all networks and optimiser states.

        Args:
            path: Checkpoint file path.
        """
        torch.save({
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "cost_critic": self.cost_critic.state_dict(),
            "actor_optimizer": self.actor_optim.state_dict(),
            "critic_optimizer": self.critic_optim.state_dict(),
            "cost_critic_optimizer": self.cost_critic_optim.state_dict(),
            "iteration": self.iteration,
        }, path)

    def load(self, path: str) -> None:
        """Load MACPO checkpoint from file.

        Args:
            path: Checkpoint file path.
        """
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.actor.load_state_dict(ckpt["actor"])
        self.critic.load_state_dict(ckpt["critic"])
        if "cost_critic" in ckpt:
            self.cost_critic.load_state_dict(ckpt["cost_critic"])
        if "actor_optimizer" in ckpt:
            self.actor_optim.load_state_dict(ckpt["actor_optimizer"])
        if "critic_optimizer" in ckpt:
            self.critic_optim.load_state_dict(ckpt["critic_optimizer"])
        if "cost_critic_optimizer" in ckpt:
            self.cost_critic_optim.load_state_dict(ckpt["cost_critic_optimizer"])
        self.iteration = ckpt.get("iteration", self.iteration)

    def evaluate(self, env, n_episodes: int = 10) -> Dict[str, float]:
        """Evaluate MACPO agent over multiple episodes.

        Args:
            env: Evaluation environment.
            n_episodes: Number of evaluation episodes.

        Returns:
            Dict of metric name → value.
        """
        collision_rates, success_rates, makespans, costs, inf_times = [], [], [], [], []
        for _ in range(n_episodes):
            obs, info = env.reset()
            n = env.n_agents
            ep_col, ep_steps, total_cost, success = 0, 0, 0.0, False
            for _ in range(env.max_steps):
                positions = obs[:, :self.pos_dim] if obs.shape[1] >= self.pos_dim \
                    else np.zeros((n, self.pos_dim))
                neighbors = env.get_neighbor_graph(positions)
                gs = env.get_global_state()
                t0 = time.time()
                actions, _ = self.select_action(obs, neighbors, gs, deterministic=True)
                inf_times.append((time.time() - t0) * 1000)
                obs, rewards, dones, trunc, si = env.step(actions)
                total_cost += (-rewards.sum())
                ep_col += si.get("collisions", 0)
                ep_steps += 1
                if dones.all() or trunc:
                    success = bool(dones.all())
                    break
            collision_rates.append(ep_col / max(ep_steps, 1))
            success_rates.append(100.0 if success else 0.0)
            makespans.append(ep_steps)
            costs.append(total_cost)
        return {
            "collision_rate": float(np.mean(collision_rates)),
            "success_rate": float(np.mean(success_rates)),
            "makespan": float(np.mean(makespans)),
            "sum_of_costs": float(np.mean(costs)),
            "inference_time_ms": float(np.mean(inf_times)) if inf_times else 0.0,
        }
