"""Analytical CBF-QP safety filter solver."""



from __future__ import annotations

import torch
from typing import Optional, Tuple


class CBFQPSolver:
    """Analytical CBF-QP solver for single-constraint safety filtering.

    Solves:
        min  (a - a_nom)^T P (a - a_nom)
        s.t. Lf_h + Lg_h @ a >= -alpha(h)

    where:
        Lf_h  = (dh/ds) f(s)          – Lie derivative along drift
        Lg_h  = (dh/ds) g(s)          – Lie derivative along input
        alpha = class-K function of h  – CBF decay rate

    For single-constraint QP, the analytical solution is:
        - If constraint already satisfied by a_nom: a* = a_nom
        - Otherwise: project a_nom onto the constraint boundary

    Args:
        n_agents: Number of agents.
        action_dim: Action dimension per agent (default: 2).
    """

    def __init__(
        self,
        n_agents: int,
        action_dim: int = 2,
    ) -> None:
        self.n_agents = n_agents
        self.action_dim = action_dim

    def solve(
        self,
        a_nom: torch.Tensor,
        h_value: torch.Tensor,
        dh_ds_f: torch.Tensor,
        dh_ds_g: torch.Tensor,
        alpha_h: torch.Tensor,
        P: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Solve CBF-QP for all agents in batch.

        Args:
            a_nom: (batch, n_agents, act_dim) - nominal actions from policy.
            h_value: (batch, n_agents) - CBF values h(s); kept for logging
                and interface compatibility (not read by the current
                analytical solvers).
            dh_ds_f: (batch, n_agents) - Lie derivative Lf h = (dh/ds) f(s).
            dh_ds_g: (batch, n_agents, act_dim) - Lie derivative Lg h = (dh/ds) g(s).
            alpha_h: (batch, n_agents) - alpha(h(s)), class-K function value.
            P: (batch, n_agents, act_dim, act_dim) - weighting matrix, or None
               for identity weighting.

        Returns:
            a_star: (batch, n_agents, act_dim) - safe actions.
            slack: (batch, n_agents) - slack variable values (0 if feasible).
        """
        B, N, A = a_nom.shape

        # Default weighting matrix: identity
        if P is None:
            # For identity P, the projection simplifies
            return self._solve_analytical_identity(
                a_nom, h_value, dh_ds_f, dh_ds_g, alpha_h
            )
        else:
            return self._solve_analytical_weighted(
                a_nom, h_value, dh_ds_f, dh_ds_g, alpha_h, P
            )

    def _solve_analytical_identity(
        self,
        a_nom: torch.Tensor,
        h_value: torch.Tensor,
        dh_ds_f: torch.Tensor,
        dh_ds_g: torch.Tensor,
        alpha_h: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Analytical solution with P = I (identity weighting).

        The QP becomes:
            min  ||a - a_nom||^2
            s.t. Lg_h @ a >= -alpha_h - Lf_h

        Let b = -alpha_h - Lf_h  (constraint: Lg_h @ a >= b)
        Let residual = Lg_h @ a_nom - b

        If residual >= 0: constraint satisfied → a* = a_nom
        Else: project onto constraint boundary:
              a* = a_nom + (residual / ||Lg_h||^2) * Lg_h

        With relaxation slack (Theorem 2 proof):
            If Lg_h = 0 (singular), use slack to maintain feasibility.
        """
        B, N, A = a_nom.shape

        # Constraint boundary: b = -alpha_h - Lf_h
        b = -alpha_h - dh_ds_f  # (B, N)

        # Residual: how much the nominal action satisfies the constraint
        # Lg_h @ a_nom: (B, N, A) . (B, N, A) → (B, N)
        Lg_a_nom = (dh_ds_g * a_nom).sum(dim=-1)  # (B, N)
        residual = Lg_a_nom - b                     # (B, N)

        # Check if constraint is satisfied
        feasible = residual >= 0  # (B, N)

        # ||Lg_h||^2 for projection
        Lg_norm_sq = (dh_ds_g * dh_ds_g).sum(dim=-1)  # (B, N)

        # Compute correction: delta = (residual / ||Lg_h||^2) * Lg_h
        # Only apply where infeasible AND Lg_h is non-zero
        eps = 1e-8
        singular_eps = 10 * eps
        max_scale = 10.0
        safe_Lg_norm = Lg_norm_sq.clamp(min=eps)
        correction_scale = (residual / safe_Lg_norm).clamp(min=-max_scale, max=0.0)  # (B, N)
        # correction_scale is negative when infeasible, clamped to [-max_scale, 0]

        # Correction vector
        correction = correction_scale.unsqueeze(-1) * dh_ds_g  # (B, N, A)

        # Handle singular case: Lg_h ≈ 0 but constraint violated
        singular_infeasible = (~feasible) & (Lg_norm_sq < singular_eps)
        slack = torch.zeros(B, N, device=a_nom.device, dtype=a_nom.dtype)

        if singular_infeasible.any():
            slack_val = (-residual).clamp(min=0.0)
            slack = torch.where(singular_infeasible, slack_val, slack)

        # Safe action: a* = a_nom - correction (correction_scale is negative)
        a_star = a_nom - correction  # (B, N, A)

        if singular_infeasible.any():
            a_star = torch.where(
                singular_infeasible.unsqueeze(-1).expand_as(a_star),
                torch.zeros_like(a_star),
                a_star,
            )

        return a_star, slack

    def _solve_analytical_weighted(
        self,
        a_nom: torch.Tensor,
        h_value: torch.Tensor,
        dh_ds_f: torch.Tensor,
        dh_ds_g: torch.Tensor,
        alpha_h: torch.Tensor,
        P: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Analytical solution with general P >> 0 (weighted norm).

        The QP becomes:
            min  (a - a_nom)^T P (a - a_nom)
            s.t. Lg_h @ a >= b  where b = -alpha_h - Lf_h

        KKT conditions give:
            2P(a - a_nom) = Lg_h^T * mu    (mu >= 0, complementary slackness)
            a = a_nom + (mu/2) * P^{-1} Lg_h^T

        Substituting into constraint (active when infeasible):
            Lg_h @ [a_nom + (mu/2) P^{-1} Lg_h^T] = b
            mu/2 = (b - Lg_h @ a_nom) / (Lg_h @ P^{-1} @ Lg_h^T)

        So: a* = a_nom + [(b - Lg_h @ a_nom) / (Lg_h P^{-1} Lg_h^T)] P^{-1} Lg_h^T
        """
        B, N, A = a_nom.shape

        # Constraint boundary
        b = -alpha_h - dh_ds_f  # (B, N)

        # Compute P^{-1} Lg_h^T via solving P x = Lg_h^T
        # P: (B, N, A, A), Lg_h: (B, N, A) → Lg_h.unsqueeze(-1): (B, N, A, 1)
        Lg_h_col = dh_ds_g.unsqueeze(-1)  # (B, N, A, 1)

        # Use torch.linalg.solve for numerical stability
        # P_inv_Lg: (B, N, A, 1)
        try:
            P_inv_Lg = torch.linalg.solve(P, Lg_h_col)  # (B, N, A, 1)
        except RuntimeError:
            # Fallback: add regularisation
            P_reg = P + 1e-6 * torch.eye(A, device=P.device, dtype=P.dtype)
            P_inv_Lg = torch.linalg.solve(P_reg, Lg_h_col)

        P_inv_Lg = P_inv_Lg.squeeze(-1)  # (B, N, A)

        # Denominator: Lg_h @ P^{-1} @ Lg_h^T = Lg_h . P_inv_Lg
        denom = (dh_ds_g * P_inv_Lg).sum(dim=-1)  # (B, N)

        # Numerator: b - Lg_h @ a_nom
        Lg_a_nom = (dh_ds_g * a_nom).sum(dim=-1)  # (B, N)
        numer = b - Lg_a_nom                        # (B, N)

        # Feasibility check
        feasible = (Lg_a_nom - b) >= 0  # equivalently: numer <= 0

        # Compute multiplier (only for infeasible cases)
        eps = 1e-8
        singular_eps = 10 * eps
        max_scale = 10.0
        safe_denom = denom.clamp(min=eps)
        mu = (numer / safe_denom).clamp(min=0.0, max=max_scale)

        # Correction: a* = a_nom + mu * P^{-1} Lg_h^T
        correction = mu.unsqueeze(-1) * P_inv_Lg  # (B, N, A)
        a_star = a_nom + correction

        # For feasible cases, a* = a_nom
        a_star = torch.where(
            feasible.unsqueeze(-1).expand_as(a_star),
            a_nom,
            a_star,
        )

        # Slack for singular cases
        slack = torch.zeros(B, N, device=a_nom.device, dtype=a_nom.dtype)
        singular_infeasible = (~feasible) & (denom < singular_eps)
        if singular_infeasible.any():
            slack = torch.where(
                singular_infeasible,
                (-numer).clamp(min=0.0),
                slack,
            )
            a_star = torch.where(
                singular_infeasible.unsqueeze(-1).expand_as(a_star),
                torch.zeros_like(a_star),
                a_star,
            )

        return a_star, slack


