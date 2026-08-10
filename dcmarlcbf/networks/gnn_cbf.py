"""Adaptive GNN-based control barrier function."""



from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict


# ──────────────────────────────────────────────
# Multi-head attention with edge features
# ──────────────────────────────────────────────

class MultiHeadAttention(nn.Module):
    """Multi-head attention with edge features.

    Attention coefficients are edge-conditioned:
        α_ij = softmax_j( MLP([q_i ‖ k_j ‖ e_ij]) )

    Edge features encode relative position and velocity:
        e_ij = MLP_enc([Δp_ij ‖ Δv_ij])                                (Eq.9)

    Args:
        edge_dim: Dimension of edge features e_ij.
        n_heads: Number of attention heads.
        negative_slope: LeakyReLU negative slope.
    """

    def __init__(
        self,
        edge_dim: int,
        n_heads: int = 4,
        negative_slope: float = 0.2,
        edge_input_dim: int = 4,
    ) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.edge_dim = edge_dim
        assert edge_dim % n_heads == 0, (
            f"edge_dim ({edge_dim}) must be divisible by n_heads ({n_heads})"
        )
        self.head_dim = edge_dim // n_heads

        # Edge MLP: Eq.(9) — maps raw [Δp ‖ Δv] to edge features
        self.edge_mlp = nn.Sequential(
            nn.Linear(edge_input_dim, edge_dim),
            nn.ReLU(inplace=True),
            nn.Linear(edge_dim, edge_dim),
        )

        # Attention logit MLP: [q ‖ k ‖ e] → scalar per head
        attn_input_dim = self.head_dim * 3
        self.attn_mlp = nn.Sequential(
            nn.Linear(attn_input_dim, self.head_dim),
            nn.LeakyReLU(negative_slope),
            nn.Linear(self.head_dim, 1),
        )

    def forward(
        self,
        h_i: torch.Tensor,
        h_j: torch.Tensor,
        edge_features: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute attention-weighted aggregation with edge features.

        Args:
            h_i: (batch, edge_dim) – centre node features.
            h_j: (batch, max_neighbors, edge_dim) – neighbour features.
            edge_features: (batch, max_neighbors, 2*pos_dim) – [Δp_ij ‖ Δv_ij].
            mask: (batch, max_neighbors) – True where neighbour is valid.

        Returns:
            out: (batch, edge_dim) – attention-aggregated neighbour info.
        """
        B, M, D = h_j.shape
        n_h = self.n_heads
        d_h = self.head_dim

        # Eq.(9): compute edge features
        e_ij = self.edge_mlp(edge_features)                        # (B, M, edge_dim)

        # Split into per-head chunks
        q_i = h_i.view(B, n_h, d_h)                               # (B, n_h, d_h)
        k_j = h_j.view(B, M, n_h, d_h)                            # (B, M, n_h, d_h)
        e_ij_h = e_ij.view(B, M, n_h, d_h)                        # (B, M, n_h, d_h)

        # Expand q_i to match neighbours
        q_i_exp = q_i.unsqueeze(1).expand_as(k_j)                  # (B, M, n_h, d_h)

        attn_input = torch.cat([q_i_exp, k_j, e_ij_h], dim=-1)     # (B, M, n_h, 3*d_h)
        attn_logits = self.attn_mlp(attn_input).squeeze(-1)        # (B, M, n_h)

        # Mask out padding neighbours
        if mask is not None:
            mask_bool = mask.bool() if not mask.dtype == torch.bool else mask
            attn_logits = attn_logits.masked_fill(
                ~mask_bool.unsqueeze(-1), float("-inf")
            )

        # Softmax over neighbours
        attn_weights = F.softmax(attn_logits, dim=1)               # (B, M, n_h)
        attn_weights = attn_weights.nan_to_num(0.0)

        # Weighted sum of neighbour features
        weighted = (attn_weights.unsqueeze(-1) * k_j).sum(dim=1)   # (B, n_h, d_h)
        out = weighted.reshape(B, D)
        return out


# ──────────────────────────────────────────────
# GNN Message-passing layer
# ──────────────────────────────────────────────

class GNNMessageLayer(nn.Module):
    """Single message-passing layer with edge-conditioned attention.

    Implements:
        Eq.(10): alpha_ij = softmax_j( MLP([q_i || k_j || e_ij]) )
        Eq.(11): h_i' = LayerNorm(h_i + sum_j alpha_ij * h_j)

    The message is the attention-weighted key (rather than the phi
    message MLP of Eq.10). message_mlp is currently unused; a strict
    Eq.10 implementation would require refactoring
    MultiHeadAttention.forward to also return attn_weights and
    weighted-sum the phi outputs.

    Args:
        edge_dim: Node/edge feature dimension.
        n_heads: Number of attention heads.
    """

    def __init__(
        self,
        edge_dim: int,
        n_heads: int = 4,
        edge_input_dim: int = 4,
    ) -> None:
        super().__init__()
        self.attention = MultiHeadAttention(
            edge_dim=edge_dim,
            n_heads=n_heads,
            edge_input_dim=edge_input_dim,
        )
        self.layer_norm = nn.LayerNorm(edge_dim)

    def forward(
        self,
        h_i: torch.Tensor,
        h_j: torch.Tensor,
        edge_features: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            h_i: (batch, edge_dim) – centre node features at layer l.
            h_j: (batch, max_neighbors, edge_dim) – neighbour features.
            edge_features: (batch, max_neighbors, 2*pos_dim) – [Δp_ij ‖ Δv_ij].
            mask: (batch, max_neighbors) – True for valid neighbours.

        Returns:
            h_new: (batch, edge_dim) – updated node features at layer l+1.
        """
        agg = self.attention(h_i, h_j, edge_features, mask)        # (B, edge_dim)
        return self.layer_norm(agg + h_i)


# ──────────────────────────────────────────────
# Main GNN-CBF module
# ──────────────────────────────────────────────

class GNNCBF(nn.Module):
    """Adaptive GNN-based Control Barrier Function.

    Implements Eq.(10)–(13) in method.tex:
      - L-layer edge-conditioned graph attention network
      - Input: local obs o_i, neighbor obs {o_j}, relative pos/vel
      - Output: scalar correction Δh_i

    The full forward pass:
      1. Compute edge features: e_ij = MLP([Δp_ij ‖ Δv_ij])          (Eq.9)
      2. Embed observations into node features
      3. L layers of edge-conditioned message passing (Eq.10–11)
      4. Output MLP → Δh_i (Eq.12)

    Args:
        obs_dim: Dimension of each agent's local observation.
        edge_dim: Dimension of edge features (default: 8).
        n_heads: Number of attention heads (default: 4).
        n_layers: Number of message-passing layers L (default: 3).
    """

    def __init__(
        self,
        obs_dim: int,
        edge_dim: int = 8,
        n_heads: int = 4,
        n_layers: int = 3,
        pos_dim: int = 2,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.edge_dim = edge_dim
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.pos_dim = pos_dim
        self.edge_input_dim = 2 * pos_dim

        # Input embedding: o_i → h_i^(0)
        self.input_embed = nn.Sequential(
            nn.Linear(obs_dim, edge_dim),
            nn.LayerNorm(edge_dim),
            nn.ReLU(inplace=True),
            nn.Linear(edge_dim, edge_dim),
        )

        # Message-passing layers (Eq.10–11)
        self.gnn_layers = nn.ModuleList([
            GNNMessageLayer(
                edge_dim=edge_dim,
                n_heads=n_heads,
                edge_input_dim=self.edge_input_dim,
            )
            for _ in range(n_layers)
        ])

        # Output MLP: h_i^(L) → Δh_i (Eq.12)
        self.output_mlp = nn.Sequential(
            nn.Linear(edge_dim, edge_dim),
            nn.ReLU(inplace=True),
            nn.Linear(edge_dim, edge_dim // 2),
            nn.ReLU(inplace=True),
            nn.Linear(edge_dim // 2, 1),  # scalar correction
        )

        self._init_weights()

    def _init_weights(self) -> None:
        """Xavier uniform init for MLPs, zeros for output bias.

        Output layer is zero-initialised so that Δh = 0 initially,
        meaning the CBF starts from h_base (safe fallback).
        """
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        # Zero-initialise output layer so initial Δh = 0 (starts from h_base)
        last_linear = self.output_mlp[-1]
        nn.init.zeros_(last_linear.weight)
        nn.init.zeros_(last_linear.bias)

    def forward(
        self,
        obs_i: torch.Tensor,
        obs_neighbors: torch.Tensor,
        neighbor_mask: Optional[torch.Tensor] = None,
        pos_i: Optional[torch.Tensor] = None,
        pos_j: Optional[torch.Tensor] = None,
        vel_i: Optional[torch.Tensor] = None,
        vel_j: Optional[torch.Tensor] = None,
        neighbor_indices: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Forward pass: compute adaptive CBF correction h_i.

        Args:
            obs_i: (batch, obs_dim) - agent i's local observation.
            obs_neighbors: (batch, max_neighbors, obs_dim) - neighbour obs.
            neighbor_mask: (batch, max_neighbors) - True for valid neighbours.
            pos_i: (batch, pos_dim) - agent i's position.
            pos_j: (batch, max_neighbors, pos_dim) - neighbour positions.
            vel_i: (batch, vel_dim) - agent i's velocity.
            vel_j: (batch, max_neighbors, vel_dim) - neighbour velocities.
            neighbor_indices: (batch, max_neighbors) - neighbour node
                indices (long, -1 for invalid); enables true L-layer
                message passing.

        Returns:
            delta_h: (batch, 1) - CBF correction term (Eq.12).
        """
        # Step 1: Compute edge features e_ij = [Δp_ij ‖ Δv_ij] (Eq.9)
        edge_features = self._compute_edge_features(
            obs_i, obs_neighbors, pos_i, pos_j, vel_i, vel_j
        )

        # Step 2: Embed observations → initial node features
        h_i = self.input_embed(obs_i)                                # (B, edge_dim)
        B, M, _ = obs_neighbors.shape
        h_j = self.input_embed(obs_neighbors.reshape(-1, self.obs_dim))
        h_j = h_j.reshape(B, M, self.edge_dim)                      # (B, M, edge_dim)

        # Step 3: L layers of message passing (Eq.10–11)
        if neighbor_indices is not None:
            idx = neighbor_indices.clamp(min=0)
            h_all = h_i
            for layer in self.gnn_layers:
                h_i = layer(h_i, h_j, edge_features, neighbor_mask)
                h_all = h_i
                h_j = h_all[idx]
        else:
            for layer in self.gnn_layers:
                h_i = layer(h_i, h_j, edge_features, neighbor_mask)

        # Step 4: Output mapping → Δh_i (Eq.12)
        delta_h = self.output_mlp(h_i)                               # (B, 1)

        return delta_h

    def _compute_edge_features(
        self,
        obs_i: torch.Tensor,
        obs_neighbors: torch.Tensor,
        pos_i: Optional[torch.Tensor],
        pos_j: Optional[torch.Tensor],
        vel_i: Optional[torch.Tensor],
        vel_j: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Compute edge features e_ij = [Δp_ij ‖ Δv_ij] for Eq.(9).

        Args:
            obs_i: (batch, obs_dim) – agent i's local observation.
            obs_neighbors: (batch, max_neighbors, obs_dim) – neighbour obs.
            pos_i: (batch, pos_dim) – agent i's position.
            pos_j: (batch, max_neighbors, pos_dim) – neighbour positions.
            vel_i: (batch, vel_dim) – agent i's velocity.
            vel_j: (batch, max_neighbors, vel_dim) – neighbour velocities.

        Returns:
            edge_feat: (batch, max_neighbors, 2*pos_dim) – [Δp_ij ‖ Δv_ij].
        """
        if pos_i is None or pos_j is None:
            # Fallback: no position info → zero edge features
            B, M, _ = obs_neighbors.shape
            return torch.zeros(
                B, M, self.edge_input_dim, device=obs_i.device, dtype=obs_i.dtype
            )
        # Δp_ij = p_j - p_i  (batch, max_neighbors, pos_dim)
        delta_p = pos_j - pos_i.unsqueeze(1)

        if vel_i is not None and vel_j is not None:
            # Δv_ij = v_j - v_i  (batch, max_neighbors, vel_dim)
            delta_v = vel_j - vel_i.unsqueeze(1)
            edge_feat = torch.cat([delta_p, delta_v], dim=-1)  # (B, M, 2*pos_dim)
        else:
            # No velocity info — zero-pad velocity part
            B, M, _ = delta_p.shape
            delta_v = torch.zeros(
                B, M, self.pos_dim, device=delta_p.device, dtype=delta_p.dtype
            )
            edge_feat = torch.cat([delta_p, delta_v], dim=-1)  # (B, M, 2*pos_dim)

        return edge_feat

    def compute_cbf_value(
        self,
        obs_i: torch.Tensor,
        obs_neighbors: torch.Tensor,
        h_base: torch.Tensor,
        neighbor_mask: Optional[torch.Tensor] = None,
        pos_i: Optional[torch.Tensor] = None,
        pos_j: Optional[torch.Tensor] = None,
        vel_i: Optional[torch.Tensor] = None,
        vel_j: Optional[torch.Tensor] = None,
        neighbor_indices: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute full adaptive CBF value: h_theta = h_base + delta_h_i.

        Implements Eq.(13):
            h_theta(s_i, N_i) = h_base(s_i, s_j) + phi_theta(GNN(o_i, {o_j}))

        Args:
            obs_i: (batch, obs_dim) - agent i's local observation.
            obs_neighbors: (batch, max_neighbors, obs_dim) - neighbour obs.
            h_base: (batch, 1) - base CBF values min_j ||p_i - p_j|| - d_safe
                (linear min-distance barrier).
            neighbor_mask: Optional neighbour mask.
            pos_i: (batch, pos_dim) - agent i's position.
            pos_j: (batch, max_neighbors, pos_dim) - neighbour positions.
            vel_i: (batch, vel_dim) - agent i's velocity.
            vel_j: (batch, max_neighbors, vel_dim) - neighbour velocities.
            neighbor_indices: (batch, max_neighbors) - neighbour node
                indices, enabling true L-layer message passing (same as
                forward).

        Returns:
            h_theta: (batch, 1) - adaptive CBF values.
        """
        delta_h = self.forward(
            obs_i, obs_neighbors, neighbor_mask,
            pos_i, pos_j, vel_i, vel_j, neighbor_indices,
        )
        return h_base + delta_h

    def get_attention_weights(
        self,
        obs_i: torch.Tensor,
        obs_neighbors: torch.Tensor,
        neighbor_mask: Optional[torch.Tensor] = None,
        pos_i: Optional[torch.Tensor] = None,
        pos_j: Optional[torch.Tensor] = None,
        vel_i: Optional[torch.Tensor] = None,
        vel_j: Optional[torch.Tensor] = None,
        neighbor_indices: Optional[torch.Tensor] = None,
    ) -> Dict[int, torch.Tensor]:
        """Extract GNN attention weights for visualisation.

        Runs a forward pass and captures the attention coefficients
        alpha_ij at each GNN layer. Useful for interpreting which
        agents the network attends to (attention visualisation).

        Args:
            obs_i: (batch, obs_dim) - agent i's local observation.
            obs_neighbors: (batch, max_neighbors, obs_dim) - neighbour obs.
            neighbor_mask: Optional neighbour mask.
            pos_i: (batch, pos_dim) - agent i's position.
            pos_j: (batch, max_neighbors, pos_dim) - neighbour positions.
            vel_i: (batch, vel_dim) - agent i's velocity.
            vel_j: (batch, max_neighbors, vel_dim) - neighbour velocities.
            neighbor_indices: (batch, max_neighbors) - neighbour node
                indices; when provided, h_all is updated per layer
                consistently with the L-layer forward semantics.

        Returns:
            Dict mapping layer_idx to attention_weights tensor of shape
            (batch, max_neighbors, n_heads).
        """
        attention_weights = {}

        # Compute edge features
        edge_features = self._compute_edge_features(
            obs_i, obs_neighbors, pos_i, pos_j, vel_i, vel_j
        )

        # Embed observations
        h_i = self.input_embed(obs_i)
        B, M, _ = obs_neighbors.shape
        h_j = self.input_embed(obs_neighbors.reshape(-1, self.obs_dim))
        h_j = h_j.reshape(B, M, self.edge_dim)

        if neighbor_indices is not None:
            idx = neighbor_indices.clamp(min=0)
        else:
            idx = None
        h_all = h_i

        # Forward through each layer, capturing attention
        for layer_idx, layer in enumerate(self.gnn_layers):
            attn = layer.attention
            n_h = attn.n_heads
            d_h = attn.head_dim

            # Compute attention logits (replicate attention forward)
            q_i = h_i.view(B, n_h, d_h)                              # (B, n_h, d_h)
            k_j = h_j.view(B, M, n_h, d_h)                           # (B, M, n_h, d_h)
            q_i_exp = q_i.unsqueeze(1).expand_as(k_j)

            e_ij = attn.edge_mlp(edge_features)                    # (B, M, edge_dim)
            e_ij_h = e_ij.view(B, M, n_h, d_h)                     # (B, M, n_h, d_h)

            attn_input = torch.cat([q_i_exp, k_j, e_ij_h], dim=-1)  # (B, M, n_h, 3*d_h)
            attn_logits = attn.attn_mlp(attn_input).squeeze(-1)    # (B, M, n_h)

            if neighbor_mask is not None:
                attn_logits = attn_logits.masked_fill(
                    ~neighbor_mask.unsqueeze(-1), float("-inf")
                )

            attn_w = F.softmax(attn_logits, dim=1)
            attn_w = attn_w.nan_to_num(0.0)
            attention_weights[layer_idx] = attn_w.detach()

            h_i = layer(h_i, h_j, edge_features, neighbor_mask)
            h_all = h_i
            if idx is not None:
                h_j = h_all[idx]

        return attention_weights
