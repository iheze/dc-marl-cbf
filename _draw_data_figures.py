# -*- coding: utf-8 -*-
"""Generate the 3 data-driven figures for Section 6.6 by rolling out the
trained DC-MARL-CBF policy on a 20-agent Grid2D scenario.

Outputs (PDF + PNG, Nature style, consistent with _draw_schematics.py):
  figures/trajectories.pdf  — 20-agent trajectory with CBF-QP activation
  figures/cbf_boundary.pdf  — nominal vs adaptive CBF boundary (2 panels)
  figures/attention.pdf     — GNN attention weights across 3 layers

Data source: best-checkpoint (experiment_results/grid2d/dcmarlcbf/seed_0/best.pt),
evaluated deterministically. The GNN-CBF / actor / critic are parameter-shared
across agents, so a checkpoint trained with 4 agents transfers to 20 agents.
"""
import sys
from pathlib import Path

PAPER_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PAPER_DIR))

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap

from dcmarlcbf.config import TrainConfig
from dcmarlcbf.envs import Grid2DEnv
from dcmarlcbf.agents.dcmarlcbf_agent import DCMARLCBFAgent

# --- Unified Nature-style rcParams (identical to _draw_schematics.py) ---
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'svg.fonttype': 'none',
    'pdf.fonttype': 42,
    'font.size': 7,
    'axes.titlesize': 7.5,
    'axes.labelsize': 7,
    'xtick.labelsize': 6,
    'ytick.labelsize': 6,
    'legend.fontsize': 6,
    'axes.linewidth': 0.6,
    'lines.linewidth': 0.9,
    'lines.markersize': 2.5,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'legend.frameon': False,
    'figure.dpi': 300,
    'savefig.dpi': 600,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.03,
    'axes.labelpad': 2,
    'xtick.major.size': 2.5,
    'ytick.major.size': 2.5,
    'xtick.major.width': 0.6,
    'ytick.major.width': 0.6,
    'xtick.direction': 'out',
    'ytick.direction': 'out',
})

NPG = {
    'red':    '#E64B35', 'blue':   '#4DBBD5', 'green':  '#00A087',
    'navy':   '#3C5488', 'orange': '#F39B7F', 'gray':   '#8491B4',
    'teal':   '#91D1C2', 'purple': '#7E6148',
}

OUT = PAPER_DIR / 'figures'
CKPT = PAPER_DIR / 'experiment_results' / 'grid2d' / 'dcmarlcbf' / 'seed_0' / 'best.pt'


# =============================================================================
# Setup: build 20-agent env + load best checkpoint
# =============================================================================

def build_agent_and_env(n_agents=20, workspace_size=20.0, n_obstacles=8, seed=42):
    """Build a 20-agent Grid2D env and load the trained checkpoint.

    The checkpoint was trained with 4 agents but the networks (GNN-CBF,
    actor, critic) are parameter-shared across agents, so the weights
    transfer directly. Only dual_variables are per-agent; we broadcast
    their mean to the new agent count (used only for logging in eval).
    """
    cfg = TrainConfig(env='navigation_medium', device='cpu')
    env = Grid2DEnv(
        n_agents=n_agents,
        workspace_size=workspace_size,
        n_obstacles=n_obstacles,
        max_steps=150,
        safety_distance=0.5,
        obstacle_radius=0.5,
        difficulty=0.5,
        obstacle_mode='random',
    )
    agent = DCMARLCBFAgent(env, cfg)
    # Selective load: only n_agents-agnostic components transfer from the
    # 4-agent training checkpoint to the 20-agent eval env. The centralised
    # critic / cost_critic depend on state_dim = n_agents * 6, so their
    # weights are skipped (select_action only uses them for optional logging).
    ckpt = torch.load(str(CKPT), map_location='cpu', weights_only=False)
    agent.gnn_cbf.load_state_dict(ckpt['gnn_cbf'])
    agent.actor.load_state_dict(ckpt['actor'])
    if 'obs_normalizer_mean' in ckpt:
        agent.obs_normalizer.mean = ckpt['obs_normalizer_mean']
        agent.obs_normalizer.var = ckpt['obs_normalizer_var']
        agent.obs_normalizer.count = ckpt['obs_normalizer_count']
    dual_mean = float(np.mean(ckpt['dual_variables']))
    agent.dual_variables = torch.full(
        (n_agents,), dual_mean, device=agent.device
    )
    return agent, env


# =============================================================================
# Rollout: capture positions, actions, CBF values, obs history
# =============================================================================

def rollout_trajectory(agent, env, seed=42):
    """Run one deterministic episode and capture all data needed for figures."""
    obs, info = env.reset(seed=seed)
    trajectory = [env.positions.copy()]
    goals = env.goals.copy()
    eff_n = env._effective_obstacle_count()
    obstacles = env.obstacle_positions[:eff_n].copy()
    obstacle_radii = env.obstacle_radii[:eff_n].copy()

    actions_final = []
    actions_nominal = []
    cbf_values = []
    obs_history = [obs.copy()]
    neighbors_history = []

    for step in range(env.max_steps):
        positions_curr = obs[:, :2]
        neighbors = env.get_neighbor_graph(positions_curr)
        neighbors_history.append(neighbors.copy())
        global_state = env.get_global_state()

        # Final action (with CBF-QP)
        actions, act_info = agent.select_action(
            obs, neighbors, global_state, deterministic=True
        )
        # Nominal action (actor mean, no CBF) — for CBF-QP activation analysis
        with torch.no_grad():
            obs_t = torch.FloatTensor(obs).to(agent.device)
            obs_norm_t = agent.obs_normalizer.normalize(obs_t)
            mean, _ = agent.actor(obs_norm_t)
            a_nom = mean.cpu().numpy()

        actions_final.append(actions)
        actions_nominal.append(a_nom)
        cbf_values.append(act_info.get('cbf_value', np.zeros(env.n_agents)))

        obs, rewards, dones, truncated, step_info = env.step(actions)
        trajectory.append(env.positions.copy())
        obs_history.append(obs.copy())

        if dones.all() or truncated:
            break

    return {
        'positions': np.array(trajectory),           # (T+1, N, 2)
        'goals': goals,                               # (N, 2)
        'obstacles': obstacles,                       # (eff_n, 2)
        'obstacle_radii': obstacle_radii,             # (eff_n,)
        'actions_final': np.array(actions_final),     # (T, N, 2)
        'actions_nominal': np.array(actions_nominal), # (T, N, 2)
        'cbf_values': np.array(cbf_values),           # (T, N)
        'obs_history': np.array(obs_history),         # (T+1, N, obs_dim)
        'neighbors_history': np.array(neighbors_history),  # (T, N, max_neigh)
    }


# =============================================================================
# Figure 1: trajectories.pdf — 20-agent trajectory with CBF-QP activation
# =============================================================================

def plot_trajectories(data, out_path):
    """Single-panel trajectory visualisation with time-coloured paths and
    CBF-QP activation markers."""
    fig, ax = plt.subplots(figsize=(3.4, 3.4))
    positions = data['positions']  # (T+1, N, 2)
    T, N, _ = positions.shape
    W = data['obstacles'][:, 0].max() if len(data['obstacles']) > 0 else 15.0
    W = max(W, positions[..., 0].max(), positions[..., 1].max()) + 1.0

    # Obstacles
    for i in range(len(data['obstacles'])):
        circ = Circle(
            data['obstacles'][i], data['obstacle_radii'][i],
            fc=NPG['gray'], ec='none', alpha=0.35, zorder=1,
        )
        ax.add_patch(circ)

    # Trajectories coloured by time (plasma gradient)
    cmap_time = plt.cm.plasma
    for i in range(N):
        traj = positions[:, i, :]  # (T+1, 2)
        pts = traj.reshape(-1, 1, 2)
        segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
        lc = LineCollection(
            segs, cmap=cmap_time, norm=plt.Normalize(0, max(T - 1, 1)),
            alpha=0.7, linewidth=0.55, zorder=2,
        )
        lc.set_array(np.arange(max(T - 1, 1)))
        ax.add_collection(lc)

    # CBF-QP activation: where action was significantly modified
    action_diff = np.linalg.norm(
        data['actions_final'] - data['actions_nominal'], axis=-1
    )  # (T, N)
    threshold = max(0.05, np.percentile(action_diff, 85))
    for t in range(action_diff.shape[0]):
        for i in range(N):
            if action_diff[t, i] > threshold:
                ax.scatter(
                    positions[t, i, 0], positions[t, i, 1],
                    c=NPG['red'], s=2.2, alpha=0.5, zorder=5,
                    edgecolors='none',
                )

    # Start (○) and goal (★) markers
    ax.scatter(
        positions[0, :, 0], positions[0, :, 1],
        c=NPG['navy'], s=10, zorder=4, edgecolors='black',
        linewidths=0.3, marker='o', label='Start',
    )
    ax.scatter(
        data['goals'][:, 0], data['goals'][:, 1],
        c=NPG['green'], s=18, zorder=4, edgecolors='black',
        linewidths=0.3, marker='*', label='Goal',
    )

    ax.set_xlim(0, W)
    ax.set_ylim(0, W)
    ax.set_aspect('equal')
    ax.set_xlabel(r'$x$ [m]')
    ax.set_ylabel(r'$y$ [m]')
    ax.legend(loc='upper right', fontsize=5.5, handletextpad=0.3, borderpad=0.2)

    # Panel label
    ax.text(
        -0.18, 1.05, 'a', transform=ax.transAxes,
        fontsize=9, fontweight='bold', va='top', ha='left',
    )

    plt.tight_layout()
    fig.savefig(out_path.with_suffix('.pdf'))
    fig.savefig(out_path.with_suffix('.png'))
    plt.close(fig)


# =============================================================================
# Figure 2: cbf_boundary.pdf — nominal vs adaptive CBF boundary (2 panels)
# =============================================================================

def compute_cbf_grid(agent, fixed_positions, grid_x, grid_y, goal):
    """Compute h_base and h_theta on a 2D grid for a probe agent.

    The probe sweeps the grid; the M fixed agents are its neighbours.
    Uses 1-hop GNN approximation (no neighbour_indices) since the grid
    probe is not part of a shared graph — sufficient for boundary viz.
    """
    Gx, Gy = len(grid_x), len(grid_y)
    M = len(fixed_positions)
    obs_dim = agent.obs_dim
    max_neighbors = agent.env.max_neighbors

    XX, YY = np.meshgrid(grid_x, grid_y)
    probe = np.stack([XX.flatten(), YY.flatten()], axis=1)  # (P, 2)
    P = probe.shape[0]

    # Build probe obs: [pos(2), vel(2)=0, goal(2), neighbour_rel(0)]
    obs = np.zeros((P, obs_dim), dtype=np.float32)
    obs[:, 0:2] = probe
    obs[:, 4:6] = goal

    # Neighbour obs (M fixed agents, padded to max_neighbors)
    obs_neigh = np.zeros((P, max_neighbors, obs_dim), dtype=np.float32)
    mask = np.zeros((P, max_neighbors), dtype=bool)
    for k in range(M):
        obs_neigh[:, k, 0:2] = fixed_positions[k]   # absolute pos
        obs_neigh[:, k, 4:6] = goal                  # shared goal
        mask[:, k] = True

    # h_base: min distance to fixed agents − d_safe
    diff = probe[:, None, :] - fixed_positions[None, :, :]  # (P, M, 2)
    dist = np.linalg.norm(diff, axis=-1)                   # (P, M)
    h_base = dist.min(axis=1) - agent.safety_distance      # (P,)

    # h_theta: forward GNN-CBF (1-hop approximation)
    with torch.no_grad():
        obs_t = torch.FloatTensor(obs)
        obs_neigh_t = torch.FloatTensor(obs_neigh)
        mask_t = torch.BoolTensor(mask)
        pos_i = obs_t[:, :2]
        pos_j = obs_neigh_t[:, :, :2]
        delta_h = agent.gnn_cbf(
            obs_t, obs_neigh_t, neighbor_mask=mask_t,
            pos_i=pos_i, pos_j=pos_j,
            vel_i=None, vel_j=None,
        )
        h_theta = h_base + delta_h.squeeze(-1).numpy()

    return h_base.reshape(Gy, Gx), h_theta.reshape(Gy, Gx)


def plot_cbf_boundary(agent, out_path):
    """Two-panel comparison: nominal CBF (left) vs adaptive GNN-CBF (right)."""
    # Scenario: 3 fixed agents in a triangle + 1 obstacle
    fixed = np.array([[4.0, 4.0], [6.0, 4.0], [5.0, 6.5]])
    goal = np.array([10.0, 5.0])
    grid = np.linspace(0, 10, 120)
    h_base, h_theta = compute_cbf_grid(agent, fixed, grid, grid, goal)

    # Diverging colormap: teal (safe) → white (boundary) → red (unsafe)
    cmap = LinearSegmentedColormap.from_list(
        'cbf_div', [NPG['teal'], '#FFFFFF', NPG['red']]
    )
    vmax = 1.5
    vmin = -vmax

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(3.4, 1.95))
    for ax, h, title, label in [
        (ax1, h_base, 'Nominal CBF', 'a'),
        (ax2, h_theta, 'Adaptive GNN-CBF', 'b'),
    ]:
        im = ax.pcolormesh(
            grid, grid, h, cmap=cmap, vmin=vmin, vmax=vmax,
            shading='auto', zorder=1,
        )
        # h = 0 contour — safety boundary
        ax.contour(
            grid, grid, h, levels=[0.0], colors='black',
            linewidths=0.7, zorder=3,
        )
        # Fixed agent positions
        ax.scatter(
            fixed[:, 0], fixed[:, 1], c=NPG['navy'], s=14, zorder=4,
            edgecolors='black', linewidths=0.3, marker='o',
        )
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.set_aspect('equal')
        ax.set_xlabel(r'$x$ [m]', fontsize=6)
        if ax is ax1:
            ax.set_ylabel(r'$y$ [m]', fontsize=6)
        ax.set_title(title, fontsize=6.5, pad=2)
        ax.text(
            -0.22, 1.08, label, transform=ax.transAxes,
            fontsize=9, fontweight='bold', va='top', ha='left',
        )

    cbar = fig.colorbar(im, ax=[ax1, ax2], shrink=0.85, pad=0.03, aspect=20)
    cbar.set_label(r'$h(\mathbf{s})$', fontsize=6)
    cbar.ax.tick_params(labelsize=5)

    plt.tight_layout()
    fig.savefig(out_path.with_suffix('.pdf'))
    fig.savefig(out_path.with_suffix('.png'))
    plt.close(fig)


# =============================================================================
# Figure 3: attention.pdf — GNN attention weights across 3 layers
# =============================================================================

def plot_attention(agent, env, data, out_path):
    """Three-panel attention heatmap (one per GNN layer) for a representative
    safety-critical agent at the most safety-critical timestep.

    The GNN's L-layer message passing requires the full agent graph
    (neighbour_indices reference global agent IDs), so get_attention_weights
    is called on the full N-agent batch and agent i_crit's row is extracted.
    """
    cbf = data['cbf_values']  # (T, N)
    # Find the most safety-critical (agent, timestep) pair
    t_crit = int(np.argmin(cbf.min(axis=1)))
    i_crit = int(np.argmin(cbf[t_crit]))

    # Retrieve obs and neighbours at critical timestep (from rollout history)
    obs = data['obs_history'][t_crit]               # (N, obs_dim)
    neighbors = data['neighbors_history'][t_crit]    # (N, max_neighbors)
    N = obs.shape[0]
    M = neighbors.shape[1]
    obs_dim = agent.obs_dim

    # Build full neighbour obs tensor for all N agents (same as select_action)
    obs_neigh_all = np.zeros((N, M, obs_dim), dtype=np.float32)
    mask_all = np.zeros((N, M), dtype=bool)
    for i in range(N):
        for k, j in enumerate(neighbors[i]):
            if j >= 0:
                obs_neigh_all[i, k] = obs[j]
                mask_all[i, k] = True

    # Extract attention weights via GNN-CBF forward on full graph
    with torch.no_grad():
        obs_t = torch.FloatTensor(obs)
        obs_neigh_t = torch.FloatTensor(obs_neigh_all)
        mask_t = torch.BoolTensor(mask_all)
        pos_i_t = obs_t[:, :2]
        pos_j_t = obs_neigh_t[:, :, :2]
        vel_i_t = obs_t[:, 2:4]
        vel_j_t = obs_neigh_t[:, :, 2:4]
        neigh_idx_t = torch.LongTensor(neighbors)
        attn = agent.gnn_cbf.get_attention_weights(
            obs_t, obs_neigh_t, mask_t,
            pos_i_t, pos_j_t, vel_i_t, vel_j_t, neigh_idx_t,
        )

    # Extract agent i_crit's attention: (M, n_heads) per layer
    n_layers = len(attn)
    n_heads = agent.gnn_cbf.n_heads
    n_valid = int(mask_all[i_crit].sum())

    # Sort valid neighbours by distance to i_crit
    pos_i = obs[i_crit, :2]
    neigh_dists = []
    for k, j in enumerate(neighbors[i_crit]):
        if j >= 0:
            d = np.linalg.norm(obs[j, :2] - pos_i)
            neigh_dists.append((k, d))
    neigh_dists.sort(key=lambda x: x[1])
    sorted_k = [x[0] for x in neigh_dists]
    sorted_d = [x[1] for x in neigh_dists]

    fig, axes = plt.subplots(1, n_layers, figsize=(3.4, 1.7))
    if n_layers == 1:
        axes = [axes]

    vmax_global = max(
        attn[l][i_crit][sorted_k[:n_valid], :].max() for l in range(n_layers)
    )
    vmax_global = max(float(vmax_global), 0.01)

    for layer_idx in range(n_layers):
        ax = axes[layer_idx]
        w = attn[layer_idx][i_crit].numpy()  # (M, n_heads)
        w_valid = w[sorted_k[:n_valid], :]  # (n_valid, n_heads)

        im = ax.imshow(
            w_valid, aspect='auto', cmap='Reds',
            vmin=0, vmax=vmax_global, origin='lower',
        )
        ax.set_xticks(range(n_heads))
        ax.set_xticklabels(
            [f'h{k + 1}' for k in range(n_heads)], fontsize=5, rotation=0,
        )
        ax.set_yticks(range(n_valid))
        ax.set_yticklabels(
            [f'{sorted_d[k]:.1f}' for k in range(n_valid)], fontsize=4.5,
        )
        ax.set_xlabel('head', fontsize=5.5)
        if layer_idx == 0:
            ax.set_ylabel('neighbour dist. [m]', fontsize=5.5)
        ax.set_title(f'Layer {layer_idx + 1}', fontsize=6.5, pad=2)
        ax.text(
            -0.22, 1.12, chr(ord('a') + layer_idx), transform=ax.transAxes,
            fontsize=9, fontweight='bold', va='top', ha='left',
        )

    cbar = fig.colorbar(im, ax=axes, shrink=0.85, pad=0.03, aspect=18)
    cbar.set_label(r'$\alpha_{ij}$', fontsize=6)
    cbar.ax.tick_params(labelsize=5)

    plt.tight_layout()
    fig.savefig(out_path.with_suffix('.pdf'))
    fig.savefig(out_path.with_suffix('.png'))
    plt.close(fig)

    print(
        f'  [attention] critical step={t_crit}, agent={i_crit}, '
        f'n_valid_neighbors={n_valid}, min_h={cbf[t_crit, i_crit]:.3f}'
    )


# =============================================================================
# Main
# =============================================================================

if __name__ == '__main__':
    print('Building 20-agent env and loading best.pt ...')
    agent, env = build_agent_and_env(
        n_agents=20, workspace_size=20.0, n_obstacles=8, seed=42
    )
    print(
        f'  checkpoint: {CKPT}\n'
        f'  env: n_agents={env.n_agents}, workspace={env.workspace_size}, '
        f'obs_dim={env.obs_dim}, max_neighbors={env.max_neighbors}'
    )

    print('Rolling out 20-agent trajectory ...')
    data = rollout_trajectory(agent, env, seed=42)
    T = data['positions'].shape[0] - 1
    N = data['positions'].shape[1]
    n_collisions = int(np.any(data['cbf_values'] < 0, axis=1).sum())
    print(f'  trajectory: {T} steps, {N} agents, steps with h<0: {n_collisions}')

    print('Generating trajectories.pdf ...')
    plot_trajectories(data, OUT / 'trajectories')

    print('Generating cbf_boundary.pdf ...')
    plot_cbf_boundary(agent, OUT / 'cbf_boundary')

    print('Generating attention.pdf ...')
    plot_attention(agent, env, data, OUT / 'attention')

    print('Done. All 3 figures saved to', OUT)
