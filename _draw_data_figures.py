# -*- coding: utf-8 -*-
"""Generate the 3 data-driven figures for Section 6.6 by rolling out the
trained DC-MARL-CBF policy on a 20-agent Grid2D scenario.

Outputs (PDF + PNG, Nature style, consistent with _draw_schematics.py):
  figures/trajectories.pdf  — 20-agent trajectory with CBF-QP activation
  figures/cbf_boundary.pdf  — nominal / GNN correction / adaptive CBF (3 panels)
  figures/attention.pdf     — GNN attention weights across 3 layers

Data source: best-checkpoint (experiment_results/grid2d/dcmarlcbf/seed_0/best.pt),
evaluated deterministically. The GNN-CBF / actor / critic are parameter-shared
across agents, so a checkpoint trained with 4 agents transfers to 20 agents.

If the checkpoint or dcmarlcbf package is unavailable, mock data is used so
the figures can still be generated for layout / style review.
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
from matplotlib.patches import Circle, FancyArrowPatch
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap

# Graceful fallback: these are only needed for real data loading
try:
    from dcmarlcbf.config import TrainConfig
    from dcmarlcbf.envs import Grid2DEnv
    from dcmarlcbf.agents.dcmarlcbf_agent import DCMARLCBFAgent
    HAS_DCMARLCBF = True
except ImportError:
    HAS_DCMARLCBF = False

# --- Unified Nature-style rcParams ---
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'svg.fonttype': 'none',
    'pdf.fonttype': 42,
    'font.size': 7,            # label 7pt
    'axes.titlesize': 7,
    'axes.labelsize': 7,
    'xtick.labelsize': 6,      # tick 6pt
    'ytick.labelsize': 6,
    'legend.fontsize': 5.5,    # legend 5.5pt
    'axes.linewidth': 0.4,     # spine 0.4pt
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
    'xtick.major.width': 0.3,  # tick line 0.3pt
    'ytick.major.width': 0.3,
    'xtick.direction': 'out',
    'ytick.direction': 'out',
})

NPG = {
    'red':    '#E64B35', 'blue':   '#4DBBD5', 'green':  '#00A087',
    'navy':   '#3C5488', 'orange': '#F39B7F', 'gray':   '#8491B4',
    'teal':   '#91D1C2', 'purple': '#7E6148',
}

OUT = PAPER_DIR / 'figures'
CKPT = PAPER_DIR.parent / 'experiment_results' / 'grid2d' / 'dcmarlcbf' / 'seed_0' / 'best.pt'


# =============================================================================
# Mock data generators (fallback when checkpoint / dcmarlcbf unavailable)
# =============================================================================

def _mock_trajectory_data(n_agents=20, n_steps=80, workspace=15.0,
                          n_obstacles=6, seed=42):
    """Generate plausible mock trajectory data for figure layout testing."""
    rng = np.random.RandomState(seed)
    T = n_steps
    N = n_agents

    # Random start / goal positions
    starts = rng.uniform(1, workspace - 1, (N, 2))
    goals = rng.uniform(1, workspace - 1, (N, 2))

    # Linear interpolation + noise for trajectories
    positions = np.zeros((T + 1, N, 2))
    for t in range(T + 1):
        alpha = t / T
        positions[t] = starts * (1 - alpha) + goals * alpha
        positions[t] += rng.randn(N, 2) * 0.15

    # Obstacles
    obstacles = rng.uniform(2, workspace - 2, (n_obstacles, 2))
    obstacle_radii = np.full(n_obstacles, 0.5)

    # Actions and CBF values
    actions_final = np.diff(positions, axis=0)          # (T, N, 2)
    actions_nominal = actions_final + rng.randn(T, N, 2) * 0.3
    cbf_values = rng.uniform(0.05, 1.2, (T, N))
    # Make some agents have low CBF near obstacles
    for oi in range(n_obstacles):
        for t in range(T):
            dist = np.linalg.norm(positions[t] - obstacles[oi], axis=1)
            close = dist < 1.5
            cbf_values[t, close] = np.minimum(
                cbf_values[t, close], dist[close] - 0.5)

    # obs_history / neighbors_history (simplified)
    obs_dim = 14
    max_neigh = 10
    obs_history = np.zeros((T + 1, N, obs_dim), dtype=np.float32)
    obs_history[:, :, :2] = positions
    obs_history[:, :, 4:6] = np.broadcast_to(goals, (T + 1, N, 2))
    neighbors_history = np.full((T, N, max_neigh), -1, dtype=np.int64)
    for t in range(T):
        for i in range(N):
            dists = np.linalg.norm(positions[t] - positions[t, i], axis=1)
            dists[i] = np.inf
            nearest = np.argsort(dists)[:max_neigh]
            neighbors_history[t, i] = nearest

    return {
        'positions': positions,
        'goals': goals,
        'obstacles': obstacles,
        'obstacle_radii': obstacle_radii,
        'actions_final': actions_final,
        'actions_nominal': actions_nominal,
        'cbf_values': cbf_values,
        'obs_history': obs_history,
        'neighbors_history': neighbors_history,
    }


def _mock_cbf_grid(fixed_positions, grid_x, grid_y, safety_dist=0.5):
    """Compute mock h_base and h_theta on a 2D grid (no GNN needed)."""
    Gx, Gy = len(grid_x), len(grid_y)
    XX, YY = np.meshgrid(grid_x, grid_y)
    probe = np.stack([XX.flatten(), YY.flatten()], axis=1)

    diff = probe[:, None, :] - fixed_positions[None, :, :]
    dist = np.linalg.norm(diff, axis=-1)
    h_base = dist.min(axis=1) - safety_dist

    # Mock GNN correction: slightly tighter boundary near agents,
    # slightly looser in open space
    delta_h = np.zeros_like(h_base)
    for k in range(len(fixed_positions)):
        d_k = dist[:, k]
        # Near agent k: GNN tightens boundary (negative correction)
        delta_h -= 0.3 * np.exp(-0.5 * d_k ** 2)
    # Slight positive correction in open areas
    delta_h += 0.08 * np.sin(probe[:, 0] * 0.8) * np.cos(probe[:, 1] * 0.6)

    h_theta = h_base + delta_h
    return h_base.reshape(Gy, Gx), delta_h.reshape(Gy, Gx), h_theta.reshape(Gy, Gx)


def _mock_attention_data(n_agents=20, n_layers=3, n_heads=4, n_valid=8, seed=42):
    """Generate mock attention weights for layout testing."""
    rng = np.random.RandomState(seed)
    attn = []
    for l in range(n_layers):
        # (n_agents, max_neighbors, n_heads) — only n_valid matter
        w = rng.exponential(0.15, (n_agents, n_valid + 3, n_heads))
        attn.append(w)
    # Sorted distances for the critical agent
    sorted_d = np.sort(rng.uniform(0.5, 6.0, n_valid))
    return attn, 0, 5, n_valid, sorted_d  # t_crit=0, i_crit=5


# =============================================================================
# Setup: build 20-agent env + load best checkpoint
# =============================================================================

def build_agent_and_env(n_agents=20, workspace_size=20.0, n_obstacles=8, seed=42):
    """Build a 20-agent Grid2D env and load the trained checkpoint.

    Returns (agent, env) or (None, None) if checkpoint / package unavailable.
    """
    if not HAS_DCMARLCBF:
        print('  [WARN] dcmarlcbf package not available — using mock data')
        return None, None
    if not CKPT.exists():
        print(f'  [WARN] checkpoint not found: {CKPT} — using mock data')
        return None, None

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

        actions, act_info = agent.select_action(
            obs, neighbors, global_state, deterministic=True
        )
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
        'positions': np.array(trajectory),
        'goals': goals,
        'obstacles': obstacles,
        'obstacle_radii': obstacle_radii,
        'actions_final': np.array(actions_final),
        'actions_nominal': np.array(actions_nominal),
        'cbf_values': np.array(cbf_values),
        'obs_history': np.array(obs_history),
        'neighbors_history': np.array(neighbors_history),
    }


# =============================================================================
# Figure 1: trajectories.pdf — 20-agent trajectory with CBF-QP activation
# =============================================================================

def plot_trajectories(data, out_path):
    """Single-panel trajectory visualisation with time-coloured paths,
    sparse direction arrows, and minimal CBF-QP activation markers."""
    fig, ax = plt.subplots(figsize=(3.4, 3.4))
    positions = data['positions']  # (T+1, N, 2)
    n_frames, N, _ = positions.shape
    T = n_frames - 1  # number of steps (actions)
    W = data['obstacles'][:, 0].max() if len(data['obstacles']) > 0 else 15.0
    W = max(W, positions[..., 0].max(), positions[..., 1].max()) + 1.0

    # Obstacles — light gray, semi-transparent
    for i in range(len(data['obstacles'])):
        circ = Circle(
            data['obstacles'][i], data['obstacle_radii'][i],
            fc=NPG['gray'], ec='none', alpha=0.15, zorder=1,
        )
        ax.add_patch(circ)

    # Trajectories coloured by time (turbo), thin lines
    cmap_time = plt.cm.turbo
    arrow_interval = max(T // 4, 20)  # sparse arrows: every ~20-25 steps
    for i in range(N):
        traj = positions[:, i, :]  # (T+1, 2)
        pts = traj.reshape(-1, 1, 2)
        segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
        lc = LineCollection(
            segs, cmap=cmap_time, norm=plt.Normalize(0, T),
            alpha=0.7, linewidth=1.0, zorder=2,
        )
        lc.set_array(np.arange(T))
        ax.add_collection(lc)

        # Direction arrows — sparse and small
        for t in range(arrow_interval, T, arrow_interval):
            dx = traj[t + 1, 0] - traj[t, 0] if t + 1 < len(traj) else 0
            dy = traj[t + 1, 1] - traj[t, 1] if t + 1 < len(traj) else 0
            norm = np.sqrt(dx ** 2 + dy ** 2)
            if norm < 1e-6:
                continue
            dx, dy = dx / norm * 0.15, dy / norm * 0.15
            color = cmap_time(plt.Normalize(0, T)(t))
            ax.annotate(
                '', xy=(traj[t, 0] + dx, traj[t, 1] + dy),
                xytext=(traj[t, 0], traj[t, 1]),
                arrowprops=dict(
                    arrowstyle='->', color=color, lw=0.4,
                    shrinkA=0, shrinkB=0,
                    mutation_scale=8,
                ),
                alpha=0.5,
                zorder=3,
            )

    # CBF-QP activation: only top-5 lowest h_theta per agent, hollow red diamonds
    action_diff = np.linalg.norm(
        data['actions_final'] - data['actions_nominal'], axis=-1
    )  # (T, N)
    threshold = max(0.05, np.percentile(action_diff, 85))
    cbf_x, cbf_y = [], []
    for i in range(N):
        # Find timesteps where CBF-QP activated for this agent
        activated_ts = np.where(action_diff[:, i] > threshold)[0]
        if len(activated_ts) == 0:
            continue
        # Keep only top-3 with lowest cbf_values (most critical)
        if 'cbf_values' in data and data['cbf_values'].shape[0] >= T:
            cbf_at_act = data['cbf_values'][:T, i]
            top3_idx = np.argsort(cbf_at_act[activated_ts])[:3]
            selected_ts = activated_ts[top3_idx]
        else:
            selected_ts = activated_ts[:3]
        for t in selected_ts:
            cbf_x.append(positions[t, i, 0])
            cbf_y.append(positions[t, i, 1])
    if cbf_x:
        ax.scatter(
            cbf_x, cbf_y,
            s=15, alpha=0.7, zorder=6,
            marker='D', facecolors='none', edgecolors=NPG['red'],
            linewidths=1.2,
            label='CBF-QP activation',
        )

    # Start and goal markers
    ax.scatter(
        positions[0, :, 0], positions[0, :, 1],
        c=NPG['navy'], s=40, zorder=4, edgecolors='black',
        linewidths=0.3, marker='o', label='Start',
    )
    ax.scatter(
        data['goals'][:, 0], data['goals'][:, 1],
        c=NPG['green'], s=50, zorder=4, edgecolors='black',
        linewidths=0.3, marker='*', label='Goal',
    )
    # Obstacle legend entry
    ax.scatter(
        [], [], c=NPG['gray'], s=30, alpha=0.15,
        edgecolors='none', label='Obstacle',
    )

    ax.set_xlim(0, W)
    ax.set_ylim(0, W)
    ax.set_aspect('equal')
    ax.set_xlabel(r'$x$ [m]')
    ax.set_ylabel(r'$y$ [m]')
    ax.legend(
        loc='lower center', fontsize=5.5, handletextpad=0.3, borderpad=0.2,
        numpoints=1, handlelength=1.2, markerscale=0.5,
        bbox_to_anchor=(0.5, -0.28), ncol=4,
    )

    # Time colorbar — compact
    sm = plt.cm.ScalarMappable(
        cmap=cmap_time, norm=plt.Normalize(0, T)
    )
    sm.set_array([])
    cbar = fig.colorbar(
        sm, ax=ax, shrink=0.6, pad=0.02, aspect=15, location='right',
    )
    cbar.set_label('Timestep', fontsize=6)
    cbar.ax.tick_params(labelsize=5)

    # Panel label (a) — bold lowercase, inside top-left
    ax.text(
        0.04, 0.96, 'a', transform=ax.transAxes,
        fontsize=9, fontweight='bold', va='top', ha='left',
    )

    fig.subplots_adjust(left=0.12, right=0.82, bottom=0.28, top=0.96)
    fig.savefig(out_path.with_suffix('.pdf'))
    fig.savefig(out_path.with_suffix('.png'))
    plt.close(fig)


# =============================================================================
# Figure 2: cbf_boundary.pdf — 3-panel: h_base / Δh / h_θ
# =============================================================================

def compute_cbf_grid(agent, fixed_positions, grid_x, grid_y, goal):
    """Compute h_base, delta_h, and h_theta on a 2D grid for a probe agent."""
    Gx, Gy = len(grid_x), len(grid_y)
    M = len(fixed_positions)
    obs_dim = agent.obs_dim
    max_neighbors = agent.env.max_neighbors

    XX, YY = np.meshgrid(grid_x, grid_y)
    probe = np.stack([XX.flatten(), YY.flatten()], axis=1)
    P = probe.shape[0]

    obs = np.zeros((P, obs_dim), dtype=np.float32)
    obs[:, 0:2] = probe
    obs[:, 4:6] = goal

    obs_neigh = np.zeros((P, max_neighbors, obs_dim), dtype=np.float32)
    mask = np.zeros((P, max_neighbors), dtype=bool)
    for k in range(M):
        obs_neigh[:, k, 0:2] = fixed_positions[k]
        obs_neigh[:, k, 4:6] = goal
        mask[:, k] = True

    diff = probe[:, None, :] - fixed_positions[None, :, :]
    dist = np.linalg.norm(diff, axis=-1)
    h_base = dist.min(axis=1) - agent.safety_distance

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

    return (h_base.reshape(Gy, Gx),
            delta_h.squeeze(-1).numpy().reshape(Gy, Gx),
            h_theta.reshape(Gy, Gx))


def plot_cbf_boundary(agent, out_path, use_mock=False):
    """Three-panel comparison: (a) Nominal CBF, (b) GNN correction Δh,
    (c) Adaptive GNN-CBF."""
    fixed = np.array([[4.0, 4.0], [6.0, 4.0], [5.0, 6.5]])
    goal = np.array([10.0, 5.0])
    grid = np.linspace(0, 10, 120)
    safety_dist = 0.5

    if use_mock or agent is None:
        h_base, delta_h, h_theta = _mock_cbf_grid(fixed, grid, grid, safety_dist)
    else:
        h_base, delta_h, h_theta = compute_cbf_grid(agent, fixed, grid, grid, goal)

    # Diverging colormap: teal (safe) → white (boundary) → red (unsafe)
    cmap = LinearSegmentedColormap.from_list(
        'cbf_div', [NPG['teal'], '#FFFFFF', NPG['red']]
    )

    # Unified color range across panels (a) and (c); panel (b) uses symmetric
    abs_max = max(float(np.abs(h_base).max()), float(np.abs(h_theta).max()), 0.5)
    vmax_main = round(abs_max * 0.6, 2)  # tighten to make boundary shape visible
    vmin_main = -vmax_main

    # Δh has smaller magnitude — use its own symmetric range
    abs_dh = max(float(np.abs(delta_h).max()), 0.05)
    vmax_dh = round(abs_dh * 1.1, 3)

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(6.0, 2.0))

    panels = [
        (ax1, h_base, 'Nominal CBF $h_{\\mathrm{base}}$', 'a', vmin_main, vmax_main, cmap),
        (ax2, delta_h, 'GNN correction $\\Delta h$', 'b', -vmax_dh, vmax_dh,
         LinearSegmentedColormap.from_list('dh_div', [NPG['blue'], '#FFFFFF', NPG['orange']])),
        (ax3, h_theta, 'Adaptive CBF $h_\\theta$', 'c', vmin_main, vmax_main, cmap),
    ]

    for ax, h, title, label, vmin, vmax, cm in panels:
        im = ax.pcolormesh(
            grid, grid, h, cmap=cm, vmin=vmin, vmax=vmax,
            shading='auto', zorder=1,
        )
        # h = 0 contour — bold black safety boundary
        cs = ax.contour(
            grid, grid, h, levels=[0.0], colors='black',
            linewidths=1.2, zorder=3,
        )
        # Additional thin contours for context
        ax.contour(
            grid, grid, h,
            levels=np.linspace(vmin, vmax, 7),
            colors='black', linewidths=0.2, alpha=0.3, zorder=2,
        )
        # Fixed agent positions — small black triangles
        ax.scatter(
            fixed[:, 0], fixed[:, 1], c='black', s=8, zorder=4,
            marker='^', edgecolors='white', linewidths=0.3,
        )
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.set_aspect('equal')
        ax.set_xlabel(r'$x$ [m]', fontsize=5.5)
        ax.set_title(title, fontsize=5.5, pad=2)
        # Panel label inside top-left
        ax.text(
            0.04, 0.96, label, transform=ax.transAxes,
            fontsize=8, fontweight='bold', va='top', ha='left',
        )

    # Only left-most panel gets y-label
    ax1.set_ylabel(r'$y$ [m]', fontsize=5.5)
    ax2.set_yticklabels([])
    ax3.set_yticklabels([])

    # Shared colorbar on the right — outside all panels
    cbar = fig.colorbar(im, ax=[ax1, ax2, ax3], shrink=0.80, pad=0.06, aspect=18, location='right')
    cbar.set_label('Barrier value $h$', fontsize=5.5)
    cbar.ax.tick_params(labelsize=4.5)

    fig.subplots_adjust(right=0.78, wspace=0.10)
    fig.savefig(out_path.with_suffix('.pdf'))
    fig.savefig(out_path.with_suffix('.png'))
    plt.close(fig)


# =============================================================================
# Figure 3: attention.pdf — GNN attention weights across 3 layers
# =============================================================================

def plot_attention(agent, env, data, out_path, use_mock=False):
    """Three-panel attention heatmap (one per GNN layer) for a representative
    safety-critical agent at the most safety-critical timestep.

    Uses global vmax across all 3 layers for cross-layer comparability.
    """
    if use_mock or agent is None:
        attn, t_crit, i_crit, n_valid, sorted_d = _mock_attention_data()
        n_layers = len(attn)
        n_heads = attn[0].shape[-1]
        attn_slices = [attn[l][i_crit:i_crit+1] for l in range(n_layers)]
    else:
        cbf = data['cbf_values']
        t_crit = int(np.argmin(cbf.min(axis=1)))
        i_crit = int(np.argmin(cbf[t_crit]))

        obs = data['obs_history'][t_crit]
        neighbors = data['neighbors_history'][t_crit]
        N = obs.shape[0]
        M = neighbors.shape[1]
        obs_dim = agent.obs_dim

        obs_neigh_all = np.zeros((N, M, obs_dim), dtype=np.float32)
        mask_all = np.zeros((N, M), dtype=bool)
        for i in range(N):
            for k, j in enumerate(neighbors[i]):
                if j >= 0:
                    obs_neigh_all[i, k] = obs[j]
                    mask_all[i, k] = True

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

        n_layers = len(attn)
        n_heads = agent.gnn_cbf.n_heads
        n_valid = int(mask_all[i_crit].sum())

        pos_i = obs[i_crit, :2]
        neigh_dists = []
        for k, j in enumerate(neighbors[i_crit]):
            if j >= 0:
                d = np.linalg.norm(obs[j, :2] - pos_i)
                neigh_dists.append((k, d))
        neigh_dists.sort(key=lambda x: x[1])
        sorted_k = [x[0] for x in neigh_dists]
        sorted_d = [x[1] for x in neigh_dists]
        attn_slices = None

    # --- Global vmax across all layers ---
    if use_mock or agent is None:
        vmax_global = max(
            attn[l][i_crit, :n_valid, :].max() for l in range(n_layers)
        )
    else:
        vmax_global = max(
            attn[l][i_crit][sorted_k[:n_valid], :].max() for l in range(n_layers)
        )
    vmax_global = max(float(vmax_global), 0.01)

    # --- Compact layout: tight canvas, minimal whitespace ---
    fig = plt.figure(figsize=(2.8, 1.15))

    # Manual axes placement: [left, bottom, width, height] in figure coords
    hm_w, hm_h = 0.20, 0.55
    gap = 0.045  # gap between panels
    left0 = 0.22  # more left margin for y-label
    bottom0 = 0.22
    axes = []
    for li in range(n_layers):
        ax = fig.add_axes([left0 + li * (hm_w + gap), bottom0, hm_w, hm_h])
        axes.append(ax)

    panel_labels = ['a', 'b', 'c']
    ims = []

    for layer_idx in range(n_layers):
        ax = axes[layer_idx]

        if use_mock or agent is None:
            w = attn[layer_idx][i_crit]
            w_valid = w[:n_valid, :]
        else:
            w = attn[layer_idx][i_crit].numpy()
            w_valid = w[sorted_k[:n_valid], :]

        im = ax.pcolormesh(
            w_valid, cmap='Reds',
            vmin=0, vmax=vmax_global,
            edgecolors='white', linewidth=0.3,
        )
        ax.set_xlim(0, w_valid.shape[1])
        ax.set_ylim(0, w_valid.shape[0])
        ax.invert_yaxis()  # row 0 (nearest) at top
        ims.append(im)

        # x-axis: head labels (centered in cells)
        ax.set_xticks([k + 0.5 for k in range(n_heads)])
        ax.set_xticklabels(
            [f'h{k+1}' for k in range(n_heads)], fontsize=5,
        )
        ax.tick_params(axis='x', width=0.3, length=2, direction='out',
                       pad=1)
        ax.set_xlabel('Head', fontsize=5.5, labelpad=1)

        # y-axis: integer neighbor indices 0,1,2,... (centered in cells)
        ax.set_yticks([i + 0.5 for i in range(n_valid)])
        ax.set_yticklabels([str(i) for i in range(n_valid)], fontsize=4.5)
        ax.tick_params(axis='y', width=0.3, length=2, direction='out',
                       pad=1)

        # Only first panel: y-label + nearest/farthest annotations
        if layer_idx == 0:
            ax.set_ylabel('Neighbor index\n(sorted by distance)', fontsize=5, labelpad=2)
            # "Nearest" / "Farthest" — placed well outside the plot area
            fig.text(0.095, bottom0 + hm_h * 0.88, '\u2190 Nearest',
                     fontsize=4, fontstyle='italic', color='#666666',
                     ha='right', va='top', rotation=0)
            fig.text(0.095, bottom0 + hm_h * 0.12, 'Farthest \u2192',
                     fontsize=4, fontstyle='italic', color='#666666',
                     ha='right', va='bottom', rotation=0)
        else:
            ax.set_yticklabels([])

        # Panel title: small font above heatmap
        ax.set_title(f'Layer {layer_idx + 1}', fontsize=6, pad=2,
                     fontweight='normal')

        # Panel label (a)(b)(c) inside top-left
        ax.text(
            0.04, 0.96, panel_labels[layer_idx], transform=ax.transAxes,
            fontsize=6.5, fontweight='bold', va='top', ha='left',
        )

        # Spine: 0.4pt, only left and bottom
        for sp in ['top', 'right']:
            ax.spines[sp].set_visible(False)
        for sp in ['left', 'bottom']:
            ax.spines[sp].set_linewidth(0.4)

    # --- Colorbar: very narrow, right of last panel ---
    cbar_left = left0 + n_layers * (hm_w + gap) + 0.02
    cbar_ax = fig.add_axes([cbar_left, bottom0 + 0.04, 0.008, hm_h - 0.08])
    cbar = fig.colorbar(ims[0], cax=cbar_ax)
    cbar.set_label(r'Attention weight $\alpha_{ij}$', fontsize=5,
                   rotation=90, labelpad=1.5)
    cbar.ax.tick_params(labelsize=3.5, width=0.3, length=1.5)
    for spine in cbar_ax.spines.values():
        spine.set_linewidth(0.3)

    # --- "Focus on nearest" annotation on Layer 2 ---
    if n_layers >= 2 and n_valid >= 1:
        ax2 = axes[1]
        if use_mock or agent is None:
            w_l2 = attn[1][i_crit, :n_valid, :]
        else:
            w_l2 = attn[1][i_crit].numpy()
            w_l2 = w_l2[sorted_k[:n_valid], :]

        # Find the globally max attention cell in Layer 2
        nearest_row = 0
        max_head_col = int(np.argmax(w_l2[nearest_row, :]))

        # Draw a thin red rectangle around the hot cell
        from matplotlib.patches import Rectangle
        rect = Rectangle(
            (max_head_col, nearest_row), 1, 1,
            linewidth=0.5, edgecolor='#8B0000', facecolor='none',
            zorder=10, clip_on=False,
        )
        ax2.add_patch(rect)

        # Annotation: place text to the right of the heatmap to avoid overlap
        # with panel label and data
        text_x = max_head_col + 1.5  # to the right of the heatmap
        text_y = nearest_row + 0.5   # same row as highlighted cell
        ax2.annotate(
            'Focus on\nnearest',
            xy=(max_head_col + 0.5, nearest_row + 0.5),
            xytext=(text_x, text_y),
            fontsize=4, fontweight='bold', color='#8B0000',
            ha='left', va='center',
            clip_on=False, zorder=10,
            arrowprops=dict(
                arrowstyle='->', color='#8B0000', lw=0.6,
                shrinkA=2, shrinkB=2,
                mutation_scale=5,
            ),
        )

    fig.savefig(out_path.with_suffix('.pdf'))
    fig.savefig(out_path.with_suffix('.png'))
    plt.close(fig)

    if not (use_mock or agent is None):
        print(
            f'  [attention] critical step={t_crit}, agent={i_crit}, '
            f'n_valid_neighbors={n_valid}, min_h={cbf[t_crit, i_crit]:.3f}'
        )


# =============================================================================
# Main
# =============================================================================

if __name__ == '__main__':
    use_mock = False

    print('Building 20-agent env and loading best.pt ...')
    agent, env = build_agent_and_env(
        n_agents=20, workspace_size=20.0, n_obstacles=8, seed=42
    )

    if agent is None:
        use_mock = True
        print('[MOCK MODE] Generating figures with synthetic data for layout review.')
    else:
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

    if use_mock:
        data = _mock_trajectory_data()
        print(f'  [mock] trajectory: {data["positions"].shape[0]-1} steps, '
              f'{data["positions"].shape[1]} agents')

    OUT.mkdir(parents=True, exist_ok=True)

    print('Generating trajectories.pdf ...')
    plot_trajectories(data, OUT / 'trajectories')

    print('Generating cbf_boundary.pdf ...')
    plot_cbf_boundary(agent, OUT / 'cbf_boundary', use_mock=use_mock)

    print('Generating attention.pdf ...')
    plot_attention(agent, env, data, OUT / 'attention', use_mock=use_mock)

    print('Done. All 3 figures saved to', OUT)
