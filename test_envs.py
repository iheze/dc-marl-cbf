"""Quick environment verification after difficulty reduction."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from dcmarlcbf.envs.grid2d import Grid2DEnv
from dcmarlcbf.envs.uav3d import MultiUAV3DEnv
from dcmarlcbf.envs.warehouse import WarehouseEnv

print("=" * 50)
print("Testing Grid2D (4 agents, 15x15, 3 obstacles)")
env = Grid2DEnv(n_agents=4, workspace_size=15.0, n_obstacles=3, max_steps=150, difficulty=0.2)
print(f"  Agents: {env.n_agents}, Workspace: {env.workspace_size}, max_steps: {env.max_steps}")
obs, info = env.reset()
print(f"  Obs shape: {obs.shape}")
for t in range(150):
    actions = np.random.uniform(-1, 1, (env.n_agents, 2))
    obs, rewards, dones, truncated, infos = env.step(actions)
    if all(dones):
        print(f"  All reached goal at step {t+1}")
        break
    if truncated:
        print(f"  Truncated at step {t+1}")
        break
print(f"  Reached: {env.reached_goal}, success_rate: {infos['success_rate']:.2f}")
print("  Grid2D OK!")

print("=" * 50)
print("Testing UAV3D (4 agents, 80x80x30)")
env = MultiUAV3DEnv(n_agents=4, workspace=(80.0, 80.0, 30.0),
                     n_static_obstacles=3, n_dynamic_obstacles=1, n_nofly_zones=1,
                     max_steps=200, safety_distance=1.5)
print(f"  Agents: {env.n_agents}, Workspace: {env.workspace}, max_steps: {env.max_steps}")
obs, info = env.reset()
print(f"  Obs shape: {obs.shape}")
for t in range(200):
    actions = np.random.uniform(-2, 2, (env.n_agents, 3))
    obs, rewards, dones, truncated, infos = env.step(actions)
    if all(dones):
        print(f"  All reached goal at step {t+1}")
        break
    if truncated:
        print(f"  Truncated at step {t+1}")
        break
print(f"  Reached: {env.reached_goal}, success_rate: {infos['success_rate']:.2f}")
print("  UAV3D OK!")

print("=" * 50)
print("Testing Warehouse (6 agents, medium layout)")
env = WarehouseEnv(n_agents=6, layout='medium', max_steps=300, safety_distance=0.8)
print(f"  Agents: {env.n_agents}, Grid: {env.grid_width}x{env.grid_height}, max_steps: {env.max_steps}")
obs, info = env.reset()
print(f"  Obs shape: {obs.shape}")
for t in range(300):
    actions = np.random.uniform(-1, 1, (env.n_agents, 2))
    obs, rewards, dones, truncated, infos = env.step(actions)
    if all(dones):
        print(f"  All reached goal at step {t+1}")
        break
    if truncated:
        print(f"  Truncated at step {t+1}")
        break
print(f"  Task complete: {env.task_complete}, completion_rate: {infos['completion_rate']:.2f}")
print("  Warehouse OK!")

print("=" * 50)
print("All environments verified successfully!")
