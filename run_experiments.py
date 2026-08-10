"""
DC-MARL-CBF 统一实验调度脚本。

用法：
  python run_experiments.py --env grid2d --method dcmarlcbf --seeds 5
  python run_experiments.py --env all --method all --seeds 5
  python run_experiments.py --env grid2d --method dcmarlcbf --seeds 5 --quick  # 快速验证模式
"""

import argparse
import json
import os
import sys
import time
import traceback
import numpy as np
import torch


class NumpyEncoder(json.JSONEncoder):
    """JSON encoder that handles numpy types."""
    def default(self, obj):
        if isinstance(obj, (np.floating, np.integer)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, torch.Tensor):
            return obj.item()
        return super().default(obj)

# Ensure the paper/ directory is on sys.path so that `dcmarlcbf` is importable
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from dcmarlcbf.config import TrainConfig, EnvConfig, ENV_CONFIGS
from dcmarlcbf.envs import Grid2DEnv, SafeMultiAgentAntEnv, MultiUAV3DEnv, WarehouseEnv
from dcmarlcbf.agents import AGENT_REGISTRY
from dcmarlcbf.trainer import Trainer
from dcmarlcbf.utils import set_seed


# ──────────────────────────────────────────────
# Mapping from CLI env names to config keys & registry keys
# ──────────────────────────────────────────────

# CLI name → ENV_REGISTRY key
ENV_TO_REGISTRY_KEY = {
    'grid2d': 'grid2d',
    'mujoco_safe': 'mujoco_ant',
    'uav3d': 'uav3d',
    'warehouse': 'warehouse',
}

# CLI name → TrainConfig.env key (used for env_config lookup)
ENV_TO_CONFIG_KEY = {
    'grid2d': 'navigation_medium',
    'mujoco_safe': 'navigation_medium',
    'uav3d': 'uav3d',
    'warehouse': 'warehouse',
}

# Default n_agents per environment
DEFAULT_N_AGENTS = {
    'grid2d': 4,
    'mujoco_safe': 4,
    'uav3d': 3,
    'warehouse': 6,
}

# All available environments and methods
ALL_ENVS = ['grid2d', 'mujoco_safe', 'uav3d', 'warehouse']
ALL_METHODS = ['dcmarlcbf', 'cbs', 'maddpg', 'mappo_lagrangian', 'macpo', 'gcbf_plus', 'hmarl_cbf']


def parse_args():
    parser = argparse.ArgumentParser(description='DC-MARL-CBF Experiments')
    parser.add_argument('--env', type=str, default='grid2d',
                        choices=['grid2d', 'mujoco_safe', 'uav3d', 'warehouse', 'all'],
                        help='Environment name')
    parser.add_argument('--method', type=str, default='dcmarlcbf',
                        choices=['dcmarlcbf', 'cbs', 'maddpg', 'mappo_lagrangian', 'macpo', 'gcbf_plus', 'hmarl_cbf', 'all'],
                        help='Method name')
    parser.add_argument('--seeds', type=int, default=5, help='Number of random seeds')
    parser.add_argument('--seed_list', type=str, default=None,
                        help='Comma-separated seed values, e.g. 42,123,256 (overrides --seeds count)')
    parser.add_argument('--output_dir', type=str, default='experiment_results', help='Output directory')
    parser.add_argument('--quick', action='store_true', help='Quick validation mode (fewer episodes)')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--n_agents', type=int, default=None, help='Override number of agents')
    parser.add_argument('--max_iterations', type=int, default=None, help='Override max iterations')
    parser.add_argument('--eval_interval', type=int, default=None,
                        help='Override eval interval (default: max(50, max_iterations // 10))')
    parser.add_argument('--n_eval_episodes', type=int, default=None,
                        help='Override number of eval episodes per evaluation (default: 5)')
    parser.add_argument('--force', action='store_true', help='Force re-run even if results exist')
    parser.add_argument('--cbf_disabled', action='store_true',
                        help='Ablation: disable GNN-CBF + CBF-QP (pure MAPPO policy)')
    return parser.parse_args()


def create_env(env_name, n_agents=None, difficulty=0.5):
    """创建环境实例。

    Args:
        env_name: CLI environment name (e.g. 'grid2d', 'mujoco_safe').
        n_agents: Number of agents (None → use default).
        difficulty: Environment difficulty in [0, 1].

    Returns:
        env: Environment instance.
    """
    if n_agents is None:
        n_agents = DEFAULT_N_AGENTS.get(env_name, 10)

    reg_key = ENV_TO_REGISTRY_KEY[env_name]

    if env_name == 'grid2d':
        env = Grid2DEnv(
            n_agents=n_agents,
            workspace_size=15.0,
            n_obstacles=3,
            max_steps=150,
            safety_distance=0.5,
            difficulty=difficulty,
        )
    elif env_name == 'mujoco_safe':
        env = SafeMultiAgentAntEnv(
            n_agents=n_agents,
            workspace_size=20.0,
            safety_distance=1.5,
            max_steps=500,
        )
    elif env_name == 'uav3d':
        env = MultiUAV3DEnv(
            n_agents=n_agents,
            workspace=(20.0, 20.0, 15.0),
            n_static_obstacles=1,
            n_dynamic_obstacles=0,
            n_nofly_zones=0,
            max_steps=300,
            safety_distance=0.8,
            goal_threshold=5.0,
            obstacle_radius=1.5,
        )
    elif env_name == 'warehouse':
        env = WarehouseEnv(
            n_agents=n_agents,
            layout='medium',
            max_steps=300,
            safety_distance=0.8,
        )
    else:
        raise ValueError(f"Unknown environment: {env_name}")

    return env


def create_agent(method_name, env, config, device):
    """创建agent实例。

    Args:
        method_name: Method key in AGENT_REGISTRY.
        env: Environment instance.
        config: TrainConfig.
        device: Device string.

    Returns:
        agent: Agent instance.
    """
    if method_name not in AGENT_REGISTRY:
        raise ValueError(
            f"Unknown method '{method_name}'. Available: {list(AGENT_REGISTRY.keys())}"
        )

    agent_cls = AGENT_REGISTRY[method_name]

    # CBS has extra constructor args
    if method_name == 'cbs':
        # max_nodes: 冲突树节点上限，限制共享目标场景下单次求解耗时
        # max_t: A* 路径长度上限
        agent = agent_cls(env, config, grid_size=20, timeout=5.0,
                          max_nodes=400, max_t=120)
    else:
        agent = agent_cls(env, config)

    return agent


def build_config(env_name, method_name, seed, device, max_iterations, quick=False,
                 eval_interval=None, n_eval_episodes=None, cbf_enabled=True):
    """Build a TrainConfig for the given experiment.

    Args:
        env_name: CLI environment name.
        method_name: Method name.
        seed: Random seed.
        device: Device string.
        max_iterations: Max training iterations.
        quick: If True, use minimal settings for quick validation.

    Returns:
        config: TrainConfig instance.
    """
    config_key = ENV_TO_CONFIG_KEY.get(env_name, 'navigation_medium')
    env_config = ENV_CONFIGS.get(config_key)

    if quick:
        mi = max_iterations or 50
        config = TrainConfig(
            env=config_key,
            seed=seed,
            training_iterations=mi,
            log_interval=max(5, mi // 40),
            eval_interval=max(10, mi // 20),
            n_eval_episodes=5,
            batch_size_episodes=8,
            ppo_epochs=2,
            mini_batch_size=64,
            device=device,
            env_config=env_config,
            early_stopping_patience=100,  # disable early stopping for quick test
            save_interval=mi,
        )
    else:
        # Scale intervals to fit the training budget
        mi = max_iterations or 1_000_000
        eval_iv = eval_interval or max(50, mi // 10)  # evaluate ~10 times during training
        log_iv = max(10, mi // 20)        # log ~20 times during training
        n_eval = n_eval_episodes or 5
        config = TrainConfig(
            env=config_key,
            seed=seed,
            training_iterations=mi,
            log_interval=log_iv,
            eval_interval=eval_iv,
            n_eval_episodes=n_eval,
            device=device,
            env_config=env_config,
            early_stopping_patience=9999,  # disable early stopping for full runs
            save_interval=mi,             # save only at end
            cbf_enabled=cbf_enabled,
        )

    return config


def run_single_experiment(env_name, method_name, seed, config, output_dir, quick=False):
    """运行单次实验。

    1. 设置随机种子
    2. 创建环境
    3. 创建agent
    4. 创建trainer
    5. 运行训练
    6. 保存结果到 output_dir/{env_name}/{method_name}/seed_{seed}/

    Returns:
        dict with train_log and eval_log paths, or None on error.
    """
    seed_dir = os.path.join(output_dir, env_name, method_name, f"seed_{seed}")
    os.makedirs(seed_dir, exist_ok=True)

    print(f"  Seed {seed}: dir={seed_dir}")

    # 1. Set seeds
    set_seed(seed)

    # 2. Create environment
    n_agents = DEFAULT_N_AGENTS.get(env_name, 10)
    # Use initial difficulty from curriculum config instead of hardcoding
    initial_difficulty = config.get_curriculum_difficulty(0)
    env = create_env(env_name, n_agents=n_agents, difficulty=initial_difficulty)

    # 3. Create agent
    agent = create_agent(method_name, env, config, config.device)

    # 4. Create trainer
    trainer = Trainer(env=env, agent=agent, config=config, log_dir=seed_dir)

    # 5. Run training
    t0 = time.time()
    try:
        train_log, eval_log = trainer.train()
    except Exception as e:
        print(f"  [ERROR] Training failed for seed {seed}: {e}")
        traceback.print_exc()
        # Save error info
        error_info = {"error": str(e), "traceback": traceback.format_exc()}
        with open(os.path.join(seed_dir, "error.json"), "w") as f:
            json.dump(error_info, f, indent=2, cls=NumpyEncoder)
        return None

    elapsed = time.time() - t0

    # 6. Save train_log and eval_log as JSONL
    train_log_path = os.path.join(seed_dir, "train_log.jsonl")
    with open(train_log_path, "w") as f:
        for entry in train_log:
            entry["seed"] = seed
            entry["env"] = env_name
            entry["method"] = method_name
            f.write(json.dumps(entry, cls=NumpyEncoder) + "\n")

    eval_log_path = os.path.join(seed_dir, "eval_log.jsonl")
    with open(eval_log_path, "w") as f:
        for entry in eval_log:
            entry["seed"] = seed
            entry["env"] = env_name
            entry["method"] = method_name
            f.write(json.dumps(entry, cls=NumpyEncoder) + "\n")

    # Save run metadata
    meta = {
        "seed": seed,
        "env": env_name,
        "method": method_name,
        "elapsed_seconds": elapsed,
        "n_train_entries": len(train_log),
        "n_eval_entries": len(eval_log),
    }
    with open(os.path.join(seed_dir, "metadata.json"), "w") as f:
        json.dump(meta, f, indent=2, cls=NumpyEncoder)

    print(f"  Seed {seed}: done in {elapsed:.1f}s, "
          f"train_entries={len(train_log)}, eval_entries={len(eval_log)}")

    return {"train_log": train_log_path, "eval_log": eval_log_path}


def aggregate_seeds(env_name, method_name, output_dir, n_seeds, seed_values=None):
    """聚合多种子结果。

    读取所有seed的train_log.jsonl和eval_log.jsonl，
    计算均值±标准差，输出aggregated.json。
    """
    base_dir = os.path.join(output_dir, env_name, method_name)
    seed_dirs = []
    if seed_values is None:
        seed_values = list(range(n_seeds))
    for seed in seed_values:
        sd = os.path.join(base_dir, f"seed_{seed}")
        if os.path.isdir(sd):
            seed_dirs.append((seed, sd))

    if not seed_dirs:
        print(f"  [WARN] No seed directories found for {env_name}/{method_name}")
        return None

    # Aggregate eval logs
    all_eval_data = {}  # seed -> list of eval entries
    for seed, sd in seed_dirs:
        eval_path = os.path.join(sd, "eval_log.jsonl")
        if os.path.isfile(eval_path):
            entries = []
            with open(eval_path, "r") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        entries.append(json.loads(line))
            all_eval_data[seed] = entries

    # Compute mean ± std for key metrics across seeds
    main_results = {}
    if all_eval_data:
        # Find common metrics
        metric_keys = [
            "collision_rate", "success_rate", "makespan",
            "sum_of_costs", "dual_variables_mean",
            "safety_margin_mean", "inference_time_ms",
        ]

        # For each metric, collect final values across seeds
        for mk in metric_keys:
            final_values = []
            for seed, entries in all_eval_data.items():
                if entries:
                    val = entries[-1].get("metrics", {}).get(mk, entries[-1].get(mk, 0.0))
                    final_values.append(float(val))

            if final_values:
                main_results[mk] = {
                    "mean": float(np.mean(final_values)),
                    "std": float(np.std(final_values)),
                    "values": final_values,
                }

    aggregated = {
        "env": env_name,
        "method": method_name,
        "n_seeds": len(seed_dirs),
        "seeds_completed": [s for s, _ in seed_dirs],
        "main_results": main_results,
    }

    agg_path = os.path.join(base_dir, "aggregated.json")
    with open(agg_path, "w") as f:
        json.dump(aggregated, f, indent=2, cls=NumpyEncoder)

    print(f"  Aggregated {len(seed_dirs)} seeds → {agg_path}")
    return aggregated


def main():
    args = parse_args()

    # Determine experiment list
    envs = ALL_ENVS if args.env == 'all' else [args.env]
    methods = ALL_METHODS if args.method == 'all' else [args.method]

    # Quick mode: fewer iterations for validation
    if args.quick:
        max_iterations = args.max_iterations if args.max_iterations else 50
    elif args.max_iterations:
        max_iterations = args.max_iterations
    else:
        max_iterations = 1_000_000

    # Create output directory
    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)

    print(f"DC-MARL-CBF Experiment Runner")
    print(f"  Environments: {envs}")
    print(f"  Methods:      {methods}")
    print(f"  Seeds:        {args.seeds}")
    print(f"  Max iter:     {max_iterations}")
    print(f"  Device:       {args.device}")
    print(f"  Output:       {output_dir}")
    print(f"  Quick mode:   {args.quick}")

    # Determine seed values
    if args.seed_list:
        seed_values = [int(s) for s in args.seed_list.split(',')]
    else:
        seed_values = list(range(args.seeds))

    # Run all experiments
    results_summary = {}
    total_experiments = len(envs) * len(methods)
    exp_count = 0

    for env_name in envs:
        for method_name in methods:
            exp_count += 1
            print(f"\n{'='*60}")
            print(f"[{exp_count}/{total_experiments}] "
                  f"Environment: {env_name} | Method: {method_name}")
            print(f"{'='*60}")

            # Run each seed
            seed_results = {}
            for seed in seed_values:
                # Skip if seed directory already exists with results (unless --force)
                seed_dir = os.path.join(output_dir, env_name, method_name, f"seed_{seed}")
                eval_path = os.path.join(seed_dir, "eval_log.jsonl")
                if not args.force and os.path.isdir(seed_dir) and os.path.isfile(eval_path):
                    # Check if eval_log has content
                    with open(eval_path, 'r') as f:
                        lines = [l for l in f if l.strip()]
                    if len(lines) > 0:
                        print(f"  Seed {seed}: already completed, skipping.")
                        seed_results[seed] = {"train_log": os.path.join(seed_dir, "train_log.jsonl"), "eval_log": eval_path}
                        continue

                config = build_config(
                    env_name, method_name, seed,
                    args.device, max_iterations, quick=args.quick,
                    eval_interval=args.eval_interval,
                    n_eval_episodes=args.n_eval_episodes,
                    cbf_enabled=not args.cbf_disabled,
                )
                result = run_single_experiment(
                    env_name, method_name, seed, config,
                    output_dir, quick=args.quick,
                )
                seed_results[seed] = result

            # Aggregate multi-seed results
            agg = aggregate_seeds(env_name, method_name, output_dir, len(seed_values), seed_values)

            key = f"{env_name}/{method_name}"
            results_summary[key] = {
                "env": env_name,
                "method": method_name,
                "n_seeds": args.seeds,
                "seeds_completed": [s for s, r in seed_results.items() if r is not None],
                "aggregated": agg,
            }

    # Save overall summary
    summary_path = os.path.join(output_dir, 'summary.json')
    with open(summary_path, "w") as f:
        json.dump(results_summary, f, indent=2, cls=NumpyEncoder)

    print(f"\n{'='*60}")
    print(f"All experiments completed!")
    print(f"Results saved to: {output_dir}")
    print(f"Summary: {summary_path}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
