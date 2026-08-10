"""
实验结果评估器。
从JSONL日志中聚合多种子结果，计算均值±标准差。
输出aggregated.json供图表脚本使用。
"""

import json
import os
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from collections import defaultdict


# 方法名映射：内部名 → 显示名
METHOD_DISPLAY = {
    'dcmarlcbf': 'DC-MARL-CBF',
    'cbs': 'CBS',
    'maddpg': 'MADDPG',
    'mappo_lag': 'MAPPO-Lag.',
    'macpo': 'MACPO',
    'gcbf_plus': 'GCBF+',
    'hmarl_cbf': 'HMARL-CBF',
}

# 环境名映射：内部名 → 显示名
ENV_DISPLAY = {
    'grid2d': '2D Grid',
    'mujoco_safe': 'MuJoCo',
    'uav3d': 'UAV 3D',
    'warehouse': 'Warehouse',
}


class ExperimentEvaluator:
    """实验结果评估与聚合器。

    功能：
    1. 从JSONL日志读取单次实验结果
    2. 聚合多种子结果（均值±标准差）
    3. 生成可扩展性数据（按agent数量分组）
    4. 输出标准格式JSON供图表脚本使用
    """

    def __init__(self, results_dir: str = 'experiment_results'):
        self.results_dir = Path(results_dir)

    # ------------------------------------------------------------------
    # 核心：读取单个seed的日志
    # ------------------------------------------------------------------
    def load_seed_results(self, env_name: str, method_name: str, seed: int) -> dict:
        """加载单个seed的训练和评估日志。

        读取:
        - {results_dir}/{env_name}/{method_name}/seed_{seed}/train_log.jsonl
        - {results_dir}/{env_name}/{method_name}/seed_{seed}/eval_log.jsonl

        返回: dict with 'train_metrics' and 'eval_metrics' lists
        """
        seed_dir = self.results_dir / env_name / method_name / f'seed_{seed}'
        result: dict = {'train_metrics': [], 'eval_metrics': []}

        train_path = seed_dir / 'train_log.jsonl'
        if train_path.exists():
            with open(train_path, 'r') as f:
                for line in f:
                    line = line.strip()
                    if line:
                        result['train_metrics'].append(json.loads(line))

        eval_path = seed_dir / 'eval_log.jsonl'
        if eval_path.exists():
            with open(eval_path, 'r') as f:
                for line in f:
                    line = line.strip()
                    if line:
                        result['eval_metrics'].append(json.loads(line))

        return result

    # ------------------------------------------------------------------
    # 聚合多种子
    # ------------------------------------------------------------------
    def aggregate_seeds(self, env_name: str, method_name: str,
                        n_seeds: int = 5) -> dict:
        """聚合多种子结果。

        对每个metric计算：
        - mean: 各seed最终指标的均值
        - std: 各seed最终指标的标准差
        - values: 各seed的最终指标原始值
        - trajectory_mean: 训练曲线各时间点的均值
        - trajectory_std: 训练曲线各时间点的标准差

        返回格式见模块docstring。
        """
        # 收集各seed的最终eval指标
        eval_keys = [
            'collision_rate', 'success_rate', 'makespan', 'sum_of_costs',
            'inference_time_ms', 'safety_margin_mean', 'dual_variables_mean',
        ]
        seed_final: Dict[str, List[float]] = {k: [] for k in eval_keys}

        # 收集训练曲线（按iteration对齐）
        train_curve_keys = ['collision_rate', 'policy_loss', 'value_loss',
                            'entropy', 'cbf_loss', 'constraint_cost']
        # 每个seed的曲线: {key: {iteration: value}}
        seed_curves: Dict[str, List[Dict[int, float]]] = {
            k: [] for k in train_curve_keys
        }

        seeds_completed: List[int] = []

        for seed in range(n_seeds):
            seed_dir = self.results_dir / env_name / method_name / f'seed_{seed}'
            if not seed_dir.exists():
                continue

            data = self.load_seed_results(env_name, method_name, seed)
            seeds_completed.append(seed)

            # 最终eval指标
            if data['eval_metrics']:
                last_eval = data['eval_metrics'][-1]
                for k in eval_keys:
                    if k in last_eval:
                        seed_final[k].append(float(last_eval[k]))

            # 训练曲线 — 使用 eval_metrics 中的 iteration 序列
            # eval_metrics 通常记录每个checkpoint的指标
            eval_entries = data['eval_metrics']
            if eval_entries:
                # 对于 collision_rate 等，从eval日志构建曲线
                for entry in eval_entries:
                    it = entry.get('iteration', 0)
                    for k in train_curve_keys:
                        if k in entry:
                            val = entry[k]
                            if isinstance(val, (int, float)):
                                seed_curves[k].append({it: float(val)})

        actual_n = len(seeds_completed)
        if actual_n == 0:
            return {
                'env': env_name,
                'method': method_name,
                'n_seeds': 0,
                'seeds_completed': [],
                'main_results': {},
                'training_curves': {},
            }

        # 聚合最终指标
        main_results: Dict[str, dict] = {}
        for k in eval_keys:
            vals = seed_final[k]
            if vals:
                arr = np.array(vals)
                main_results[k] = {
                    'mean': float(np.mean(arr)),
                    'std': float(np.std(arr)),
                    'values': vals,
                }
            else:
                main_results[k] = {'mean': 0.0, 'std': 0.0, 'values': []}

        # 聚合训练曲线
        training_curves: Dict[str, dict] = {}
        for k in train_curve_keys:
            curve_list = seed_curves[k]
            if not curve_list:
                continue
            # 按iteration分组
            it_values: Dict[int, List[float]] = defaultdict(list)
            for curve_entry in curve_list:
                for it, val in curve_entry.items():
                    it_values[it].append(val)
            if it_values:
                its = sorted(it_values.keys())
                means = [float(np.mean(it_values[it])) for it in its]
                stds = [float(np.std(it_values[it])) for it in its]
                training_curves[k] = {
                    'iterations': its,
                    'mean': means,
                    'std': stds,
                }

        return {
            'env': env_name,
            'method': method_name,
            'n_seeds': actual_n,
            'seeds_completed': seeds_completed,
            'main_results': main_results,
            'training_curves': training_curves,
        }

    # ------------------------------------------------------------------
    # 可扩展性
    # ------------------------------------------------------------------
    def compute_scalability(self, env_name: str, method_name: str,
                            agent_counts: Optional[List[int]] = None) -> dict:
        """计算可扩展性数据。

        扫描 results_dir 下是否存在 {env_name}_{n_agents} 子目录，
        或者从已有的聚合结果中推断。

        返回格式：
        {
            "agents": [10, 20, 50, 100, 150, 200],
            "collision_rate": {"mean": [...], "std": [...]},
            "success_rate": {"mean": [...], "std": [...]},
            "inference_time_ms": {"mean": [...], "std": [...]},
        }
        """
        if agent_counts is None:
            agent_counts = [10, 20, 50, 100, 150, 200]

        metrics = ['collision_rate', 'success_rate', 'inference_time_ms']
        result: dict = {'agents': []}
        for m in metrics:
            result[m] = {'mean': [], 'std': []}

        for n in agent_counts:
            # 尝试读取 {env_name}_n{n} 目录
            sub_env = f'{env_name}_n{n}'
            sub_dir = self.results_dir / sub_env / method_name
            if sub_dir.exists():
                agg = self.load_aggregated(sub_env, method_name)
                if agg is None:
                    agg = self.aggregate_seeds(sub_env, method_name)
                    self.save_aggregated(sub_env, method_name, agg)
                if agg and agg.get('main_results'):
                    result['agents'].append(n)
                    for m in metrics:
                        mr = agg['main_results'].get(m, {})
                        result[m]['mean'].append(mr.get('mean', 0.0))
                        result[m]['std'].append(mr.get('std', 0.0))

        return result

    # ------------------------------------------------------------------
    # 汇总
    # ------------------------------------------------------------------
    def generate_summary(self, env_names: List[str], method_names: List[str],
                         n_seeds: int = 5) -> dict:
        """生成全部实验汇总。

        返回: {
            "environments": {
                env_name: {
                    "methods": {
                        method_name: aggregated_results
                    }
                }
            },
            "comparison_table": {
                "collision_rate": {env: {method: value}},
                ...
            }
        }
        """
        environments: Dict[str, dict] = {}
        comparison_table: Dict[str, Dict[str, Dict[str, float]]] = defaultdict(
            lambda: defaultdict(dict)
        )

        for env_name in env_names:
            environments[env_name] = {'methods': {}}
            for method_name in method_names:
                agg = self.aggregate_seeds(env_name, method_name, n_seeds)
                environments[env_name]['methods'][method_name] = agg

                # 填充comparison table
                for metric, vals in agg.get('main_results', {}).items():
                    comparison_table[metric][env_name][method_name] = vals.get('mean', 0.0)

        return {
            'environments': environments,
            'comparison_table': dict(comparison_table),
        }

    # ------------------------------------------------------------------
    # 持久化
    # ------------------------------------------------------------------
    def save_aggregated(self, env_name: str, method_name: str, data: dict) -> None:
        """保存聚合结果到 {results_dir}/{env_name}/{method_name}/aggregated.json"""
        out_dir = self.results_dir / env_name / method_name
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / 'aggregated.json'
        with open(out_path, 'w') as f:
            json.dump(data, f, indent=2, default=str)

    def load_aggregated(self, env_name: str, method_name: str) -> Optional[dict]:
        """加载已保存的聚合结果"""
        path = self.results_dir / env_name / method_name / 'aggregated.json'
        if path.exists():
            with open(path, 'r') as f:
                return json.load(f)
        return None


# =====================================================================
# 便捷函数
# =====================================================================

def aggregate_all_results(results_dir: str = 'experiment_results',
                          n_seeds: int = 5) -> dict:
    """聚合所有实验结果。

    扫描results_dir下的所有env/method组合，
    对每个组合调用aggregate_seeds，
    生成并保存所有aggregated.json和summary.json。
    """
    results_path = Path(results_dir)
    if not results_path.exists():
        return {}

    evaluator = ExperimentEvaluator(results_dir)

    # 发现所有 env/method 组合
    env_dirs = [d for d in results_path.iterdir() if d.is_dir()]
    all_envs: List[str] = []
    all_methods: List[str] = set()  # type: ignore

    for env_dir in env_dirs:
        env_name = env_dir.name
        # 跳过非环境目录（如 __pycache__）
        if env_name.startswith('__'):
            continue
        all_envs.append(env_name)

        method_dirs = [d for d in env_dir.iterdir() if d.is_dir()]
        for method_dir in method_dirs:
            method_name = method_dir.name
            all_methods.add(method_name)

            # 聚合
            agg = evaluator.aggregate_seeds(env_name, method_name, n_seeds)
            evaluator.save_aggregated(env_name, method_name, agg)

    # 生成汇总
    summary = evaluator.generate_summary(all_envs, sorted(all_methods), n_seeds)
    summary_path = results_path / 'summary.json'
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2, default=str)

    return summary


def load_results_for_figures(results_dir: str = 'experiment_results') -> dict:
    """加载图表脚本所需的所有数据。

    返回格式与generate_figures3.py中硬编码数据对应的结构：
    {
        "scalability": {
            "agents": [10, 20, 50, 100, 150, 200],
            "collision_rate": {method: {"mean": [...], "std": [...]}},
            "success_rate": {method: {"mean": [...], "std": [...]}},
            "inference_time_ms": {method: {"mean": [...], "std": [...]}},
        },
        "main_results": {
            env_name: {
                method: {
                    "collision_rate": {"mean": x, "std": y},
                    "success_rate": {"mean": x, "std": y},
                    ...
                }
            }
        },
        "ablation": {
            variant: {
                "collision_rate": {"mean": x, "std": y},
                ...
            }
        },
        "training_curves": {
            env_name: {
                method: {
                    metric: {"mean": [...], "std": [...]}
                }
            }
        }
    }
    """
    results_path = Path(results_dir)
    evaluator = ExperimentEvaluator(results_dir)

    # 发现环境和方法
    env_names: List[str] = []
    method_names: set = set()

    if results_path.exists():
        for d in results_path.iterdir():
            if d.is_dir() and not d.name.startswith('__'):
                env_names.append(d.name)
                for md in d.iterdir():
                    if md.is_dir() and not md.name.startswith('__'):
                        method_names.add(md.name)

    method_names_sorted = sorted(method_names)

    # --- 可扩展性数据 ---
    scalability: dict = {
        'agents': [10, 20, 50, 100, 150, 200],
        'collision_rate': {},
        'success_rate': {},
        'inference_time_ms': {},
    }

    for method in method_names_sorted:
        for env in env_names:
            scale = evaluator.compute_scalability(env, method)
            if scale.get('agents'):
                display = METHOD_DISPLAY.get(method, method)
                scalability['collision_rate'][display] = {
                    'mean': scale['collision_rate']['mean'],
                    'std': scale['collision_rate']['std'],
                }
                scalability['success_rate'][display] = {
                    'mean': scale['success_rate']['mean'],
                    'std': scale['success_rate']['std'],
                }
                scalability['inference_time_ms'][display] = {
                    'mean': scale['inference_time_ms']['mean'],
                    'std': scale['inference_time_ms']['std'],
                }
                break  # 只用第一个有数据的env

    # --- 主结果 ---
    main_results: dict = {}
    for env in env_names:
        env_display = ENV_DISPLAY.get(env, env)
        main_results[env_display] = {}
        for method in method_names_sorted:
            agg = evaluator.load_aggregated(env, method)
            if agg is None:
                agg = evaluator.aggregate_seeds(env, method)
                evaluator.save_aggregated(env, method, agg)
            if agg and agg.get('main_results'):
                method_display = METHOD_DISPLAY.get(method, method)
                main_results[env_display][method_display] = agg['main_results']

    # --- 消融实验 ---
    ablation: dict = {}
    ablation_dir = results_path / 'ablation'
    if ablation_dir.exists():
        for variant_dir in ablation_dir.iterdir():
            if variant_dir.is_dir():
                variant = variant_dir.name
                agg_file = variant_dir / 'aggregated.json'
                if agg_file.exists():
                    with open(agg_file, 'r') as f:
                        ablation[variant] = json.load(f)

    # --- 训练曲线 ---
    training_curves: dict = {}
    for env in env_names:
        env_display = ENV_DISPLAY.get(env, env)
        training_curves[env_display] = {}
        for method in method_names_sorted:
            agg = evaluator.load_aggregated(env, method)
            if agg and agg.get('training_curves'):
                method_display = METHOD_DISPLAY.get(method, method)
                training_curves[env_display][method_display] = agg['training_curves']

    return {
        'scalability': scalability,
        'main_results': main_results,
        'ablation': ablation,
        'training_curves': training_curves,
    }
