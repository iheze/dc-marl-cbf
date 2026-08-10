"""
Data-pipeline step (iv) of Appendix A.1:
paired t-tests of DC-MARL-CBF vs. each baseline on per-seed best-checkpoint
success/collision rates (same-seed pairing).

Input : experiment_results/per_seed_data.json   (produced by _build_aggregated.py)
Output: experiment_results/paired_t_stats.json
        experiment_results/stats_paired.txt

Run:  python _paired_stats.py [results_dir]
"""

import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

from dcmarlcbf.evaluator import METHOD_DISPLAY, ENV_DISPLAY

DC_MARL = 'dcmarlcbf'


def paired_t_tests(per_seed: dict) -> dict:
    """For each env and baseline, run a paired t-test on success rate
    (and collision rate) using the seeds shared by both methods."""
    out: dict = {}
    for env, methods in per_seed.items():
        if DC_MARL not in methods:
            continue
        dcmarl_seeds = methods[DC_MARL]
        out[env] = {}
        for method, seeds in methods.items():
            if method == DC_MARL:
                continue
            common = sorted(set(dcmarl_seeds) & set(seeds))
            if len(common) < 2:
                continue
            x = np.array([dcmarl_seeds[s]['success_rate'] for s in common], dtype=float)
            y = np.array([seeds[s]['success_rate'] for s in common], dtype=float)
            diff = x - y
            t_stat, p_val = stats.ttest_rel(x, y)
            n_obs = x[~np.isnan(x)].size
            out[env][method] = {
                'n_seeds': len(common),
                'delta_success_mean': float(np.nanmean(diff)),
                't_statistic': float(t_stat),
                'p_value': float(p_val),
            }
    return out


def main() -> None:
    results_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path('experiment_results')
    per_seed_path = results_dir / 'per_seed_data.json'
    if not per_seed_path.exists():
        print(f'[skip] {per_seed_path} not found; run _build_aggregated.py first.')
        return

    with per_seed_path.open('r') as f:
        per_seed = json.load(f)

    stats_out = paired_t_tests(per_seed)
    with (results_dir / 'paired_t_stats.json').open('w') as f:
        json.dump(stats_out, f, indent=2, default=str)

    lines = ['Paired t-test (DC-MARL-CBF vs. baseline), success rate',
             '=' * 60]
    for env, baselines in stats_out.items():
        lines.append(f'\n[{ENV_DISPLAY.get(env, env)}]')
        for method, s in baselines.items():
            lines.append(
                f"  {METHOD_DISPLAY.get(method, method):<14} "
                f"n={s['n_seeds']}  Delta={s['delta_success_mean']:+.2f}  "
                f"t={s['t_statistic']:.2f}  p={s['p_value']:.4f}"
            )
    text_path = results_dir / 'stats_paired.txt'
    text_path.write_text('\n'.join(lines), encoding='utf-8')
    print(f'[ok] paired t-test results written to {results_dir / "paired_t_stats.json"} '
          f'and {text_path}')


if __name__ == '__main__':
    main()
