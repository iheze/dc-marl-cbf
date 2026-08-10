"""
Data-pipeline step (ii)-(iii) of Appendix A.1:
aggregate per-seed evaluation logs into mean +/- std tables and extract the
per-seed best-checkpoint archive used by the statistical scripts.

Input : experiment_results/{env}/{method}/seed_{s}/eval_log.jsonl
        (last row carries the "checkpoint: best" tag)
Output: experiment_results/{env}/{method}/aggregated.json
        experiment_results/per_seed_data.json
        experiment_results/summary.json

Run:  python _build_aggregated.py [results_dir]
"""

import json
import sys
from pathlib import Path

from dcmarlcbf.evaluator import ExperimentEvaluator, aggregate_all_results


def extract_per_seed_data(results_dir: Path, n_seeds: int = 5) -> dict:
    """Extract per-seed best-checkpoint success/collision rates from eval logs.

    Mirrors Appendix A.1 item (ii): per_seed_data.json archives, for every
    environment, method, and seed, the best-checkpoint evaluation metrics,
    which are the inputs to the paired t-tests of Table (statistical tests).
    """
    per_seed: dict = {}
    env_dirs = [d for d in results_dir.iterdir() if d.is_dir() and not d.name.startswith('__')]
    for env_dir in env_dirs:
        env_name = env_dir.name
        per_seed[env_name] = {}
        for method_dir in env_dir.iterdir():
            if not method_dir.is_dir() or method_dir.name.startswith('__'):
                continue
            method_name = method_dir.name
            per_seed[env_name][method_name] = {}
            for seed in range(n_seeds):
                seed_dir = method_dir / f'seed_{seed}'
                eval_log = seed_dir / 'eval_log.jsonl'
                if not eval_log.exists():
                    continue
                # Last row carrying the "checkpoint: best" tag
                best = None
                for line in eval_log.open('r'):
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    if rec.get('checkpoint') == 'best':
                        best = rec
                if best is not None:
                    per_seed[env_name][method_name][str(seed)] = {
                        'success_rate': best.get('success_rate'),
                        'collision_rate': best.get('collision_rate'),
                        'inference_time_ms': best.get('inference_time_ms'),
                        'safety_margin_mean': best.get('safety_margin_mean'),
                    }
    return per_seed


def main() -> None:
    results_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path('experiment_results')
    if not results_dir.exists():
        print(f'[skip] {results_dir} not found; nothing to aggregate.')
        return

    # (iii) aggregated.json for every env/method + summary.json
    aggregate_all_results(str(results_dir))

    # (ii) per-seed best-checkpoint archive
    per_seed = extract_per_seed_data(results_dir)
    out_path = results_dir / 'per_seed_data.json'
    with out_path.open('w') as f:
        json.dump(per_seed, f, indent=2, default=str)
    print(f'[ok] per-seed archive written to {out_path} '
          f'({len(per_seed)} environments)')


if __name__ == '__main__':
    main()
