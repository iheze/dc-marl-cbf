"""Parallel experiment runner for DC-MARL-CBF.

Launches multiple `run_experiments.py` subprocesses concurrently so that the
underutilised GPU/CPU are shared across independent (env, method) jobs.

Usage:
    python run_parallel.py --jobs 2 --max_iterations 5000 --seeds 1
"""

import argparse
import os
import subprocess
import sys
import time
from datetime import datetime

ALL_ENVS = ["grid2d", "mujoco_safe", "uav3d", "warehouse"]
ALL_METHODS = [
    "dcmarlcbf", "cbs", "maddpg", "mappo_lagrangian",
    "macpo", "gcbf_plus", "hmarl_cbf",
]


def main():
    parser = argparse.ArgumentParser(description="Run DC-MARL-CBF experiments in parallel")
    parser.add_argument("--jobs", type=int, default=2, help="Number of concurrent experiment processes")
    parser.add_argument("--max_iterations", type=int, default=5000, help="Training iterations per run")
    parser.add_argument("--seeds", type=int, default=1, help="Number of seeds per (env, method)")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--eval_interval", type=int, default=1000, help="Eval interval (fewer evals = faster)")
    parser.add_argument("--n_eval_episodes", type=int, default=3, help="Eval episodes per evaluation")
    parser.add_argument("--output_dir", type=str, default="experiment_results")
    args = parser.parse_args()

    tasks = [(e, m) for e in ALL_ENVS for m in ALL_METHODS]
    total = len(tasks)
    log_root = os.path.join(args.output_dir, "_parallel_logs")
    os.makedirs(log_root, exist_ok=True)

    print(f"[Parallel] {total} tasks, {args.jobs} concurrent jobs, "
          f"max_iterations={args.max_iterations}, seeds={args.seeds}, device={args.device}",
          flush=True)
    print(f"[Parallel] eval_interval={args.eval_interval}, "
          f"n_eval_episodes={args.n_eval_episodes}", flush=True)

    base = os.path.dirname(os.path.abspath(__file__))
    idx = 0
    done = 0
    failed = []
    procs = {}  # (env, method) -> Popen

    while idx < total or procs:
        # Fill free slots
        while len(procs) < args.jobs and idx < total:
            env, method = tasks[idx]
            idx += 1
            log_path = os.path.join(log_root, f"{env}_{method}.log")
            logf = open(log_path, "w", encoding="utf-8")
            cmd = [
                sys.executable, "run_experiments.py",
                "--env", env, "--method", method,
                "--seeds", str(args.seeds),
                "--max_iterations", str(args.max_iterations),
                "--device", args.device,
                "--eval_interval", str(args.eval_interval),
                "--n_eval_episodes", str(args.n_eval_episodes),
                "--output_dir", args.output_dir,
            ]
            print(f"[{idx:2d}/{total}] START  {env}/{method}  (log: {log_path})",
                  flush=True)
            procs[(env, method)] = subprocess.Popen(
                cmd, cwd=base, stdout=logf, stderr=subprocess.STDOUT
            )

        # Poll for completion
        finished = [k for k, p in procs.items() if p.poll() is not None]
        for k in finished:
            env, method = k
            p = procs.pop(k)
            done += 1
            if p.returncode != 0:
                failed.append((env, method, p.returncode))
                print(f"[{done:2d}/{total}] FAIL  {env}/{method} (rc={p.returncode})",
                      flush=True)
            else:
                print(f"[{done:2d}/{total}] DONE  {env}/{method}  "
                      f"({datetime.now().strftime('%H:%M:%S')})", flush=True)

        time.sleep(5)

    print(f"\n[Parallel] Finished: {total - len(failed)} OK, {len(failed)} FAILED", flush=True)
    for env, method, rc in failed:
        log_path = os.path.join(log_root, f"{env}_{method}.log")
        print(f"  FAILED: {env}/{method} (rc={rc}) — see {log_path}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
