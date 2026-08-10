"""
Trainer for DC-MARL-CBF.

Orchestrates the complete training loop aligned with Algorithm 1:
  1. Collect rollout data via environment interaction (multi-step)
  2. Update observation / reward normalisers
  3. Compute GAE advantages for reward and constraint cost
  4. Multi-epoch PPO update with mini-batch sampling
  5. Update dual variables with diminishing step size
  6. Evaluate periodically with detailed safety metrics
  7. Early stopping based on validation metrics
  8. Multi-seed training support for statistical significance
  9. Log metrics in JSONL format for downstream analysis

Key enhancements:
  - Observation / reward normalisation via RunningMeanStd
  - Multi-epoch PPO with MiniBatchGenerator
  - Early stopping with configurable patience
  - Multi-seed training loop with result aggregation
  - Detailed evaluation metrics (safety margin, constraint violation rate, etc.)
"""
from __future__ import annotations

import os
import json
import time
import copy
import numpy as np
import torch
from typing import Dict, List, Optional, Any, Tuple

from .config import TrainConfig
from .utils import (
    ReplayBuffer,
    RunningMeanStd,
    MiniBatchGenerator,
    ConstraintCostTracker,
    set_seed,
    compute_gae,
    compute_advantages,
)


class Trainer:
    """Main training loop for DC-MARL-CBF and baselines.

    Implements the full training pipeline with:
      - Observation / value normalisation
      - Multi-epoch PPO updates with mini-batch sampling
      - Dual variable management
      - Early stopping
      - Multi-seed training
      - Comprehensive logging and checkpointing

    Args:
        env: Training environment (BaseSafeEnv subclass).
        agent: Agent instance (DCMARLCBFAgent or any baseline).
        config: TrainConfig hyperparameters.
        log_dir: Directory for JSONL logs and checkpoints.
    """

    def __init__(self, env, agent, config: TrainConfig, log_dir: str = "./logs") -> None:
        self.env = env
        self.agent = agent
        self.config = config
        self.log_dir = log_dir
        # [Fix-P2] 日志中的方法名取真实 agent 类名（此前硬编码 "dcmarlcbf"，
        # 训练 cbs/maddpg/macpo 等基线时日志元数据错误）
        self.method_name = type(agent).__name__.lower()

        # Create log directory
        os.makedirs(log_dir, exist_ok=True)

        # JSONL log file
        self._log_path = os.path.join(log_dir, "metrics.jsonl")
        self._log_file = open(self._log_path, "w", encoding="utf-8")

        # Training state
        self.episode_count = 0
        self.iteration_count = 0
        self.best_success_rate = 0.0

        # Replay buffer for on-policy data
        self.buffer = ReplayBuffer(capacity=200_000)

        # Device
        self.device = torch.device(config.device)

        # --- Observation / Reward normalisers ---
        self.obs_normalizer = RunningMeanStd(
            shape=(env.obs_dim * env.n_agents,), clip=config.obs_norm_clip
        )
        self.reward_normalizer = RunningMeanStd(shape=(1,))
        self.value_normalizer = RunningMeanStd(shape=(1,))

        # Constraint cost tracker
        self.constraint_tracker = ConstraintCostTracker(alpha=0.01)

        # Early stopping state
        self._early_stop_patience = config.early_stopping_patience
        self._early_stop_metric = config.early_stopping_metric
        self._early_stop_min_delta = config.early_stopping_min_delta
        self._early_stop_min_iterations = getattr(config, 'early_stopping_min_iterations', 5000)  # [Tune]
        self._eval_history: List[Dict[str, float]] = []
        self._patience_counter = 0
        self._best_metric = -float("inf")
        self._metric_ema: Optional[float] = None  # [Tune] EMA-smoothed metric for stable early stopping

    # ------------------------------------------------------------------
    # Main training loop
    # ------------------------------------------------------------------

    def train(self) -> Tuple[List[Dict], List[Dict]]:
        """Complete training loop (aligned with Algorithm 1 + engineering best practices).

        For each iteration:
          1. Collect rollout data (multi-step episodes)
          2. Update observation / reward normalisers
          3. Compute GAE advantages for reward and constraint cost
          4. Normalise advantages
          5. PPO update (multiple epochs, mini-batches) — handled by agent.update()
          6. Update dual variables periodically
          7. Update learning rates
          8. Logging
          9. Evaluation + early stopping check
          10. Checkpointing

        Returns:
            train_log: list of training metric dicts per logging interval.
            eval_log: list of evaluation metric dicts per eval interval.
        """
        print(f"[Trainer] Starting training for {self.config.training_iterations} iterations")
        print(f"[Trainer] Environment: {self.config.env}")
        print(f"[Trainer] Log directory: {self.log_dir}")
        print(f"[Trainer] PPO epochs: {self.config.ppo_epochs}, "
              f"Mini-batch size: {self.config.mini_batch_size}")

        t_start = time.time()
        train_log: List[Dict] = []
        eval_log: List[Dict] = []

        for iteration in range(1, self.config.training_iterations + 1):
            self.iteration_count = iteration

            # --- 0. Curriculum learning: adjust difficulty ---
            self._update_curriculum(iteration)

            # --- 1. Collect rollout data ---
            rollout_data, episode_metrics = self.collect_rollout()

            # --- 2. Update normalisers ---
            if self.config.use_obs_norm:
                obs_np = rollout_data["obs"].cpu().numpy()
                self.obs_normalizer.update(obs_np)
                if hasattr(self.agent, 'obs_normalizer'):
                    self.agent.obs_normalizer.update(
                        rollout_data["obs"].reshape(-1, self.agent.obs_dim).cpu().numpy()
                    )

            # --- 3-5. Agent update (GAE + PPO + CBF + dual) ---
            if hasattr(self.agent, 'update'):
                update_metrics = self.agent.update(rollout_data)
            else:
                update_metrics = {}

            self.episode_count += 1

            # --- 6. Dual variable update (handled inside agent.update, but
            #        also do an explicit update here for non-DCMARLCBF agents) ---
            if not hasattr(self.agent, 'dual_variables'):
                constraint_cost = rollout_data.get("constraint_cost", torch.zeros(1))
                self.constraint_tracker.update(constraint_cost.mean().item())

            # --- 7. Logging ---
            if iteration % self.config.log_interval == 0:
                all_metrics = {**episode_metrics, **update_metrics}
                self.log_metrics(iteration, all_metrics)
                train_log.append({"iteration": iteration, **all_metrics})

            # --- 8. Evaluation ---
            if iteration % self.config.eval_interval == 0:
                eval_metrics = self.evaluate(n_episodes=self.config.n_eval_episodes)
                eval_entry = {"iteration": iteration, **eval_metrics}
                eval_log.append(eval_entry)
                self._eval_history.append(eval_metrics)

                # Print summary
                elapsed = time.time() - t_start
                def _fmt(v, fmt_spec):
                    try:
                        return format(float(v), fmt_spec)
                    except (ValueError, TypeError):
                        return str(v)
                print(
                    f"[Iter {iteration}/{self.config.training_iterations}] "
                    f"collision_rate={_fmt(eval_metrics.get('collision_rate', 'N/A'), '.4f')} | "
                    f"success_rate={_fmt(eval_metrics.get('success_rate', 'N/A'), '.1f')}% | "
                    f"safety_margin={_fmt(eval_metrics.get('safety_margin_mean', 'N/A'), '.3f')} | "
                    f"dual_λ={_fmt(eval_metrics.get('dual_variables_mean', 'N/A'), '.4f')} | "
                    f"makespan={_fmt(eval_metrics.get('makespan', 'N/A'), '.0f')} | "
                    f"time={elapsed:.1f}s"
                )

                # Log eval metrics
                self._log_eval_metrics(iteration, eval_metrics)

                # Track best
                sr = eval_metrics.get("success_rate", 0.0)
                if sr > self.best_success_rate:
                    self.best_success_rate = sr
                    self._save_checkpoint("best.pt")

                # --- 9. Early stopping check ---
                if self._check_early_stopping(eval_metrics):
                    print(f"[Trainer] Early stopping triggered at iteration {iteration}")
                    break

            # --- 10. Periodic checkpoint ---
            if iteration % self.config.save_interval == 0:
                self._save_checkpoint(f"checkpoint_{iteration}.pt")

        # Final evaluation with best checkpoint (if any).
        # [优化] 训练后期 PPO 优势收敛后策略易在高原上漂移退化（grid2d 实测
        # best_success_rate=66.7% 但末次权重 sr=0%）。结束时应以训练中表现
        # 最好的权重（best.pt）评估作为最终结果，而不是末次漂移后的权重。
        best_path = os.path.join(self.log_dir, "best.pt")
        if self.best_success_rate > 0.0 and os.path.exists(best_path):
            if hasattr(self.agent, 'load'):
                self.agent.load(best_path)
            best_metrics = self.evaluate(n_episodes=self.config.n_eval_episodes)
            best_metrics["iteration"] = iteration
            best_metrics["checkpoint"] = "best"
            eval_log.append(best_metrics)
            print(
                f"[Trainer] Final eval with best.pt (saved at iter with "
                f"success_rate={self.best_success_rate:.1f}%): "
                f"success_rate={best_metrics['success_rate']:.1f}% | "
                f"collision_rate={best_metrics['collision_rate']:.4f} | "
                f"makespan={best_metrics['makespan']:.0f}"
            )
        self._log_file.close()

        return train_log, eval_log

    # ------------------------------------------------------------------
    # Multi-seed training
    # ------------------------------------------------------------------

    def run_multi_seed(self) -> Dict[str, Any]:
        """Multi-seed training loop for statistical significance.

        Runs the full training pipeline for each seed:
          for seed in range(n_seeds):
              set_seed(seed)
              train_log, eval_log = self.train()
              save results to seed-specific directory

        After all seeds complete, aggregates results (mean ± std) for
        plotting and comparison.

        Returns:
            results: dict with per-seed logs and aggregated statistics.
        """
        n_seeds = self.config.n_seeds
        base_seed = self.config.seed
        all_results = []

        print(f"[Trainer] Starting multi-seed training: {n_seeds} seeds")
        print(f"[Trainer] Base seed: {base_seed}")

        for seed_idx in range(n_seeds):
            current_seed = base_seed + seed_idx
            print(f"\n{'='*60}")
            print(f"[Trainer] Seed {seed_idx + 1}/{n_seeds}: seed={current_seed}")
            print(f"{'='*60}")

            # Set seed for reproducibility
            set_seed(current_seed)
            self.config.seed = current_seed

            # Create seed-specific log directory
            seed_log_dir = os.path.join(self.log_dir, f"seed_{current_seed}")
            os.makedirs(seed_log_dir, exist_ok=True)
            # 关闭上一个 seed 的日志句柄，避免文件句柄泄漏
            if self._log_file is not None and not self._log_file.closed:
                self._log_file.close()
            self._log_path = os.path.join(seed_log_dir, "metrics.jsonl")
            self._log_file = open(self._log_path, "w", encoding="utf-8")

            # Reset training state
            self.episode_count = 0
            self.iteration_count = 0
            self.best_success_rate = 0.0
            self._eval_history = []
            self._patience_counter = 0
            self._best_metric = -float("inf")
            self._metric_ema = None  # [Tune] reset EMA for new seed
            self.buffer.clear()

            # Train
            train_log, eval_log = self.train()

            # Store results
            all_results.append({
                "seed": current_seed,
                "train_log": train_log,
                "eval_log": eval_log,
                "best_success_rate": self.best_success_rate,
            })

            self._log_file.close()

        # Aggregate results across seeds
        aggregated = self._aggregate_seeds(all_results)

        # Save aggregated results
        agg_path = os.path.join(self.log_dir, "aggregated_results.json")
        with open(agg_path, "w") as f:
            # Convert to serialisable format
            serialisable = {
                "n_seeds": n_seeds,
                "base_seed": base_seed,
                "seeds": [
                    {
                        "seed": r["seed"],
                        "best_success_rate": r["best_success_rate"],
                        "n_eval_points": len(r["eval_log"]),
                    }
                    for r in all_results
                ],
                "aggregated": aggregated,
            }
            json.dump(serialisable, f, indent=2)

        print(f"\n[Trainer] Multi-seed results saved to {agg_path}")
        return {"per_seed": all_results, "aggregated": aggregated}

    def _aggregate_seeds(self, all_results: List[Dict]) -> Dict[str, Any]:
        """Aggregate metrics across multiple seeds.

        Computes mean ± std for key metrics at each evaluation point.

        Args:
            all_results: list of per-seed result dicts.

        Returns:
            aggregated: dict with mean/std for each metric.
        """
        # Collect all eval logs
        eval_logs = [r["eval_log"] for r in all_results]
        best_srs = [r["best_success_rate"] for r in all_results]

        aggregated = {
            "best_success_rate_mean": float(np.mean(best_srs)),
            "best_success_rate_std": float(np.std(best_srs)),
        }

        # Aggregate per-iteration metrics if eval logs have same length
        if eval_logs and all(len(el) > 0 for el in eval_logs):
            min_len = min(len(el) for el in eval_logs)
            for key in ["collision_rate", "success_rate", "makespan",
                        "safety_margin_mean", "dual_variables_mean"]:
                values_at_t = []
                for t in range(min_len):
                    vals = [el[t].get(key, 0.0) for el in eval_logs if t < len(el)]
                    values_at_t.append(vals)

                if values_at_t:
                    means = [np.mean(v) for v in values_at_t]
                    stds = [np.std(v) for v in values_at_t]
                    aggregated[f"{key}_mean_curve"] = means
                    aggregated[f"{key}_std_curve"] = stds

        return aggregated

    # ------------------------------------------------------------------
    # Rollout collection
    # ------------------------------------------------------------------

    def collect_rollout(self) -> Tuple[Dict[str, torch.Tensor], Dict[str, float]]:
        """Collect multi-step rollout data for on-policy training.

        Runs the environment for up to max_steps, collecting transitions
        including neighbor observations, constraint costs, and cost values.

        Returns:
            transitions: dict of tensors for the update step.
            episode_metrics: dict with episode-level statistics.
        """
        obs, info = self.env.reset()
        n_agents = self.env.n_agents
        max_steps = self.env.max_steps

        # Storage for this episode
        obs_list = []
        actions_list = []
        rewards_list = []
        next_obs_list = []
        dones_list = []
        log_probs_list = []
        values_list = []
        cost_values_list = []
        constraint_costs = []
        qp_slacks = []  # [Tune] store QP slack for dual variable activation
        obs_neighbors_list = []
        neighbor_masks_list = []
        global_states_list = []
        next_global_states_list = []

        episode_collisions = 0
        episode_cost = 0.0
        episode_steps = 0

        for step in range(max_steps):
            # Get neighbor graph
            pos_dim = getattr(self.agent, 'pos_dim', 2)
            positions = obs[:, :pos_dim] if obs.shape[1] >= pos_dim else np.zeros((n_agents, pos_dim))
            neighbors = self.env.get_neighbor_graph(positions)
            global_state = self.env.get_global_state()

            # Select action
            actions, act_info = self.agent.select_action(
                obs, neighbors, global_state, deterministic=False
            )

            # Step environment
            next_obs, rewards, dones, truncated, step_info = self.env.step(actions)

            # Store transition (flattened across agents)
            obs_flat = obs.reshape(1, -1)  # (1, n_agents * obs_dim)
            next_obs_flat = next_obs.reshape(1, -1)
            actions_flat = actions.reshape(1, -1)
            rewards_t = torch.FloatTensor(rewards).unsqueeze(0)
            dones_t = torch.FloatTensor(dones.astype(np.float32)).unsqueeze(0)

            obs_list.append(torch.FloatTensor(obs_flat))
            actions_list.append(torch.FloatTensor(actions_flat))
            # [Fix-P0] 使用均值代替求和，保持奖励量级合理，避免agent数量影响奖励尺度
            rewards_list.append(rewards_t.mean(dim=-1, keepdim=True))
            next_obs_list.append(torch.FloatTensor(next_obs_flat))
            # [Fix-P0] 只有全部agent完成才标记done，避免一个agent完成即结束全部
            dones_list.append(dones_t.all(dim=-1, keepdim=True).float())

            # Log probs and values
            log_prob = act_info.get("log_prob", np.zeros(n_agents))
            value = act_info.get("value", 0.0)
            cost_value = act_info.get("cost_value", 0.0)
            # [Fix-P0] 保留per-agent log_prob，与reward均值聚合方式一致
            log_probs_list.append(torch.FloatTensor(log_prob))  # (n_agents,) 而非标量
            values_list.append(torch.FloatTensor([value]))
            cost_values_list.append(torch.FloatTensor([cost_value]))

            # Constraint cost (CBF violation)
            if "cbf_value" in act_info:
                cbf_vals = act_info["cbf_value"]
                violation = np.maximum(0.0, -cbf_vals).mean()
                constraint_costs.append(torch.FloatTensor([violation]))
            else:
                # [Fix-P0] 基线方法无 cbf_value：从 step_info 提取真实约束违反/碰撞，
                # 避免约束成本恒为 0 导致 MACPO / MAPPO-Lagrangian 约束机制退化
                violation = 0.0
                if "constraint_violations" in step_info:
                    violation = float(np.mean(
                        np.maximum(0.0, np.asarray(step_info["constraint_violations"], dtype=float))
                    ))
                elif "n_collisions" in step_info:
                    violation = float(step_info["n_collisions"]) / max(n_agents, 1)
                constraint_costs.append(torch.FloatTensor([violation]))

            # [Tune] Store QP slack for dual variable activation
            if "slack" in act_info:
                qp_slacks.append(torch.FloatTensor([np.mean(act_info["slack"])]))
            else:
                qp_slacks.append(torch.FloatTensor([0.0]))

            # Neighbor observations
            if "obs_neighbors" in act_info:
                obs_neighbors_list.append(
                    torch.FloatTensor(act_info["obs_neighbors"]).reshape(1, -1)
                )
            if "neighbor_mask" in act_info:
                neighbor_masks_list.append(
                    torch.FloatTensor(act_info["neighbor_mask"]).reshape(1, -1)
                )

            # Global states
            global_states_list.append(
                torch.FloatTensor(global_state).unsqueeze(0)
            )
            next_global_state = self.env.get_global_state()
            next_global_states_list.append(
                torch.FloatTensor(next_global_state).unsqueeze(0)
            )

            # Track metrics
            episode_cost += (-rewards.sum())
            if "collisions" in step_info:
                episode_collisions += step_info["collisions"]

            episode_steps += 1
            obs = next_obs

            if dones.all() or truncated:
                break

        # Build transitions dict
        transitions = {
            "obs": torch.cat(obs_list, dim=0),
            "actions": torch.cat(actions_list, dim=0),
            "rewards": torch.cat(rewards_list, dim=0),
            "next_obs": torch.cat(next_obs_list, dim=0),
            "dones": torch.cat(dones_list, dim=0),
            "log_probs": torch.cat(log_probs_list, dim=0),
            "values": torch.cat(values_list, dim=0),
            "cost_values": torch.cat(cost_values_list, dim=0),
            "constraint_cost": torch.cat(constraint_costs, dim=0),
            "global_states": torch.cat(global_states_list, dim=0),
            "next_global_states": torch.cat(next_global_states_list, dim=0),
        }

        # Add neighbor data if collected
        if obs_neighbors_list:
            transitions["obs_neighbors"] = torch.cat(obs_neighbors_list, dim=0)
        if neighbor_masks_list:
            transitions["neighbor_mask"] = torch.cat(neighbor_masks_list, dim=0)

        # [Tune] Add QP slack data for dual variable activation
        if qp_slacks:
            transitions["qp_slack"] = torch.cat(qp_slacks, dim=0)

        episode_metrics = {
            "episode_collisions": episode_collisions,
            "episode_cost": episode_cost,
            "episode_length": episode_steps,
            "collision_rate": episode_collisions / max(episode_steps, 1),
        }

        return transitions, episode_metrics

    # Legacy alias for backward compatibility
    def collect_episode(self) -> tuple:
        """Alias for collect_rollout (backward compatibility)."""
        return self.collect_rollout()

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def evaluate(self, n_episodes: int = 10) -> Dict[str, float]:
        """Evaluate the current agent with detailed safety metrics.

        Metrics:
          - collision_rate: collision events per step (%)
          - success_rate: task completion rate (%)
          - makespan: max agent completion time (steps)
          - sum_of_costs: cumulative task cost
          - dual_variables_mean: average dual variable λ
          - inference_time_ms: average action selection time (ms)
          - constraint_violation_rate: CBF violation frequency (%)
          - safety_margin_mean: average h_θ value
          - episode_reward_mean: average cumulative reward

        Args:
            n_episodes: Number of evaluation episodes.

        Returns:
            metrics dict with all statistics above.
        """
        if hasattr(self.agent, 'evaluate'):
            return self.agent.evaluate(self.env, n_episodes)

        # Fallback evaluation loop
        collision_rates = []
        success_rates = []
        makespans = []
        sum_of_costs_list = []
        inference_times = []
        violation_rates = []
        safety_margins = []
        episode_rewards = []

        for _ in range(n_episodes):
            obs, info = self.env.reset()
            n_agents = self.env.n_agents
            ep_collisions = 0
            ep_steps = 0
            total_cost = 0.0
            total_reward = 0.0
            success = False
            n_violations = 0
            h_values = []

            for step in range(self.env.max_steps):
                pos_dim = getattr(self.agent, 'pos_dim', 2)
                positions = obs[:, :pos_dim] if obs.shape[1] >= pos_dim else np.zeros((n_agents, pos_dim))
                neighbors = self.env.get_neighbor_graph(positions)
                global_state = self.env.get_global_state()

                t0 = time.time()
                actions, act_info = self.agent.select_action(
                    obs, neighbors, global_state, deterministic=True
                )
                inference_times.append((time.time() - t0) * 1000)

                # Track safety
                if "cbf_value" in act_info:
                    cbf_vals = act_info["cbf_value"]
                    h_values.extend(cbf_vals.tolist())
                    n_violations += np.sum(cbf_vals < 0)

                next_obs, rewards, dones, truncated, step_info = self.env.step(actions)
                total_cost += (-rewards.sum())
                total_reward += rewards.sum()
                if "collisions" in step_info:
                    ep_collisions += step_info["collisions"]

                ep_steps += 1
                obs = next_obs
                if dones.all() or truncated:
                    success = bool(dones.all())
                    break

            collision_rates.append(ep_collisions / max(ep_steps, 1))
            # 使用per-agent成功率
            if hasattr(self.env, 'reached_goal'):
                individual_sr = float(np.mean(self.env.reached_goal))
            elif hasattr(self.env, 'task_complete'):
                individual_sr = float(np.mean(self.env.task_complete))
            else:
                individual_sr = 1.0 if success else 0.0
            success_rates.append(100.0 * individual_sr)
            makespans.append(ep_steps)
            sum_of_costs_list.append(total_cost)
            violation_rates.append(n_violations / max(ep_steps * n_agents, 1))
            safety_margins.append(np.mean(h_values) if h_values else 0.0)
            episode_rewards.append(total_reward)

        return {
            "collision_rate": float(np.mean(collision_rates)),
            "success_rate": float(np.mean(success_rates)),
            "makespan": float(np.mean(makespans)),
            "sum_of_costs": float(np.mean(sum_of_costs_list)),
            "dual_variables_mean": float(
                self.agent.dual_variables.mean().item()
                if hasattr(self.agent, 'dual_variables') else 0.0
            ),
            "inference_time_ms": float(np.mean(inference_times)) if inference_times else 0.0,
            "constraint_violation_rate": float(np.mean(violation_rates)),
            "safety_margin_mean": float(np.mean(safety_margins)),
            "episode_reward_mean": float(np.mean(episode_rewards)),
        }

    # ------------------------------------------------------------------
    # Curriculum learning
    # ------------------------------------------------------------------

    def _update_curriculum(self, iteration: int) -> None:
        """Adjust environment difficulty based on training iteration.

        [Fix] 统一使用 config.get_curriculum_difficulty() 计算难度，
        避免硬编码阶段与 config.py 中 curriculum_stages 双重逻辑。

        Only applies to environments that expose a ``difficulty`` attribute
        (e.g. Grid2DEnv).  For other environments this is a no-op.
        """
        if not hasattr(self.env, 'difficulty'):
            return

        # 统一从 config 获取课程难度（支持可配置的 curriculum_stages）
        new_difficulty = self.config.get_curriculum_difficulty(iteration)

        if self.env.difficulty != new_difficulty:
            self.env.difficulty = np.clip(new_difficulty, 0.0, 1.0)
            if iteration % self.config.log_interval == 0:
                print(f"[Curriculum] Iter {iteration}: difficulty → {new_difficulty:.3f}")

    # ------------------------------------------------------------------
    # Early stopping
    # ------------------------------------------------------------------

    def _check_early_stopping(self, eval_metrics: Dict[str, float]) -> bool:
        """Early stopping based on validation metrics.

        [Tune] Improvements over original:
          - Minimum iteration guard: never stop before min_iterations
          - EMA smoothing: uses exponential moving average of the metric
            to avoid stopping due to transient dips
          - Best metric tracking: compares against best smoothed value

        Monitors the configured metric (e.g. success_rate).
        If no improvement of at least min_delta for `patience` consecutive
        evaluation periods, training is stopped.

        Args:
            eval_metrics: dict of evaluation metrics from the latest eval.

        Returns:
            True if training should stop, False otherwise.
        """
        # [Tune] Minimum iteration guard: never early-stop too early
        if self.iteration_count < self._early_stop_min_iterations:
            return False

        # Determine the metric to monitor
        metric_name = self._early_stop_metric
        if metric_name == "safety_rate":
            # safety_rate = 1 - collision_rate
            current = 1.0 - eval_metrics.get("collision_rate", 1.0)
        elif metric_name == "success_rate":
            current = eval_metrics.get("success_rate", 0.0)
        else:
            current = eval_metrics.get(metric_name, 0.0)

        # [Tune] EMA smoothing (alpha=0.3) to reduce noise in metric
        ema_alpha = 0.3
        if self._metric_ema is None:
            self._metric_ema = current
        else:
            self._metric_ema = ema_alpha * current + (1.0 - ema_alpha) * self._metric_ema

        smoothed = self._metric_ema

        # Check improvement against best smoothed value
        if smoothed > self._best_metric + self._early_stop_min_delta:
            self._best_metric = smoothed
            self._patience_counter = 0
        else:
            self._patience_counter += 1

        if self._patience_counter >= self._early_stop_patience:
            return True

        return False

    # ------------------------------------------------------------------
    # Logging
    # ------------------------------------------------------------------

    def log_metrics(self, iteration: int, metrics: Dict[str, float]) -> None:
        """Write a JSONL log entry.

        Args:
            iteration: Current training iteration.
            metrics: Dictionary of metric names to values.
        """
        def _to_float(v):
            """Convert numpy/scalar types to Python float for JSON."""
            if isinstance(v, (np.floating, np.integer)):
                return float(v)
            if isinstance(v, np.ndarray):
                return float(v.item()) if v.ndim == 0 else float(v.flat[0])
            if isinstance(v, torch.Tensor):
                return v.item()
            return float(v) if v is not None else 0.0

        entry = {
            "episode": self.episode_count,
            "iteration": iteration,
            "seed": self.config.seed,
            "env": self.config.env,
            "method": self.method_name,
            "metrics": {
                "collision_rate": _to_float(metrics.get("collision_rate", 0.0)),
                "success_rate": _to_float(metrics.get("success_rate", 0.0)),
                "makespan": _to_float(metrics.get("makespan", 0.0)),
                "sum_of_costs": _to_float(metrics.get("sum_of_costs", 0.0)),
                "dual_variables_mean": _to_float(metrics.get(
                    "dual_lambda_mean",
                    metrics.get("dual_lambda", 0.0),
                )),
                "cbf_loss": _to_float(metrics.get("cbf_loss", 0.0)),
                "policy_loss": _to_float(metrics.get("policy_loss", 0.0)),
                "value_loss": _to_float(metrics.get("value_loss", 0.0)),
                "entropy": _to_float(metrics.get("entropy", 0.0)),
                "constraint_cost": _to_float(metrics.get("constraint_cost", 0.0)),
                "inference_time_ms": _to_float(metrics.get("inference_time_ms", 0.0)),
            },
        }
        self._log_file.write(json.dumps(entry) + "\n")
        self._log_file.flush()

    def _log_eval_metrics(
        self, iteration: int, eval_metrics: Dict[str, float]
    ) -> None:
        """Write evaluation-specific JSONL log entry.

        Args:
            iteration: Current training iteration.
            eval_metrics: Evaluation metrics dict.
        """
        entry = {
            "episode": self.episode_count,
            "iteration": iteration,
            "seed": self.config.seed,
            "env": self.config.env,
            "method": self.method_name,
            "type": "evaluation",
            "metrics": eval_metrics,
        }
        self._log_file.write(json.dumps(entry) + "\n")
        self._log_file.flush()

    # ------------------------------------------------------------------
    # Checkpointing
    # ------------------------------------------------------------------

    def _save_checkpoint(self, filename: str) -> None:
        """Save agent checkpoint to log directory.

        Args:
            filename: checkpoint file name.
        """
        path = os.path.join(self.log_dir, filename)
        if hasattr(self.agent, 'save'):
            self.agent.save(path)
        else:
            pass
