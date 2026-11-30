#!/usr/bin/env python3
"""
Standalone training script for the GRPO-inspired autoscaling agent.

Every trajectory in a group faces the same workload realization and every
environment step of every group member counts toward the training budget.
The budget is expressed as `--episodes` full-trace equivalents, so
`--episodes 100` means 100 x 1000 = 100k environment steps, the same
budget as PPO and A2C.

Grouping modes:
- episode (survey formulation): each group is G full episodes from reset.
  A 100k-step budget then allows only budget / (G * 1000) updates.
- segment: G rollouts branch from the same simulator state and run for
  `--segment-length` steps. One member, chosen uniformly at random, is
  continued as the next anchor, so the anchor path is an ordinary on-policy
  trajectory. This gives many more updates per step budget but needs a
  simulator that can be copied, which a real cloud system cannot.

Recommended configuration (best results found):
    python scripts/train_grpo.py --episodes 100 --group-mode segment \
        --segment-length 50 --advantage-mode process --one-hot-states \
        --anneal-lr --eval-every 5 --keep-best

Results over 10 seeds, 100k steps, greedy evaluation (threshold in brackets):
    smooth     5887 +/- 0    (5471),   10/10 seeds better
    seasonal -15270 +/- 5    (-18158), 10/10 better
    bursty   -12963 +/- 454  (-13365), 10/10 better
These use the defaults of 10 update epochs and minibatch 64. With the
earlier 4 epochs / minibatch 256 the policy was under-optimized per group
and failed on 1-4 of 10 seeds per workload (smooth 5539 +/- 1044).
The survey formulation (--group-mode episode --advantage-mode outcome)
gets only 12 updates in 100k steps and reaches 1519 +/- 823 on smooth.

Bursty workload: adding --history-len 4 --include-prev-action (agent-side
memory, environment unchanged) improves bursty to -12638 +/- 461 (10/10
better) but makes smooth less reliable (5584 +/- 1073), so it is a
per-workload setting. Seasonal is unchanged by memory.

Usage:
    python scripts/train_grpo.py --episodes 10
    python scripts/train_grpo.py --episodes 100
    python scripts/train_grpo.py --episodes 100 --group-mode segment \\
        --segment-length 50 --advantage-mode process --one-hot-states
"""

import argparse
import copy
import json
import logging
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import run_baselines as rb  # noqa: E402
from agent.cloud_autoscaling_env import CloudAutoscalingEnv  # noqa: E402
from agent.grpo_agent import ADVANTAGE_MODES, GRPOAgent  # noqa: E402
from agent.ppo_agent import ObservationHistory  # noqa: E402
from train_ppo import build_env, evaluate_agent  # noqa: E402

logger = logging.getLogger("train_grpo")
GROUP_MODES = ("episode", "segment")


def _rollout(env, agent, state, features, max_steps=None):
    """
    Roll the policy from `state` in `env`; return trajectory and state.

    `state` is already a feature vector built by `features`, which is
    advanced in place with each new observation and action.
    """
    traj = {"states": [], "actions": [], "log_probs": [], "rewards": [],
            "sla": 0}
    done = False
    steps = 0
    while not done and (max_steps is None or steps < max_steps):
        action, log_prob = agent.sample_action(state)
        next_obs, reward, terminated, truncated, info = env.step(action)
        next_state = features.step(next_obs, action)
        traj["states"].append(np.asarray(state, dtype=np.float32).flatten())
        traj["actions"].append(action)
        traj["log_probs"].append(log_prob)
        traj["rewards"].append(float(reward))
        traj["sla"] += int(info.get("sla_violation", 0))
        state = next_state
        done = terminated or truncated
        steps += 1
    return traj, state, done


def train_grpo_agent(
    env: CloudAutoscalingEnv,
    n_episodes: int = 100,
    group_mode: str = "episode",
    group_size: int = 8,
    segment_length: int = 50,
    advantage_mode: str = "outcome",
    learning_rate: float = 3e-4,
    gamma: float = 1.0,
    hidden_dim: int = 128,
    minibatch_size: int = 64,
    update_epochs: int = 10,
    clip_epsilon: float = 0.2,
    entropy_coef: float = 0.01,
    kl_coef: float = 0.0,
    max_grad_norm: float = 0.5,
    normalize_states: bool = False,
    one_hot_states: bool = False,
    history_len: int = 1,
    include_prev_action: bool = False,
    anneal_lr: bool = False,
    eval_every: int = 0,
    keep_best: bool = False,
    seed: int = 42,
    save: bool = True,
) -> Dict[str, Any]:
    """Train the GRPO-inspired agent within an environment-step budget."""

    if n_episodes <= 0:
        raise ValueError("n_episodes must be positive.")
    if group_mode not in GROUP_MODES:
        raise ValueError(f"group_mode must be one of {GROUP_MODES}.")
    if group_mode == "segment" and segment_length <= 0:
        raise ValueError("segment_length must be positive.")
    if keep_best and eval_every <= 0:
        raise ValueError("keep_best requires eval_every > 0.")

    episode_length = len(env.workload_data)
    step_budget = n_episodes * episode_length
    steps_per_update = group_size * (
        episode_length if group_mode == "episode" else segment_length
    )
    # Never exceed the budget: only start a group that fits in it.
    if steps_per_update > step_budget:
        raise ValueError(
            f"One group needs {steps_per_update} steps but the budget is "
            f"{step_budget}; lower group_size/segment_length or raise n_episodes."
        )
    total_updates = step_budget // steps_per_update

    config = {
        "algorithm": "grpo",
        "n_episodes": n_episodes,
        "step_budget": step_budget,
        "group_mode": group_mode,
        "group_size": group_size,
        "segment_length": segment_length if group_mode == "segment" else None,
        "advantage_mode": advantage_mode,
        "learning_rate": learning_rate,
        "gamma": gamma,
        "hidden_dim": hidden_dim,
        "minibatch_size": minibatch_size,
        "update_epochs": update_epochs,
        "clip_epsilon": clip_epsilon,
        "entropy_coef": entropy_coef,
        "kl_coef": kl_coef,
        "max_grad_norm": max_grad_norm,
        "normalize_states": normalize_states,
        "one_hot_states": one_hot_states,
        "history_len": history_len,
        "include_prev_action": include_prev_action,
        "anneal_lr": anneal_lr,
        "eval_every": eval_every,
        "keep_best": keep_best,
        "seed": seed,
        "workload_type": rb.WORKLOAD_TYPE,
    }

    np.random.seed(seed)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    logger.info("=" * 50)
    logger.info("Training GRPO-inspired Agent")
    for key, value in config.items():
        logger.info(f"  {key}: {value}")

    # Optional agent-side memory (same helper as PPO); history_len=1 and no
    # previous action reproduce the raw observation.
    features = ObservationHistory(
        env.observation_space.nvec,
        history_len=history_len,
        include_prev_action=include_prev_action,
        n_actions=env.action_space.n,
    )
    agent = GRPOAgent(
        state_dim=len(features.dims),
        action_dim=env.action_space.n,
        learning_rate=learning_rate,
        hidden_dim=hidden_dim,
        group_size=group_size,
        gamma=gamma,
        advantage_mode=advantage_mode,
        minibatch_size=minibatch_size,
        update_epochs=update_epochs,
        clip_epsilon=clip_epsilon,
        entropy_coef=entropy_coef,
        kl_coef=kl_coef,
        max_grad_norm=max_grad_norm,
        state_scale=features.scale if normalize_states else None,
        one_hot_dims=features.dims if one_hot_states else None,
        anneal_lr=anneal_lr,
        total_updates=total_updates,
        seed=seed,
    )
    # Evaluation must build the same features as training.
    agent.features = features

    history: Dict[str, List] = {
        "update_steps": [], "group_return_mean": [], "group_return_std": [],
        "update_losses": [], "update_entropies": [], "update_approx_kl": [],
        "update_clip_fractions": [],
        # Rewards of complete on-policy trajectories seen during training:
        # every group member in episode mode, the anchor path in segment mode.
        "episode_rewards": [], "episode_sla": [],
        "eval_steps": [], "eval_rewards": [], "eval_sla": [],
    }
    total_steps = 0
    next_eval = eval_every * episode_length if eval_every > 0 else None
    best_eval_reward, best_step, best_state = -math.inf, None, None
    episode_seed = seed

    def record_update(metrics):
        history["update_steps"].append(total_steps)
        history["group_return_mean"].append(metrics["group_return_mean"])
        history["group_return_std"].append(metrics["group_return_std"])
        history["update_losses"].append(metrics["loss"])
        history["update_entropies"].append(metrics["entropy"])
        history["update_approx_kl"].append(metrics["approx_kl"])
        history["update_clip_fractions"].append(metrics["clip_fraction"])

    def maybe_evaluate():
        nonlocal next_eval, best_eval_reward, best_step, best_state
        while next_eval is not None and total_steps >= next_eval:
            reward, sla = evaluate_agent(env, agent, n_episodes=1)
            history["eval_steps"].append(total_steps)
            history["eval_rewards"].append(reward)
            history["eval_sla"].append(sla)
            if reward > best_eval_reward:
                best_eval_reward, best_step = reward, total_steps
                best_state = copy.deepcopy(agent.policy.state_dict())
            next_eval += eval_every * episode_length

    def can_afford():
        return total_steps + steps_per_update <= step_budget

    while can_afford():
        if group_mode == "episode":
            group = []
            for _ in range(group_size):
                obs, _ = env.reset(seed=episode_seed)
                episode_seed += 1
                member_features = copy.deepcopy(features)
                state = member_features.reset(obs)
                traj, _, _ = _rollout(env, agent, state, member_features)
                group.append(traj)
                total_steps += len(traj["rewards"])
                history["episode_rewards"].append(float(np.sum(traj["rewards"])))
                history["episode_sla"].append(traj["sla"])
            metrics = agent.update(group)
            record_update(metrics)
            maybe_evaluate()
        else:
            # One pass along the trace, branching a group at each segment.
            obs, _ = env.reset(seed=episode_seed)
            episode_seed += 1
            anchor_env = copy.deepcopy(env)
            anchor_features = copy.deepcopy(features)
            anchor_state = anchor_features.reset(obs)
            path_reward, path_sla, done = 0.0, 0, False
            while not done and can_afford():
                group, ends = [], []
                for _ in range(group_size):
                    # Each member branches the simulator and its memory.
                    member_env = copy.deepcopy(anchor_env)
                    member_features = copy.deepcopy(anchor_features)
                    traj, end_state, end_done = _rollout(
                        member_env, agent, anchor_state, member_features,
                        segment_length,
                    )
                    group.append(traj)
                    ends.append(
                        (member_env, member_features, end_state, end_done)
                    )
                    total_steps += len(traj["rewards"])
                metrics = agent.update(group)
                record_update(metrics)

                # Continue from a random member: an on-policy anchor path.
                k = int(rng.integers(group_size))
                anchor_env, anchor_features, anchor_state, done = ends[k]
                path_reward += float(np.sum(group[k]["rewards"]))
                path_sla += group[k]["sla"]
                maybe_evaluate()
            if done:
                history["episode_rewards"].append(path_reward)
                history["episode_sla"].append(path_sla)

        n_upd = agent.update_count
        if n_upd % max(1, total_updates // 10) == 0 or not can_afford():
            logger.info(
                f"Update {n_upd}/{total_updates} steps={total_steps}: "
                f"group_return={history['group_return_mean'][-1]:.2f} "
                f"(std {history['group_return_std'][-1]:.2f}), "
                f"entropy={history['update_entropies'][-1]:.3f}"
            )

    if keep_best and best_state is not None:
        agent.policy.load_state_dict(best_state)
        logger.info(
            f"Restored best greedy policy from step {best_step} "
            f"(eval reward={best_eval_reward:.2f})"
        )

    recent = history["episode_rewards"][-100:]
    final_reward = float(np.mean(recent)) if recent else float("nan")
    final_sla = (
        float(np.mean(history["episode_sla"][-100:])) if recent else float("nan")
    )
    logger.info(
        f"GRPO training complete: steps={total_steps}, updates={agent.update_count}, "
        f"final_reward={final_reward:.2f}, final_sla={final_sla:.2f}"
    )

    metadata = {
        **config,
        **history,
        "mean_reward": final_reward,
        "mean_sla": final_sla,
        "total_steps": total_steps,
        "total_updates": agent.update_count,
        "total_gradient_steps": agent.gradient_steps,
        "best_eval_reward": best_eval_reward if best_step is not None else None,
        "best_eval_step": best_step,
    }
    if save:
        rb.save_model(agent, "grpo", n_episodes, metadata)
    return {"agent": agent, **metadata}


def main():
    p = argparse.ArgumentParser(description="Train GRPO-inspired agent")
    p.add_argument("--episodes", type=int, default=10,
                   help="Step budget in full-trace equivalents")
    p.add_argument("--workload", default="smooth",
                   choices=["smooth", "bursty", "seasonal"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--group-mode", default="episode", choices=GROUP_MODES)
    p.add_argument("--group-size", type=int, default=8)
    p.add_argument("--segment-length", type=int, default=50)
    p.add_argument("--advantage-mode", default="outcome", choices=ADVANTAGE_MODES)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=1.0)
    p.add_argument("--hidden-dim", type=int, default=128)
    p.add_argument("--minibatch-size", type=int, default=64)
    p.add_argument("--update-epochs", type=int, default=10)
    p.add_argument("--clip-epsilon", type=float, default=0.2)
    p.add_argument("--entropy-coef", type=float, default=0.01)
    p.add_argument("--kl-coef", type=float, default=0.0)
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument("--normalize-states", action="store_true")
    p.add_argument("--one-hot-states", action="store_true")
    p.add_argument("--history-len", type=int, default=1,
                   help="Number of recent observations the agent sees")
    p.add_argument("--include-prev-action", action="store_true",
                   help="Add the previous action to the agent's input")
    p.add_argument("--anneal-lr", action="store_true")
    p.add_argument("--eval-every", type=int, default=0,
                   help="Greedy-evaluate every N trace-equivalents of steps")
    p.add_argument("--keep-best", action="store_true")
    p.add_argument("--eval-episodes", type=int, default=10)
    p.add_argument("--no-save", action="store_true")
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
    rb.logger = logger
    rb.WORKLOAD_TYPE = args.workload

    env = build_env(args.workload, args.seed)
    result = train_grpo_agent(
        env,
        n_episodes=args.episodes,
        group_mode=args.group_mode,
        group_size=args.group_size,
        segment_length=args.segment_length,
        advantage_mode=args.advantage_mode,
        learning_rate=args.lr,
        gamma=args.gamma,
        hidden_dim=args.hidden_dim,
        minibatch_size=args.minibatch_size,
        update_epochs=args.update_epochs,
        clip_epsilon=args.clip_epsilon,
        entropy_coef=args.entropy_coef,
        kl_coef=args.kl_coef,
        max_grad_norm=args.max_grad_norm,
        normalize_states=args.normalize_states,
        one_hot_states=args.one_hot_states,
        history_len=args.history_len,
        include_prev_action=args.include_prev_action,
        anneal_lr=args.anneal_lr,
        eval_every=args.eval_every,
        keep_best=args.keep_best,
        seed=args.seed,
        save=not args.no_save,
    )

    greedy = evaluate_agent(env, result["agent"], args.eval_episodes)
    stoch = evaluate_agent(env, result["agent"], args.eval_episodes, greedy=False)
    logger.info(f"Greedy eval ({args.eval_episodes} ep): "
                f"reward={greedy[0]:.2f}, sla={greedy[1]:.2f}")
    logger.info(f"Stochastic eval ({args.eval_episodes} ep): "
                f"reward={stoch[0]:.2f}, sla={stoch[1]:.2f}")

    results_dir = PROJECT_ROOT / "artifacts" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    out = results_dir / f"grpo_{args.episodes}ep_{datetime.now():%Y%m%d_%H%M%S}.json"
    summary = {k: v for k, v in result.items() if k != "agent"}
    summary.update(
        eval_mean_reward=greedy[0], eval_mean_sla=greedy[1],
        eval_stochastic_mean_reward=stoch[0], eval_stochastic_mean_sla=stoch[1],
    )
    out.write_text(json.dumps(summary, indent=2))
    logger.info(f"Results written to {out}")
    env.close()


if __name__ == "__main__":
    main()
