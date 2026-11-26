#!/usr/bin/env python3
"""
Standalone training script for the custom PPO agent.

Uses the same workload generation, environment and model-saving
helpers as run_baselines.py so results are directly comparable.
`train_ppo_agent` mirrors `train_a2c_agent` and is intended to be
moved into run_baselines.py when A2C and PPO are integrated.

Usage:
    python scripts/train_ppo.py --episodes 10
    python scripts/train_ppo.py --episodes 100
    python scripts/train_ppo.py --episodes 100 --clip-epsilon 0.1 --ppo-epochs 8
"""

import argparse
import json
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import run_baselines as rb  # noqa: E402
from agent.cloud_autoscaling_env import CloudAutoscalingEnv  # noqa: E402
from agent.ppo_agent import PPOAgent  # noqa: E402
from agent.rollout_buffer import RolloutBuffer  # noqa: E402
from env_configs import transform_workload  # noqa: E402

logger = logging.getLogger("train_ppo")


def train_ppo_agent(
    env: CloudAutoscalingEnv,
    n_episodes: int = 1000,
    learning_rate: float = 3e-4,
    discount_factor: float = 0.99,
    hidden_dim: int = 128,
    gae_lambda: float = 0.95,
    rollout_steps: int = 128,
    minibatch_size: int = 64,
    ppo_epochs: int = 4,
    clip_epsilon: float = 0.2,
    entropy_coef: float = 0.01,
    value_coef: float = 0.5,
    max_grad_norm: float = 0.5,
    normalize_advantages: bool = True,
    clip_value_loss: bool = False,
    target_kl: Optional[float] = None,
    seed: int = 42,
    save: bool = True,
) -> Dict[str, Any]:
    """Train the custom PPO agent and return experiment metrics."""

    if n_episodes <= 0:
        raise ValueError("n_episodes must be positive.")

    config = {
        "algorithm": "ppo",
        "n_episodes": n_episodes,
        "learning_rate": learning_rate,
        "discount_factor": discount_factor,
        "hidden_dim": hidden_dim,
        "gae_lambda": gae_lambda,
        "rollout_steps": rollout_steps,
        "minibatch_size": minibatch_size,
        "ppo_epochs": ppo_epochs,
        "clip_epsilon": clip_epsilon,
        "entropy_coef": entropy_coef,
        "value_coef": value_coef,
        "max_grad_norm": max_grad_norm,
        "normalize_advantages": normalize_advantages,
        "clip_value_loss": clip_value_loss,
        "target_kl": target_kl,
        "seed": seed,
        "workload_type": rb.WORKLOAD_TYPE,
    }

    np.random.seed(seed)
    torch.manual_seed(seed)

    logger.info("=" * 50)
    logger.info("Training PPO Agent")
    for key, value in config.items():
        logger.info(f"  {key}: {value}")

    agent = PPOAgent(
        state_dim=len(env.observation_space.nvec),
        action_dim=env.action_space.n,
        learning_rate=learning_rate,
        gamma=discount_factor,
        hidden_dim=hidden_dim,
        gae_lambda=gae_lambda,
        rollout_steps=rollout_steps,
        minibatch_size=minibatch_size,
        ppo_epochs=ppo_epochs,
        clip_epsilon=clip_epsilon,
        entropy_coef=entropy_coef,
        value_coef=value_coef,
        max_grad_norm=max_grad_norm,
        normalize_advantages=normalize_advantages,
        clip_value_loss=clip_value_loss,
        target_kl=target_kl,
        seed=seed,
    )
    buffer = RolloutBuffer(gamma=discount_factor, gae_lambda=gae_lambda)

    history = {
        "episode_rewards": [],
        "episode_sla": [],
        "episode_losses": [],
        "episode_actor_losses": [],
        "episode_critic_losses": [],
        "episode_entropies": [],
        "episode_approx_kl": [],
        "episode_clip_fractions": [],
        "episode_lengths": [],
    }
    total_steps = 0

    for ep in range(n_episodes):
        state, info = env.reset(seed=seed + ep)
        state = state.astype(np.float32).flatten()
        total_reward = 0.0
        sla_violations = 0
        episode_steps = 0
        done = False
        update_metrics = []

        while not done:
            action, log_prob, value = agent.sample_action(state)
            next_state, reward, terminated, truncated, info = env.step(action)
            next_state = next_state.astype(np.float32).flatten()
            done = terminated or truncated

            # Bootstrap on truncation, but not on true termination.
            next_value = 0.0 if terminated else agent.get_value(next_state)
            buffer.add(
                state=state,
                action=action,
                reward=reward,
                value=value,
                next_value=next_value,
                log_prob=log_prob,
                terminated=terminated,
                truncated=truncated,
            )

            total_reward += float(reward)
            sla_violations += int(info.get("sla_violation", 0))
            episode_steps += 1
            total_steps += 1
            state = next_state

            # PPO update per rollout; PPOAgent.update clears the buffer.
            if len(buffer) >= rollout_steps or done:
                metrics = agent.update(buffer)
                if not all(np.isfinite(v) for v in metrics.values()):
                    raise FloatingPointError(
                        f"Non-finite PPO metrics at episode {ep + 1}"
                    )
                update_metrics.append(metrics)

        def avg(key):
            return float(np.mean([m[key] for m in update_metrics]))

        history["episode_rewards"].append(total_reward)
        history["episode_sla"].append(sla_violations)
        history["episode_losses"].append(avg("loss"))
        history["episode_actor_losses"].append(avg("actor_loss"))
        history["episode_critic_losses"].append(avg("critic_loss"))
        history["episode_entropies"].append(avg("entropy"))
        history["episode_approx_kl"].append(avg("approx_kl"))
        history["episode_clip_fractions"].append(avg("clip_fraction"))
        history["episode_lengths"].append(episode_steps)

        if n_episodes <= 10 or (ep + 1) % 10 == 0 or ep + 1 == n_episodes:
            logger.info(
                f"Episode {ep + 1}/{n_episodes}: "
                f"reward={total_reward:.2f}, sla={sla_violations}, "
                f"loss={avg('loss'):.4f}, entropy={avg('entropy'):.3f}, "
                f"kl={avg('approx_kl'):.5f}, clip={avg('clip_fraction'):.3f}"
            )

    # Match the existing final-100-episode reporting convention.
    final_reward = float(np.mean(history["episode_rewards"][-100:]))
    final_sla = float(np.mean(history["episode_sla"][-100:]))
    logger.info(
        f"PPO training complete: final_reward={final_reward:.2f}, "
        f"final_sla={final_sla:.2f}"
    )
    logger.info(f"Total environment steps: {total_steps}")
    logger.info(f"Total rollouts: {agent.update_count}")
    logger.info(f"Total gradient steps: {agent.gradient_steps}")

    metadata = {
        **config,
        **history,
        "mean_reward": final_reward,
        "mean_sla": final_sla,
        "total_steps": total_steps,
        "total_updates": agent.update_count,
        "total_gradient_steps": agent.gradient_steps,
    }
    if save:
        rb.save_model(agent, "ppo", n_episodes, metadata)

    return {"agent": agent, **metadata}


def evaluate_agent(env, agent, n_episodes: int = 10, seed: int = 10_000,
                   greedy: bool = True):
    """Evaluate a trained agent (greedy argmax, or sampling from the policy)."""
    rewards, slas = [], []
    for ep in range(n_episodes):
        state, _ = env.reset(seed=seed + ep)
        done, total, sla = False, 0.0, 0
        while not done:
            action = agent.select_action(state, training=not greedy)
            state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            total += float(reward)
            sla += int(info.get("sla_violation", 0))
        rewards.append(total)
        slas.append(sla)
    return float(np.mean(rewards)), float(np.mean(slas))


def build_env(workload_type: str, seed: int) -> CloudAutoscalingEnv:
    """Build the environment exactly as run_baselines.main() does."""
    workload = rb.generate_workload(length=1000, seed=seed)
    df = pd.DataFrame({"avg_cpu": workload / 100.0})
    workload = (
        transform_workload(df, workload_type)["avg_cpu"].values * 100.0
    ).astype(np.float32)
    return CloudAutoscalingEnv(workload_data=workload, seed=seed)


def main():
    p = argparse.ArgumentParser(description="Train custom PPO agent")
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--workload", default="smooth",
                   choices=["smooth", "bursty", "seasonal"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--hidden-dim", type=int, default=128)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--rollout-steps", type=int, default=128)
    p.add_argument("--minibatch-size", type=int, default=64)
    p.add_argument("--ppo-epochs", type=int, default=4)
    p.add_argument("--clip-epsilon", type=float, default=0.2)
    p.add_argument("--entropy-coef", type=float, default=0.01)
    p.add_argument("--value-coef", type=float, default=0.5)
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument("--no-normalize-advantages", action="store_true")
    p.add_argument("--clip-value-loss", action="store_true")
    p.add_argument("--target-kl", type=float, default=None)
    p.add_argument("--eval-episodes", type=int, default=10)
    p.add_argument("--no-save", action="store_true")
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
    rb.logger = logger
    rb.WORKLOAD_TYPE = args.workload

    env = build_env(args.workload, args.seed)
    result = train_ppo_agent(
        env,
        n_episodes=args.episodes,
        learning_rate=args.lr,
        discount_factor=args.gamma,
        hidden_dim=args.hidden_dim,
        gae_lambda=args.gae_lambda,
        rollout_steps=args.rollout_steps,
        minibatch_size=args.minibatch_size,
        ppo_epochs=args.ppo_epochs,
        clip_epsilon=args.clip_epsilon,
        entropy_coef=args.entropy_coef,
        value_coef=args.value_coef,
        max_grad_norm=args.max_grad_norm,
        normalize_advantages=not args.no_normalize_advantages,
        clip_value_loss=args.clip_value_loss,
        target_kl=args.target_kl,
        seed=args.seed,
        save=not args.no_save,
    )

    # Report both: a policy that relies on stochastic actions can look
    # much worse under argmax than under sampling.
    eval_reward, eval_sla = evaluate_agent(env, result["agent"], args.eval_episodes)
    stoch_reward, stoch_sla = evaluate_agent(
        env, result["agent"], args.eval_episodes, greedy=False
    )
    logger.info(f"Greedy eval ({args.eval_episodes} ep): "
                f"reward={eval_reward:.2f}, sla={eval_sla:.2f}")
    logger.info(f"Stochastic eval ({args.eval_episodes} ep): "
                f"reward={stoch_reward:.2f}, sla={stoch_sla:.2f}")

    results_dir = PROJECT_ROOT / "artifacts" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    out = results_dir / f"ppo_{args.episodes}ep_{datetime.now():%Y%m%d_%H%M%S}.json"
    summary = {k: v for k, v in result.items() if k != "agent"}
    summary.update(
        eval_mean_reward=eval_reward, eval_mean_sla=eval_sla,
        eval_stochastic_mean_reward=stoch_reward,
        eval_stochastic_mean_sla=stoch_sla,
    )
    out.write_text(json.dumps(summary, indent=2))
    logger.info(f"Results written to {out}")
    env.close()


if __name__ == "__main__":
    main()
