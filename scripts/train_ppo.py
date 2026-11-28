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

Tuned configuration (best results found; see the sweep notes below):
    python scripts/train_ppo.py --episodes 100 --one-hot-states \
        --reward-scale 0.02 --ppo-epochs 10 --gamma 0.95 --anneal-lr \
        --eval-every 5 --keep-best

Why these settings:
- --one-hot-states: the smooth workload visits only ~8 states, and the
  decisive one (high utilization at 4 units) is seen 2-3 times per episode.
  With raw or scaled integer inputs the network copies the "hold" action
  from its frequent neighbour (high utilization at max capacity), so the
  greedy policy never scales up. One-hot inputs keep those states apart.
- --reward-scale 0.02: raw step rewards span roughly -60..+15, so critic
  losses reach thousands and dominate the shared gradient-norm clip,
  starving the actor. Scaling keeps both losses comparable.
- --ppo-epochs 10, --anneal-lr: more reuse of each rollout, then a stable
  end of training instead of late policy drift.
- --eval-every 5 --keep-best: restore the best greedy policy seen, which
  guards against occasional late collapses on a single seed.
- --gamma 0.95: the payoff of a scaling decision arrives within a few
  steps; a shorter horizon helped on the bursty workload.
- Bursty workload: --lr 1e-3 --rollout-steps 256 --entropy-coef 0.003
  improved the 10-seed mean from -13280 to -13051 (threshold -13365) but
  made smooth slightly less reliable, so it is a per-workload setting.
- --history-len N --include-prev-action (optional): agent-side memory.
  Single runs exceeded the best memoryless policy on smooth (up to ~6060)
  but not reliably within 100 episodes; with 300 episodes, a history of 2
  beat the threshold baseline on bursty for all three seeds tested.
"""

import argparse
import copy
import json
import math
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


class ObservationHistory:
    """
    Agent-side memory: concatenate the last `history_len` observations and,
    optionally, the previous action. The environment is unchanged; the
    policy simply sees a short window of its own past inputs, which lets it
    infer demand direction that the single-step state does not expose.

    With history_len=1 and include_prev_action=False the features are the
    raw observation, so the default behaviour is unchanged.
    """

    def __init__(self, nvec, history_len: int = 1,
                 include_prev_action: bool = False, n_actions: int = 3):
        if history_len < 1:
            raise ValueError("history_len must be at least 1.")
        self.nvec = [int(n) for n in nvec]
        self.history_len = history_len
        self.include_prev_action = include_prev_action
        self.n_actions = n_actions
        self._frames = []
        self._prev_action = 1  # the environment starts from "hold"

    @property
    def dims(self):
        """Number of categories for each output feature (for one-hot)."""
        dims = self.nvec * self.history_len
        return dims + [self.n_actions] if self.include_prev_action else dims

    @property
    def scale(self):
        """Per-feature divisor mapping each feature to [0, 1]."""
        return np.clip(np.asarray(self.dims, dtype=np.float32) - 1, 1, None)

    def reset(self, obs) -> np.ndarray:
        obs = np.asarray(obs, dtype=np.float32).flatten()
        # Pad the window with the first observation.
        self._frames = [obs] * self.history_len
        self._prev_action = 1
        return self._features()

    def step(self, obs, action: int) -> np.ndarray:
        obs = np.asarray(obs, dtype=np.float32).flatten()
        self._frames = self._frames[1:] + [obs]
        self._prev_action = int(action)
        return self._features()

    def _features(self) -> np.ndarray:
        # Oldest frame first, newest last.
        parts = list(self._frames)
        if self.include_prev_action:
            parts.append(np.array([self._prev_action], dtype=np.float32))
        return np.concatenate(parts).astype(np.float32)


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
    reward_scale: float = 1.0,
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
    """Train the custom PPO agent and return experiment metrics."""

    if n_episodes <= 0:
        raise ValueError("n_episodes must be positive.")
    if reward_scale <= 0:
        raise ValueError("reward_scale must be positive.")
    if keep_best and eval_every <= 0:
        raise ValueError("keep_best requires eval_every > 0.")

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
        "reward_scale": reward_scale,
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

    logger.info("=" * 50)
    logger.info("Training PPO Agent")
    for key, value in config.items():
        logger.info(f"  {key}: {value}")

    # One update per full rollout plus one flush at each episode end.
    episode_length = len(env.workload_data)
    total_updates = n_episodes * math.ceil(episode_length / rollout_steps)
    features = ObservationHistory(
        env.observation_space.nvec,
        history_len=history_len,
        include_prev_action=include_prev_action,
        n_actions=env.action_space.n,
    )
    state_scale = features.scale if normalize_states else None
    one_hot_dims = features.dims if one_hot_states else None

    agent = PPOAgent(
        state_dim=len(features.dims),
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
        state_scale=state_scale,
        one_hot_dims=one_hot_dims,
        anneal_lr=anneal_lr,
        total_updates=total_updates,
        seed=seed,
    )
    # Evaluation must build the same features as training.
    agent.features = features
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
        "eval_episodes": [],
        "eval_rewards": [],
        "eval_sla": [],
    }
    total_steps = 0
    best_eval_reward = -math.inf
    best_episode = None
    best_state_dict = None

    for ep in range(n_episodes):
        obs, info = env.reset(seed=seed + ep)
        state = features.reset(obs)
        total_reward = 0.0
        sla_violations = 0
        episode_steps = 0
        done = False
        update_metrics = []

        while not done:
            action, log_prob, value = agent.sample_action(state)
            next_obs, reward, terminated, truncated, info = env.step(action)
            next_state = features.step(next_obs, action)
            done = terminated or truncated

            # Bootstrap on truncation, but not on true termination.
            next_value = 0.0 if terminated else agent.get_value(next_state)
            # Learning uses scaled rewards; reporting uses raw rewards.
            buffer.add(
                state=state,
                action=action,
                reward=float(reward) * reward_scale,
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

        # Periodic greedy evaluation, optionally tracking the best policy.
        if eval_every > 0 and ((ep + 1) % eval_every == 0 or ep + 1 == n_episodes):
            eval_reward, eval_sla = evaluate_agent(env, agent, n_episodes=1)
            history["eval_episodes"].append(ep + 1)
            history["eval_rewards"].append(eval_reward)
            history["eval_sla"].append(eval_sla)
            if eval_reward > best_eval_reward:
                best_eval_reward = eval_reward
                best_episode = ep + 1
                best_state_dict = copy.deepcopy(agent.model.state_dict())

        if n_episodes <= 10 or (ep + 1) % 10 == 0 or ep + 1 == n_episodes:
            logger.info(
                f"Episode {ep + 1}/{n_episodes}: "
                f"reward={total_reward:.2f}, sla={sla_violations}, "
                f"loss={avg('loss'):.4f}, entropy={avg('entropy'):.3f}, "
                f"kl={avg('approx_kl'):.5f}, clip={avg('clip_fraction'):.3f}"
            )

    if keep_best and best_state_dict is not None:
        agent.model.load_state_dict(best_state_dict)
        logger.info(
            f"Restored best greedy policy from episode {best_episode} "
            f"(eval reward={best_eval_reward:.2f})"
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
        "best_eval_reward": (
            best_eval_reward if best_episode is not None else None
        ),
        "best_episode": best_episode,
    }
    if save:
        rb.save_model(agent, "ppo", n_episodes, metadata)

    return {"agent": agent, **metadata}


def evaluate_agent(env, agent, n_episodes: int = 10, seed: int = 10_000,
                   greedy: bool = True):
    """Evaluate a trained agent (greedy argmax, or sampling from the policy)."""
    rewards, slas = [], []
    for ep in range(n_episodes):
        features = getattr(agent, "features", None)
        obs, _ = env.reset(seed=seed + ep)
        state = features.reset(obs) if features is not None else obs
        done, total, sla = False, 0.0, 0
        while not done:
            action = agent.select_action(state, training=not greedy)
            obs, reward, terminated, truncated, info = env.step(action)
            state = features.step(obs, action) if features is not None else obs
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
    p.add_argument("--reward-scale", type=float, default=1.0,
                   help="Multiply rewards by this before learning")
    p.add_argument("--normalize-states", action="store_true",
                   help="Scale each state feature to [0, 1]")
    p.add_argument("--one-hot-states", action="store_true",
                   help="One-hot encode each discrete state feature")
    p.add_argument("--history-len", type=int, default=1,
                   help="Number of recent observations the agent sees")
    p.add_argument("--include-prev-action", action="store_true",
                   help="Add the previous action to the agent's input")
    p.add_argument("--anneal-lr", action="store_true",
                   help="Linearly decay the learning rate to zero")
    p.add_argument("--eval-every", type=int, default=0,
                   help="Greedy-evaluate every N episodes (0 = off)")
    p.add_argument("--keep-best", action="store_true",
                   help="Restore the best greedy-evaluated policy at the end")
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
        reward_scale=args.reward_scale,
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
