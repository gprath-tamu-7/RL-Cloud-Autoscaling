"""Standalone A2C trainer using the original autoscaling environment."""
import argparse
import copy
import json
import logging
import math
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import run_baselines as rb
from agent.a2c_agent import A2CAgent
from agent.rollout_buffer import RolloutBuffer
from train_ppo import build_env, evaluate_agent

logger = logging.getLogger(__name__)

A2C_CONFIG = dict(
    learning_rate=3e-4,
    discount_factor=0.95,
    hidden_dim=128,
    gae_lambda=0.95,
    rollout_steps=32,
    entropy_coef=0.01,
    value_coef=0.5,
    max_grad_norm=0.5,
    normalize_advantages=True,
    one_hot_states=True,
    reward_scale=0.02,
    anneal_lr=True,
    eval_every=5,
    keep_best=True,
)


class A2CFeatures:
    """Stateless observation encoder compatible with the common evaluator."""

    def __init__(self, nvec, one_hot=True):
        self.nvec = tuple(int(n) for n in nvec)
        self.one_hot = bool(one_hot)
        self.output_dim = sum(self.nvec) if self.one_hot else len(self.nvec)
        self.offsets = np.cumsum((0,) + self.nvec[:-1])

    def encode(self, obs):
        raw = np.asarray(obs).reshape(-1)
        if len(raw) != len(self.nvec):
            raise ValueError("Unexpected observation length")
        if not self.one_hot:
            return raw.astype(np.float32)
        indices = raw.astype(np.int64)
        if np.any(indices != raw) or np.any(indices < 0) or np.any(indices >= self.nvec):
            raise ValueError(f"Invalid discrete observation: {raw}")
        encoded = np.zeros(self.output_dim, dtype=np.float32)
        encoded[self.offsets + indices] = 1.0
        return encoded

    def reset(self, obs):
        return self.encode(obs)

    def step(self, obs, action):
        return self.encode(obs)


def train_a2c_agent(
    env,
    n_episodes=100,
    learning_rate=3e-4,
    discount_factor=0.95,
    hidden_dim=128,
    gae_lambda=0.95,
    rollout_steps=32,
    entropy_coef=0.01,
    value_coef=0.5,
    max_grad_norm=0.5,
    normalize_advantages=True,
    one_hot_states=True,
    reward_scale=0.02,
    anneal_lr=True,
    eval_every=5,
    keep_best=True,
    seed=42,
    save=False,
    validation_env=None,
):
    """Train with one A2C update per rollout; report unscaled rewards.

    By default checkpoint selection uses a separate copy of the training
    environment, matching PPO's training-trace checkpoint protocol. Pass a
    separate validation environment to select on a different trace instead.
    Never supply final held-out test traces for checkpoint selection.
    """
    if n_episodes < 1 or rollout_steps < 1 or reward_scale <= 0:
        raise ValueError("Episodes, rollout steps and reward scale must be positive")
    if eval_every < 0 or (keep_best and eval_every == 0):
        raise ValueError("keep_best requires positive eval_every")

    cfg = dict(
        algorithm="a2c", n_episodes=n_episodes, learning_rate=learning_rate,
        discount_factor=discount_factor, hidden_dim=hidden_dim,
        gae_lambda=gae_lambda, rollout_steps=rollout_steps,
        entropy_coef=entropy_coef, value_coef=value_coef,
        max_grad_norm=max_grad_norm, normalize_advantages=normalize_advantages,
        one_hot_states=one_hot_states, reward_scale=reward_scale,
        anneal_lr=anneal_lr, eval_every=eval_every, keep_best=keep_best,
        seed=seed, workload_type=rb.WORKLOAD_TYPE,
        checkpoint_trace="training" if validation_env is None else "validation",
    )
    np.random.seed(seed)
    torch.manual_seed(seed)
    features = A2CFeatures(env.observation_space.nvec, one_hot_states)
    agent = A2CAgent(
        state_dim=features.output_dim, action_dim=int(env.action_space.n),
        learning_rate=learning_rate, gamma=discount_factor,
        hidden_dim=hidden_dim, gae_lambda=gae_lambda, rollout_steps=rollout_steps,
        entropy_coef=entropy_coef, value_coef=value_coef,
        max_grad_norm=max_grad_norm, normalize_advantages=normalize_advantages,
    )
    # The existing evaluate_agent() calls features.reset/step when present.
    agent.features = features
    buffer = RolloutBuffer(gamma=discount_factor, gae_lambda=gae_lambda)
    checkpoint_env = None
    if eval_every:
        checkpoint_env = copy.deepcopy(env if validation_env is None else validation_env)
    planned_updates = max(1, n_episodes * math.ceil(len(env.workload_data) / rollout_steps))
    history = {k: [] for k in (
        "episode_rewards", "episode_sla", "episode_lengths", "episode_losses",
        "episode_actor_losses", "episode_critic_losses", "episode_entropies",
        "episode_gradient_norms", "eval_episodes", "eval_rewards", "eval_sla",
    )}
    metric_names = dict(episode_losses="loss", episode_actor_losses="actor_loss",
                        episode_critic_losses="critic_loss", episode_entropies="entropy",
                        episode_gradient_norms="gradient_norm")
    best_reward, best_episode, best_weights = -math.inf, None, None
    total_steps = 0

    for ep in range(1, n_episodes + 1):
        obs, _ = env.reset(seed=seed + ep - 1)
        state = features.reset(obs)
        done, score, sla, steps = False, 0.0, 0, 0
        updates = []
        while not done:
            action, log_prob, value = agent.sample_action(state)
            obs, raw_reward, terminated, truncated, info = env.step(action)
            successor = features.step(obs, action)
            done = bool(terminated or truncated)
            buffer.add(
                state=state, action=action, reward=float(raw_reward) * reward_scale,
                value=value, next_value=0.0 if terminated else agent.get_value(successor),
                log_prob=log_prob, terminated=terminated, truncated=truncated,
            )
            state = successor
            score += float(raw_reward)
            sla += int(info.get("sla_violation", 0))
            steps += 1
            if done or len(buffer) >= rollout_steps:
                if anneal_lr:
                    fraction = max(0.0, 1.0 - agent.update_count / planned_updates)
                    for group in agent.optimizer.param_groups:
                        group["lr"] = learning_rate * fraction
                metrics = agent.update(buffer)  # A2C clears its on-policy buffer.
                if not all(np.isfinite(v) for v in metrics.values()):
                    raise FloatingPointError(f"Non-finite A2C update at episode {ep}")
                updates.append(metrics)
        total_steps += steps
        history["episode_rewards"].append(score)
        history["episode_sla"].append(sla)
        history["episode_lengths"].append(steps)
        for name, key in metric_names.items():
            history[name].append(float(np.mean([m[key] for m in updates])))

        if eval_every and (ep % eval_every == 0 or ep == n_episodes):
            eval_reward, eval_sla = evaluate_agent(checkpoint_env, agent, n_episodes=1)
            history["eval_episodes"].append(ep)
            history["eval_rewards"].append(eval_reward)
            history["eval_sla"].append(eval_sla)
            if eval_reward > best_reward:
                best_reward, best_episode = eval_reward, ep
                if keep_best:
                    best_weights = copy.deepcopy(agent.model.state_dict())
        if n_episodes <= 10 or ep % 10 == 0 or ep == n_episodes:
            logger.info("A2C %d/%d reward=%.2f SLA=%d loss=%.4f", ep, n_episodes,
                        score, sla, history["episode_losses"][-1])

    if best_weights is not None:
        agent.model.load_state_dict(best_weights)
    metadata = dict(
        **cfg, **history, mean_reward=float(np.mean(history["episode_rewards"][-100:])),
        mean_sla=float(np.mean(history["episode_sla"][-100:])), total_steps=total_steps,
        total_updates=agent.update_count, best_episode=best_episode,
        best_eval_reward=None if best_episode is None else float(best_reward),
    )
    if save:
        # Distinct prefix avoids replacing legacy A2C checkpoints.
        rb.save_model(agent, "a2c_tuned", n_episodes, metadata)
    return {"agent": agent, **metadata}


def main():
    p = argparse.ArgumentParser(description="Train custom A2C agent")
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--workload", default="smooth",
                   choices=["smooth", "bursty", "seasonal"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--trace-seed", type=int, default=42)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.95)
    p.add_argument("--hidden-dim", type=int, default=128)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--rollout-steps", type=int, default=32)
    p.add_argument("--entropy-coef", type=float, default=0.01)
    p.add_argument("--value-coef", type=float, default=0.5)
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument("--no-normalize-advantages", action="store_true")
    p.add_argument("--reward-scale", type=float, default=0.02,
               help="Multiply rewards by this before learning")
    p.add_argument("--one-hot-states",
               action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--anneal-lr",
               action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--eval-every", type=int, default=5)
    p.add_argument("--keep-best",
               action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--eval-episodes", type=int, default=10)
    p.add_argument("--no-save", action="store_true")
    args = p.parse_args()
    if args.eval_episodes <= 0:
        p.error("--eval-episodes must be positive")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
    torch.set_num_threads(1)
    rb.logger = logger
    rb.USE_WANDB = False
    rb.WORKLOAD_TYPE = args.workload

    env = build_env(args.workload, args.trace_seed)
    try:
        result = train_a2c_agent(
            env,
            n_episodes=args.episodes,
            learning_rate=args.lr,
            discount_factor=args.gamma,
            hidden_dim=args.hidden_dim,
            gae_lambda=args.gae_lambda,
            rollout_steps=args.rollout_steps,
            entropy_coef=args.entropy_coef,
            value_coef=args.value_coef,
            max_grad_norm=args.max_grad_norm,
            normalize_advantages=not args.no_normalize_advantages,
            reward_scale=args.reward_scale,
            one_hot_states=args.one_hot_states,
            anneal_lr=args.anneal_lr,
            eval_every=args.eval_every,
            keep_best=args.keep_best,
            seed=args.seed,
            save=not args.no_save,
        )

        greedy = evaluate_agent(env, result["agent"], args.eval_episodes)
        stoch = evaluate_agent(
            env, result["agent"], args.eval_episodes, greedy=False
        )
        logger.info(f"Greedy eval ({args.eval_episodes} ep): "
                    f"reward={greedy[0]:.2f}, sla={greedy[1]:.2f}")
        logger.info(f"Stochastic eval ({args.eval_episodes} ep): "
                    f"reward={stoch[0]:.2f}, sla={stoch[1]:.2f}")
        logger.info(f"Best checkpoint: {result['best_episode']}")
        logger.info(f"Total environment steps: {result['total_steps']}")
        logger.info(f"Total gradient steps: {result['total_updates']}")

        results_dir = ROOT / "artifacts" / "results"
        results_dir.mkdir(parents=True, exist_ok=True)
        out = results_dir / f"a2c_{args.episodes}ep_{datetime.now():%Y%m%d_%H%M%S}.json"
        summary = {k: v for k, v in result.items() if k != "agent"}
        summary.update(
            train_trace_seed=args.trace_seed,
            total_gradient_steps=result["total_updates"],
            eval_mean_reward=greedy[0], eval_mean_sla=greedy[1],
            eval_stochastic_mean_reward=stoch[0],
            eval_stochastic_mean_sla=stoch[1],
        )
        out.write_text(json.dumps(summary, indent=2, default=float))
        logger.info(f"Results written to {out}")
    finally:
        env.close()


if __name__ == "__main__":
    # Keep feature class importable by name when saved with pickle.
    from train_a2c import main as run_main
    run_main()
