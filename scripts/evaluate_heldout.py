#!/usr/bin/env python3
"""
Held-out evaluation for the policy-gradient agents.

Each agent is trained on the standard workload trace (generate_workload
seed 42) and then evaluated greedily on unseen traces generated with other
seeds. Model selection (--keep-best) uses only the training trace, so the
test traces are never seen during training. The threshold baseline is
evaluated on exactly the same traces.

Two questions are answered at once:
- in-distribution generalization: new traces of the training workload type;
- cross-workload generalization: traces of the other workload types.

Usage:
    python scripts/evaluate_heldout.py --algos ppo grpo
    python scripts/evaluate_heldout.py --algos ppo grpo a2c --train-seeds 10 \\
        --test-traces 20 --jobs 10
A2C is available once feature/a2c is merged (it needs train_a2c_agent in
run_baselines.py).
"""

import argparse
import json
import logging
import os
import sys
from datetime import datetime
from multiprocessing import Pool
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

WORKLOADS = ("smooth", "bursty", "seasonal")
TRAIN_TRACE_SEED = 42
DEFAULT_TEST_SEED = 1000

# Recommended configurations (see train_ppo.py / train_grpo.py docstrings).
PPO_CONFIG = dict(
    one_hot_states=True, reward_scale=0.02, ppo_epochs=10,
    discount_factor=0.95, anneal_lr=True, eval_every=5, keep_best=True,
)
GRPO_CONFIG = dict(
    group_mode="segment", segment_length=50, advantage_mode="process",
    one_hot_states=True, anneal_lr=True, eval_every=5, keep_best=True,
)


class ThresholdAgent:
    """
    The repository's threshold rule, wrapped in the agent interface.

    With guarded=True it never requests a scale action that cannot take
    effect (scale up at max capacity, scale down at min capacity). Every
    non-hold action costs -2 even when capacity cannot change, so the
    unguarded rule loses reward on no-op actions; the guarded rule is the
    fairer rule-based baseline.
    """

    def __init__(self, guarded: bool = False):
        self.guarded = guarded

    def select_action(self, state, training=False):
        level, capacity_level = int(state[0]), int(state[1])
        if level == 2 and not (self.guarded and capacity_level >= 4):
            return 2
        if level == 0 and not (self.guarded and capacity_level <= 0):
            return 0
        return 1


def _train(algo, train_workload, seed, episodes):
    import torch

    torch.set_num_threads(1)
    logging.disable(logging.CRITICAL)
    import run_baselines as rb
    from train_ppo import build_env

    rb.USE_WANDB = False
    rb.WORKLOAD_TYPE = train_workload
    env = build_env(train_workload, TRAIN_TRACE_SEED)

    if algo == "ppo":
        from train_ppo import train_ppo_agent
        result = train_ppo_agent(
            env, n_episodes=episodes, seed=seed, save=False, **PPO_CONFIG
        )
    elif algo == "grpo":
        from train_grpo import train_grpo_agent
        result = train_grpo_agent(
            env, n_episodes=episodes, seed=seed, save=False, **GRPO_CONFIG
        )
    elif algo == "a2c":
        if not hasattr(rb, "train_a2c_agent"):
            raise RuntimeError("A2C needs feature/a2c merged into this branch.")
        save_model = rb.save_model
        rb.save_model = lambda *a, **k: None  # do not write model files
        try:
            result = rb.train_a2c_agent(
                env, n_episodes=episodes, seed=seed, skip_if_exists=False
            )
        finally:
            rb.save_model = save_model
    else:
        raise ValueError(f"Unknown algorithm: {algo}")
    return result["agent"]


def _evaluate(agent, workload, trace_seeds):
    from train_ppo import build_env, evaluate_agent

    out = []
    for trace_seed in trace_seeds:
        env = build_env(workload, trace_seed)
        reward, sla = evaluate_agent(env, agent, n_episodes=1)
        out.append({"trace_seed": int(trace_seed), "reward": reward, "sla": sla})
    return out


def _job(args):
    algo, train_workload, seed, episodes, test_workloads, test_seeds = args
    if algo in ("threshold", "threshold_guarded"):
        agent = ThresholdAgent(guarded=algo == "threshold_guarded")
    else:
        agent = _train(algo, train_workload, seed, episodes)
    record = {
        "algo": algo, "train_workload": train_workload, "train_seed": seed,
        "train_trace": (
            None if algo.startswith("threshold")
            else _evaluate(agent, train_workload, [TRAIN_TRACE_SEED])[0]
        ),
        "test": {w: _evaluate(agent, w, test_seeds) for w in test_workloads},
    }
    return record


def summarize(records, test_workloads):
    """Print mean held-out reward per (train workload, algo, test workload)."""
    thr, guarded = {}, {}
    for r in records:
        for name, store in (("threshold", thr), ("threshold_guarded", guarded)):
            if r["algo"] == name:
                for w in test_workloads:
                    store[w] = np.array([t["reward"] for t in r["test"][w]])

    def key(r):
        return (r["train_workload"], r["algo"])

    groups = {}
    for r in records:
        if not r["algo"].startswith("threshold"):
            groups.setdefault(key(r), []).append(r)

    header = "train    algo  | " + " | ".join(
        f"{w:^34}" for w in test_workloads
    )
    print(header)
    print("-" * len(header))
    print("threshold      | " + " | ".join(
        f"{thr[w].mean():>9.0f} (on same traces)         " for w in test_workloads
    ))
    if guarded:
        print("thr. guarded   | " + " | ".join(
            f"{guarded[w].mean():>9.0f} (on same traces)         "
            for w in test_workloads
        ))
    for (train_w, algo), rs in sorted(groups.items()):
        cells = []
        for w in test_workloads:
            # Per training seed: mean over traces; then mean/std over seeds.
            per_seed = np.array(
                [np.mean([t["reward"] for t in r["test"][w]]) for r in rs]
            )
            # Fraction of (seed, trace) pairs beating the baseline on that
            # trace: the guarded threshold when present, else the plain one.
            ref = guarded.get(w, thr[w])
            wins = np.mean([
                t["reward"] > ref[i] + 1
                for r in rs for i, t in enumerate(r["test"][w])
            ])
            cells.append(
                f"{per_seed.mean():>9.0f} ± {per_seed.std():>5.0f} "
                f"beat {wins:>4.0%}      "
            )
        print(f"{train_w:<8} {algo:<5} | " + " | ".join(cells))


def main():
    p = argparse.ArgumentParser(description="Held-out evaluation")
    p.add_argument("--algos", nargs="+", default=["ppo", "grpo"],
                   choices=["ppo", "grpo", "a2c"])
    p.add_argument("--train-workloads", nargs="+", default=list(WORKLOADS),
                   choices=WORKLOADS)
    p.add_argument("--test-workloads", nargs="+", default=list(WORKLOADS),
                   choices=WORKLOADS)
    p.add_argument("--train-seeds", type=int, default=10)
    p.add_argument("--test-traces", type=int, default=20)
    p.add_argument("--test-seed-start", type=int, default=DEFAULT_TEST_SEED)
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--jobs", type=int, default=os.cpu_count())
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    test_seeds = list(range(args.test_seed_start,
                            args.test_seed_start + args.test_traces))
    if TRAIN_TRACE_SEED in test_seeds:
        raise ValueError("Test traces must not include the training trace.")
    train_seeds = [42] + list(range(args.train_seeds - 1))

    jobs = [(name, "-", 0, 0, args.test_workloads, test_seeds)
            for name in ("threshold", "threshold_guarded")]
    jobs += [
        (algo, tw, s, args.episodes, args.test_workloads, test_seeds)
        for algo in args.algos for tw in args.train_workloads
        for s in train_seeds
    ]

    out = args.out or (
        PROJECT_ROOT / "artifacts" / "results"
        / f"heldout_{datetime.now():%Y%m%d_%H%M%S}.json"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    records = []
    with Pool(min(args.jobs, len(jobs))) as pool:
        for i, rec in enumerate(pool.imap_unordered(_job, jobs), 1):
            records.append(rec)
            print(f"[{i}/{len(jobs)}] {rec['algo']} train={rec['train_workload']} "
                  f"seed={rec['train_seed']}", flush=True)

    meta = {
        "train_trace_seed": TRAIN_TRACE_SEED, "test_trace_seeds": test_seeds,
        "train_seeds": train_seeds, "episodes": args.episodes,
        "ppo_config": PPO_CONFIG, "grpo_config": GRPO_CONFIG,
        "a2c_config": "train_a2c_agent defaults (feature/a2c)",
    }
    out.write_text(json.dumps({"meta": meta, "records": records}, indent=1,
                              default=float))
    print(f"\nResults written to {out}\n")
    summarize(records, args.test_workloads)


if __name__ == "__main__":
    main()
