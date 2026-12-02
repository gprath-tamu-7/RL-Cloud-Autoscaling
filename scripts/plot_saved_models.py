#!/usr/bin/env python3
"""Report figures from the pushed 1000-episode models (no retraining).

Loads the saved seed-42 PPO, GRPO and tuned A2C models for every workload
and reuses the plotting functions of plot_graphs.py:
  - learning curves   (the evaluation history stored with each model)
  - capacity traces   (greedy rollout of each model on its training trace)
  - cost vs. SLA      (one point per algorithm)
  - ceilings          (seed-42 reward vs. baselines and reference ceilings)
The GRPO ablation and training-time figures need runs that were never saved
as models, so they are only produced by plot_graphs.py --collect.

Usage:
    python scripts/plot_saved_models.py [--date 20261201] [--episodes 1000]
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.axes  # noqa: E402
import matplotlib.figure  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import plot_graphs as pg  # noqa: E402
import run_baselines as rb  # noqa: E402
from train_ppo import build_env  # noqa: E402

# File prefix of each algorithm's saved model.
MODEL_PREFIX = {"ppo": "ppo", "grpo": "grpo", "a2c": "a2c_tuned"}


def model_path(algo, workload, episodes, date):
    wl = "" if workload == "smooth" else f"{workload}_"
    return rb.MODELS_DIR / f"{MODEL_PREFIX[algo]}_{wl}{episodes}ep_{date}.pkl"


def load_run(algo, workload, episodes, date):
    path = model_path(algo, workload, episodes, date)
    agent, saved = rb.load_model(path)
    meta = saved.get("metadata", saved)
    if meta.get("workload_type", workload) != workload:
        raise ValueError(f"{path.name} was trained on {meta['workload_type']}")
    seed = int(meta["seed"])
    env = build_env(workload, pg.TRAIN_TRACE_SEED)
    try:
        if algo == "grpo":  # GRPO counts every group-member interaction
            steps = meta["eval_steps"]
        else:
            steps = [e * len(env.workload_data) for e in meta["eval_episodes"]]
        trace = pg._trace(env, agent)
    finally:
        env.close()
    grad = meta["total_updates"] if algo == "a2c" else meta["total_gradient_steps"]
    print(f"{path.name:38} seed {seed}  reward {trace['reward']:10.1f}  "
          f"SLA {sum(trace['sla'])}")
    return dict(name=pg.variant_name(algo, workload), algo=algo, workload=workload,
                seed=seed, curve_steps=[int(s) for s in steps],
                curve_rewards=[float(x) for x in meta["eval_rewards"]],
                final_reward=trace["reward"], final_sla=sum(trace["sla"]),
                trace=trace, total_steps=int(meta["total_steps"]),
                gradient_steps=int(grad))


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--episodes", type=int, default=1000)
    p.add_argument("--date", default="20261201", help="Date stamp of the model files")
    args = p.parse_args()

    runs = [load_run(a, w, args.episodes, args.date)
            for w in pg.WORKLOADS for a in pg.ALGOS]
    seeds = sorted({r["seed"] for r in runs})
    baselines = {}
    for w in pg.WORKLOADS:
        env = build_env(w, pg.TRAIN_TRACE_SEED)
        try:
            baselines[w] = {"threshold": pg._trace(env, pg.Threshold()),
                            "guarded": pg._trace(env, pg.GuardedThreshold())}
        finally:
            env.close()
    data = {"meta": {"episodes": args.episodes, "seeds": seeds},
            "runs": runs, "baselines": baselines}

    # plot_graphs titles describe 10-seed statistics; name the seed instead.
    seed_label = ", ".join(str(s) for s in seeds)
    original = matplotlib.figure.Figure.suptitle

    def suptitle(self, t, *a, **k):
        t = t.replace(f"median and IQR, {len(seeds)} seeds", f"saved model, seed {seed_label}")
        return original(self, t, *a, **k)

    original_title = matplotlib.axes.Axes.set_title

    def set_title(self, label, *a, **k):
        label = label.replace("one point per seed", f"saved models, seed {seed_label}")
        return original_title(self, label, *a, **k)

    matplotlib.figure.Figure.suptitle = suptitle
    matplotlib.axes.Axes.set_title = set_title
    plt.rcParams["axes.titlesize"] = 10

    out = pg.PLOTS / f"{args.episodes}ep_saved_models"
    out.mkdir(parents=True, exist_ok=True)
    pg._style(plt)
    for w in pg.WORKLOADS:
        pg.plot_learning_curves(plt, data, out, w)
        pg.plot_capacity_traces(plt, data, out, w)
        pg.plot_cost_sla(plt, data, out, w)
    pg.plot_ceilings(plt, data, out)
    print(f"Figures written to {out}")


if __name__ == "__main__":
    main()
