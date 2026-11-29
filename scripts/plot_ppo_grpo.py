#!/usr/bin/env python3
"""
Report figures for the PPO and GRPO agents.

Step 1 (collect, slow): trains PPO and GRPO variants over several seeds on
the standard smooth trace and records greedy-evaluation learning curves,
capacity traces and cost/SLA totals. The data is cached as JSON so plots
can be regenerated without retraining.

Step 2 (plot, fast): writes PNG figures to artifacts/plots/.

Usage:
    python scripts/plot_ppo_grpo.py --collect          # train + cache + plot
    python scripts/plot_ppo_grpo.py                    # plot from cache
    python scripts/plot_ppo_grpo.py --heldout artifacts/results/heldout_*.json
"""

import argparse
import json
import logging
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

CACHE = PROJECT_ROOT / "artifacts" / "results" / "figures_data.json"
PLOTS = PROJECT_ROOT / "artifacts" / "plots"
SEEDS = [42] + list(range(9))

# Fixed identity colors (reference categorical slots 1-3) + neutral baseline.
COLORS = {
    "PPO": "#257de0", "GRPO": "#f47230", "A2C": "#00b894",
    "Threshold": "#8c8c8c",
}
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"

_PPO = dict(
    one_hot_states=True, reward_scale=0.02, ppo_epochs=10,
    discount_factor=0.95, anneal_lr=True, eval_every=5, keep_best=True)
_GRPO = dict(
    group_mode="segment", segment_length=50, advantage_mode="process",
    one_hot_states=True, anneal_lr=True, eval_every=5, keep_best=True)

VARIANTS = {
    # name: (algo, config, training workload)
    "PPO (seasonal)": ("ppo", _PPO, "seasonal"),
    "GRPO (seasonal)": ("grpo", _GRPO, "seasonal"),
    "PPO": ("ppo", dict(
        one_hot_states=True, reward_scale=0.02, ppo_epochs=10,
        discount_factor=0.95, anneal_lr=True, eval_every=5, keep_best=True),
        "smooth"),
    "GRPO": ("grpo", dict(
        group_mode="segment", segment_length=50, advantage_mode="process",
        one_hot_states=True, anneal_lr=True, eval_every=5, keep_best=True),
        "smooth"),
    "GRPO (4 epochs, mb 256)": ("grpo", dict(
        group_mode="segment", segment_length=50, advantage_mode="process",
        one_hot_states=True, anneal_lr=True, eval_every=5, keep_best=True,
        update_epochs=4, minibatch_size=256), "smooth"),
    "GRPO (survey: episode groups)": ("grpo", dict(
        group_mode="episode", advantage_mode="outcome", one_hot_states=True,
        anneal_lr=True, eval_every=5, keep_best=True), "smooth"),
}


# ---------------------------------------------------------------------------
# Data collection
# ---------------------------------------------------------------------------
def _trace(env, agent):
    """Greedy rollout returning demand, capacity and SLA flags per step."""
    features = getattr(agent, "features", None)
    obs, info = env.reset()
    state = features.reset(obs) if features is not None else obs
    demand, capacity, sla = [], [], []
    done = False
    while not done:
        action = agent.select_action(state, training=False)
        obs, _, terminated, truncated, info = env.step(action)
        state = features.step(obs, action) if features is not None else obs
        demand.append(float(info["demand"]))
        capacity.append(int(info["capacity"]))
        sla.append(int(info["sla_violation"]))
        done = terminated or truncated
    return {"demand": demand, "capacity": capacity, "sla": sla,
            "total_cost": int(info["total_cost"])}


def _collect_job(args):
    name, seed = args
    import torch

    torch.set_num_threads(1)
    logging.disable(logging.CRITICAL)
    from train_ppo import build_env, evaluate_agent

    algo, cfg, workload = VARIANTS[name]
    env = build_env(workload, 42)
    if algo == "ppo":
        from train_ppo import train_ppo_agent
        r = train_ppo_agent(env, n_episodes=100, seed=seed, save=False, **cfg)
        steps = [e * len(env.workload_data) for e in r["eval_episodes"]]
    else:
        from train_grpo import train_grpo_agent
        r = train_grpo_agent(env, n_episodes=100, seed=seed, save=False, **cfg)
        steps = r["eval_steps"]
    reward, sla = evaluate_agent(env, r["agent"], n_episodes=1)
    return {
        "name": name, "seed": seed,
        "curve_steps": [int(s) for s in steps],
        "curve_rewards": [float(x) for x in r["eval_rewards"]],
        "final_reward": reward, "final_sla": sla,
        "trace": _trace(env, r["agent"]),
    }


def collect(jobs):
    from train_ppo import build_env

    old = json.loads(CACHE.read_text()) if CACHE.exists() else {"runs": []}
    done = {(r["name"], r["seed"]) for r in old["runs"]}
    tasks = [(n, s) for n in VARIANTS for s in SEEDS if (n, s) not in done]
    runs = list(old["runs"])
    with Pool(max(1, min(jobs, len(tasks)))) as pool:
        for i, r in enumerate(pool.imap_unordered(_collect_job, tasks), 1):
            runs.append(r)
            print(f"[{i}/{len(tasks)}] {r['name']} seed={r['seed']}: "
                  f"{r['final_reward']:.0f}", flush=True)

    class Threshold:
        def select_action(self, s, training=False):
            return 2 if s[0] == 2 else (0 if s[0] == 0 else 1)

    class GuardedThreshold:
        def select_action(self, s, training=False):
            if s[0] == 2 and s[1] < 4:
                return 2
            if s[0] == 0 and s[1] > 0:
                return 0
            return 1

    data = {"runs": runs}
    for w in ("smooth", "seasonal"):
        env = build_env(w, 42)
        data[f"threshold_trace_{w}"] = _trace(env, Threshold())
        data[f"guarded_trace_{w}"] = _trace(env, GuardedThreshold())
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps(data))
    print(f"Cached figure data to {CACHE}")
    return data


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
def _style(plt):
    plt.rcParams.update({
        "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT_2,
        "xtick.color": TEXT_2, "ytick.color": TEXT_2, "axes.titlesize": 11,
        "axes.titlecolor": TEXT, "axes.titleweight": "bold",
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight",
    })


THRESHOLD_SMOOTH = 5470.81
STATE_CEILING = {"smooth": 5886.81, "bursty": -12121.80, "seasonal": -14933.57}
ORACLE = {"smooth": 6803.8, "bursty": -10661.4, "seasonal": -13737.3}


def plot_learning_curves(plt, data):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    for name in ("PPO", "GRPO"):
        runs = [r for r in data["runs"] if r["name"] == name]
        steps = np.array(runs[0]["curve_steps"]) / 1000
        curves = np.array([r["curve_rewards"] for r in runs])
        best = np.maximum.accumulate(curves, axis=1)
        for ax, c in ((ax1, curves), (ax2, best)):
            med = np.median(c, axis=0)
            lo, hi = np.percentile(c, [25, 75], axis=0)
            ax.fill_between(steps, lo, hi, color=COLORS[name], alpha=0.18, lw=0)
            ax.plot(steps, med, color=COLORS[name], lw=2, label=f"{name}")
    for ax in (ax1, ax2):
        ax.axhline(THRESHOLD_SMOOTH, color=COLORS["Threshold"], lw=1.5,
                   ls="--", label="Threshold")
        ax.axhline(STATE_CEILING["smooth"], color=TEXT_2, lw=1, ls=":",
                   label="Guarded threshold = best state-only policy")
        ax.set_xlabel("Environment steps (thousands)")
    ax1.set_ylabel("Greedy evaluation reward")
    ax1.set_title("Greedy evaluation of the current policy", loc="left")
    ax2.set_title("Best policy so far (what --keep-best saves)", loc="left")
    ax2.set_ylim(0, 6500)
    ax2.legend(loc="lower right", fontsize=8)
    fig.suptitle("Learning curves, smooth workload (median and IQR over 10 seeds)",
                 x=0.01, ha="left", fontweight="bold", color=TEXT)
    fig.tight_layout()
    fig.savefig(PLOTS / "fig_learning_curves.png")
    plt.close(fig)


def plot_capacity_traces(plt, data, workload="seasonal", window=(0, 400)):
    ppo = next(r for r in data["runs"]
               if r["name"] == f"PPO ({workload})" and r["seed"] == 42)
    grpo = next(r for r in data["runs"]
                if r["name"] == f"GRPO ({workload})" and r["seed"] == 42)
    rows = [("Guarded threshold", data[f"guarded_trace_{workload}"], "Threshold"),
            ("PPO", ppo["trace"], "PPO"), ("GRPO", grpo["trace"], "GRPO")]
    a, b = window
    fig, axes = plt.subplots(3, 1, figsize=(8, 6.5), sharex=True, sharey=True)
    for ax, (name, tr, color_key) in zip(axes, rows):
        t = np.arange(a, b)
        demand = np.array(tr["demand"])[a:b]
        cap = np.array(tr["capacity"])[a:b] * 20.0  # capacity_unit = 20
        ax.plot(t, demand, color=TEXT_2, lw=1, label="Demand")
        ax.step(t, cap, where="post", color=COLORS[color_key], lw=2,
                label="Capacity")
        viol = np.flatnonzero(np.array(tr["sla"])[a:b])
        ax.scatter(t[viol], demand[viol], s=14, marker="x", color="#ec4647",
                   zorder=3, label="SLA violation")
        ax.set_title(f"{name}: whole trace cost {tr['total_cost']} unit-steps, "
                     f"{sum(tr['sla'])} SLA violations", loc="left")
        ax.set_ylabel("Requests")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8,
               bbox_to_anchor=(0.5, -0.03))
    axes[-1].set_xlabel(f"Time step (first {b - a} of 1000 shown)")
    fig.suptitle(f"Capacity vs. demand, {workload} trace (greedy, seed 42)",
                 x=0.01, ha="left", fontweight="bold", color=TEXT)
    fig.tight_layout()
    fig.savefig(PLOTS / "fig_capacity_traces.png")
    plt.close(fig)


def plot_grpo_ablation(plt, data):
    order = ["GRPO (survey: episode groups)", "GRPO (4 epochs, mb 256)",
             "GRPO", "PPO"]
    labels = ["GRPO, survey\n(episode groups)", "GRPO, segments\n(4 epochs)",
              "GRPO, segments\n(tuned)", "PPO\n(tuned)"]
    vals = [[r["final_reward"] for r in data["runs"] if r["name"] == n]
            for n in order]
    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(len(order))
    colors = [COLORS["GRPO"]] * 3 + [COLORS["PPO"]]
    ax.bar(x, [np.mean(v) for v in vals], width=0.6, color=colors, zorder=2)
    for xi, v in zip(x, vals):
        ax.scatter(np.full(len(v), xi) + np.linspace(-0.15, 0.15, len(v)), v,
                   s=12, color=TEXT, zorder=3, alpha=0.6)
        ax.annotate(f"mean {np.mean(v):,.0f}", (xi, max(v)),
                    xytext=(0, 8), textcoords="offset points", ha="center",
                    color=TEXT)
    ax.axhline(THRESHOLD_SMOOTH, color=COLORS["Threshold"], lw=1.5, ls="--")
    ax.annotate(f"Threshold {THRESHOLD_SMOOTH:,.0f}", (-0.45, THRESHOLD_SMOOTH),
                xytext=(0, 4), textcoords="offset points", fontsize=8,
                ha="left", color=TEXT_2)
    ax.set_ylim(0, 6800)
    ax.set_xticks(x, labels)
    ax.set_ylabel("Greedy evaluation reward")
    ax.set_title("GRPO adaptation ablation, smooth workload (10 seeds; dots = seeds)")
    fig.savefig(PLOTS / "fig_grpo_ablation.png")
    plt.close(fig)


def plot_cost_sla(plt, data, workload="seasonal"):
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for name in ("PPO", "GRPO"):
        runs = [r for r in data["runs"] if r["name"] == f"{name} ({workload})"]
        ax.scatter([r["trace"]["total_cost"] for r in runs],
                   [sum(r["trace"]["sla"]) for r in runs], s=60,
                   color=COLORS[name], edgecolor="white", lw=2,
                   label=f"{name} (one point per seed)", zorder=3)
    tr = data[f"guarded_trace_{workload}"]
    ax.scatter([tr["total_cost"]], [sum(tr["sla"])], s=90, marker="D",
               color=COLORS["Threshold"], edgecolor="white", lw=2,
               label="Threshold (guarded and plain provision identically)",
               zorder=3)
    ax.set_xlabel("Total provisioned capacity (unit-steps, lower is cheaper)")
    ax.set_ylabel("SLA violations")
    ax.set_title(f"Cost vs. SLA violations, {workload} trace", loc="left")
    ax.legend(fontsize=8)
    fig.savefig(PLOTS / "fig_cost_vs_sla.png")
    plt.close(fig)


GUARDED = {"smooth": 5886.81, "bursty": -12606.85, "seasonal": -17379.84}


def plot_ceilings(plt, results):
    """results: {workload: {"PPO": mean, "GRPO": mean, "Threshold": value}}"""
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
    names = ["Threshold", "Guarded threshold", "PPO", "GRPO",
             "Best state-only policy", "Oracle (knows future)"]
    colors = [COLORS["Threshold"], COLORS["Threshold"], COLORS["PPO"],
              COLORS["GRPO"], TEXT_2, TEXT_2]
    markers = ["o", "D", "o", "o", "s", "s"]
    for ax, w in zip(axes, ("smooth", "bursty", "seasonal")):
        vals = [results[w]["Threshold"], GUARDED[w], results[w]["PPO"],
                results[w]["GRPO"], STATE_CEILING[w], ORACLE[w]]
        y = np.arange(len(names))[::-1]
        ax.scatter(vals, y, c=colors, s=70, zorder=3, edgecolor="white", lw=2,
                   marker="o")
        for yi, v, m, c in zip(y, vals, markers, colors):
            ax.scatter([v], [yi], marker=m, s=70, color=c, edgecolor="white",
                       lw=2, zorder=4)
            ax.annotate(f"{v:,.0f}", (v, yi), xytext=(0, 9),
                        textcoords="offset points", ha="center", fontsize=8,
                        color=TEXT)
        span = max(vals) - min(vals)
        ax.set_xlim(min(vals) - 0.12 * span, max(vals) + 0.12 * span)
        ax.set_ylim(-0.7, len(names) - 0.3)
        ax.set_yticks(y, names if w == "smooth" else [""] * len(names))
        ax.set_title(w.capitalize(), loc="left")
        ax.grid(axis="y", visible=False)
        ax.xaxis.set_major_locator(plt.MaxNLocator(4))
    fig.suptitle("Reward on the training trace vs. baselines and ceilings "
                 "(RL: 10-seed means; higher is better)",
                 x=0.01, ha="left", fontweight="bold", color=TEXT)
    fig.tight_layout()
    fig.savefig(PLOTS / "fig_ceilings.png")
    plt.close(fig)


def plot_heldout(plt, path):
    blob = json.loads(Path(path).read_text())
    recs = blob["records"]
    thr = next(r for r in recs if r["algo"] == "threshold")
    grd = next((r for r in recs if r["algo"] == "threshold_guarded"), None)
    algos = [a for a in ("ppo", "grpo", "a2c") if any(r["algo"] == a for r in recs)]
    workloads = list(thr["test"].keys())
    fig, axes = plt.subplots(1, len(workloads), figsize=(11, 3.4))
    for ax, w in zip(np.atleast_1d(axes), workloads):
        base = np.mean([t["reward"] for t in thr["test"][w]])
        g = np.mean([t["reward"] for t in grd["test"][w]]) if grd else None
        stats = {}
        for a in algos:
            rs = [r for r in recs if r["algo"] == a and r["train_workload"] == w]
            per_seed = [np.mean([t["reward"] for t in r["test"][w]]) for r in rs]
            stats[a] = (np.mean(per_seed), np.std(per_seed))
        # Fit the axis to PPO/GRPO and the baselines; A2C is far off-scale.
        core = [stats[a] for a in algos if a != "a2c"]
        lo = min([m - e for m, e in core] + [base] + ([g] if g else []))
        hi = max([m + e for m, e in core] + [base] + ([g] if g else []))
        pad = 0.15 * (hi - lo)
        ax.set_xlim(lo - pad, hi + pad)
        y = {a: i for i, a in enumerate(reversed(algos))}
        for a in algos:
            m, e = stats[a]
            if a == "a2c" and m < lo - pad:
                ax.annotate(f"\u25c0 A2C {m:,.0f} (off scale)",
                            (lo - pad, y[a]), xytext=(4, 0),
                            textcoords="offset points", va="center",
                            fontsize=8, color=COLORS["A2C"])
                continue
            ax.errorbar(m, y[a], xerr=e, fmt="o", ms=8, color=COLORS[a.upper()],
                        ecolor=COLORS[a.upper()], elinewidth=2, capsize=3,
                        zorder=3)
            ax.annotate(f"{m:,.0f}", (m, y[a]), xytext=(0, 9),
                        textcoords="offset points", ha="center", fontsize=8,
                        color=TEXT)
        ax.axvline(base, color=COLORS["Threshold"], ls="--", lw=1.5,
                   label=f"Threshold ({base:,.0f})")
        if g is not None:
            ax.axvline(g, color=TEXT, ls=":", lw=1.5,
                       label=f"Guarded threshold ({g:,.0f})")
        ax.set_yticks(list(y.values()), [a.upper() for a in y])
        ax.set_ylim(-0.6, len(algos) - 0.4)
        ax.set_title(f"{w.capitalize()} (20 unseen traces)", loc="left")
        ax.grid(axis="y", visible=False)
        ax.xaxis.set_major_locator(plt.MaxNLocator(4))
        ax.legend(loc="lower right", fontsize=7)
    fig.suptitle("Held-out evaluation: trained on the standard trace, tested on "
                 "unseen traces of the same workload (mean \u00b1 std, 10 seeds)",
                 x=0.01, ha="left", fontweight="bold", color=TEXT)
    fig.tight_layout()
    fig.savefig(PLOTS / "fig_heldout.png")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description="PPO/GRPO report figures")
    p.add_argument("--collect", action="store_true",
                   help="Train agents and refresh the cached figure data")
    p.add_argument("--heldout", type=Path, default=None,
                   help="Held-out results JSON from evaluate_heldout.py")
    p.add_argument("--jobs", type=int, default=os.cpu_count())
    args = p.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _style(plt)
    PLOTS.mkdir(parents=True, exist_ok=True)
    if args.collect or not CACHE.exists():
        data = collect(args.jobs)
    else:
        data = json.loads(CACHE.read_text())

    plot_learning_curves(plt, data)
    plot_capacity_traces(plt, data)
    plot_grpo_ablation(plt, data)
    plot_cost_sla(plt, data)

    def mean_of(name):
        return float(np.mean([r["final_reward"] for r in data["runs"]
                              if r["name"] == name]))
    # Ceilings chart: smooth from this data; other workloads from the
    # 10-seed validation runs reported in the training-script docstrings.
    plot_ceilings(plt, {
        "smooth": {"Threshold": THRESHOLD_SMOOTH, "PPO": mean_of("PPO"),
                   "GRPO": mean_of("GRPO")},
        "bursty": {"Threshold": -13365.15, "PPO": -13280.0, "GRPO": -12963.0},
        "seasonal": {"Threshold": -18158.12, "PPO": -15800.0, "GRPO": -15270.0},
    })
    if args.heldout:
        plot_heldout(plt, args.heldout)
    print(f"Figures written to {PLOTS}")


if __name__ == "__main__":
    main()
