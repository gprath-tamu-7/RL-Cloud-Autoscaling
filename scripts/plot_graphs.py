#!/usr/bin/env python3
"""Report figures for A2C, PPO and GRPO on the original autoscaling simulator.

From the repository root:
  python scripts/plot_graphs.py --heldout-only --heldout artifacts/results/final_heldout_1000ep.json
  python scripts/plot_graphs.py --collect --episodes 1000 --jobs 2
  python scripts/plot_graphs.py --episodes 1000 --heldout artifacts/results/final_heldout_1000ep.json

Collection trains fresh agents (save=False); it does not load checkpoints.
A separate, resumable cache is maintained for each budget and seed count.
The optional --skip-ablation omits the two extra GRPO variants. All three
main agents are always collected for all three workloads. Checkpoint selection
and training-curve evaluation use the training trace, NOT the held-out traces.
The held-out-only path never imports trainers or runs the environment.
"""
import argparse
import json
import logging
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
RESULTS = PROJECT_ROOT / "artifacts" / "results"
PLOTS = PROJECT_ROOT / "artifacts" / "plots"
WORKLOADS = ("smooth", "bursty", "seasonal")
ALGOS = ("ppo", "grpo", "a2c")
TRAIN_TRACE_SEED = 42
COLORS = {"PPO": "#257de0", "GRPO": "#f47230", "A2C": "#00b894", "Threshold": "#8c8c8c"}
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"
COMMON = dict(one_hot_states=True, anneal_lr=True, eval_every=5, keep_best=True)
CONFIGS = {
    "ppo": dict(**COMMON, reward_scale=0.02, ppo_epochs=10, discount_factor=0.95),
    "grpo": dict(**COMMON, group_mode="segment", segment_length=50, advantage_mode="process"),
    "a2c": dict(**COMMON, reward_scale=0.02, normalize_advantages=True,
                discount_factor=0.95, rollout_steps=32),
}
# These are the reference estimates from the original plotting script, for
# the standard seed-42 trace only. The state-only search is not a proof of optimality.
STATE_CEILING = {"smooth": 5886.81, "bursty": -12121.80, "seasonal": -14933.57}
ORACLE = {"smooth": 6803.8, "bursty": -10661.4, "seasonal": -13737.3}
ABLATION_NAMES = ("GRPO (4 epochs, mb 256)", "GRPO (survey: episode groups)")


def variant_name(algo, workload):
    return algo.upper() if workload == "smooth" else f"{algo.upper()} ({workload})"


VARIANTS = {variant_name(a, w): (a, dict(CONFIGS[a]), w) for w in WORKLOADS for a in ALGOS}
VARIANTS[ABLATION_NAMES[0]] = ("grpo", dict(CONFIGS["grpo"], update_epochs=4, minibatch_size=256), "smooth")
VARIANTS[ABLATION_NAMES[1]] = ("grpo", dict(COMMON, group_mode="episode", advantage_mode="outcome"), "smooth")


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


def _trace(env, agent):
    """Greedy rollout, with the same reset seed as evaluate_agent()."""
    features = getattr(agent, "features", None)
    obs, _ = env.reset(seed=10000)
    state = features.reset(obs) if features is not None else obs
    demand, capacity, sla, actions = [], [], [], []
    total_reward = 0.0
    done = False
    while not done:
        action = agent.select_action(state, training=False)
        obs, reward, terminated, truncated, info = env.step(action)
        state = features.step(obs, action) if features is not None else obs
        demand.append(float(info["demand"]))
        capacity.append(int(info["capacity"]))
        sla.append(int(info["sla_violation"]))
        actions.append(int(action))
        total_reward += float(reward)
        done = terminated or truncated
    return dict(demand=demand, capacity=capacity, sla=sla, actions=actions,
                total_cost=float(info["total_cost"]), reward=total_reward)


def _collect_job(args):
    name, seed, episodes = args
    import torch
    import run_baselines as rb
    from train_ppo import build_env, train_ppo_agent

    torch.set_num_threads(1)
    logging.disable(logging.CRITICAL)
    algo, cfg, workload = VARIANTS[name]
    rb.USE_WANDB = False
    rb.WORKLOAD_TYPE = workload
    env = build_env(workload, TRAIN_TRACE_SEED)
    try:
        if algo == "ppo":
            train = train_ppo_agent
        elif algo == "grpo":
            from train_grpo import train_grpo_agent
            train = train_grpo_agent
        else:
            from train_a2c import train_a2c_agent
            train = train_a2c_agent
        start = time.perf_counter()
        r = train(env, n_episodes=episodes, seed=seed, save=False, **cfg)
        elapsed = time.perf_counter() - start
        # GRPO counts all group-member interactions; other trainers count episodes.
        steps = (r["eval_steps"] if algo == "grpo" else
                 [e * len(env.workload_data) for e in r["eval_episodes"]])
        tr = _trace(env, r["agent"])
        return dict(name=name, algo=algo, workload=workload, seed=seed,
                    curve_steps=[int(s) for s in steps],
                    curve_rewards=[float(x) for x in r["eval_rewards"]],
                    final_reward=tr["reward"], final_sla=sum(tr["sla"]), trace=tr,
                    total_steps=int(r["total_steps"]), total_updates=int(r["total_updates"]),
                    gradient_steps=int(r["total_updates"] if algo == "a2c" else r["total_gradient_steps"]),
                    training_seconds=elapsed)
    finally:
        env.close()


def _atomic_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def _cache_meta(episodes, seeds):
    return dict(schema=1, episodes=episodes, seeds=seeds, train_trace_seed=TRAIN_TRACE_SEED,
                variants={n: dict(algo=a, config=c, workload=w) for n, (a, c, w) in VARIANTS.items()})


def _load_cache(path, episodes, seeds):
    meta = _cache_meta(episodes, seeds)
    if not path.exists():
        return {"meta": meta, "runs": [], "baselines": {}}
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("meta") != meta:
        raise ValueError(f"Incompatible cache {path}. Rename it before collecting with changed settings.")
    keys = [(r["name"], r["seed"]) for r in data["runs"]]
    if len(keys) != len(set(keys)):
        raise ValueError(f"Duplicate runs in {path}")
    return data


def _missing(data, names, seeds):
    done = {(r["name"], r["seed"]) for r in data["runs"]}
    return [(n, s) for n in names for s in seeds if (n, s) not in done]


def collect(data, path, names, seeds, episodes, jobs):
    from train_ppo import build_env
    for w in WORKLOADS:
        if w not in data["baselines"]:
            env = build_env(w, TRAIN_TRACE_SEED)
            try:
                data["baselines"][w] = {"threshold": _trace(env, Threshold()),
                                        "guarded": _trace(env, GuardedThreshold())}
            finally:
                env.close()
    _atomic_json(path, data)
    tasks = [(n, s, episodes) for n, s in _missing(data, names, seeds)]
    if not tasks:
        print("All requested runs already cached; no retraining.")
        return data
    print(f"Collecting {len(tasks)} missing runs, {episodes} episode-equivalents each.", flush=True)
    with mp.Pool(min(jobs, len(tasks))) as pool:
        for i, r in enumerate(pool.imap_unordered(_collect_job, tasks), 1):
            data["runs"].append(r)
            _atomic_json(path, data)  # retain completed runs if interrupted
            print(f"[{i}/{len(tasks)}] {r['name']} seed={r['seed']}: "
                  f"{r['final_reward']:.0f} (cached)", flush=True)
    return data


def _style(plt):
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT_2,
                         "xtick.color": TEXT_2, "ytick.color": TEXT_2,
                         "axes.titlesize": 11, "axes.titlecolor": TEXT, "axes.titleweight": "bold",
                         "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight"})


def _save(plt, fig, out, name):
    fig.tight_layout()
    fig.savefig(out / name)
    plt.close(fig)


def _runs(data, name):
    return sorted((r for r in data["runs"] if r["name"] == name), key=lambda r: r["seed"])


def _filename(base, w, original_workload):
    return f"{base}{'' if w == original_workload else '_' + w}.png"


def plot_learning_curves(plt, data, out, w):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for a in ALGOS:
        runs = _runs(data, variant_name(a, w))
        # Align by actual interaction counts. Never extrapolate before the first
        # evaluation or after the last evaluation; use last observed score.
        start = max(r["curve_steps"][0] for r in runs)
        end = min(r["curve_steps"][-1] for r in runs)
        steps = np.array(sorted({s for r in runs for s in r["curve_steps"] if start <= s <= end}))
        if not len(steps):
            raise ValueError(f"No overlapping curve steps for {a} / {w}")
        curves, best = [], []
        for r in runs:
            scores = np.asarray(r["curve_rewards"])
            idx = np.searchsorted(r["curve_steps"], steps, side="right") - 1
            curves.append(scores[idx])
            best.append(np.maximum.accumulate(scores)[idx])
        for ax, c in zip(axes, (curves, best)):
            lo, hi = np.percentile(c, [25, 75], axis=0)
            ax.fill_between(steps / 1000, lo, hi, color=COLORS[a.upper()], alpha=.18, lw=0)
            ax.plot(steps / 1000, np.median(c, axis=0), color=COLORS[a.upper()], lw=2, label=a.upper())
    for ax in axes:
        for k, label, ls in [("threshold", "Threshold", "--"), ("guarded", "Guarded threshold", ":")]:
            ax.axhline(data["baselines"][w][k]["reward"], color=COLORS["Threshold"], ls=ls, label=label)
        ax.set_xlabel("Training environment steps (thousands)")
    axes[0].set_ylabel("Greedy evaluation reward")
    axes[0].set_title("Current policy", loc="left")
    axes[1].set_title("Best policy so far", loc="left")
    axes[1].legend(fontsize=8)
    fig.suptitle(f"Learning curves — {w} (median and IQR, {len(data['meta']['seeds'])} seeds; training trace)")
    _save(plt, fig, out, _filename("fig_learning_curves", w, "smooth"))


def plot_capacity_traces(plt, data, out, w, window=(0, 400)):
    rows = [("Guarded threshold", data["baselines"][w]["guarded"], "Threshold")]
    for a in ALGOS:
        r = next(r for r in _runs(data, variant_name(a, w)) if r["seed"] == 42)
        rows.append((a.upper(), r["trace"], a.upper()))
    fig, axes = plt.subplots(len(rows), 1, figsize=(9, 8), sharex=True, sharey=True)
    first, last = window
    for ax, (name, tr, key) in zip(axes, rows):
        demand = np.asarray(tr["demand"])[first:last]
        t = np.arange(first, first + len(demand))
        cap = np.asarray(tr["capacity"])[first:last] * 20.0  # original capacity_unit
        ax.plot(t, demand, color=TEXT_2, lw=1, label="Demand")
        ax.step(t, cap, where="post", color=COLORS[key], lw=1.8, label="Capacity")
        viol = np.flatnonzero(np.asarray(tr["sla"])[first:last])
        ax.scatter(t[viol], demand[viol], s=14, marker="x", color="#ec4647", zorder=3, label="SLA violation")
        ax.set_title(f"{name}: whole-trace cost {tr['total_cost']:,.0f} unit-steps, {sum(tr['sla'])} SLA violations", loc="left")
        ax.set_ylabel("Requests")
    axes[0].legend(ncol=3, fontsize=8)
    axes[-1].set_xlabel(f"Time step (first {last-first} shown)")
    fig.suptitle(f"Capacity vs. demand — {w} training trace (training seed 42)")
    _save(plt, fig, out, _filename("fig_capacity_traces", w, "seasonal"))


def plot_cost_sla(plt, data, out, w):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for a in ALGOS:
        runs = _runs(data, variant_name(a, w))
        ax.scatter([r["trace"]["total_cost"] for r in runs], [sum(r["trace"]["sla"]) for r in runs],
                   s=60, color=COLORS[a.upper()], edgecolor="white", lw=1, label=a.upper(), zorder=3)
    tr = data["baselines"][w]["guarded"]
    ax.scatter(tr["total_cost"], sum(tr["sla"]), s=90, marker="D", color=COLORS["Threshold"],
               edgecolor="white", label="Guarded threshold", zorder=3)
    ax.set_xlabel("Total provisioned capacity (unit-steps; lower is cheaper)")
    ax.set_ylabel("SLA violations")
    ax.set_title(f"Cost vs. SLA — {w} training trace (one point per seed)", loc="left")
    ax.legend(fontsize=8)
    _save(plt, fig, out, _filename("fig_cost_vs_sla", w, "seasonal"))


def plot_grpo_ablation(plt, data, out):
    order = [ABLATION_NAMES[1], ABLATION_NAMES[0], "GRPO", "PPO", "A2C"]
    labels = ["GRPO\nepisode groups", "GRPO\n4 epochs", "GRPO\ntuned", "PPO\ntuned", "A2C\ntuned"]
    vals = [[r["final_reward"] for r in _runs(data, n)] for n in order]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(order))
    ax.bar(x, [np.mean(v) for v in vals], color=[COLORS["GRPO"]]*3 + [COLORS["PPO"], COLORS["A2C"]], width=.6)
    for i, v in enumerate(vals):
        ax.scatter(i + np.linspace(-.15, .15, len(v)), v, s=14, color=TEXT, alpha=.6, zorder=3)
    ax.axhline(data["baselines"]["smooth"]["guarded"]["reward"], color=COLORS["Threshold"], ls=":", label="Guarded threshold")
    ax.set_xticks(x, labels)
    ax.set_ylabel("Greedy evaluation reward")
    ax.set_title("GRPO ablation and A2C/PPO references — smooth training trace")
    ax.legend(fontsize=8)
    _save(plt, fig, out, "fig_grpo_ablation.png")


def plot_ceilings(plt, data, out):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4))
    names = ["Threshold", "Guarded threshold", "PPO", "GRPO", "A2C", "Estimated state-only ceiling", "Oracle (reference)"]
    colors = [COLORS["Threshold"]]*2 + [COLORS[a.upper()] for a in ALGOS] + [TEXT_2]*2
    for ax, w in zip(axes, WORKLOADS):
        b = data["baselines"][w]
        vals = [b["threshold"]["reward"], b["guarded"]["reward"]]
        vals += [np.mean([r["final_reward"] for r in _runs(data, variant_name(a, w))]) for a in ALGOS]
        vals += [STATE_CEILING[w], ORACLE[w]]
        y = np.arange(len(names))[::-1]
        ax.scatter(vals, y, c=colors, s=58, edgecolor="white", zorder=3)
        for v, yi in zip(vals, y):
            ax.annotate(f"{v:,.0f}", (v, yi), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=8)
        span = max(max(vals)-min(vals), 1)
        ax.set_xlim(min(vals)-.15*span, max(vals)+.15*span)
        ax.set_ylim(-.7, len(names)-.2)
        ax.set_yticks(y, names if w == "smooth" else [""]*len(names))
        ax.set_title(w.capitalize())
        ax.grid(axis="y", visible=False)
    fig.suptitle("Training-trace reward vs. baselines and reference ceilings (higher is better)")
    _save(plt, fig, out, "fig_ceilings.png")


def plot_efficiency(plt, data, out):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, field, label in [(axes[0], "gradient_steps", "Gradient optimizer steps"),
                             (axes[1], "training_seconds", "Training wall time (seconds)")]:
        x = np.arange(len(WORKLOADS))
        for i, a in enumerate(ALGOS):
            v = [[r[field] for r in _runs(data, variant_name(a, w))] for w in WORKLOADS]
            ax.bar(x + (i-1)*.24, [np.mean(z) for z in v], .23,
                   yerr=[np.std(z) for z in v], capsize=2, color=COLORS[a.upper()], label=a.upper())
        ax.set_xticks(x, [w.capitalize() for w in WORKLOADS])
        ax.set_ylabel(label)
    axes[0].legend(fontsize=8)
    fig.suptitle("Training effort (mean ± seed SD; wall time affected by concurrent jobs)")
    _save(plt, fig, out, "fig_training_efficiency.png")


def _heldout_data(path):
    blob = json.loads(Path(path).read_text(encoding="utf-8"))
    meta, recs = blob["meta"], blob["records"]
    seeds, traces = set(meta["train_seeds"]), set(meta["test_trace_seeds"])
    if not seeds or not traces or len(seeds) != len(meta["train_seeds"]) or len(traces) != len(meta["test_trace_seeds"]):
        raise ValueError("Empty or duplicate seeds in held-out metadata")
    threshold = [r for r in recs if r["algo"] == "threshold"]
    if len(threshold) != 1:
        raise ValueError("Expected exactly one threshold baseline")
    workloads = list(threshold[0]["test"])
    guarded = [r for r in recs if r["algo"] == "threshold_guarded"]
    if len(guarded) > 1:
        raise ValueError("Duplicate guarded threshold baseline")
    algos = [a for a in ALGOS if any(r["algo"] == a for r in recs)]
    train_workloads = [w for w in WORKLOADS if any(r["algo"] in algos and r["train_workload"] == w for r in recs)]
    if not algos or not train_workloads or not workloads:
        raise ValueError("No RL evaluation records or workloads")
    groups = {}
    for a in algos:
        for w in train_workloads:
            rs = [r for r in recs if r["algo"] == a and r["train_workload"] == w]
            if len(rs) != len(seeds) or {r["train_seed"] for r in rs} != seeds:
                raise ValueError(f"Incomplete or duplicate held-out training seeds: {a}/{w}")
            groups[a, w] = rs
    for r in threshold + guarded + [r for rs in groups.values() for r in rs]:
        for w in workloads:
            tests = r["test"][w]
            if len(tests) != len(traces) or {t["trace_seed"] for t in tests} != traces:
                raise ValueError(f"Mismatched test traces: {r['algo']}/{w}")
    return meta, workloads, train_workloads, algos, groups, threshold[0], guarded[0] if guarded else None


def _stat(rs, w, metric):
    v = [np.mean([t[metric] for t in r["test"][w]]) for r in rs]
    return float(np.mean(v)), float(np.std(v))


def plot_heldout(plt, path, out):
    meta, test_ws, train_ws, algos, groups, thr, grd = _heldout_data(path)
    same = [w for w in test_ws if w in train_ws]
    for metric, fname, ylabel in [("reward", "fig_heldout.png", "Mean reward (higher is better)"),
                                 ("sla", "fig_heldout_sla.png", "SLA violations (lower is better)")]:
        if same:
            fig, axes = plt.subplots(1, len(same), figsize=(4.1*len(same), 3.8), squeeze=False)
            for ax, w in zip(axes[0], same):
                vals = [_stat(groups[a,w], w, metric) for a in algos]
                base = _stat([thr], w, metric)[0]
                guard = _stat([grd], w, metric)[0] if grd else None
                y = np.arange(len(algos))[::-1]
                for a, yi, (m, sd) in zip(algos, y, vals):
                    ax.errorbar(m, yi, xerr=sd, fmt="o", ms=7, color=COLORS[a.upper()], capsize=3)
                    ax.annotate(f"{m:,.1f}", (m, yi), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8)
                ax.axvline(base, color=COLORS["Threshold"], ls="--", label=f"Threshold ({base:,.1f})")
                if guard is not None:
                    ax.axvline(guard, color=TEXT, ls=":", label=f"Guarded ({guard:,.1f})")
                bounds = [m-sd for m,sd in vals] + [m+sd for m,sd in vals] + [base] + ([] if guard is None else [guard])
                pad = .15*max(max(bounds)-min(bounds), 1)
                ax.set_xlim(min(bounds)-pad, max(bounds)+pad)  # include all algorithms, including A2C
                ax.set_yticks(y, [a.upper() for a in algos])
                ax.set_ylim(-.6, len(algos)-.3)
                ax.set_title(w.capitalize())
                ax.set_xlabel(ylabel)
                ax.grid(axis="y", visible=False)
                ax.legend(fontsize=7, loc="lower right")
            fig.suptitle(f"Held-out {metric}: {meta['episodes']} episode-equivalents; {len(meta['train_seeds'])} seeds, "
                         f"{len(meta['test_trace_seeds'])} traces (mean ± seed SD)")
            _save(plt, fig, out, fname)
    # Same and cross-workload mean rewards, shared color scale across algorithms.
    mats = [np.array([[_stat(groups[a,w], t, "reward")[0] for t in test_ws] for w in train_ws]) for a in algos]
    vmin, vmax = min(m.min() for m in mats), max(m.max() for m in mats)
    fig, axes = plt.subplots(1, len(algos), figsize=(4.2*len(algos), 4), squeeze=False, layout="constrained")
    for ax, a, mat in zip(axes[0], algos, mats):
        im = ax.imshow(mat, cmap="RdYlGn", vmin=vmin, vmax=vmax, aspect="auto")
        for i in range(len(train_ws)):
            for j in range(len(test_ws)):
                ax.text(j, i, f"{mat[i,j]:,.0f}", ha="center", va="center", fontsize=9, color="black",
                        bbox=dict(facecolor="white", alpha=.8, edgecolor="none", pad=1))
        ax.set_xticks(range(len(test_ws)), test_ws, rotation=25)
        ax.set_yticks(range(len(train_ws)), train_ws)
        ax.set_xlabel("Test workload")
        ax.set_ylabel("Training workload")
        ax.set_title(a.upper())
        ax.grid(False)
    fig.colorbar(im, ax=list(axes[0]), shrink=.75, label="Mean held-out reward")
    fig.suptitle(f"Workload transfer — {meta['episodes']} episode-equivalents")
    fig.savefig(out / "fig_heldout_transfer.png")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--collect", action="store_true", help="Train missing runs and cache them")
    p.add_argument("--episodes", type=int, default=1000)
    p.add_argument("--train-seeds", type=int, default=10)
    p.add_argument("--jobs", type=int, default=2)
    p.add_argument("--skip-ablation", action="store_true", help="Skip the two additional GRPO variants")
    p.add_argument("--heldout", type=Path, help="JSON from evaluate_heldout.py")
    p.add_argument("--heldout-only", action="store_true", help="Plot held-out JSON without training or figure cache")
    args = p.parse_args()
    if args.episodes < 1 or not 1 <= args.train_seeds <= 42 or args.jobs < 1:
        p.error("episodes/jobs must be positive and train-seeds must be 1..42")
    if args.heldout_only and (not args.heldout or args.collect):
        p.error("--heldout-only requires --heldout and cannot be combined with --collect")
    if args.heldout and not args.heldout.is_file():
        p.error(f"Held-out JSON not found: {args.heldout}")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _style(plt)
    if args.heldout_only:
        meta = json.loads(args.heldout.read_text(encoding="utf-8"))["meta"]
        out = PLOTS / f"{meta['episodes']}ep_{len(meta['train_seeds'])}seeds" / "heldout" / args.heldout.stem
        out.mkdir(parents=True, exist_ok=True)
        plot_heldout(plt, args.heldout, out)
        print(f"Held-out figures written to {out}")
        return
    seeds = [42] + list(range(args.train_seeds - 1))
    if args.heldout:
        meta, *_ = _heldout_data(args.heldout)
        if meta["episodes"] != args.episodes or set(meta["train_seeds"]) != set(seeds):
            p.error("Held-out budget/seeds differ from collected figures. Use --heldout-only separately.")
        if meta.get("train_trace_seed") != TRAIN_TRACE_SEED:
            p.error("Held-out training trace differs from collected figures. Use --heldout-only separately.")
    names = [n for n in VARIANTS if not (args.skip_ablation and n in ABLATION_NAMES)]
    if args.episodes < 8 and not args.skip_ablation:
        p.error("Episode-group GRPO requires at least 8 episode-equivalents; use --skip-ablation")
    if args.episodes < 5:
        p.error("Use at least 5 episodes for the common checkpoint evaluation interval")
    tag = f"{args.episodes}ep_{args.train_seeds}seeds"
    cache = RESULTS / f"figures_data_{tag}.json"
    out = PLOTS / tag
    data = _load_cache(cache, args.episodes, seeds)
    if args.collect:
        data = collect(data, cache, names, seeds, args.episodes, args.jobs)
    elif _missing(data, names, seeds) or any(w not in data["baselines"] for w in WORKLOADS):
        p.error(f"Incomplete/missing cache {cache}. Use --collect to train missing runs, or --heldout-only to plot evaluation JSON.")
    out.mkdir(parents=True, exist_ok=True)
    for w in WORKLOADS:
        plot_learning_curves(plt, data, out, w)
        plot_capacity_traces(plt, data, out, w)
        plot_cost_sla(plt, data, out, w)
    if not args.skip_ablation:
        plot_grpo_ablation(plt, data, out)
    plot_ceilings(plt, data, out)
    plot_efficiency(plt, data, out)
    if args.heldout:
        heldout_dir = out / "heldout" / args.heldout.stem
        heldout_dir.mkdir(parents=True, exist_ok=True)
        plot_heldout(plt, args.heldout, heldout_dir)
    print(f"Figures written to {out}")


if __name__ == "__main__":
    mp.freeze_support()
    main()
