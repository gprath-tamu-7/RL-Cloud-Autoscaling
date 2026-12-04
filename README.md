# Reinforcement Learning for Adaptive Cloud Resource Autoscaling

![Python 3.12](https://img.shields.io/badge/Python-3.12-black?logo=python&logoColor=blue)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)

CSCE 642 (Deep Reinforcement Learning) course project by **Gagan Kumar Chowdary Prathapaneni** and **Siva Sai Deepank Manoj**.

This repository extends the open-source
[Cloud Autoscaling using Reinforcement Learning](https://github.com/rah-ds/Cloud-Autoscaling-using-RL)
project (Balasubramanyam, Healy and McGregor). We keep its simulator, workload generator and reward
function unchanged, and add three policy-optimization controllers and a held-out evaluation:

- **A2C**: synchronous Advantage Actor–Critic with GAE.
- **PPO**: clipped-objective PPO with GAE and several minibatch passes per rollout.
- **GRPO-inspired controller**: critic-free. It branches groups of 8 rollout segments from the same
  simulator state and normalizes each member's reward-to-go across the group.
- **Guarded Threshold baseline**: the upstream threshold rule, except that it never requests a scale
  action at a capacity limit. The simulator charges −2 even for those no-op requests.
- **Held-out evaluation**: train on one trace per workload type, then test on 20 unseen traces of every
  workload type, with 10 training seeds per configuration.

## Main results

The table shows mean held-out reward after 1,000 episode-equivalents of training: 10 training seeds,
each tested on 20 unseen traces (seeds 3000–3019) of its own workload type. "vs Guarded" is the
difference from the Guarded Threshold baseline. Higher reward is better.

| Workload | Guarded Threshold | A2C | PPO | GRPO |
|---|---|---|---|---|
| Smooth | 6,246 | 6,246 (−0) | 6,245 (−1) | 5,588 (−658) |
| Bursty | −12,617 | **−12,477 (+140)** | −12,659 (−42) | −12,562 (+55) |
| Seasonal | −17,240 | **−15,253 (+1,986)** | −15,517 (+1,722) | −15,500 (+1,739) |

On seasonal demand, all three agents also average 28–36 fewer SLA violations per trace than the
baseline. The full numbers are in [`artifacts/results/final_heldout_1000ep.json`](artifacts/results/final_heldout_1000ep.json),
and the figures are in [`artifacts/plots/1000ep_10seeds/`](artifacts/plots/1000ep_10seeds/).

## Setup

You need Python 3.12 and [uv](https://github.com/astral-sh/uv).

```bash
git clone https://github.com/gprath-tamu-7/RL-Cloud-Autoscaling.git
cd RL-Cloud-Autoscaling
uv sync                                  # creates .venv with the locked dependencies
uv run python -m pytest -q               # 140 tests, about 20 s
```

Every command below is run from the repository root. You can also activate the environment with
`source .venv/bin/activate` and drop the `uv run` prefix.

## Folder structure

Files marked ★ were added or extended for this project. Everything else comes from the upstream repository.

```text
RL-Cloud-Autoscaling/
├── src/
│   ├── agent/
│   │   ├── cloud_autoscaling_env.py   # Gymnasium simulator (state, actions, reward) – unchanged
│   │   ├── a2c_agent.py             ★ # A2C actor–critic with GAE
│   │   ├── ppo_agent.py             ★ # PPO agent, one-hot state encoding, observation history
│   │   ├── grpo_agent.py            ★ # GRPO-inspired agent and group-relative advantages
│   │   ├── networks.py                # Shared policy / actor–critic networks
│   │   ├── rollout_buffer.py          # On-policy buffer with GAE
│   │   ├── q_learning_agent.py, sarsa_agent.py, deep_rl_agents.py, reinforce_agent.py
│   │   └── baseline_policies.py       # Random and Threshold policies
│   └── env_configs.py                 # Smooth / bursty / seasonal workload transformations
├── scripts/
│   ├── run_baselines.py               # Upstream entry point: workload generation, model save/load
│   ├── train_a2c.py                 ★ # Train tuned A2C on one workload
│   ├── train_ppo.py                 ★ # Train PPO on one workload (also: build_env, evaluate_agent)
│   ├── train_grpo.py                ★ # Train the GRPO-inspired controller on one workload
│   ├── evaluate_heldout.py          ★ # Multi-seed training + held-out evaluation (main experiment)
│   ├── plot_graphs.py               ★ # Report figures (learning curves, traces, held-out, transfer)
│   ├── plot_saved_models.py         ★ # Report figures from the saved seed-42 models, no retraining
│   └── plot_ppo_grpo.py             ★ # Earlier PPO/GRPO figures (100-episode budget)
├── tests/
│   ├── test_ppo_agent.py, test_train_ppo.py, test_grpo_agent.py, test_policy_agents.py  ★
│   └── ...                            # Upstream tests
├── artifacts/
│   ├── results/                     ★ # JSON results (see "Result files" below)
│   ├── models/                      ★ # Saved agents (pickles, loaded with run_baselines.load_model)
│   └── plots/
│       ├── 1000ep_10seeds/          ★ # Final report figures (10 seeds) + heldout/ subfolder
│       └── 1000ep_saved_models/     ★ # Same figures from the saved seed-42 models
├── configs/, docs/, notebooks/        # Upstream configs, docs and EDA notebooks
├── pyproject.toml, uv.lock            # Dependencies
└── makefile                           # Upstream make targets (setup, test, lint, ...)
```

## Reproducing the results

Runtimes are for a 10-core Apple-silicon laptop that is **plugged in**. On battery with Low Power
Mode enabled, everything runs about 3× slower.

### 1. Train one agent

Each command trains one agent for 1,000 episode-equivalents (1,000,000 environment steps) on the
seed-42 training trace of the chosen workload. It saves the model to `artifacts/models/` and a
result JSON to `artifacts/results/`. Use `--workload smooth|bursty|seasonal`.

```bash
# PPO (~20–30 min)
uv run python scripts/train_ppo.py --episodes 1000 --workload bursty --seed 42 \
    --one-hot-states --reward-scale 0.02 --ppo-epochs 10 --gamma 0.95 \
    --anneal-lr --eval-every 5 --keep-best

# GRPO-inspired controller (~15 min)
uv run python scripts/train_grpo.py --episodes 1000 --workload bursty --seed 42 \
    --group-mode segment --segment-length 50 --advantage-mode process \
    --one-hot-states --anneal-lr --eval-every 5 --keep-best

# A2C (~15 min; the tuned settings are the script defaults)
uv run python scripts/train_a2c.py --episodes 1000 --workload bursty --seed 42
```

Add `--no-save` to skip writing the model file. `run_baselines.py --algo a2c` runs the
**original, untuned** A2C configuration. Use `train_a2c.py` for the tuned agent reported here.

### 2. Main experiment: held-out evaluation at 1,000 episodes (~2.5 h)

This trains A2C, PPO and GRPO on every workload with 10 seeds (42, 0–8). It then tests each policy
on 20 unseen traces (seeds 3000–3019) of every workload type, together with Threshold and Guarded Threshold.

```bash
uv run python scripts/evaluate_heldout.py --algos a2c ppo grpo \
    --train-workloads smooth bursty seasonal --test-workloads smooth bursty seasonal \
    --train-seeds 10 --test-traces 20 --test-seed-start 3000 --episodes 1000 \
    --jobs 10 --out artifacts/results/final_heldout_1000ep.json
```

It prints a summary table when it finishes. `--jobs` only changes speed: each run is seeded and
single-threaded, so the results are identical for any job count.

### 3. Training-budget comparison (10 / 100 / 1,000 episodes)

The same protocol, run for PPO and GRPO on test traces 1000–1019 (the script's default):

```bash
uv run python scripts/evaluate_heldout.py --algos ppo grpo --episodes 10   --jobs 10 --out artifacts/results/heldout_10ep.json    # ~3 min
uv run python scripts/evaluate_heldout.py --algos ppo grpo --episodes 100  --jobs 10 --out artifacts/results/heldout_100ep.json   # ~25 min
uv run python scripts/evaluate_heldout.py --algos ppo grpo --episodes 1000 --jobs 10 --out artifacts/results/heldout_1000ep.json  # ~2 h
```

The 100-episode A2C/PPO comparison on traces 3000–3019 that the report uses is
`artifacts/results/final_a2c_ppo_comparison.json`. To regenerate it, run the step 2 command with
`--algos a2c ppo --episodes 100`.

### 4. Figures

```bash
# Held-out reward, SLA and workload-transfer figures from the main experiment (seconds)
uv run python scripts/plot_graphs.py --heldout-only \
    --heldout artifacts/results/final_heldout_1000ep.json

# All report figures from the cached 10-seed runs (seconds; uses figures_data_1000ep_10seeds.json)
uv run python scripts/plot_graphs.py --episodes 1000 \
    --heldout artifacts/results/final_heldout_1000ep.json

# Retrain the 110 runs behind those figures (~3.5 h). --collect only trains runs missing from the
# cache, so rename artifacts/results/figures_data_1000ep_10seeds.json first to start from scratch.
uv run python scripts/plot_graphs.py --collect --episodes 1000 --jobs 10 \
    --heldout artifacts/results/final_heldout_1000ep.json

# Learning curves, capacity traces, cost vs. SLA and ceilings from the saved models (~1 min)
uv run python scripts/plot_saved_models.py
```

### 5. Evaluate a saved model

```bash
uv run python - <<'EOF'
import sys; sys.path[:0] = ["src", "scripts"]
import run_baselines as rb
from train_ppo import build_env, evaluate_agent

agent, _ = rb.load_model(rb.MODELS_DIR / "grpo_bursty_1000ep_20261201.pkl")
reward, sla = evaluate_agent(build_env("bursty", 42), agent, n_episodes=1)
print(f"reward={reward:.1f}  SLA violations={sla:.0f}")   # reward=-12105.4  SLA violations=284
EOF
```

Saved 1,000-episode models (seed 42). Smooth models have no workload in the file name:

| Algorithm | Smooth | Bursty | Seasonal |
|---|---|---|---|
| PPO | `ppo_1000ep_20261201.pkl` | `ppo_bursty_1000ep_20261201.pkl` | `ppo_seasonal_1000ep_20261201.pkl` |
| GRPO | `grpo_1000ep_20261201.pkl` | `grpo_bursty_1000ep_20261201.pkl` | `grpo_seasonal_1000ep_20261201.pkl` |
| A2C | `a2c_tuned_1000ep_20261201.pkl` | `a2c_tuned_bursty_1000ep_20261201.pkl` | `a2c_tuned_seasonal_1000ep_20261201.pkl` |

## Result files

| File | Contents |
|---|---|
| `final_heldout_1000ep.json` | **Main experiment**: A2C, PPO, GRPO at 1,000 episodes; 10 seeds; test traces 3000–3019 |
| `final_a2c_ppo_comparison.json` | A2C and PPO at 100 episodes on the same test traces |
| `heldout_10ep.json`, `heldout_20261129.json`, `heldout_1000ep.json` | PPO and GRPO at 10 / 100 / 1,000 episodes on test traces 1000–1019 (the 100-episode file also has the original untuned A2C) |
| `figures_data_1000ep_10seeds.json` | Cache of the 110 training runs behind the 10-seed figures |
| `ppo_*`, `grpo_*`, `a2c_*` `_<N>ep_<date>.json` | Single training runs: configuration, learning curve, final evaluation |
| `results_*.json` | Upstream baseline runs |

## Reproducibility notes

- **Seeds.** Training seeds are 42 and 0–8. The training trace is generated with seed 42, and the test traces with seeds 3000–3019 (main experiment) or 1000–1019 (budget comparison).
- **Same machine, same numbers.** Re-running a command on the same machine gives identical results.
  On a different machine, PyTorch numerics can change individual seeds over 1,000 episodes, while the
  means stay close. For example, the saved A2C bursty and seasonal models were trained on a different
  machine from `final_heldout_1000ep.json`.
- **Checkpoint selection.** Every agent is evaluated greedily on its training trace every 5 episode-equivalents, and the best checkpoint is kept. The test traces are never used for training or selection.
- **Workload randomness.** The bursty and seasonal transformations in `src/env_configs.py` use fixed
  random seeds. Test traces therefore differ in the base trace but share burst timing and seasonal noise.
- **Reward.** The simulator charges −2 for every scale request, including no-op requests at the
  capacity limits. Guarded Threshold avoids these requests, which makes it the fairer rule-based baseline.

## Acknowledgements

Simulator, workload generator and original baselines (Random, Threshold, Q-learning, SARSA, DQN
variants, REINFORCE) are from [rah-ds/Cloud-Autoscaling-using-RL](https://github.com/rah-ds/Cloud-Autoscaling-using-RL)
by Srivatsa Balasubramanyam, Ryan Healy and Bruce McGregor. See [LICENSE](LICENSE).
