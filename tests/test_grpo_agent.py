"""Tests for the GRPO-inspired agent and its training script."""

import pickle
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from agent.cloud_autoscaling_env import CloudAutoscalingEnv  # noqa: E402
from agent.grpo_agent import GRPOAgent, group_relative_advantages  # noqa: E402
from train_grpo import train_grpo_agent  # noqa: E402
from train_ppo import evaluate_agent  # noqa: E402


def _group(agent, group_size=4, length=20, seed=0):
    """Synthetic group: same states for every member, rewards favour action 2."""
    rng = np.random.default_rng(seed)
    states = [rng.integers(0, [3, 5, 3]).astype(np.float32) for _ in range(length)]
    group = []
    for _ in range(group_size):
        traj = {"states": [], "actions": [], "log_probs": [], "rewards": []}
        for s in states:
            a, lp = agent.sample_action(s)
            traj["states"].append(s)
            traj["actions"].append(a)
            traj["log_probs"].append(lp)
            traj["rewards"].append(1.0 if a == 2 else 0.0)
        group.append(traj)
    return group


# --- group-relative advantages -------------------------------------------

def test_outcome_advantages_are_normalized_returns():
    adv = group_relative_advantages([[1, 1], [0, 0], [2, 0]], mode="outcome")
    returns = np.array([2.0, 0.0, 2.0])
    expected = (returns - returns.mean()) / returns.std()
    for a, e in zip(adv, expected):
        np.testing.assert_allclose(a, e, rtol=1e-5)
        assert len(set(a.tolist())) == 1  # same advantage for every step


def test_outcome_advantages_zero_mean_unit_std():
    rng = np.random.default_rng(0)
    adv = group_relative_advantages(rng.normal(size=(8, 30)), mode="outcome")
    first = np.array([a[0] for a in adv])
    assert abs(first.mean()) < 1e-6
    assert first.std() == pytest.approx(1.0, rel=1e-4)


def test_process_advantages_normalize_per_step():
    rewards = [[1.0, 0.0], [0.0, 0.0], [0.0, 3.0]]
    adv = group_relative_advantages(rewards, mode="process")
    # Step 1 reward-to-go is the last reward alone: [0, 0, 3]
    rtg1 = np.array([0.0, 0.0, 3.0])
    np.testing.assert_allclose(
        [a[1] for a in adv], (rtg1 - rtg1.mean()) / rtg1.std(), rtol=1e-5
    )
    # Step 0 reward-to-go is the full return: [1, 0, 3]
    rtg0 = np.array([1.0, 0.0, 3.0])
    np.testing.assert_allclose(
        [a[0] for a in adv], (rtg0 - rtg0.mean()) / rtg0.std(), rtol=1e-5
    )


def test_process_advantages_handle_ragged_groups():
    adv = group_relative_advantages([[1, 1, 1], [0], [1, 0]], mode="process")
    assert [len(a) for a in adv] == [3, 1, 2]
    assert adv[0][2] == 0.0  # only one member reached step 2


def test_identical_returns_give_zero_advantage():
    adv = group_relative_advantages([[1, 2], [1, 2], [1, 2]], mode="outcome")
    for a in adv:
        np.testing.assert_allclose(a, 0.0, atol=1e-6)


def test_discounting():
    adv_undiscounted = group_relative_advantages([[0, 10], [10, 0]], gamma=1.0)
    adv_discounted = group_relative_advantages([[0, 10], [10, 0]], gamma=0.5)
    assert adv_undiscounted[0][0] == pytest.approx(0.0, abs=1e-6)
    assert adv_discounted[0][0] < 0 < adv_discounted[1][0]


def test_invalid_advantage_inputs():
    with pytest.raises(ValueError):
        group_relative_advantages([[1.0]], mode="outcome")
    with pytest.raises(ValueError):
        group_relative_advantages([[1.0], []], mode="outcome")
    with pytest.raises(ValueError):
        group_relative_advantages([[1.0], [2.0]], mode="bad")


# --- agent -----------------------------------------------------------------

def test_agent_has_no_critic():
    agent = GRPOAgent(seed=0)
    assert not hasattr(agent, "model")
    assert all("critic" not in n for n, _ in agent.policy.named_parameters())


def test_agent_actions_and_log_probs():
    agent = GRPOAgent(one_hot_dims=[3, 5, 3], seed=0)
    assert agent.network_input_dim == 11
    a, lp = agent.sample_action(np.array([1, 2, 1]))
    assert a in (0, 1, 2) and lp <= 0.0
    assert agent.select_action(np.array([1, 2, 1]), training=False) in (0, 1, 2)


def test_update_learns_preferred_action():
    agent = GRPOAgent(one_hot_dims=[3, 5, 3], learning_rate=3e-3, seed=0)
    state = torch.as_tensor([[1.0, 2.0, 1.0]])
    before = agent._distribution(agent._preprocess(state)).probs[0, 2].item()
    for i in range(15):
        metrics = agent.update(_group(agent, seed=i))
        assert all(np.isfinite(v) for v in metrics.values())
    after = agent._distribution(agent._preprocess(state)).probs[0, 2].item()
    assert after > before + 0.2


def test_update_kl_penalty_reported():
    agent = GRPOAgent(kl_coef=0.1, seed=0)
    metrics = agent.update(_group(agent))
    assert agent.reference_policy is not None
    assert metrics["kl_ref"] >= 0.0


def test_first_epoch_ratio_is_one():
    agent = GRPOAgent(update_epochs=1, minibatch_size=10_000, seed=0)
    metrics = agent.update(_group(agent))
    assert metrics["approx_kl"] == pytest.approx(0.0, abs=1e-6)
    assert metrics["clip_fraction"] == 0.0


def test_update_validates_group():
    agent = GRPOAgent(seed=0)
    group = _group(agent)
    with pytest.raises(ValueError):
        agent.update(group[:1])
    group[0]["actions"] = group[0]["actions"][:-1]
    with pytest.raises(ValueError):
        agent.update(group)


def test_invalid_hyperparameters():
    for kwargs in (
        {"group_size": 1}, {"clip_epsilon": 0}, {"kl_coef": -1},
        {"advantage_mode": "bad"}, {"anneal_lr": True},
        {"one_hot_dims": [3, 5, 3], "state_scale": [2, 4, 2]},
        {"one_hot_dims": [3, 5]},
    ):
        with pytest.raises(ValueError):
            GRPOAgent(**kwargs)


def test_seed_reproducibility():
    a, b = GRPOAgent(seed=7), GRPOAgent(seed=7)
    for pa, pb in zip(a.policy.parameters(), b.policy.parameters()):
        assert torch.equal(pa, pb)


# --- training script -----------------------------------------------------------

def _env(length=40):
    return CloudAutoscalingEnv(
        workload_data=np.linspace(20, 90, length).astype(np.float32), seed=0
    )


@pytest.mark.parametrize("mode", ["episode", "segment"])
def test_training_respects_step_budget(mode):
    env = _env(40)
    result = train_grpo_agent(
        env, n_episodes=10, group_mode=mode, group_size=4, segment_length=10,
        one_hot_states=True, seed=0, save=False,
    )
    assert result["total_steps"] <= 10 * 40
    expected_updates = 2 if mode == "episode" else 10
    assert result["total_updates"] == expected_updates


def test_training_rejects_unaffordable_group():
    with pytest.raises(ValueError):
        train_grpo_agent(_env(40), n_episodes=2, group_size=4, save=False)


def test_training_keep_best_and_pickle():
    env = _env(40)
    result = train_grpo_agent(
        env, n_episodes=8, group_mode="segment", group_size=4,
        segment_length=10, advantage_mode="process", one_hot_states=True,
        anneal_lr=True, eval_every=1, keep_best=True, seed=0, save=False,
    )
    agent = result["agent"]
    reward, _ = evaluate_agent(env, agent, n_episodes=1)
    assert reward == pytest.approx(result["best_eval_reward"])
    restored = pickle.loads(pickle.dumps(agent))
    assert evaluate_agent(env, restored, 1) == evaluate_agent(env, agent, 1)


@pytest.mark.parametrize("mode", ["episode", "segment"])
def test_training_with_observation_history(mode):
    env = _env(40)
    result = train_grpo_agent(
        env, n_episodes=8, group_mode=mode, group_size=4, segment_length=10,
        advantage_mode="process", one_hot_states=True, history_len=3,
        include_prev_action=True, eval_every=2, keep_best=True, seed=0,
        save=False,
    )
    agent = result["agent"]
    assert agent.network_input_dim == 3 * (3 + 5 + 3) + 3
    reward, _ = evaluate_agent(env, agent, n_episodes=1)
    assert reward == pytest.approx(result["best_eval_reward"])
    restored = pickle.loads(pickle.dumps(agent))
    assert evaluate_agent(env, restored, 1) == evaluate_agent(env, agent, 1)
