"""Tests for the PPO training script helpers."""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from agent.cloud_autoscaling_env import CloudAutoscalingEnv  # noqa: E402
from train_ppo import ObservationHistory, evaluate_agent, train_ppo_agent  # noqa: E402


def test_history_default_is_raw_observation():
    hist = ObservationHistory([3, 5, 3])
    assert hist.dims == [3, 5, 3]
    np.testing.assert_array_equal(hist.reset([2, 4, 1]), [2, 4, 1])
    np.testing.assert_array_equal(hist.step([0, 1, 2], action=2), [0, 1, 2])


def test_history_window_and_prev_action():
    hist = ObservationHistory([3, 5, 3], history_len=2, include_prev_action=True)
    assert hist.dims == [3, 5, 3, 3, 5, 3, 3]
    np.testing.assert_allclose(hist.scale, [2, 4, 2, 2, 4, 2, 2])

    # Reset pads with the first observation; previous action starts as hold.
    np.testing.assert_array_equal(hist.reset([1, 2, 1]), [1, 2, 1, 1, 2, 1, 1])
    # Oldest frame first, newest last, then the action just taken.
    np.testing.assert_array_equal(
        hist.step([2, 3, 1], action=2), [1, 2, 1, 2, 3, 1, 2]
    )
    np.testing.assert_array_equal(
        hist.step([1, 3, 0], action=0), [2, 3, 1, 1, 3, 0, 0]
    )


def test_history_invalid_length():
    with pytest.raises(ValueError):
        ObservationHistory([3, 5, 3], history_len=0)


def test_train_with_history_and_keep_best():
    env = CloudAutoscalingEnv(
        workload_data=np.linspace(20, 90, 60).astype(np.float32), seed=0
    )
    result = train_ppo_agent(
        env, n_episodes=3, rollout_steps=32, one_hot_states=True,
        history_len=3, include_prev_action=True, reward_scale=0.02,
        anneal_lr=True, eval_every=1, keep_best=True, seed=0, save=False,
    )
    agent = result["agent"]
    assert agent.network_input_dim == 3 * (3 + 5 + 3) + 3
    assert result["best_episode"] in (1, 2, 3)
    # The restored policy reproduces its recorded greedy score.
    reward, _ = evaluate_agent(env, agent, n_episodes=1)
    assert reward == pytest.approx(result["best_eval_reward"])


def test_trained_agent_pickles_and_reloads():
    """Saved agents must load outside train_ppo.py (e.g. from run_baselines)."""
    import pickle

    env = CloudAutoscalingEnv(
        workload_data=np.linspace(20, 90, 40).astype(np.float32), seed=0
    )
    agent = train_ppo_agent(
        env, n_episodes=1, rollout_steps=16, one_hot_states=True,
        history_len=2, include_prev_action=True, seed=0, save=False,
    )["agent"]
    assert type(agent.features).__module__ == "agent.ppo_agent"

    restored = pickle.loads(pickle.dumps(agent))
    assert evaluate_agent(env, restored, n_episodes=1) == evaluate_agent(
        env, agent, n_episodes=1
    )
