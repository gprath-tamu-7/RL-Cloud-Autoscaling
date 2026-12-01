"""Tests for the custom PPO agent."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "src")
)

from agent.cloud_autoscaling_env import CloudAutoscalingEnv
from agent.ppo_agent import PPOAgent
from agent.rollout_buffer import RolloutBuffer


def _fill_buffer(agent, n_steps=128):
    """Collect a synthetic on-policy rollout."""
    buffer = RolloutBuffer(gamma=agent.gamma, gae_lambda=agent.gae_lambda)

    for step in range(n_steps):
        state = np.array([step % 3, step % 5, step % 3], dtype=np.float32)
        next_state = np.array(
            [(step + 1) % 3, (step + 1) % 5, (step + 1) % 3],
            dtype=np.float32,
        )
        action, log_prob, value = agent.sample_action(state)
        terminated = step == n_steps - 1
        next_value = 0.0 if terminated else agent.get_value(next_state)

        buffer.add(
            state=state,
            action=action,
            reward=float(action == 1) - 0.1 * step % 3,
            value=value,
            next_value=next_value,
            log_prob=log_prob,
            terminated=terminated,
            truncated=False,
        )

    return buffer


def test_ppo_default_hyperparameters():
    """Verify defaults match the agreed initial configuration."""
    agent = PPOAgent()

    assert agent.state_dim == 3
    assert agent.action_dim == 3
    assert agent.hidden_dim == 128
    assert agent.learning_rate == 3e-4
    assert agent.gamma == 0.99
    assert agent.gae_lambda == 0.95
    assert agent.rollout_steps == 128
    assert agent.minibatch_size == 64
    assert agent.ppo_epochs == 4
    assert agent.clip_epsilon == 0.2
    assert agent.entropy_coef == 0.01
    assert agent.value_coef == 0.5
    assert agent.max_grad_norm == 0.5
    assert agent.seed == 42
    assert isinstance(agent.optimizer, torch.optim.Adam)
    assert agent.update_count == 0


def test_ppo_hyperparameters_configurable():
    """Verify every hyperparameter can be overridden."""
    agent = PPOAgent(
        state_dim=4, action_dim=2, hidden_dim=32, learning_rate=1e-3,
        gamma=0.9, gae_lambda=0.8, rollout_steps=64, minibatch_size=16,
        ppo_epochs=2, clip_epsilon=0.1, entropy_coef=0.0, value_coef=1.0,
        max_grad_norm=1.0, seed=7,
    )

    assert agent.optimizer.param_groups[0]["lr"] == 1e-3
    assert agent.minibatch_size == 16
    assert agent.ppo_epochs == 2
    assert agent.clip_epsilon == 0.1
    assert agent.select_action(np.zeros(4)) in (0, 1)


def test_ppo_invalid_hyperparameters():
    with pytest.raises(ValueError):
        PPOAgent(minibatch_size=0)
    with pytest.raises(ValueError):
        PPOAgent(clip_epsilon=0.0)


def test_ppo_seed_reproducibility():
    """Same seed gives identical initial weights."""
    a, b = PPOAgent(seed=42), PPOAgent(seed=42)

    for pa, pb in zip(a.model.parameters(), b.model.parameters()):
        assert torch.equal(pa, pb)


def test_ppo_action_selection():
    """Training actions are valid; evaluation is greedy."""
    agent = PPOAgent()
    state = np.array([1, 2, 1], dtype=np.float32)

    for _ in range(20):
        action = agent.select_action(state, training=True)
        assert isinstance(action, int)
        assert 0 <= action < 3

    with torch.no_grad():
        probs = agent.model.get_distribution(
            torch.as_tensor(state).unsqueeze(0)
        ).probs
    expected = int(probs.argmax(dim=-1).item())

    for _ in range(10):
        assert agent.select_action(state, training=False) == expected


def test_ppo_accepts_int_env_observation():
    """The env returns int32 arrays; the agent must accept them."""
    agent = PPOAgent()
    state = np.array([0, 4, 2], dtype=np.int32)

    assert 0 <= agent.select_action(state) < 3
    assert np.isfinite(agent.get_value(state))


def test_ppo_sample_action():
    """sample_action returns a consistent (action, log_prob, value)."""
    agent = PPOAgent()
    state = np.array([1, 2, 1], dtype=np.float32)

    action, log_prob, value = agent.sample_action(state)

    assert isinstance(action, int) and 0 <= action < 3
    assert isinstance(log_prob, float) and log_prob <= 0
    assert isinstance(value, float) and np.isfinite(value)
    assert np.isclose(value, agent.get_value(state))

    with torch.no_grad():
        dist = agent.model.get_distribution(
            torch.as_tensor(state).unsqueeze(0)
        )
        expected = dist.log_prob(torch.tensor([action])).item()
    assert np.isclose(log_prob, expected)


def test_ppo_update_metrics_and_parameters():
    """An update changes actor and critic and clears the buffer."""
    agent = PPOAgent()
    buffer = _fill_buffer(agent, n_steps=128)

    actor_before = [p.detach().clone() for p in agent.model.actor.parameters()]
    critic_before = [p.detach().clone() for p in agent.model.critic.parameters()]

    metrics = agent.update(buffer)

    for key in [
        "loss", "actor_loss", "critic_loss", "entropy",
        "approx_kl", "clip_fraction", "gradient_norm",
    ]:
        assert key in metrics
        assert np.isfinite(metrics[key])

    assert metrics["critic_loss"] >= 0
    assert metrics["entropy"] >= 0
    assert 0.0 <= metrics["clip_fraction"] <= 1.0
    assert metrics["epochs_completed"] == 4

    assert any(
        not torch.equal(b, a.detach())
        for b, a in zip(actor_before, agent.model.actor.parameters())
    )
    assert any(
        not torch.equal(b, a.detach())
        for b, a in zip(critic_before, agent.model.critic.parameters())
    )
    assert all(torch.isfinite(p).all() for p in agent.model.parameters())

    assert len(buffer) == 0
    assert agent.update_count == 1
    # 128 samples / 64 per minibatch * 4 epochs
    assert agent.gradient_steps == 8


def test_ppo_partial_rollout_update():
    """Rollouts shorter than the minibatch size still update."""
    agent = PPOAgent()
    buffer = _fill_buffer(agent, n_steps=10)

    metrics = agent.update(buffer)

    assert np.isfinite(metrics["loss"])
    assert agent.gradient_steps == agent.ppo_epochs


def test_ppo_single_transition_update():
    """A one-step rollout (e.g. episode ends right after an update)."""
    agent = PPOAgent()
    buffer = _fill_buffer(agent, n_steps=1)

    metrics = agent.update(buffer)

    assert np.isfinite(metrics["loss"])


def test_ppo_first_epoch_ratio_is_one():
    """Before any step, new and old log-probs match, so KL is ~0."""
    agent = PPOAgent(ppo_epochs=1, minibatch_size=128)
    buffer = _fill_buffer(agent, n_steps=128)

    metrics = agent.update(buffer)

    assert abs(metrics["approx_kl"]) < 1e-6
    assert metrics["clip_fraction"] == 0.0


def test_ppo_target_kl_early_stop():
    """A tiny target_kl stops after the first epoch."""
    agent = PPOAgent(target_kl=1e-12, learning_rate=1e-2)
    buffer = _fill_buffer(agent, n_steps=128)

    metrics = agent.update(buffer)

    assert metrics["epochs_completed"] < agent.ppo_epochs
    assert metrics["early_stopped"] == 1.0


def test_ppo_clip_value_loss():
    agent = PPOAgent(clip_value_loss=True)
    metrics = agent.update(_fill_buffer(agent))

    assert np.isfinite(metrics["critic_loss"])


def test_ppo_empty_buffer():
    agent = PPOAgent()

    with pytest.raises(ValueError):
        agent.update(RolloutBuffer())

    assert agent.update_count == 0


def test_ppo_env_episode():
    """Run a full episode on the real environment with updates."""
    env = CloudAutoscalingEnv(seed=42)
    agent = PPOAgent(
        state_dim=len(env.observation_space.nvec),
        action_dim=env.action_space.n,
        rollout_steps=64,
    )
    buffer = RolloutBuffer(gamma=agent.gamma, gae_lambda=agent.gae_lambda)

    state, _ = env.reset(seed=42)
    done, steps = False, 0

    while not done:
        action, log_prob, value = agent.sample_action(state)
        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        next_value = 0.0 if terminated else agent.get_value(next_state)
        buffer.add(state, action, reward, value, next_value,
                   log_prob, terminated, truncated)
        state = next_state
        steps += 1

        if len(buffer) >= agent.rollout_steps or done:
            metrics = agent.update(buffer)
            assert np.isfinite(metrics["loss"])

    assert steps > 0
    assert agent.update_count >= 1


def test_ppo_one_hot_states():
    """One-hot encoding widens the network input and keeps updates working."""
    agent = PPOAgent(one_hot_dims=[3, 5, 3], seed=0)

    assert agent.network_input_dim == 11
    encoded = agent._state_tensor(np.array([2, 4, 0]))
    assert encoded.shape == (1, 11)
    assert encoded.sum().item() == 3.0
    assert encoded[0, 2] == 1.0  # utilization level 2
    assert encoded[0, 3 + 4] == 1.0  # capacity level 4
    assert encoded[0, 8 + 0] == 1.0  # trend 0

    action = agent.select_action(np.array([1, 2, 1]), training=False)
    assert action in (0, 1, 2)
    metrics = agent.update(_fill_buffer(agent, 64))
    assert np.isfinite(metrics["loss"])


def test_ppo_state_scale():
    """State scaling divides each feature before it reaches the network."""
    agent = PPOAgent(state_scale=[2.0, 4.0, 2.0], seed=0)

    scaled = agent._state_tensor(np.array([2, 4, 1]))
    assert torch.allclose(scaled, torch.tensor([[1.0, 1.0, 0.5]]))
    metrics = agent.update(_fill_buffer(agent, 64))
    assert np.isfinite(metrics["loss"])


def test_ppo_invalid_state_encoding():
    with pytest.raises(ValueError):
        PPOAgent(state_scale=[1.0, 1.0])
    with pytest.raises(ValueError):
        PPOAgent(state_scale=[1.0, 0.0, 1.0])
    with pytest.raises(ValueError):
        PPOAgent(one_hot_dims=[3, 5])
    with pytest.raises(ValueError):
        PPOAgent(one_hot_dims=[3, 5, 3], state_scale=[2.0, 4.0, 2.0])


def test_ppo_anneal_lr():
    """Annealing decays the learning rate linearly with completed updates."""
    agent = PPOAgent(anneal_lr=True, total_updates=4, learning_rate=1e-3, seed=0)

    lrs = [agent.update(_fill_buffer(agent, 32))["learning_rate"] for _ in range(4)]
    assert lrs == pytest.approx([1e-3, 7.5e-4, 5e-4, 2.5e-4])

    with pytest.raises(ValueError):
        PPOAgent(anneal_lr=True)
