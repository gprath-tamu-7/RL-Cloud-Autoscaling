
"""Tests for shared policy learning components and A2C agent."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "src")
)

from agent.networks import ActorCriticNetwork
from agent.rollout_buffer import RolloutBuffer
from agent.a2c_agent import A2CAgent


# ============================================================
# Shared Network Tests
# ============================================================


def test_actor_critic_network():
    """Verify actor and critic output dimensions."""
    model = ActorCriticNetwork(3, 3)

    states = torch.zeros(4, 3)
    probs, values = model(states)

    assert probs.shape == (4, 3)
    assert values.shape == (4,)

    assert torch.allclose(
        probs.sum(dim=-1), torch.ones(4)
    )


def test_action_evaluation():
    """Verify action evaluation and gradient computation."""
    model = ActorCriticNetwork(3, 3)

    states = torch.zeros(4, 3)
    actions = torch.tensor([0, 1, 2, 1])

    log_probs, entropy, values = model.evaluate_actions(
        states, actions
    )

    assert log_probs.shape == (4,)
    assert entropy.shape == (4,)
    assert values.shape == (4,)

    loss = -log_probs.mean() + values.square().mean()
    loss.backward()

    assert all(
        p.grad is not None for p in model.parameters()
    )

    assert all(
        torch.isfinite(p.grad).all()
        for p in model.parameters()
    )


# ============================================================
# Shared Rollout Buffer Tests
# ============================================================


def test_rollout_buffer_gae():
    """Verify advantages, returns and episode boundaries."""
    buffer = RolloutBuffer(
        gamma=0.9,
        gae_lambda=1.0,
    )

    buffer.add(
        [0, 1, 0], 1, 1.0, 0.5, 0.7, -1.0, False
    )

    buffer.add(
        [1, 2, 0], 2, 2.0, 0.7, 3.0, -1.2, False, True
    )

    buffer.add(
        [2, 3, 1], 0, 3.0, 1.0, 99.0, -0.8, True
    )

    batch = buffer.get_batch()

    assert len(buffer) == 3
    assert batch["states"].shape == (3, 3)

    assert torch.allclose(
        batch["advantages"],
        torch.tensor([4.73, 4.0, 2.0])
    )

    assert torch.allclose(
        batch["returns"],
        torch.tensor([5.23, 4.7, 3.0])
    )


def test_rollout_buffer_clear():
    """Verify that the rollout buffer can be reset."""
    buffer = RolloutBuffer()

    buffer.add(
        [0, 1, 0], 1, 1.0, 0.5, 0.7, -1.0, False
    )

    buffer.clear()

    assert len(buffer) == 0

    with pytest.raises(ValueError):
        buffer.compute_gae()


# ============================================================
# A2C Agent Tests
# ============================================================


def test_a2c_initialization():
    """Verify A2C initializes with the expected configuration."""
    agent = A2CAgent(
        state_dim=3,
        action_dim=3,
    )

    assert agent.state_dim == 3
    assert agent.action_dim == 3
    assert agent.learning_rate == 3e-4
    assert agent.gamma == 0.99
    assert agent.gae_lambda == 0.95
    assert agent.rollout_steps == 128
    assert agent.update_count == 0


def test_a2c_action_selection():
    """Verify training and evaluation actions are valid."""
    agent = A2CAgent(
        state_dim=3,
        action_dim=3,
    )

    state = np.array([1, 2, 1], dtype=np.float32)

    # Training actions must be valid
    for _ in range(20):
        action = agent.select_action(
            state, training=True
        )

        assert isinstance(action, int)
        assert 0 <= action < 3

    # Evaluation should select the highest-probability action
    with torch.no_grad():
        state_tensor = torch.as_tensor(
            state, dtype=torch.float32
        ).unsqueeze(0)

        distribution = agent.model.get_distribution(
            state_tensor
        )

        expected_action = int(
            distribution.probs.argmax(dim=-1).item()
        )

    for _ in range(10):
        assert (
            agent.select_action(state, training=False)
            == expected_action
        )


def test_a2c_sample_action():
    """Verify action, log probability and value outputs."""
    agent = A2CAgent(
        state_dim=3,
        action_dim=3,
    )

    state = np.array([1, 2, 1], dtype=np.float32)

    action, log_prob, value = agent.sample_action(state)

    assert isinstance(action, int)
    assert 0 <= action < 3

    assert isinstance(log_prob, float)
    assert np.isfinite(log_prob)
    assert log_prob <= 0

    assert isinstance(value, float)
    assert np.isfinite(value)

    assert np.isclose(
        value, agent.get_value(state)
    )

    # Verify the recorded log probability matches the policy
    with torch.no_grad():
        state_tensor = torch.as_tensor(
            state, dtype=torch.float32
        ).unsqueeze(0)

        distribution = agent.model.get_distribution(
            state_tensor
        )

        expected_log_prob = distribution.log_prob(
            torch.tensor([action])
        ).item()

    assert np.isclose(log_prob, expected_log_prob)


def test_a2c_value_estimation():
    """Verify the critic returns a finite scalar value."""
    agent = A2CAgent(
        state_dim=3,
        action_dim=3,
    )

    state = np.array([2, 3, 0], dtype=np.float32)

    value = agent.get_value(state)

    assert isinstance(value, float)
    assert np.isfinite(value)


def test_a2c_parameter_update():
    """Verify an update changes both actor and critic parameters."""
    torch.manual_seed(42)

    agent = A2CAgent(
        state_dim=3,
        action_dim=3,
    )

    buffer = RolloutBuffer(
        gamma=agent.gamma,
        gae_lambda=agent.gae_lambda,
    )

    # Save initial actor parameters
    actor_before = [
        p.detach().clone()
        for p in agent.model.actor.parameters()
    ]

    # Save initial critic parameters
    critic_before = [
        p.detach().clone()
        for p in agent.model.critic.parameters()
    ]

    # Generate a synthetic on-policy rollout
    for step in range(16):
        state = np.array(
            [step % 3, step % 5, step % 3],
            dtype=np.float32,
        )

        next_state = np.array(
            [
                (step + 1) % 3,
                (step + 1) % 5,
                (step + 1) % 3,
            ],
            dtype=np.float32,
        )

        action, log_prob, value = agent.sample_action(
            state
        )

        terminated = step == 15

        next_value = (
            0.0 if terminated
            else agent.get_value(next_state)
        )

        buffer.add(
            state=state,
            action=action,
            reward=float(step + 1),
            value=value,
            next_value=next_value,
            log_prob=log_prob,
            terminated=terminated,
            truncated=False,
        )

    assert len(buffer) == 16

    # Perform one A2C update
    metrics = agent.update(buffer)

    # Verify training metrics
    expected_metrics = [
        "loss",
        "actor_loss",
        "critic_loss",
        "entropy",
        "gradient_norm",
    ]

    for key in expected_metrics:
        assert key in metrics
        assert np.isfinite(metrics[key])

    assert metrics["critic_loss"] >= 0
    assert metrics["entropy"] >= 0
    assert metrics["gradient_norm"] >= 0

    # Verify actor parameters changed
    actor_changed = any(
        not torch.equal(before, after.detach())
        for before, after in zip(
            actor_before,
            agent.model.actor.parameters(),
        )
    )

    # Verify critic parameters changed
    critic_changed = any(
        not torch.equal(before, after.detach())
        for before, after in zip(
            critic_before,
            agent.model.critic.parameters(),
        )
    )

    assert actor_changed
    assert critic_changed

    # Verify updated parameters remain finite
    assert all(
        torch.isfinite(p).all()
        for p in agent.model.parameters()
    )

    # Verify the rollout buffer is cleared after updating
    assert len(buffer) == 0

    # Verify exactly one optimization update occurred
    assert agent.update_count == 1


def test_a2c_empty_buffer():
    """Verify updating with an empty buffer raises an error."""
    agent = A2CAgent(
        state_dim=3,
        action_dim=3,
    )

    buffer = RolloutBuffer()

    with pytest.raises(ValueError):
        agent.update(buffer)

    assert agent.update_count == 0
