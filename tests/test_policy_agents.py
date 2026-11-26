
"""Tests for shared policy learning components."""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "src")
)

from agent.networks import ActorCriticNetwork
from agent.rollout_buffer import RolloutBuffer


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
