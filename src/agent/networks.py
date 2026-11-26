"""
Shared neural network architectures for A2C, PPO and GRPO.

Reuses the existing PolicyNetwork from reinforce_agent.py.
"""

import torch
import torch.nn as nn
from torch.distributions import Categorical

from .reinforce_agent import PolicyNetwork


class ValueNetwork(nn.Module):
    """Estimate the expected return V(s) of a state."""

    def __init__(
        self,
        state_dim: int,
        hidden_dim: int = 128,
    ):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.network(state).squeeze(-1)


class ActorCriticNetwork(nn.Module):
    """Common actor-critic architecture for A2C and PPO."""

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_dim: int = 128,
    ):
        super().__init__()

        self.actor = PolicyNetwork(
            state_dim,
            action_dim,
            hidden_dim,
        )

        self.critic = ValueNetwork(
            state_dim,
            hidden_dim,
        )

    def forward(self, state: torch.Tensor):
        action_probs = self.actor(state)
        state_values = self.critic(state)

        return action_probs, state_values

    def get_distribution(self, state: torch.Tensor):
        action_probs = self.actor(state)
        return Categorical(probs=action_probs)

    def get_value(self, state: torch.Tensor):
        return self.critic(state)

    def evaluate_actions(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
    ):
        distribution = self.get_distribution(states)

        log_probs = distribution.log_prob(actions)
        entropy = distribution.entropy()
        values = self.get_value(states)

        return log_probs, entropy, values