
"""
Advantage Actor-Critic (A2C) Agent for Cloud Autoscaling.

Custom on-policy actor-critic implementation using generalized
advantage estimation, entropy regularization and gradient clipping.

Reuses the shared ActorCriticNetwork and RolloutBuffer.
"""

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim

from .networks import ActorCriticNetwork
from .rollout_buffer import RolloutBuffer


class A2CAgent:
    """
    Advantage Actor-Critic agent.

    The actor learns a policy over scaling actions.
    The critic estimates the expected return from each state.
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        learning_rate: float = 3e-4,
        gamma: float = 0.99,
        hidden_dim: int = 128,
        gae_lambda: float = 0.95,
        entropy_coef: float = 0.01,
        value_coef: float = 0.5,
        max_grad_norm: float = 0.5,
        rollout_steps: int = 128,
        normalize_advantages: bool = False,
        device: str = "cpu",
    ):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.learning_rate = learning_rate
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef
        self.max_grad_norm = max_grad_norm
        self.rollout_steps = rollout_steps
        self.normalize_advantages = normalize_advantages
        self.device = torch.device(device)

        # Shared actor-critic network
        self.model = ActorCriticNetwork(
            state_dim=state_dim,
            action_dim=action_dim,
            hidden_dim=hidden_dim,
        ).to(self.device)

        # Joint optimizer for actor and critic
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=learning_rate,
        )

        # Training statistics
        self.update_count = 0
        self.total_loss = 0.0

    def _state_tensor(self, state):
        """Convert an environment observation into a tensor."""

        return torch.as_tensor(
            state,
            dtype=torch.float32,
            device=self.device,
        ).unsqueeze(0)

    @torch.no_grad()
    def select_action(
        self,
        state: np.ndarray,
        training: bool = True,
    ) -> int:
        """
        Sample an action during training.
        Select the most probable action during evaluation.
        """

        state_tensor = self._state_tensor(state)
        distribution = self.model.get_distribution(state_tensor)

        if training:
            action = distribution.sample()
        else:
            action = distribution.probs.argmax(dim=-1)

        return int(action.item())

    @torch.no_grad()
    def sample_action(self, state: np.ndarray):
        """
        Sample an action and return its log probability
        and the critic's current state-value estimate.
        """

        state_tensor = self._state_tensor(state)

        distribution = self.model.get_distribution(state_tensor)
        action = distribution.sample()

        log_prob = distribution.log_prob(action)
        value = self.model.get_value(state_tensor)

        return (
            int(action.item()),
            float(log_prob.item()),
            float(value.item()),
        )

    @torch.no_grad()
    def get_value(self, state: np.ndarray) -> float:
        """Estimate the expected return from a state."""

        state_tensor = self._state_tensor(state)
        value = self.model.get_value(state_tensor)

        return float(value.item())

    def update(self, buffer: RolloutBuffer):
        """
        Perform one A2C optimization update using
        the collected on-policy rollout.
        """

        if len(buffer) == 0:
            raise ValueError("Cannot update from an empty rollout.")

        self.model.train()

        # Retrieve rollout data and computed advantages
        batch = buffer.get_batch(
            device=self.device,
            normalize_advantages=self.normalize_advantages,
        )

        states = batch["states"]
        actions = batch["actions"]
        advantages = batch["advantages"].detach()
        returns = batch["returns"].detach()

        # Evaluate actions using the current policy
        log_probs, entropy, values = self.model.evaluate_actions(
            states,
            actions,
        )

        # Actor loss
        actor_loss = -(log_probs * advantages).mean()

        # Critic loss
        critic_loss = F.mse_loss(values, returns)

        # Entropy bonus
        entropy_bonus = entropy.mean()

        # Combined A2C objective
        loss = (
            actor_loss
            + self.value_coef * critic_loss
            - self.entropy_coef * entropy_bonus
        )

        # Update actor and critic parameters
        self.optimizer.zero_grad()
        loss.backward()

        gradient_norm = torch.nn.utils.clip_grad_norm_(
            self.model.parameters(),
            self.max_grad_norm,
        )

        self.optimizer.step()

        # Update training statistics
        self.update_count += 1
        self.total_loss += loss.item()

        metrics = {
            "loss": float(loss.item()),
            "actor_loss": float(actor_loss.item()),
            "critic_loss": float(critic_loss.item()),
            "entropy": float(entropy_bonus.item()),
            "gradient_norm": float(gradient_norm.item()),
        }

        # Discard experiences after the on-policy update
        buffer.clear()

        return metrics
