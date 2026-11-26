
"""
Shared rollout buffer for on-policy reinforcement learning.

Supports experience storage, discounted returns through GAE,
and PyTorch batch conversion for A2C and PPO.
"""

import numpy as np
import torch


class RolloutBuffer:
    """Store on-policy transitions and compute advantages."""

    def __init__(
        self,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
    ):
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clear()

    def clear(self):
        """Reset the buffer after a policy update."""
        self.states = []
        self.actions = []
        self.rewards = []
        self.values = []
        self.next_values = []
        self.log_probs = []
        self.terminated = []
        self.truncated = []

    def __len__(self):
        return len(self.rewards)

    def add(
        self,
        state,
        action,
        reward,
        value,
        next_value,
        log_prob,
        terminated,
        truncated=False,
    ):
        """Store one environment transition."""

        self.states.append(
            np.array(state, dtype=np.float32, copy=True)
        )
        self.actions.append(int(action))
        self.rewards.append(float(reward))
        self.values.append(float(value))
        self.next_values.append(float(next_value))
        self.log_probs.append(float(log_prob))
        self.terminated.append(bool(terminated))
        self.truncated.append(bool(truncated))

    def compute_gae(self):
        """Compute Generalized Advantage Estimation and returns."""

        if len(self) == 0:
            raise ValueError("Rollout buffer is empty.")

        rewards = np.asarray(self.rewards, dtype=np.float32)
        values = np.asarray(self.values, dtype=np.float32)
        next_values = np.asarray(
            self.next_values, dtype=np.float32
        )

        advantages = np.zeros(len(self), dtype=np.float32)
        gae = 0.0

        for t in reversed(range(len(self))):

            # Bootstrap unless the environment truly terminates.
            bootstrap_mask = 1.0 - float(self.terminated[t])

            # Do not propagate advantages across episode boundaries.
            continuation_mask = 1.0 - float(
                self.terminated[t] or self.truncated[t]
            )

            delta = (
                rewards[t]
                + self.gamma * next_values[t] * bootstrap_mask
                - values[t]
            )

            gae = (
                delta
                + self.gamma
                * self.gae_lambda
                * continuation_mask
                * gae
            )

            advantages[t] = gae

        returns = advantages + values

        return advantages, returns

    def get_batch(
        self,
        device="cpu",
        normalize_advantages=False,
    ):
        """Convert collected transitions into PyTorch tensors."""

        advantages, returns = self.compute_gae()

        if normalize_advantages and len(advantages) > 1:
            advantages = (
                advantages - advantages.mean()
            ) / (advantages.std() + 1e-8)

        return {
            "states": torch.as_tensor(
                np.asarray(self.states),
                dtype=torch.float32,
                device=device,
            ),
            "actions": torch.as_tensor(
                self.actions,
                dtype=torch.long,
                device=device,
            ),
            "rewards": torch.as_tensor(
                self.rewards,
                dtype=torch.float32,
                device=device,
            ),
            "old_log_probs": torch.as_tensor(
                self.log_probs,
                dtype=torch.float32,
                device=device,
            ),
            "values": torch.as_tensor(
                self.values,
                dtype=torch.float32,
                device=device,
            ),
            "advantages": torch.as_tensor(
                advantages,
                dtype=torch.float32,
                device=device,
            ),
            "returns": torch.as_tensor(
                returns,
                dtype=torch.float32,
                device=device,
            ),
        }
