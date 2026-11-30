"""
Proximal Policy Optimization (PPO) Agent for Cloud Autoscaling.

Custom PyTorch implementation of PPO with the clipped surrogate
objective (Schulman et al., 2017), generalized advantage estimation,
minibatch updates over multiple epochs, entropy regularization and
gradient clipping.

Reuses the shared ActorCriticNetwork and RolloutBuffer.
"""

from typing import Dict, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim

from .networks import ActorCriticNetwork
from .rollout_buffer import RolloutBuffer


class ObservationHistory:
    """
    Agent-side memory: concatenate the last `history_len` observations and,
    optionally, the previous action. The environment is unchanged; the
    policy simply sees a short window of its own past inputs, which lets it
    infer demand direction that the single-step state does not expose.

    With history_len=1 and include_prev_action=False the features are the
    raw observation, so the default behaviour is unchanged.
    """

    def __init__(self, nvec, history_len: int = 1,
                 include_prev_action: bool = False, n_actions: int = 3):
        if history_len < 1:
            raise ValueError("history_len must be at least 1.")
        self.nvec = [int(n) for n in nvec]
        self.history_len = history_len
        self.include_prev_action = include_prev_action
        self.n_actions = n_actions
        self._frames = []
        self._prev_action = 1  # the environment starts from "hold"

    @property
    def dims(self):
        """Number of categories for each output feature (for one-hot)."""
        dims = self.nvec * self.history_len
        return dims + [self.n_actions] if self.include_prev_action else dims

    @property
    def scale(self):
        """Per-feature divisor mapping each feature to [0, 1]."""
        return np.clip(np.asarray(self.dims, dtype=np.float32) - 1, 1, None)

    def reset(self, obs) -> np.ndarray:
        obs = np.asarray(obs, dtype=np.float32).flatten()
        # Pad the window with the first observation.
        self._frames = [obs] * self.history_len
        self._prev_action = 1
        return self._features()

    def step(self, obs, action: int) -> np.ndarray:
        obs = np.asarray(obs, dtype=np.float32).flatten()
        self._frames = self._frames[1:] + [obs]
        self._prev_action = int(action)
        return self._features()

    def _features(self) -> np.ndarray:
        # Oldest frame first, newest last.
        parts = list(self._frames)
        if self.include_prev_action:
            parts.append(np.array([self._prev_action], dtype=np.float32))
        return np.concatenate(parts).astype(np.float32)


class PPOAgent:
    """
    Proximal Policy Optimization agent.

    The actor learns a stochastic policy over scaling actions.
    The critic estimates the expected return from each state.
    Each rollout is reused for several epochs of minibatch updates,
    with the policy ratio clipped to keep updates conservative.
    """

    def __init__(
        self,
        state_dim: int = 3,
        action_dim: int = 3,
        learning_rate: float = 3e-4,
        gamma: float = 0.99,
        hidden_dim: int = 128,
        gae_lambda: float = 0.95,
        rollout_steps: int = 128,
        minibatch_size: int = 64,
        ppo_epochs: int = 4,
        clip_epsilon: float = 0.2,
        entropy_coef: float = 0.01,
        value_coef: float = 0.5,
        max_grad_norm: float = 0.5,
        normalize_advantages: bool = True,
        clip_value_loss: bool = False,
        target_kl: Optional[float] = None,
        state_scale: Optional[Sequence[float]] = None,
        one_hot_dims: Optional[Sequence[int]] = None,
        anneal_lr: bool = False,
        total_updates: Optional[int] = None,
        seed: Optional[int] = 42,
        device: str = "cpu",
    ):
        if rollout_steps <= 0 or minibatch_size <= 0 or ppo_epochs <= 0:
            raise ValueError(
                "rollout_steps, minibatch_size and ppo_epochs must be positive."
            )
        if clip_epsilon <= 0:
            raise ValueError("clip_epsilon must be positive.")

        self.state_dim = state_dim
        self.action_dim = action_dim
        self.learning_rate = learning_rate
        self.gamma = gamma
        self.hidden_dim = hidden_dim
        self.gae_lambda = gae_lambda
        self.rollout_steps = rollout_steps
        self.minibatch_size = minibatch_size
        self.ppo_epochs = ppo_epochs
        self.clip_epsilon = clip_epsilon
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef
        self.max_grad_norm = max_grad_norm
        self.normalize_advantages = normalize_advantages
        self.clip_value_loss = clip_value_loss
        self.target_kl = target_kl
        self.anneal_lr = anneal_lr
        self.total_updates = total_updates
        if anneal_lr and (total_updates is None or total_updates <= 0):
            raise ValueError("anneal_lr requires a positive total_updates.")
        self.seed = seed
        self.device = torch.device(device)

        # Optional per-feature divisor so discrete observations reach the
        # network in [0, 1] (e.g. the observation space's nvec - 1).
        if state_scale is None:
            self.state_scale = None
        else:
            scale = torch.as_tensor(state_scale, dtype=torch.float32)
            if scale.numel() != state_dim or torch.any(scale <= 0):
                raise ValueError(
                    "state_scale must have state_dim positive entries."
                )
            self.state_scale = scale.to(self.device)

        # Optional one-hot encoding of each discrete feature (e.g. the
        # observation space's nvec). The network then sees sum(dims) inputs,
        # so neighbouring levels such as capacity 4 and 5 are not forced to
        # share a policy through a near-identical scalar input.
        if one_hot_dims is not None and state_scale is not None:
            raise ValueError("Use either state_scale or one_hot_dims, not both.")
        if one_hot_dims is None:
            self.one_hot_dims = None
            network_input_dim = state_dim
        else:
            dims = [int(d) for d in one_hot_dims]
            if len(dims) != state_dim or any(d <= 0 for d in dims):
                raise ValueError(
                    "one_hot_dims must have state_dim positive entries."
                )
            self.one_hot_dims = dims
            network_input_dim = sum(dims)
        self.network_input_dim = network_input_dim

        # Seed before building the network so initial weights are reproducible.
        if seed is not None:
            torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)

        # Shared actor-critic network
        self.model = ActorCriticNetwork(
            state_dim=network_input_dim,
            action_dim=action_dim,
            hidden_dim=hidden_dim,
        ).to(self.device)

        # Joint optimizer for actor and critic
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=learning_rate,
        )

        # Training statistics
        self.update_count = 0  # number of rollouts processed
        self.gradient_steps = 0  # number of minibatch optimizer steps
        self.total_loss = 0.0

    def _preprocess(self, states: torch.Tensor) -> torch.Tensor:
        """Apply the optional scaling or one-hot encoding to raw states."""

        if self.one_hot_dims is not None:
            features = [
                F.one_hot(
                    states[:, i].long().clamp(0, dim - 1), num_classes=dim
                ).float()
                for i, dim in enumerate(self.one_hot_dims)
            ]
            return torch.cat(features, dim=-1)
        if self.state_scale is None:
            return states
        return states / self.state_scale

    def _state_tensor(self, state):
        """Convert an environment observation into a batched tensor."""

        return self._preprocess(
            torch.as_tensor(
                np.asarray(state, dtype=np.float32).flatten(),
                dtype=torch.float32,
                device=self.device,
            ).unsqueeze(0)
        )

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
        Sample an action and return (action, log_prob, value).

        The log probability is stored in the rollout buffer and becomes
        the "old" policy probability in the PPO ratio.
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

    def update(self, buffer: RolloutBuffer) -> Dict[str, float]:
        """
        Run PPO optimization on the collected on-policy rollout.

        Performs `ppo_epochs` passes over the rollout in shuffled
        minibatches of `minibatch_size`, then clears the buffer.
        Returns metrics averaged over all minibatch steps.
        """

        if len(buffer) == 0:
            raise ValueError("Cannot update from an empty rollout.")

        self.model.train()

        # Advantages and returns are computed once, from the
        # rollout-time value estimates, and held fixed for all epochs.
        batch = buffer.get_batch(
            device=self.device,
            normalize_advantages=self.normalize_advantages,
        )

        # The buffer stores raw observations; scale them like at rollout time.
        states = self._preprocess(batch["states"])
        actions = batch["actions"]
        old_log_probs = batch["old_log_probs"].detach()
        old_values = batch["values"].detach()
        advantages = batch["advantages"].detach()
        returns = batch["returns"].detach()

        # Optional linear learning-rate decay to zero over training.
        if self.anneal_lr:
            frac = max(0.0, 1.0 - self.update_count / self.total_updates)
            for group in self.optimizer.param_groups:
                group["lr"] = self.learning_rate * frac

        n_samples = states.shape[0]
        minibatch_size = min(self.minibatch_size, n_samples)

        stats = {
            "loss": [],
            "actor_loss": [],
            "critic_loss": [],
            "entropy": [],
            "approx_kl": [],
            "clip_fraction": [],
            "gradient_norm": [],
        }
        epochs_completed = 0
        early_stopped = False

        for _ in range(self.ppo_epochs):
            indices = self.rng.permutation(n_samples)
            epoch_kls = []

            for start in range(0, n_samples, minibatch_size):
                mb_idx = torch.as_tensor(
                    indices[start:start + minibatch_size],
                    dtype=torch.long,
                    device=self.device,
                )

                mb_states = states[mb_idx]
                mb_actions = actions[mb_idx]
                mb_old_log_probs = old_log_probs[mb_idx]
                mb_old_values = old_values[mb_idx]
                mb_advantages = advantages[mb_idx]
                mb_returns = returns[mb_idx]

                # Evaluate actions under the current policy
                log_probs, entropy, values = self.model.evaluate_actions(
                    mb_states,
                    mb_actions,
                )

                # Probability ratio r_t = pi_new(a|s) / pi_old(a|s)
                log_ratio = log_probs - mb_old_log_probs
                ratio = torch.exp(log_ratio)

                # Clipped surrogate objective (negated for minimization)
                surrogate_unclipped = ratio * mb_advantages
                surrogate_clipped = torch.clamp(
                    ratio,
                    1.0 - self.clip_epsilon,
                    1.0 + self.clip_epsilon,
                ) * mb_advantages
                actor_loss = -torch.min(
                    surrogate_unclipped,
                    surrogate_clipped,
                ).mean()

                # Critic loss, optionally clipped around old value estimates
                if self.clip_value_loss:
                    values_clipped = mb_old_values + torch.clamp(
                        values - mb_old_values,
                        -self.clip_epsilon,
                        self.clip_epsilon,
                    )
                    critic_loss = torch.max(
                        (values - mb_returns).pow(2),
                        (values_clipped - mb_returns).pow(2),
                    ).mean()
                else:
                    critic_loss = F.mse_loss(values, mb_returns)

                # Entropy bonus
                entropy_bonus = entropy.mean()

                # Combined PPO objective
                loss = (
                    actor_loss
                    + self.value_coef * critic_loss
                    - self.entropy_coef * entropy_bonus
                )

                self.optimizer.zero_grad()
                loss.backward()

                gradient_norm = torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.max_grad_norm,
                )

                self.optimizer.step()
                self.gradient_steps += 1

                # Diagnostics (low-variance KL estimator, Schulman 2020)
                with torch.no_grad():
                    approx_kl = ((ratio - 1.0) - log_ratio).mean()
                    clip_fraction = (
                        (ratio - 1.0).abs() > self.clip_epsilon
                    ).float().mean()

                epoch_kls.append(float(approx_kl.item()))
                stats["loss"].append(float(loss.item()))
                stats["actor_loss"].append(float(actor_loss.item()))
                stats["critic_loss"].append(float(critic_loss.item()))
                stats["entropy"].append(float(entropy_bonus.item()))
                stats["approx_kl"].append(float(approx_kl.item()))
                stats["clip_fraction"].append(float(clip_fraction.item()))
                stats["gradient_norm"].append(float(gradient_norm.item()))

            epochs_completed += 1

            # Optional early stopping when the policy drifts too far
            if (
                self.target_kl is not None
                and float(np.mean(epoch_kls)) > self.target_kl
            ):
                early_stopped = True
                break

        metrics = {key: float(np.mean(vals)) for key, vals in stats.items()}
        metrics["epochs_completed"] = float(epochs_completed)
        metrics["early_stopped"] = float(early_stopped)
        metrics["learning_rate"] = float(self.optimizer.param_groups[0]["lr"])

        # Update training statistics
        self.update_count += 1
        self.total_loss += metrics["loss"]

        # Discard experiences after the on-policy update
        buffer.clear()

        return metrics
