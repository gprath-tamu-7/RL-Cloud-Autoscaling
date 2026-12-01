"""
GRPO-inspired Policy Optimization Agent for Cloud Autoscaling.

Adapts Group Relative Policy Optimization (Shao et al., 2024, DeepSeekMath)
from LLM fine-tuning to autoscaling. Instead of sampling several responses
to one prompt, the agent samples a *group* of autoscaling trajectories that
all face the same workload, and scores each trajectory relative to the
group rather than with a learned critic:

    A_i = (R_i - mean(R_1..R_G)) / (std(R_1..R_G) + eps)

The advantages are optimized with PPO's clipped surrogate objective. There
is no value network. An optional KL penalty toward a frozen reference
policy (the k3 estimator used by GRPO) is available but off by default.

This is a GRPO-inspired adaptation, not a reproduction of the original
LLM algorithm. Reuses the existing PolicyNetwork from reinforce_agent.py.
"""

import copy
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Categorical

from .reinforce_agent import PolicyNetwork

ADVANTAGE_MODES = ("outcome", "process")


def group_relative_advantages(
    group_rewards: Sequence[Sequence[float]],
    mode: str = "outcome",
    gamma: float = 1.0,
    eps: float = 1e-8,
) -> List[np.ndarray]:
    """
    Compute per-step advantages for a group of trajectories.

    Args:
        group_rewards: G reward sequences collected under the same workload.
        mode:
            "outcome": every step of trajectory i gets the normalized total
                (discounted) return of trajectory i, as in outcome-supervised
                GRPO. Trajectories may have different lengths.
            "process": at each time step t, the reward-to-go G_{i,t} is
                normalized across the group members that reached t. Because
                every member faces the same demand at step t, this compares
                actions under identical conditions, analogous to GRPO's
                process supervision. Requires aligned time steps.
        gamma: discount for returns / reward-to-go.

    Returns:
        A list of G float32 arrays, one advantage per step.
    """
    if mode not in ADVANTAGE_MODES:
        raise ValueError(f"mode must be one of {ADVANTAGE_MODES}.")
    if len(group_rewards) < 2:
        raise ValueError("A group needs at least two trajectories.")

    rewards = [np.asarray(r, dtype=np.float64) for r in group_rewards]
    if any(len(r) == 0 for r in rewards):
        raise ValueError("Trajectories must be non-empty.")

    def reward_to_go(r):
        out = np.zeros_like(r)
        running = 0.0
        for t in reversed(range(len(r))):
            running = r[t] + gamma * running
            out[t] = running
        return out

    rtg = [reward_to_go(r) for r in rewards]

    if mode == "outcome":
        returns = np.array([g[0] for g in rtg])
        normalized = (returns - returns.mean()) / (returns.std() + eps)
        return [
            np.full(len(r), a, dtype=np.float32)
            for r, a in zip(rewards, normalized)
        ]

    # Process mode: normalize across the group at each time step.
    max_len = max(len(r) for r in rewards)
    advantages = [np.zeros(len(r), dtype=np.float32) for r in rewards]
    for t in range(max_len):
        members = [i for i, g in enumerate(rtg) if t < len(g)]
        if len(members) < 2:
            continue  # nothing to compare against: zero advantage
        values = np.array([rtg[i][t] for i in members])
        normalized = (values - values.mean()) / (values.std() + eps)
        for i, a in zip(members, normalized):
            advantages[i][t] = a
    return advantages


class GRPOAgent:
    """
    Critic-free, group-relative policy optimization agent.

    Collect a group of trajectories with `sample_action`, then call
    `update(group)` where each group member is a dict with the keys
    "states", "actions", "log_probs" and "rewards".
    """

    def __init__(
        self,
        state_dim: int = 3,
        action_dim: int = 3,
        learning_rate: float = 3e-4,
        hidden_dim: int = 128,
        group_size: int = 8,
        gamma: float = 1.0,
        advantage_mode: str = "outcome",
        minibatch_size: int = 64,
        update_epochs: int = 10,
        clip_epsilon: float = 0.2,
        entropy_coef: float = 0.01,
        kl_coef: float = 0.0,
        max_grad_norm: float = 0.5,
        state_scale: Optional[Sequence[float]] = None,
        one_hot_dims: Optional[Sequence[int]] = None,
        anneal_lr: bool = False,
        total_updates: Optional[int] = None,
        seed: Optional[int] = 42,
        device: str = "cpu",
    ):
        if group_size < 2:
            raise ValueError("group_size must be at least 2.")
        if minibatch_size <= 0 or update_epochs <= 0:
            raise ValueError("minibatch_size and update_epochs must be positive.")
        if clip_epsilon <= 0:
            raise ValueError("clip_epsilon must be positive.")
        if kl_coef < 0:
            raise ValueError("kl_coef must be non-negative.")
        if advantage_mode not in ADVANTAGE_MODES:
            raise ValueError(f"advantage_mode must be one of {ADVANTAGE_MODES}.")
        if anneal_lr and (total_updates is None or total_updates <= 0):
            raise ValueError("anneal_lr requires a positive total_updates.")
        if one_hot_dims is not None and state_scale is not None:
            raise ValueError("Use either state_scale or one_hot_dims, not both.")

        self.state_dim = state_dim
        self.action_dim = action_dim
        self.learning_rate = learning_rate
        self.hidden_dim = hidden_dim
        self.group_size = group_size
        self.gamma = gamma
        self.advantage_mode = advantage_mode
        self.minibatch_size = minibatch_size
        self.update_epochs = update_epochs
        self.clip_epsilon = clip_epsilon
        self.entropy_coef = entropy_coef
        self.kl_coef = kl_coef
        self.max_grad_norm = max_grad_norm
        self.anneal_lr = anneal_lr
        self.total_updates = total_updates
        self.seed = seed
        self.device = torch.device(device)

        if state_scale is None:
            self.state_scale = None
        else:
            scale = torch.as_tensor(state_scale, dtype=torch.float32)
            if scale.numel() != state_dim or torch.any(scale <= 0):
                raise ValueError("state_scale must have state_dim positive entries.")
            self.state_scale = scale.to(self.device)

        if one_hot_dims is None:
            self.one_hot_dims = None
            network_input_dim = state_dim
        else:
            dims = [int(d) for d in one_hot_dims]
            if len(dims) != state_dim or any(d <= 0 for d in dims):
                raise ValueError("one_hot_dims must have state_dim positive entries.")
            self.one_hot_dims = dims
            network_input_dim = sum(dims)
        self.network_input_dim = network_input_dim

        if seed is not None:
            torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)

        # Policy only: GRPO replaces the critic with group statistics.
        self.policy = PolicyNetwork(
            network_input_dim, action_dim, hidden_dim
        ).to(self.device)
        self.optimizer = optim.Adam(self.policy.parameters(), lr=learning_rate)

        # Frozen reference policy for the optional KL penalty.
        self.reference_policy = None
        if kl_coef > 0:
            self.reference_policy = copy.deepcopy(self.policy).eval()
            for p in self.reference_policy.parameters():
                p.requires_grad_(False)

        self.update_count = 0
        self.gradient_steps = 0
        self.total_loss = 0.0

    # ------------------------------------------------------------------
    # State handling and action selection
    # ------------------------------------------------------------------
    def _preprocess(self, states: torch.Tensor) -> torch.Tensor:
        if self.one_hot_dims is not None:
            return torch.cat(
                [
                    F.one_hot(
                        states[:, i].long().clamp(0, d - 1), num_classes=d
                    ).float()
                    for i, d in enumerate(self.one_hot_dims)
                ],
                dim=-1,
            )
        if self.state_scale is None:
            return states
        return states / self.state_scale

    def _state_tensor(self, state) -> torch.Tensor:
        return self._preprocess(
            torch.as_tensor(
                np.asarray(state, dtype=np.float32).flatten(),
                dtype=torch.float32,
                device=self.device,
            ).unsqueeze(0)
        )

    def _distribution(self, encoded_states: torch.Tensor) -> Categorical:
        return Categorical(probs=self.policy(encoded_states))

    @torch.no_grad()
    def select_action(self, state: np.ndarray, training: bool = True) -> int:
        """Sample during training; take the most probable action otherwise."""
        dist = self._distribution(self._state_tensor(state))
        action = dist.sample() if training else dist.probs.argmax(dim=-1)
        return int(action.item())

    @torch.no_grad()
    def sample_action(self, state: np.ndarray):
        """Sample an action and return (action, log_prob)."""
        dist = self._distribution(self._state_tensor(state))
        action = dist.sample()
        return int(action.item()), float(dist.log_prob(action).item())

    # ------------------------------------------------------------------
    # Learning
    # ------------------------------------------------------------------
    def compute_advantages(self, group: List[Dict]) -> List[np.ndarray]:
        return group_relative_advantages(
            [traj["rewards"] for traj in group],
            mode=self.advantage_mode,
            gamma=self.gamma,
        )

    def update(self, group: List[Dict]) -> Dict[str, float]:
        """Run clipped policy optimization on one group of trajectories."""
        if len(group) < 2:
            raise ValueError("A group needs at least two trajectories.")
        for traj in group:
            n = len(traj["rewards"])
            if n == 0 or not (
                len(traj["states"]) == len(traj["actions"])
                == len(traj["log_probs"]) == n
            ):
                raise ValueError("Each trajectory needs aligned, non-empty data.")

        advantages = self.compute_advantages(group)

        states = self._preprocess(
            torch.as_tensor(
                np.concatenate(
                    [np.asarray(t["states"], dtype=np.float32) for t in group]
                ),
                dtype=torch.float32,
                device=self.device,
            )
        )
        actions = torch.as_tensor(
            np.concatenate([t["actions"] for t in group]),
            dtype=torch.long, device=self.device,
        )
        old_log_probs = torch.as_tensor(
            np.concatenate([t["log_probs"] for t in group]),
            dtype=torch.float32, device=self.device,
        )
        advantages_t = torch.as_tensor(
            np.concatenate(advantages), dtype=torch.float32, device=self.device
        )

        if self.anneal_lr:
            frac = max(0.0, 1.0 - self.update_count / self.total_updates)
            for g in self.optimizer.param_groups:
                g["lr"] = self.learning_rate * frac

        n_samples = states.shape[0]
        mb = min(self.minibatch_size, n_samples)
        stats = {k: [] for k in (
            "loss", "policy_loss", "entropy", "kl_ref",
            "approx_kl", "clip_fraction", "gradient_norm",
        )}

        for _ in range(self.update_epochs):
            order = self.rng.permutation(n_samples)
            for start in range(0, n_samples, mb):
                idx = torch.as_tensor(
                    order[start:start + mb], dtype=torch.long, device=self.device
                )
                dist = self._distribution(states[idx])
                log_probs = dist.log_prob(actions[idx])
                entropy = dist.entropy().mean()

                log_ratio = log_probs - old_log_probs[idx]
                ratio = torch.exp(log_ratio)
                adv = advantages_t[idx]
                policy_loss = -torch.min(
                    ratio * adv,
                    torch.clamp(
                        ratio, 1.0 - self.clip_epsilon, 1.0 + self.clip_epsilon
                    ) * adv,
                ).mean()

                loss = policy_loss - self.entropy_coef * entropy

                kl_ref = torch.zeros((), device=self.device)
                if self.reference_policy is not None:
                    with torch.no_grad():
                        ref_log_probs = Categorical(
                            probs=self.reference_policy(states[idx])
                        ).log_prob(actions[idx])
                    # k3 estimator: exp(ref - cur) - (ref - cur) - 1 >= 0
                    diff = ref_log_probs - log_probs
                    kl_ref = (torch.exp(diff) - diff - 1.0).mean()
                    loss = loss + self.kl_coef * kl_ref

                self.optimizer.zero_grad()
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    self.policy.parameters(), self.max_grad_norm
                )
                self.optimizer.step()
                self.gradient_steps += 1

                with torch.no_grad():
                    approx_kl = ((ratio - 1.0) - log_ratio).mean()
                    clip_frac = ((ratio - 1.0).abs() > self.clip_epsilon).float().mean()

                stats["loss"].append(float(loss.item()))
                stats["policy_loss"].append(float(policy_loss.item()))
                stats["entropy"].append(float(entropy.item()))
                stats["kl_ref"].append(float(kl_ref.item()))
                stats["approx_kl"].append(float(approx_kl.item()))
                stats["clip_fraction"].append(float(clip_frac.item()))
                stats["gradient_norm"].append(float(grad_norm.item()))

        metrics = {k: float(np.mean(v)) for k, v in stats.items()}
        returns = [float(np.sum(t["rewards"])) for t in group]
        metrics["group_return_mean"] = float(np.mean(returns))
        metrics["group_return_std"] = float(np.std(returns))
        metrics["learning_rate"] = float(self.optimizer.param_groups[0]["lr"])

        self.update_count += 1
        self.total_loss += metrics["loss"]
        return metrics
