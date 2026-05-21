# src/explorer/runner.py
"""Three-way training driver: vanilla DQN | ICM + DQN | RND + DQN.

Runs on sparse-reward MountainCar and compares:
  1. Vanilla DQN (extrinsic reward only)
  2. DQN + ICM intrinsic bonus
  3. DQN + RND intrinsic bonus

Seeded for reproducibility.  Extrinsic reward is tracked separately
so we always compare the same metric across methods.
"""

import copy
import random
from collections import deque

import numpy as np
import torch

from .env_wrapper import make_env
from .vanilla_dqn import DQN
from .icm import ICM
from .rnd import RND
from .plot import plot_results


# ---------------------------------------------------------------------------
# Running normalizer for intrinsic rewards (prevents explosion)
# ---------------------------------------------------------------------------

class RunningNormalizer:
    """Running mean/std normalizer with clipping for intrinsic rewards."""

    def __init__(self, eps: float = 1e-8, clip: float = 5.0):
        self.running_mean = 0.0
        self.running_m2 = 0.0
        self.eps = eps
        self.clip = clip
        self._n = 0

    def normalize(self, value: float) -> float:
        self._n += 1
        delta = value - self.running_mean
        self.running_mean += delta / self._n
        delta2 = value - self.running_mean
        self.running_m2 += delta * delta2

        if self._n < 2:
            return 0.0

        variance = self.running_m2 / (self._n - 1)
        std = float(np.sqrt(max(variance, 0.0)))
        normalized = (value - self.running_mean) / (std + self.eps)
        return float(np.clip(normalized, -self.clip, self.clip))

    def reset(self):
        self.running_mean = 0.0
        self.running_m2 = 0.0
        self._n = 0


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

class Runner:
    """Trains and compares vanilla / ICM / RND on sparse MountainCar."""

    def __init__(
        self,
        state_dim: int = 2,
        action_dim: int = 3,
        seed: int = 42,
        # DQN
        dqn_hidden: int = 128,
        dqn_lr: float = 1e-3,
        gamma: float = 0.99,
        buffer_size: int = 10_000,
        batch_size: int = 64,
        target_update_freq: int = 100,
        # ICM
        icm_beta: float = 0.1,
        icm_lr: float = 1e-3,
        # RND
        rnd_beta: float = 1.0,
        rnd_lr: float = 1e-3,
    ):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.seed = seed

        # Hyper-params (stored for factory methods)
        self._dqn_kwargs = dict(
            hidden_dim=dqn_hidden, lr=dqn_lr, gamma=gamma,
            buffer_size=buffer_size, batch_size=batch_size,
            target_update_freq=target_update_freq,
        )
        self._icm_kwargs = dict(lr=icm_lr, forward_loss_weight=0.2)
        self._rnd_kwargs = dict(lr=rnd_lr)
        self.icm_beta = icm_beta
        self.rnd_beta = rnd_beta

    # ------------------------------------------------------------------
    # Seeding helpers
    # ------------------------------------------------------------------

    def _seed_all(self):
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)

    # ------------------------------------------------------------------
    # Factory helpers
    # ------------------------------------------------------------------

    def _make_dqn(self) -> DQN:
        return DQN(self.state_dim, self.action_dim, **self._dqn_kwargs)

    def _make_icm(self) -> ICM:
        return ICM(self.state_dim, self.action_dim, **self._icm_kwargs)

    def _make_rnd(self) -> RND:
        return RND(self.state_dim, **self._rnd_kwargs)

    # ------------------------------------------------------------------
    # Epsilon schedule
    # ------------------------------------------------------------------

    @staticmethod
    def _epsilon(episode: int, total_episodes: int, eps_start: float = 1.0, eps_end: float = 0.01) -> float:
        """Linear decay over first 60 % of episodes."""
        frac = min(episode / max(1, int(total_episodes * 0.6)), 1.0)
        return eps_start + frac * (eps_end - eps_start)

    # ------------------------------------------------------------------
    # Training loops
    # ------------------------------------------------------------------

    def train_vanilla(self, episodes: int, verbose: bool = False) -> list[float]:
        """Train vanilla DQN. Returns list of extrinsic episode rewards."""
        self._seed_all()
        env = make_env(self.seed)
        dqn = self._make_dqn()
        rewards = []

        try:
            for ep in range(episodes):
                state, _ = env.reset()
                done = False
                ep_reward = 0.0
                epsilon = self._epsilon(ep, episodes)

                while not done:
                    action = dqn.select_action(state, epsilon)
                    next_state, ext_reward, terminated, truncated, _ = env.step(action)
                    done = terminated or truncated

                    # Vanilla: only extrinsic reward
                    dqn.push(state, action, ext_reward, next_state, terminated)
                    dqn.update()

                    state = next_state
                    ep_reward += ext_reward

                rewards.append(ep_reward)
                if verbose and (ep + 1) % 50 == 0:
                    avg = np.mean(rewards[-50:])
                    print(f"  [vanilla] ep {ep+1:4d}/{episodes}  avg-reward(last 50)={avg:.3f}  eps={epsilon:.3f}")
        finally:
            env.close()

        return rewards

    def train_icm(self, episodes: int, verbose: bool = False) -> list[float]:
        """Train DQN + ICM. ICM provides intrinsic reward added to extrinsic."""
        self._seed_all()
        env = make_env(self.seed)
        dqn = self._make_dqn()
        icm = self._make_icm()
        int_norm = RunningNormalizer()
        rewards = []

        try:
            for ep in range(episodes):
                state, _ = env.reset()
                done = False
                ep_reward = 0.0
                epsilon = self._epsilon(ep, episodes)

                while not done:
                    state_t = torch.FloatTensor(state).unsqueeze(0)
                    action = dqn.select_action(state, epsilon)
                    next_state, ext_reward, terminated, truncated, _ = env.step(action)
                    done = terminated or truncated

                    next_state_t = torch.FloatTensor(next_state).unsqueeze(0)

                    # Intrinsic reward from ICM (forward prediction error)
                    int_reward_raw = icm.compute_intrinsic_reward(state_t, action, next_state_t)
                    int_reward = int_norm.normalize(int_reward_raw)

                    # Combined reward
                    total_reward = ext_reward + self.icm_beta * int_reward

                    dqn.push(state, action, total_reward, next_state, terminated)
                    dqn.update()

                    # Update ICM (encoder + forward + inverse)
                    icm.update(state_t, action, next_state_t)

                    state = next_state
                    ep_reward += ext_reward  # track only extrinsic for comparison

                rewards.append(ep_reward)
                if verbose and (ep + 1) % 50 == 0:
                    avg = np.mean(rewards[-50:])
                    print(f"  [icm]    ep {ep+1:4d}/{episodes}  avg-reward(last 50)={avg:.3f}  eps={epsilon:.3f}")
        finally:
            env.close()

        return rewards

    def train_rnd(self, episodes: int, verbose: bool = False) -> list[float]:
        """Train DQN + RND. RND predictor error serves as intrinsic reward."""
        self._seed_all()
        env = make_env(self.seed)
        dqn = self._make_dqn()
        rnd = self._make_rnd()
        int_norm = RunningNormalizer()
        rewards = []

        try:
            for ep in range(episodes):
                state, _ = env.reset()
                done = False
                ep_reward = 0.0
                epsilon = self._epsilon(ep, episodes)

                while not done:
                    state_t = torch.FloatTensor(state).unsqueeze(0)
                    action = dqn.select_action(state, epsilon)
                    next_state, ext_reward, terminated, truncated, _ = env.step(action)
                    done = terminated or truncated

                    next_state_t = torch.FloatTensor(next_state).unsqueeze(0)

                    # Intrinsic reward from RND (predictor error on next_state)
                    int_reward_raw = rnd.compute_intrinsic_reward(next_state_t)
                    int_reward = int_norm.normalize(int_reward_raw)

                    # Combined reward
                    total_reward = ext_reward + self.rnd_beta * int_reward

                    dqn.push(state, action, total_reward, next_state, terminated)
                    dqn.update()

                    # Update RND predictor (try to match target on next_state)
                    rnd.update(next_state_t)

                    state = next_state
                    ep_reward += ext_reward  # track only extrinsic for comparison

                rewards.append(ep_reward)
                if verbose and (ep + 1) % 50 == 0:
                    avg = np.mean(rewards[-50:])
                    print(f"  [rnd]    ep {ep+1:4d}/{episodes}  avg-reward(last 50)={avg:.3f}  eps={epsilon:.3f}")
        finally:
            env.close()

        return rewards

    # ------------------------------------------------------------------
    # Run all three + plot
    # ------------------------------------------------------------------

    def run_all(self, episodes: int, output_dir: str, verbose: bool = True):
        """Train all three variants and save comparison plot."""
        import os
        os.makedirs(output_dir, exist_ok=True)

        if verbose:
            print(f"Training {episodes} episodes each (vanilla / ICM / RND) ...")

        rewards_vanilla = self.train_vanilla(episodes, verbose=verbose)
        rewards_icm = self.train_icm(episodes, verbose=verbose)
        rewards_rnd = self.train_rnd(episodes, verbose=verbose)

        results = {"vanilla": rewards_vanilla, "icm": rewards_icm, "rnd": rewards_rnd}

        plot_path = os.path.join(output_dir, "comparison.png")
        plot_results(results, plot_path)

        # Summary
        if verbose:
            for name, r in results.items():
                successes = sum(1 for v in r if v > 0)
                avg_last_50 = np.mean(r[-50:])
                print(f"  {name:>8}:  successes={successes}/{episodes}  avg-last-50={avg_last_50:.4f}")

        return results
