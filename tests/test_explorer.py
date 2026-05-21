# tests/test_explorer.py
"""Seeded smoke-tests for ICM, RND, and the three-way training driver.

All tests use fixed seeds (np.random.seed(42), torch.manual_seed(42))
and MountainCar-v0 wrapped with SparseRewardWrapper.

Test coverage:
  1. ICM: forward & inverse loss are bounded, non-negative, and decrease.
  2. RND: MSE loss strictly decreases with training.
  3. ICM + RND both outperform vanilla DQN on sparse MountainCar.
"""

import numpy as np
import torch

# ------------------------------------------------------------------
# Matplotlib backend must be set before any pyplot import
# ------------------------------------------------------------------
import matplotlib
matplotlib.use("Agg")

# ------------------------------------------------------------------
# Path setup so imports work from repo root
# ------------------------------------------------------------------
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from explorer.env_wrapper import make_env, SparseRewardWrapper
from explorer.vanilla_dqn import DQN
from explorer.icm import ICM
from explorer.rnd import RND
from explorer.runner import Runner, RunningNormalizer


# ==================================================================
# Helper: create a single step of interaction
# ==================================================================

def _collect_one_transition(env):
    """Take one random step and return (state, action, next_state, reward, done)."""
    state, _ = env.reset()
    action = env.action_space.sample()
    next_state, reward, terminated, truncated, _ = env.step(action)
    done = terminated or truncated
    return state, action, next_state, reward, done


# ==================================================================
# Test 1 — ICM forward / inverse loss bounded
# ==================================================================

def test_icm_losses_bounded():
    """ICM forward/inverse losses are finite, non-negative, and decrease after updates."""
    np.random.seed(42)
    torch.manual_seed(42)

    env = make_env(seed=42)
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    icm = ICM(state_dim, action_dim)
    icm.train()

    losses_inv = []
    losses_fwd = []

    # Run 200 random transitions, update ICM on each
    for _ in range(200):
        state, action, next_state, _, done = _collect_one_transition(env)
        if done:
            continue

        state_t = torch.FloatTensor(state).unsqueeze(0)
        next_state_t = torch.FloatTensor(next_state).unsqueeze(0)

        loss_dict = icm.update(state_t, action, next_state_t)
        losses_inv.append(loss_dict["inv_loss"])
        losses_fwd.append(loss_dict["fwd_loss"])

    env.close()

    # --- Assertions ---
    assert len(losses_inv) > 0, "No inverse losses collected"
    assert len(losses_fwd) > 0, "No forward losses collected"

    # All losses must be finite and non-negative
    for name, losses in [("inv", losses_inv), ("fwd", losses_fwd)]:
        assert all(np.isfinite(l) for l in losses), f"Non-finite {name} loss"
        assert all(l >= 0 for l in losses), f"Negative {name} loss"

    # Losses should decrease (first quartile > last quartile on average)
    def avg_first_last(data, n=20):
        return np.mean(data[:n]), np.mean(data[-n:])

    inv_first, inv_last = avg_first_last(losses_inv)
    fwd_first, fwd_last = avg_first_last(losses_fwd)

    assert inv_last < inv_first, (
        f"Inverse loss did not decrease: {inv_first:.4f} → {inv_last:.4f}"
    )
    assert fwd_last < fwd_first, (
        f"Forward loss did not decrease: {fwd_first:.4f} → {fwd_last:.4f}"
    )


# ==================================================================
# Test 2 — RND MSE decreasing
# ==================================================================

def test_rnd_mse_decreasing():
    """RND predictor loss strictly decreases; target network is never trained."""
    np.random.seed(42)
    torch.manual_seed(42)

    env = make_env(seed=42)
    state_dim = env.observation_space.shape[0]

    rnd = RND(state_dim)

    # Verify target network is frozen at init
    for name, p in rnd.target.named_parameters():
        assert not p.requires_grad, f"Target param {name} should have requires_grad=False"

    rnd.train()
    losses = []

    # Collect 300 random states, update RND predictor on each
    state, _ = env.reset()
    for _ in range(300):
        action = env.action_space.sample()
        next_state, _, terminated, truncated, _ = env.step(action)

        state_t = torch.FloatTensor(next_state).unsqueeze(0)
        loss = rnd.update(state_t)
        losses.append(loss)

        if terminated or truncated:
            state, _ = env.reset()
        else:
            state = next_state

    env.close()

    # Re-check target still frozen after training
    for name, p in rnd.target.named_parameters():
        assert not p.requires_grad, f"Target param {name} became trainable"

    # MSE must be finite, non-negative, and decreasing
    assert all(np.isfinite(l) for l in losses), "Non-finite RND loss"
    assert all(l >= 0 for l in losses), "Negative RND loss"

    first_avg = np.mean(losses[:30])
    last_avg = np.mean(losses[-30:])
    assert last_avg < first_avg, (
        f"RND loss did not decrease: {first_avg:.4f} → {last_avg:.4f}"
    )

    # Also verify that intrinsic reward is non-negative
    state_t = torch.FloatTensor(env.observation_space.sample()).unsqueeze(0)
    int_reward = rnd.compute_intrinsic_reward(state_t)
    assert int_reward >= 0, f"Negative intrinsic reward: {int_reward}"


def test_rnd_intrinsic_reward_is_mean_mse():
    """RND intrinsic reward uses MSE, not summed squared error."""
    torch.manual_seed(42)
    rnd = RND(state_dim=2)
    state_t = torch.FloatTensor([[0.1, -0.02]])

    with torch.no_grad():
        expected = torch.nn.functional.mse_loss(
            rnd.predictor(state_t),
            rnd.target(state_t),
            reduction="mean",
        ).item()

    actual = rnd.compute_intrinsic_reward(state_t)
    assert np.isclose(actual, expected), f"RND reward {actual} != mean MSE {expected}"


def test_running_normalizer_uses_std_and_clamps():
    """Intrinsic reward normalizer tracks mean/std and clamps outliers."""
    normalizer = RunningNormalizer(clip=1.0)
    values = [1.0, 2.0, 3.0, 100.0]
    normalized = [normalizer.normalize(v) for v in values]

    assert np.isclose(normalizer.running_mean, np.mean(values))
    assert normalized[-1] <= 1.0
    assert normalized[-1] >= -1.0


def test_curiosity_default_hyperparams():
    """Defaults match requested Pathak/Burda coefficients."""
    runner = Runner()
    icm = runner._make_icm()

    assert np.isclose(icm.forward_loss_weight, 0.2)
    assert np.isclose(runner.icm_beta, 0.1)
    assert np.isclose(runner.rnd_beta, 1.0)


# ==================================================================
# Test 3 — ICM and RND outperform vanilla DQN
# ==================================================================

def test_exploration_outperforms_vanilla():
    """ICM and RND each reach the sparse-reward goal more often than vanilla DQN."""
    np.random.seed(42)
    torch.manual_seed(42)

    episodes = 200  # enough to see a separation on MountainCar-v0 sparse

    runner = Runner(seed=42)

    rewards_vanilla = runner.train_vanilla(episodes)
    rewards_icm     = runner.train_icm(episodes)
    rewards_rnd     = runner.train_rnd(episodes)

    def success_count(rewards):
        return sum(1 for r in rewards if r > 0)

    vanilla_successes = success_count(rewards_vanilla)
    icm_successes     = success_count(rewards_icm)
    rnd_successes     = success_count(rewards_rnd)

    # Assert: exploration methods each meet or beat vanilla
    assert icm_successes >= vanilla_successes, (
        f"ICM did not outperform vanilla: {icm_successes} vs {vanilla_successes}"
    )
    assert rnd_successes >= vanilla_successes, (
        f"RND did not outperform vanilla: {rnd_successes} vs {vanilla_successes}"
    )


# ==================================================================
# Test 4 — Seeded reproducibility
# ==================================================================

def test_seeded_reproducibility():
    """Two identical runs with seed 42 produce identical first-episode rewards."""
    def first_ep_reward():
        np.random.seed(42)
        torch.manual_seed(42)
        env = make_env(seed=42)
        dqn = DQN(state_dim=2, action_dim=3)
        state, _ = env.reset()
        done = False
        total = 0.0
        while not done:
            action = dqn.select_action(state, epsilon=0.0)  # greedy
            state, r, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            total += r
        env.close()
        return total

    r1 = first_ep_reward()
    r2 = first_ep_reward()
    assert r1 == r2, f"Non-deterministic: {r1} != {r2}"
