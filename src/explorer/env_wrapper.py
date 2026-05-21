# src/explorer/env_wrapper.py
"""Sparse-reward wrapper for MountainCar — only +1 when the goal flag is reached."""

import gymnasium as gym


class SparseRewardWrapper(gym.Wrapper):
    """Wraps MountainCar-v0 so extrinsic reward is 0 everywhere except at the goal.

    Goal condition: car position >= 0.5  → reward = +1.0, else 0.
    """

    GOAL_POSITION = 0.5

    def __init__(self, env: gym.Env):
        super().__init__(env)

    def step(self, action):
        obs, _reward, terminated, truncated, info = self.env.step(action)
        if obs[0] >= self.GOAL_POSITION:
            reward = 1.0
        else:
            reward = 0.0
        return obs, reward, terminated, truncated, info


def make_env(seed: int = 42) -> gym.Env:
    """Create a seeded, sparse-reward MountainCar environment."""
    env = gym.make("MountainCar-v0")
    env.reset(seed=seed)
    env.action_space.seed(seed)
    env.observation_space.seed(seed)
    env = SparseRewardWrapper(env)
    return env
