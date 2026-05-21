# src/explorer/rnd.py
"""Random Network Distillation (RND) — Burda et al. 2018.

Architecture:
  • Target network: randomly initialised, **frozen** (requires_grad_(False) at init).
  • Predictor network: trained to match the target output on every state.

Intrinsic reward:  ||f̂(s) - f(s)||²   (prediction error)
Novel states → high error → high intrinsic reward → encouraged exploration.

Key rules enforced:
  * Target network is NEVER trained — no .backward(), no .step(), no .train().
  * Only the predictor receives gradient updates.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim


# ---------------------------------------------------------------------------
# Target network (frozen)
# ---------------------------------------------------------------------------

class TargetNetwork(nn.Module):
    """Random mapping s → f(s).  Frozen — never trained."""

    def __init__(self, state_dim: int, hidden_dim: int = 128, output_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ---------------------------------------------------------------------------
# Predictor network (trained)
# ---------------------------------------------------------------------------

class PredictorNetwork(nn.Module):
    """Trained to match target-network output on every visited state."""

    def __init__(self, state_dim: int, hidden_dim: int = 128, output_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ---------------------------------------------------------------------------
# RND module
# ---------------------------------------------------------------------------

class RND(nn.Module):
    """RND exploration bonus module.

    Usage::

        rnd = RND(state_dim)
        int_reward = rnd.compute_intrinsic_reward(state_tensor)
        loss = rnd.update(state_tensor)   # only predictor updated
    """

    def __init__(
        self,
        state_dim: int,
        hidden_dim: int = 128,
        output_dim: int = 128,
        lr: float = 1e-3,
    ):
        super().__init__()

        # --- Target network: random init, frozen forever ---
        self.target = TargetNetwork(state_dim, hidden_dim, output_dim)
        for p in self.target.parameters():
            p.requires_grad_(False)

        # --- Predictor network: trained to match target output ---
        self.predictor = PredictorNetwork(state_dim, hidden_dim, output_dim)
        self.optimizer = optim.Adam(self.predictor.parameters(), lr=lr)

    def compute_intrinsic_reward(self, state: torch.Tensor) -> float:
        """Intrinsic reward = MSE between predictor(s) and frozen target(s)."""
        with torch.no_grad():
            target_features = self.target(state)
            pred_features = self.predictor(state)
            reward = F.mse_loss(pred_features, target_features, reduction="mean").item()
        return reward

    def update(self, state: torch.Tensor) -> float:
        """Train predictor on a single state to better match the target.

        Returns the loss value (scalar float) for logging.
        """
        # Target features (no grad — target is frozen)
        with torch.no_grad():
            target_features = self.target(state)

        pred_features = self.predictor(state)
        loss = F.mse_loss(pred_features, target_features, reduction="mean")

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.predictor.parameters(), 10.0)
        self.optimizer.step()

        return loss.item()
