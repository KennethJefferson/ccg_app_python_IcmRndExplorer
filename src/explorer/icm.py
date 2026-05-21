# src/explorer/icm.py
"""Intrinsic Curiosity Module (ICM) — Pathak et al. 2017.

Encoder:        state → φ             (shared across both sub-models)
Inverse model:  [φ_t, φ_{t+1}] → â_t   (predicts action — updates encoder + inverse)
Forward model:  [φ_t, a_t] → φ̂_{t+1}   (predicts next φ — updates encoder + forward)

Intrinsic reward:  ||φ̂_{t+1} - φ_{t+1}||²  (prediction error)

Key gradient-flow rules:
  * Inverse loss back-props through encoder AND inverse model.
  * Forward  loss back-props through encoder AND forward model, but φ_{t+1}
    is detached so the encoder cannot trivially collapse the target.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim


# ---------------------------------------------------------------------------
# Encoder
# ---------------------------------------------------------------------------

class Encoder(nn.Module):
    """Encodes raw state into a compact feature vector φ."""

    def __init__(self, state_dim: int, hidden_dim: int = 64, feature_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, feature_dim),
            nn.ReLU(),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.net(state)


# ---------------------------------------------------------------------------
# Forward dynamics model
# ---------------------------------------------------------------------------

class ForwardModel(nn.Module):
    """Predicts φ_{t+1} from [φ_t, one_hot(a_t)]."""

    def __init__(self, feature_dim: int, action_dim: int, hidden_dim: int = 128):
        super().__init__()
        input_dim = feature_dim + action_dim
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, feature_dim),
        )

    def forward(self, phi_t: torch.Tensor, action_onehot: torch.Tensor) -> torch.Tensor:
        x = torch.cat([phi_t, action_onehot], dim=-1)
        return self.net(x)


# ---------------------------------------------------------------------------
# Inverse dynamics model
# ---------------------------------------------------------------------------

class InverseModel(nn.Module):
    """Predicts a_t from [φ_t, φ_{t+1}]."""

    def __init__(self, feature_dim: int, action_dim: int, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feature_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, phi_t: torch.Tensor, phi_next: torch.Tensor) -> torch.Tensor:
        x = torch.cat([phi_t, phi_next], dim=-1)
        return self.net(x)


# ---------------------------------------------------------------------------
# ICM module
# ---------------------------------------------------------------------------

class ICM(nn.Module):
    """Full ICM: encoder + forward model + inverse model.

    Training::

        icm_loss = icm.update(states, actions, next_states)
        # intrinsic_reward already available via icm.compute_intrinsic_reward()

    Intrinsic reward is the **forward prediction error** (MSE between
    predicted φ̂_{t+1} from the forward model and the actual φ_{t+1}
    produced by the encoder — but φ_{t+1} is detached as the encoder
    target so gradients only flow through φ_t).
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        enc_hidden: int = 64,
        feature_dim: int = 128,
        fwd_hidden: int = 128,
        inv_hidden: int = 64,
        lr: float = 1e-3,
        forward_loss_weight: float = 0.2,
    ):
        super().__init__()
        self.action_dim = action_dim
        self.forward_loss_weight = forward_loss_weight

        self.encoder = Encoder(state_dim, enc_hidden, feature_dim)
        self.forward_model = ForwardModel(feature_dim, action_dim, fwd_hidden)
        self.inverse_model = InverseModel(feature_dim, action_dim, inv_hidden)

        self.optimizer = optim.Adam(self.parameters(), lr=lr)

    def compute_intrinsic_reward(
        self,
        state: torch.Tensor,
        action: int,
        next_state: torch.Tensor,
    ) -> float:
        """Return curiosity reward = ||φ̂_{t+1} - φ_{t+1}||² *before* any update."""
        with torch.no_grad():
            phi_t = self.encoder(state)
            phi_next = self.encoder(next_state)
            action_oh = F.one_hot(
                torch.tensor([action], device=state.device), self.action_dim
            ).float()
            phi_next_pred = self.forward_model(phi_t, action_oh)
            reward = F.mse_loss(phi_next_pred, phi_next, reduction="mean").item()
        return reward

    def update(
        self,
        state: torch.Tensor,
        action: int,
        next_state: torch.Tensor,
    ) -> dict:
        """Perform one ICM update step. Returns loss components for logging."""
        phi_t = self.encoder(state)
        phi_next = self.encoder(next_state)

        action_tensor = torch.tensor([action], device=state.device)
        action_oh = F.one_hot(action_tensor, self.action_dim).float()

        # --- Inverse dynamics loss ---
        # Predict action from [φ_t, φ_{t+1}]; gradients through encoder + inverse.
        pred_action_logits = self.inverse_model(phi_t, phi_next)
        inv_loss = F.cross_entropy(pred_action_logits, action_tensor)

        # --- Forward dynamics loss ---
        # Predict φ_{t+1} from [φ_t, a_t]; gradients through encoder + forward.
        # Detach target φ_{t+1} so encoder cannot make the target trivial.
        phi_next_pred = self.forward_model(phi_t, action_oh)
        fwd_loss = F.mse_loss(phi_next_pred, phi_next.detach(), reduction="mean")

        total_loss = inv_loss + self.forward_loss_weight * fwd_loss

        self.optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.parameters(), 10.0)
        self.optimizer.step()

        return {
            "inv_loss": inv_loss.item(),
            "fwd_loss": fwd_loss.item(),
            "total": total_loss.item(),
        }
