# src/explorer/plot.py
"""Plot training curves — must use Agg backend for headless environments."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


# ---------------------------------------------------------------------------
# Smoothing helper
# ---------------------------------------------------------------------------

def _smooth(data: list[float], window: int = 50) -> np.ndarray:
    if len(data) < window:
        return np.array(data)
    kernel = np.ones(window) / window
    return np.convolve(data, kernel, mode="valid")


# ---------------------------------------------------------------------------
# Main plot entry-point
# ---------------------------------------------------------------------------

def plot_results(
    results: dict[str, list[float]],
    output_path: str,
    smooth_window: int = 50,
) -> None:
    """Plot extrinsic episode rewards with moving-average overlay.

    Parameters
    ----------
    results : dict
        Keys "vanilla", "icm", "rnd" → list of per-episode extrinsic rewards.
    output_path : str
        File path to save the PNG (e.g. ``output/comparison.png``).
    smooth_window : int
        Moving-average window size.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    colors = {"vanilla": "#1f77b4", "icm": "#ff7f0e", "rnd": "#2ca02c"}

    # --- Panel 1: episode rewards (raw + smoothed) ---
    ax = axes[0]
    for name, rewards in results.items():
        episodes = np.arange(len(rewards))
        color = colors.get(name, "gray")
        # Raw trace (faint)
        ax.plot(episodes, rewards, alpha=0.15, color=color)
        # Smoothed trace
        smoothed = _smooth(rewards, smooth_window)
        if len(smoothed) > 0:
            offset = len(rewards) - len(smoothed)
            ax.plot(np.arange(offset, len(rewards)), smoothed, linewidth=2, color=color, label=name)

    ax.set_xlabel("Episode")
    ax.set_ylabel("Extrinsic Reward")
    ax.set_title("Episode Rewards (smoothed)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # --- Panel 2: cumulative successes (episodes reaching the goal) ---
    ax = axes[1]
    for name, rewards in results.items():
        color = colors.get(name, "gray")
        successes = np.cumsum([1.0 if r > 0 else 0.0 for r in rewards])
        ax.plot(successes, linewidth=2, color=color, label=name)

    ax.set_xlabel("Episode")
    ax.set_ylabel("Cumulative Successes")
    ax.set_title("Cumulative Goal Reaches")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=120)
    plt.close(fig)
    print(f"Plot saved to {output_path}")
