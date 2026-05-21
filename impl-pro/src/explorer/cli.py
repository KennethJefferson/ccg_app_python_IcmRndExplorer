# src/explorer/cli.py
"""CLI entry-point for the ICM+RND sparse-reward explorer.

Usage::

    python -m src.explorer.cli --mode all       --episodes 500 --output output/
    python -m src.explorer.cli --mode vanilla   --episodes 500 --output output/
    python -m src.explorer.cli --mode icm       --episodes 500 --output output/
    python -m src.explorer.cli --mode rnd       --episodes 500 --output output/
"""

import argparse
import sys

from .runner import Runner


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(
        description="ICM + RND Sparse-Reward Explorer",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python -m src.explorer.cli --mode all       --episodes 500 --output ./output
  python -m src.explorer.cli --mode vanilla   --episodes 500 --output ./output
  python -m src.explorer.cli --mode icm       --episodes 500 --output ./output
  python -m src.explorer.cli --mode rnd       --episodes 500 --output ./output
        """,
    )

    parser.add_argument(
        "--mode",
        choices=["vanilla", "icm", "rnd", "all"],
        default="all",
        help="Which variant(s) to train (default: all)",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=500,
        help="Number of training episodes per variant (default: 500)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="./output",
        help="Output directory for plots and logs (default: ./output)",
    )

    args = parser.parse_args(argv)

    runner = Runner()

    if args.mode == "all":
        runner.run_all(args.episodes, args.output)
    elif args.mode == "vanilla":
        rewards = runner.train_vanilla(args.episodes, verbose=True)
        _print_summary("vanilla", rewards)
    elif args.mode == "icm":
        rewards = runner.train_icm(args.episodes, verbose=True)
        _print_summary("icm", rewards)
    elif args.mode == "rnd":
        rewards = runner.train_rnd(args.episodes, verbose=True)
        _print_summary("rnd", rewards)


def _print_summary(name: str, rewards: list[float]):
    import numpy as np
    successes = sum(1 for r in rewards if r > 0)
    avg = np.mean(rewards[-50:]) if len(rewards) >= 50 else np.mean(rewards)
    print(f"\n[{name}]  successes={successes}/{len(rewards)}  avg-last-50={avg:.4f}")


if __name__ == "__main__":
    main()
