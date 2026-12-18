"""Run the offline F7.4 synthetic spatial experiment from the repository root."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from src.ml.deep_learning.spatial_experiment import SpatialExperimentConfig, run_experiment


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--output-dir", type=Path, help="New directory for reports and synthetic checkpoints.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--noise-std", type=float, default=0.015)
    parser.add_argument("--max-epochs", type=int, help="Defaults to 1 for smoke and 10 for full.")
    args = parser.parse_args()
    default_name = "synthetic_spatial_smoke" if args.mode == "smoke" else "synthetic_spatial"
    output = args.output_dir or Path("data/processed/reports") / default_name
    if output.exists():
        parser.error(f"Output directory already exists. Choose a new directory: {output}")
    try:
        settings = SpatialExperimentConfig(args.mode, args.seed, args.threads, args.noise_std, args.max_epochs)
    except ValueError as exc:
        parser.error(str(exc))
    torch.set_num_interop_threads(1)
    result = run_experiment(settings, output)
    print(f"Synthetic-only {args.mode} run completed in {result['total_seconds']:.2f} seconds.")
    print(f"Reports and checkpoints written to {output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
