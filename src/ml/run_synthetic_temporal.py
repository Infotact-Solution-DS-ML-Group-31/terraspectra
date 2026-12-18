"""Run the F7.7–F7.8 offline synthetic temporal experiment from the repository root."""

import argparse
from pathlib import Path

from src.ml.temporal_demo.experiment import run_experiment


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42, help="Seed for the persistent scene and observation noise.")
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed/reports/synthetic_temporal"),
                        help="New directory for derived reports and figures.")
    args = parser.parse_args()
    try:
        evaluation = run_experiment(args.seed, args.output_dir)
    except (FileExistsError, ValueError) as exc:
        parser.error(str(exc))

    print(f"Synthetic temporal evidence written to {args.output_dir.resolve()}")
    for model, metrics in evaluation["metrics"].items():
        print(f"{model}: MAE {metrics['mae']:.6f}, RMSE {metrics['rmse']:.6f} (fraction units)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
