from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

import torch

from src.ml.deep_learning.checkpoints import save_checkpoint
from src.ml.deep_learning.cnn3d import Compact3DCNN
from src.ml.deep_learning.config import CNN3DConfig


ROOT = Path(__file__).resolve().parents[3]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Deep-learning software smoke test; does not perform real disease training."
    )
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    if not args.smoke_test:
        print("NO-GO: real training requires a valid acquired and grouped dataset.")
        return 0

    config = CNN3DConfig(spectral_bands=16, num_classes=2)
    model = Compact3DCNN(config)
    input_tensor = torch.zeros(2, 1, 16, 8, 8)
    logits = model(input_tensor)
    loss = torch.nn.functional.cross_entropy(logits, torch.tensor([0, 1]))
    loss.backward()

    checkpoint_dir = ROOT / "data" / "processed" / "deep_learning"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = checkpoint_dir / "synthetic_cnn_smoke_test.pt"
    save_checkpoint(
        checkpoint_path,
        model=model,
        metadata={
            "architecture": "compact_3d_cnn",
            "spectral_bands": 16,
            "num_classes": 2,
            "training_status": "synthetic_smoke_test_only",
            "evaluation_status": "software_only",
            "software": {
                "python": platform.python_version(),
                "torch": torch.__version__,
                "cuda_available": torch.cuda.is_available(),
            },
        },
    )
    print(
        json.dumps(
            {
                "status": "synthetic_smoke_test_only",
                "logits_shape": list(logits.shape),
                "finite_loss": bool(torch.isfinite(loss).item()),
                "checkpoint": str(checkpoint_path),
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
