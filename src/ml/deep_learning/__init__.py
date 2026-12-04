"""Optional PyTorch architectures for TerraSpectra deep-learning experiments.

PyTorch is not imported here, keeping classical ML and backend imports usable
on environments without an optional deep-learning installation.
"""

__all__ = [
    "CNN3DConfig",
    "VisionTransformerConfig",
    "HybridConfig",
    "HyperspectralPatchDataset",
]


def __getattr__(name: str):
    if name in {"CNN3DConfig", "VisionTransformerConfig", "HybridConfig"}:
        from src.ml.deep_learning import config

        return getattr(config, name)
    if name == "HyperspectralPatchDataset":
        from src.ml.deep_learning.patch_dataset import HyperspectralPatchDataset

        return HyperspectralPatchDataset
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
