from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class CNN3DConfig:
    in_channels: int = 1
    spectral_bands: int = 204
    num_classes: int = 2
    embedding_dim: int = 64
    base_channels: int = 16
    dropout: float = 0.25


@dataclass(frozen=True)
class VisionTransformerConfig:
    spectral_bands: int = 204
    num_classes: int = 2
    embedding_dim: int = 64
    depth: int = 2
    num_heads: int = 4
    mlp_dim: int = 128
    patch_spectral: int = 16
    patch_height: int = 4
    patch_width: int = 4
    dropout: float = 0.1


@dataclass(frozen=True)
class HybridConfig:
    cnn: CNN3DConfig
    transformer: VisionTransformerConfig
    fusion_dim: int = 64
    num_classes: int = 2
    dropout: float = 0.25


def config_dict(config: object) -> dict:
    return asdict(config)
