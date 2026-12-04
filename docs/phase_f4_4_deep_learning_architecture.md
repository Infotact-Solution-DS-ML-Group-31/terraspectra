# Phase F4.4 — Deep-Learning Architecture

This phase implements optional PyTorch software only. It does not validate disease prediction.

## Implemented architectures

- `Compact3DCNN`: controlled 3D convolution, batch normalization, adaptive pooling and an embedding head.
- `CompactVisionTransformer`: volumetric spectral-spatial patch projection, positional embeddings, multi-head attention and a classification token.
- `Hybrid3DCNNViT`: parallel CNN and ViT embeddings fused through a normalized projection head.

All models accept `[batch, 1, spectral_bands, height, width]` and return logits.

## Status

The existing F4.3 real-data registry remains `unavailable`. Synthetic smoke-test checkpoints are explicitly marked `synthetic_smoke_test_only` and cannot be used as disease models.

Checkpoint loading uses PyTorch's restricted `weights_only` mode and requires a SHA-256 checksum supplied by a trusted registry before deserialization. Synthetic checkpoints may be loaded for software tests, but the inference interface rejects them.
