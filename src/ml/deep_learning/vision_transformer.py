from __future__ import annotations

import torch
from torch import Tensor, nn

from src.ml.deep_learning.config import VisionTransformerConfig


class TransformerBlock(nn.Module):
    def __init__(self, embedding_dim: int, num_heads: int, mlp_dim: int, dropout: float) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(embedding_dim)
        self.attention = nn.MultiheadAttention(
            embedding_dim, num_heads, dropout=dropout, batch_first=True
        )
        self.norm2 = nn.LayerNorm(embedding_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embedding_dim, mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, embedding_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: Tensor) -> Tensor:
        normalized = self.norm1(x)
        attended, _ = self.attention(normalized, normalized, normalized, need_weights=False)
        x = x + attended
        return x + self.mlp(self.norm2(x))


class CompactVisionTransformer(nn.Module):
    """Compact ViT using spectral-spatial volumetric convolutional patch projection."""

    def __init__(self, config: VisionTransformerConfig) -> None:
        super().__init__()
        if config.num_classes <= 1 or config.spectral_bands <= 0:
            raise ValueError("spectral_bands must be positive and num_classes >= 2.")
        if config.num_heads <= 0 or config.embedding_dim <= 0:
            raise ValueError("embedding_dim and num_heads must be positive.")
        self.config = config
        self.patch_projection = nn.Conv3d(
            1,
            config.embedding_dim,
            kernel_size=(config.patch_spectral, config.patch_height, config.patch_width),
            stride=(config.patch_spectral, config.patch_height, config.patch_width),
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, config.embedding_dim))
        self.positional_embedding = nn.Parameter(
            torch.zeros(1, 1025, config.embedding_dim)
        )
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    config.embedding_dim,
                    config.num_heads,
                    config.mlp_dim,
                    config.dropout,
                )
                for _ in range(config.depth)
            ]
        )
        self.norm = nn.LayerNorm(config.embedding_dim)
        self.classifier = nn.Linear(config.embedding_dim, config.num_classes)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.positional_embedding, std=0.02)

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 5:
            raise ValueError(f"Expected [batch, 1, spectral, height, width], got {tuple(x.shape)}.")
        if x.shape[2] != self.config.spectral_bands:
            raise ValueError(
                f"Expected {self.config.spectral_bands} spectral bands, got {x.shape[2]}."
            )
        projected = self.patch_projection(x).flatten(2).transpose(1, 2)
        cls = self.cls_token.expand(x.shape[0], -1, -1)
        tokens = torch.cat((cls, projected), dim=1)
        if tokens.shape[1] > self.positional_embedding.shape[1]:
            raise ValueError(
                f"Patch grid produced {tokens.shape[1]} tokens, exceeding supported maximum "
                f"{self.positional_embedding.shape[1]}."
            )
        tokens = tokens + self.positional_embedding[:, :tokens.shape[1], :]
        for block in self.blocks:
            tokens = block(tokens)
        embedding = self.norm(tokens[:, 0])
        return self.classifier(embedding)

    def embed(self, x: Tensor) -> Tensor:
        projected = self.patch_projection(x).flatten(2).transpose(1, 2)
        cls = self.cls_token.expand(x.shape[0], -1, -1)
        tokens = torch.cat((cls, projected), dim=1)
        tokens = tokens + self.positional_embedding[:, :tokens.shape[1], :]
        for block in self.blocks:
            tokens = block(tokens)
        return self.norm(tokens[:, 0])
