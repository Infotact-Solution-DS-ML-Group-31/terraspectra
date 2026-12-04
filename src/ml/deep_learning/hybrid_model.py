from __future__ import annotations

import torch
from torch import Tensor, nn

from src.ml.deep_learning.config import HybridConfig
from src.ml.deep_learning.cnn3d import Compact3DCNN
from src.ml.deep_learning.vision_transformer import CompactVisionTransformer


class Hybrid3DCNNViT(nn.Module):
    def __init__(self, config: HybridConfig) -> None:
        super().__init__()
        if config.cnn.spectral_bands != config.transformer.spectral_bands:
            raise ValueError("CNN and ViT spectral band counts must match.")
        self.config = config
        self.cnn = Compact3DCNN(config.cnn)
        self.vit = CompactVisionTransformer(config.transformer)
        self.fusion = nn.Sequential(
            nn.Linear(
                config.cnn.embedding_dim + config.transformer.embedding_dim,
                config.fusion_dim,
            ),
            nn.LayerNorm(config.fusion_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
        )
        self.classifier = nn.Linear(config.fusion_dim, config.num_classes)

    def forward(self, x: Tensor) -> Tensor:
        cnn_embedding = self.cnn.embed(x)
        vit_embedding = self.vit.embed(x)
        fused = self.fusion(torch.cat((cnn_embedding, vit_embedding), dim=1))
        return self.classifier(fused)

    def embed(self, x: Tensor) -> Tensor:
        import torch
        cnn_embedding = self.cnn.embed(x)
        vit_embedding = self.vit.embed(x)
        return self.fusion(torch.cat((cnn_embedding, vit_embedding), dim=1))
