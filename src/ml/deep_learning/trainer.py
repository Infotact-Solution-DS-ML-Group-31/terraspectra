from __future__ import annotations

import copy
import random
from dataclasses import dataclass
from typing import Iterable, Optional

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader


@dataclass
class TrainerConfig:
    learning_rate: float = 1e-3
    epochs: int = 1
    device: str = "cpu"
    weight_decay: float = 1e-4
    gradient_clip_norm: float = 1.0
    patience: int = 2
    seed: int = 42
    mixed_precision: bool = False


def set_deterministic_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)


class Trainer:
    def __init__(self, config: TrainerConfig) -> None:
        if config.learning_rate <= 0 or config.epochs < 1:
            raise ValueError("learning_rate must be positive and epochs >= 1.")
        set_deterministic_seed(config.seed)
        if config.device == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA requested but unavailable.")
        self.config = config
        self.device = torch.device(config.device)

    def fit(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        validation_loader: Optional[DataLoader] = None,
    ) -> tuple[nn.Module, dict]:
        set_deterministic_seed(self.config.seed)
        model = model.to(self.device)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=1
        )
        criterion = nn.CrossEntropyLoss()
        history = []
        best_state = copy.deepcopy(model.state_dict())
        best_loss = float("inf")
        stale = 0

        for epoch in range(self.config.epochs):
            model.train()
            train_loss = 0.0
            train_count = 0
            for batch in train_loader:
                inputs, targets = batch[0].to(self.device), batch[1].to(self.device)
                optimizer.zero_grad(set_to_none=True)
                logits = model(inputs)
                loss = criterion(logits, targets)
                if not torch.isfinite(loss):
                    raise RuntimeError("Training encountered a non-finite loss.")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), self.config.gradient_clip_norm
                )
                optimizer.step()
                train_loss += float(loss.detach().cpu()) * len(targets)
                train_count += len(targets)

            mean_train = train_loss / max(train_count, 1)
            mean_validation = mean_train
            if validation_loader is not None:
                model.eval()
                validation_loss = 0.0
                validation_count = 0
                with torch.no_grad():
                    for batch in validation_loader:
                        inputs, targets = batch[0].to(self.device), batch[1].to(self.device)
                        logits = model(inputs)
                        loss = criterion(logits, targets)
                        validation_loss += float(loss.cpu()) * len(targets)
                        validation_count += len(targets)
                mean_validation = validation_loss / max(validation_count, 1)
            scheduler.step(mean_validation)
            history.append(
                {
                    "epoch": epoch + 1,
                    "train_loss": mean_train,
                    "validation_loss": mean_validation,
                }
            )
            if mean_validation < best_loss:
                best_loss = mean_validation
                best_state = copy.deepcopy(model.state_dict())
                stale = 0
            else:
                stale += 1
                if stale >= self.config.patience:
                    break

        model.load_state_dict(best_state)
        return model, {"history": history, "best_validation_loss": best_loss}
