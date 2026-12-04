from __future__ import annotations

from pathlib import Path
from typing import Optional

from src.ml.model_registry import unified_model_registry


class ModelService:
    def list_models(self) -> list[dict]:
        return unified_model_registry()

    def get_model(self, model_id: str) -> Optional[dict]:
        return next(
            (model for model in unified_model_registry() if model["model_id"] == model_id),
            None,
        )

    def get_evaluation(self, model_id: str) -> Optional[dict]:
        model = self.get_model(model_id)
        if model is None:
            return None
        return {
            "model_id": model_id,
            "evaluation_status": model["evaluation_status"],
            "metrics": None,
            "reason": "No real disease evaluation is available.",
            "synthetic_metrics_are_not_reported": True,
        }


model_service = ModelService()
