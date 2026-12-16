from __future__ import annotations

from pathlib import Path

from src.ml.model_registry import unified_model_registry


class ModelService:
    def __init__(self, manifest_root: Path | None = None) -> None:
        self.manifest_root = manifest_root

    def _registry(self) -> tuple[list[dict], list[dict[str, str]]]:
        return unified_model_registry(
            manifest_root=self.manifest_root,
            include_discovery_errors=True,
        )

    def list_models(self) -> list[dict]:
        return self._registry()[0]

    def get_model(self, model_id: str, version: str | None = None) -> dict | None:
        matches = [
            model for model in self.list_models()
            if model["model_id"] == model_id
            and (version is None or model.get("model_version") == version)
        ]
        if not matches:
            return None
        if version is not None or len(matches) == 1:
            return matches[0]
        return max(matches, key=lambda model: model.get("model_version") or "")

    def get_evaluation(self, model_id: str, version: str | None = None) -> dict | None:
        model = self.get_model(model_id, version)
        if model is None:
            return None
        evidence = model.get("evaluation")
        if evidence:
            return {
                "model_id": model_id,
                "model_version": model.get("model_version"),
                "evaluation_status": model["evaluation_status"],
                "metrics": evidence.get("metrics"),
                "confusion_matrix": evidence.get("confusion_matrix"),
                "confusion_matrix_labels": evidence.get("confusion_matrix_labels"),
                "evaluation_sample_count": evidence.get("evaluation_sample_count"),
                "independent_biological_group_count": evidence.get("independent_biological_group_count"),
                "dataset_id": evidence.get("dataset_id"),
                "dataset_domain": evidence.get("dataset_domain"),
                "protocol": evidence.get("protocol"),
                "training_curves": evidence.get("training_curves"),
                "aggregation_method": evidence.get("aggregation_method"),
                "evaluation_seed_count": evidence.get("evaluation_seed_count"),
                "evaluation_prediction_count": evidence.get("evaluation_prediction_count"),
                "evaluation_seeds": evidence.get("evaluation_seeds"),
                "seed_metrics": evidence.get("seed_metrics"),
                "seed_confusion_matrices": evidence.get("seed_confusion_matrices"),
                "seed_macro_f1_std": evidence.get("seed_macro_f1_std"),
                "reason": (
                    "Synthetic fixture metrics describe software behavior only, not agricultural performance."
                    if model.get("synthetic_data") else None
                ),
                "synthetic_metrics_are_not_reported": bool(model.get("synthetic_data")),
                "comparison_compatible": False,
            }
        return {
            "model_id": model_id,
            "model_version": model.get("model_version"),
            "evaluation_status": model["evaluation_status"],
            "metrics": None,
            "confusion_matrix": None,
            "confusion_matrix_labels": None,
            "evaluation_sample_count": None,
            "independent_biological_group_count": None,
            "dataset_id": None,
            "dataset_domain": None,
            "protocol": None,
            "training_curves": None,
            "aggregation_method": None,
            "evaluation_seed_count": None,
            "evaluation_prediction_count": None,
            "evaluation_seeds": None,
            "seed_metrics": None,
            "seed_confusion_matrices": None,
            "seed_macro_f1_std": None,
            "reason": (
                "Synthetic evaluation evidence is not reported as agricultural performance."
                if model.get("synthetic_data")
                else "No real disease evaluation is available."
            ),
            "synthetic_metrics_are_not_reported": bool(model.get("synthetic_data")),
            "comparison_compatible": False,
        }

    def get_status(self) -> dict:
        models, errors = self._registry()
        eligible = [
            model["model_id"] for model in models
            if model.get("availability_status") == "evaluated_on_real_data"
            and model.get("inference_eligible") is True
        ]
        return {
            "eligible_trained_model_count": len(eligible),
            "eligible_model_ids": eligible,
            "model_count": len(models),
            "model_family_count": len({
                model.get("model_family", model.get("architecture_type"))
                for model in models
            }),
            "trained_model_count": sum(
                not model.get("synthetic_data")
                and model.get("training_status") in {"trained_not_validated", "evaluated_on_real_data"}
                for model in models
            ),
            "evaluated_model_count": sum(
                not model.get("synthetic_data")
                and model.get("evaluation_status") == "evaluated"
                for model in models
            ),
            "synthetic_model_count": sum(bool(model.get("synthetic_data")) for model in models),
            "unavailable_model_count": sum(
                model.get("artifact_availability") != "verified" for model in models
            ),
            "invalid_manifest_count": len(errors),
            "invalid_manifests": errors,
            "scientific_inference_available": False,
        }


model_service = ModelService()
