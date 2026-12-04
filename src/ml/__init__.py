"""Leakage-safe classical machine-learning utilities for TerraSpectra."""

from src.ml.dataset_builder import DatasetManifestError, MLRecord, build_dataset_manifest
from src.ml.feature_extraction import extract_spectrum_features
from src.ml.splitting import build_grouped_splits, validate_split_configuration
from src.ml.evaluation import calculate_binary_metrics
from src.ml.model_registry import ModelRegistryError, create_unavailable_registry

__all__ = [
    "DatasetManifestError",
    "MLRecord",
    "ModelRegistryError",
    "build_dataset_manifest",
    "build_grouped_splits",
    "calculate_binary_metrics",
    "create_unavailable_registry",
    "extract_spectrum_features",
    "validate_split_configuration",
]
