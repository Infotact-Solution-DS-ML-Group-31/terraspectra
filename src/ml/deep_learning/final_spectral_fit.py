"""Grouped selection and full-dataset refit; no independent performance claim."""
from __future__ import annotations

import math
from statistics import mean, median, stdev
from time import perf_counter

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.ml.deep_learning.spectral_config import SpectralModelConfig
from src.ml.deep_learning.spectral_dataset import (
    SpectralDataset, build_nested_grouped_folds, EXPECTED_GROUP_COUNTS,
)
from src.ml.deep_learning.spectral_experiment import NORMALIZATIONS, ARCHITECTURES
from src.ml.deep_learning.spectral_loaders import (
    SpectralLoaderConfig, prepare_spectral_fold, make_tensor_dataset,
    calculate_class_weights,
)
from src.ml.deep_learning.spectral_models import count_trainable_parameters
from src.ml.deep_learning.spectral_preprocessing import (
    SpectralPreprocessor, SpectralPreprocessingConfig,
)
from src.ml.deep_learning.spectral_trainer import (
    SpectralTrainingConfig, fit_with_validation, fit_fixed_epochs,
    validate_logits,
)


def select_final_candidate(candidates, normalization_order, max_epochs):
    order = tuple(normalization_order)
    if not order or len(set(order)) != len(order) or not set(order) <= set(NORMALIZATIONS):
        raise ValueError('Invalid normalization order.')
    if type(max_epochs) is not int or max_epochs < 1:
        raise ValueError('Invalid maximum epochs.')
    ranked = []
    seen = set()
    for candidate in candidates:
        norm = candidate['normalization']
        if norm not in order or norm in seen:
            raise ValueError('Invalid or duplicate normalization candidate.')
        seen.add(norm)
        folds = candidate['validation_folds']
        if (len(folds) != 5 or {r['held_out_group'] for r in folds} != set(EXPECTED_GROUP_COUNTS)
                or {r['fold'] for r in folds} != set(range(1, 6))):
            raise ValueError('Expected five distinct vineyard validation folds.')
        scores = [r['best_validation_macro_f1'] for r in folds]
        epochs = [r['best_epoch'] for r in folds]
        if any(type(x) not in (int, float) or not math.isfinite(x) or not 0 <= x <= 1 for x in scores):
            raise ValueError('Invalid validation macro F1.')
        if any(type(x) is not int or not 1 <= x <= max_epochs for x in epochs):
            raise ValueError('Invalid best epoch.')
        ranked.append({**candidate, 'mean_validation_macro_f1': mean(scores),
                       'std_validation_macro_f1': stdev(scores),
                       'selected_epochs': int(median(epochs))})
    if seen != set(order):
        raise ValueError('Incomplete candidate evaluation.')
    return sorted(ranked, key=lambda x: (-x['mean_validation_macro_f1'], order.index(x['normalization'])))


def prepare_full_training(dataset: SpectralDataset, normalization: str, loader_config: SpectralLoaderConfig):
    if dataset.sample_count != 204:
        raise ValueError('Expected all 204 candidate specimens.')
    preprocessor = SpectralPreprocessor(SpectralPreprocessingConfig(normalization=normalization, standardize=True))
    features = preprocessor.fit_transform(dataset.features)
    tensors = make_tensor_dataset(features, dataset.targets)
    generator = torch.Generator().manual_seed(loader_config.seed)
    loader = DataLoader(tensors, batch_size=loader_config.batch_size, shuffle=True,
                        generator=generator, num_workers=0, drop_last=False)
    return loader, calculate_class_weights(dataset.targets), preprocessor


def fit_final_architecture(dataset, architecture, normalizations, training_config, loader_config, *, progress=True):
    if architecture not in ARCHITECTURES:
        raise ValueError('Unsupported architecture.')
    if training_config.seed != 42 or loader_config.seed != 42:
        raise ValueError('Final fitting requires predetermined seed 42.')
    normalizations = tuple(normalizations)
    if not normalizations or len(set(normalizations)) != len(normalizations) or not set(normalizations) <= set(NORMALIZATIONS):
        raise ValueError('Invalid normalization candidates.')
    start = perf_counter()
    folds = [nested.outer for nested in build_nested_grouped_folds(dataset)]
    model_config = SpectralModelConfig(architecture=architecture, dropout=0.25)
    candidates = []
    for norm in normalizations:
        rows = []
        for fold in folds:
            prepared = prepare_spectral_fold(dataset, fold, SpectralPreprocessingConfig(normalization=norm), loader_config)
            result = fit_with_validation(model_config, training_config, prepared.train_loader,
                                         prepared.evaluation_loader, prepared.class_weights)
            row = dict(fold=fold.fold, held_out_group=fold.held_out_group,
                       train_count=prepared.train_count, validation_count=prepared.evaluation_count,
                       best_epoch=result.best_epoch, epochs_completed=result.epochs_completed,
                       best_validation_macro_f1=result.best_validation_macro_f1,
                       stopped_early=result.stopped_early, history=result.history,
                       training_class_weights=prepared.class_weights.tolist(),
                       preprocessing_state=prepared.preprocessor.export_state())
            rows.append(row)
            if progress:
                print(f'{architecture} | {norm} | {fold.held_out_group} | F1={result.best_validation_macro_f1:.4f} | epoch={result.best_epoch}', flush=True)
        candidates.append(dict(normalization=norm, validation_folds=rows))
    ranked = select_final_candidate(candidates, normalizations, training_config.max_epochs)
    selected = ranked[0]
    loader, weights, preprocessor = prepare_full_training(dataset, selected['normalization'], loader_config)
    result = fit_fixed_epochs(model_config, training_config, loader, weights, epochs=selected['selected_epochs'])
    if result.best_validation_macro_f1 is not None or result.epochs_completed != selected['selected_epochs']:
        raise RuntimeError('Unexpected final refit result.')
    # Capture direct in-memory references for later export parity, NOT evaluation.
    raw = np.concatenate([dataset.features, np.zeros((1,204)), np.ones((1,204)),
                          np.linspace(-1,1,204)[None,:], np.random.default_rng(42).normal(size=(4,204))])
    transformed = preprocessor.transform(raw)
    result.model.eval()
    with torch.inference_mode():
        logits = result.model(torch.from_numpy(transformed))
        validate_logits(logits, len(raw))
        probabilities = torch.softmax(logits, dim=1)
    state = {}
    for name, tensor in result.model.state_dict().items():
        if tensor.dtype != torch.float32 or not torch.isfinite(tensor).all():
            raise RuntimeError('Unexpected model state tensor.')
        state[name] = {'shape': list(tensor.shape), 'dtype': 'float32', 'values': tensor.detach().cpu().reshape(-1).tolist()}
    return {
        'architecture': architecture, 'seed': 42, 'dropout': 0.25,
        'parameter_count': count_trainable_parameters(result.model),
        'selected_normalization': selected['normalization'], 'selected_epochs': selected['selected_epochs'],
        'selection_mean_macro_f1': selected['mean_validation_macro_f1'], 'candidates': ranked,
        'training_sample_count': dataset.sample_count, 'class_weights': weights.tolist(),
        'preprocessing_state': preprocessor.export_state(), 'final_history': result.history,
        'final_training_loss': result.history[-1]['train_loss'], 'state_dict': state,
        'parity_reference': {'specimen_ids': list(dataset.specimen_ids), 'synthetic_vectors': raw[204:].tolist(),
                             'preprocessed': transformed.tolist(), 'logits': logits.tolist(),
                             'probabilities': probabilities.tolist(), 'predicted_ids': logits.argmax(dim=1).tolist()},
        'candidate_training_runs': len(normalizations)*5, 'final_refits': 1,
        'runtime_seconds': round(perf_counter()-start, 3),
        'independent_validation': False, 'public_inference_eligible': False,
        'training_status': 'trained_not_validated', 'validation_status': 'not_validated',
    }
