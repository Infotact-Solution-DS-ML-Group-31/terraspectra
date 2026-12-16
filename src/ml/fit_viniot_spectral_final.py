"""Run final fitting once in an exclusive output directory; no registry writes."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import sklearn
import torch

from src.ml.deep_learning.final_spectral_fit import fit_final_architecture
from src.ml.deep_learning.spectral_dataset import load_spectral_dataset, CLASS_NAMES, SPECTRAL_COLUMNS, SOURCE_DOI
from src.ml.deep_learning.spectral_experiment import ARCHITECTURES, NORMALIZATIONS
from src.ml.deep_learning.spectral_loaders import SpectralLoaderConfig
from src.ml.deep_learning.spectral_trainer import SpectralTrainingConfig
from src.ml.train_viniot_spectral import get_source_fingerprints, json_bytes, atomic_write_bytes
from src.ml.register_viniot_spectral_evaluations import load_verified_reports

ROOT = Path(__file__).resolve().parents[2]
REPORT_ROOT = ROOT / 'data/processed/reports'
FULL_OUTPUT = REPORT_ROOT / 'viniot_spectral_final_candidates'
SMOKE_OUTPUT = REPORT_ROOT / 'viniot_spectral_final_smoke'


def configuration(mode):
    if mode == 'smoke':
        return ('identity',), SpectralTrainingConfig(max_epochs=2, patience=1)
    if mode == 'full':
        return NORMALIZATIONS, SpectralTrainingConfig()
    raise ValueError('Unsupported fitting mode.')


def verify_frozen_evaluation():
    reports = load_verified_reports()
    config = json.loads(reports['experiment_config.json'])
    if get_source_fingerprints() != config['source_fingerprints']:
        raise ValueError('Frozen evaluation source fingerprint mismatch.')
    return {name: hashlib.sha256(raw).hexdigest() for name, raw in reports.items()}


def run_final_fit(mode, cpu_threads=4):
    if type(cpu_threads) is not int or not 1 <= cpu_threads <= 16:
        raise ValueError('CPU threads must be between 1 and 16.')
    normalizations, train_config = configuration(mode)
    output = SMOKE_OUTPUT if mode == 'smoke' else FULL_OUTPUT
    if output.exists() or output.is_symlink():
        raise FileExistsError(f'Output already exists: {output}. No overwrite or resume supported.')
    if output.parent.resolve() != REPORT_ROOT.resolve():
        raise ValueError('Unexpected output location.')
    start = perf_counter()
    pins = verify_frozen_evaluation()
    dataset = load_spectral_dataset()
    torch.set_num_threads(cpu_threads)
    loader_config = SpectralLoaderConfig(batch_size=16, seed=42)
    source_paths = [Path(__file__), ROOT / 'src/ml/deep_learning/final_spectral_fit.py']
    manifest = {
        'format_version': '1.0.0', 'mode': mode, 'seed': 42,
        'source_doi': SOURCE_DOI, 'feature_sha256': dataset.dataset_sha256,
        'sample_count': dataset.sample_count, 'feature_columns': list(SPECTRAL_COLUMNS),
        'class_order': list(CLASS_NAMES), 'architectures': list(ARCHITECTURES),
        'normalizations': list(normalizations), 'training_config': asdict(train_config),
        'loader_config': asdict(loader_config), 'dropout': 0.25, 'cpu_threads': cpu_threads,
        'selection_protocol': 'five_fold_leave_one_vineyard_out_for_final_selection',
        'selection_metric': 'mean_best_validation_macro_f1', 'epoch_selection': 'median_best_epoch',
        'tie_policy': 'configured_normalization_order', 'frozen_report_sha256': pins,
        'frozen_source_sha256': get_source_fingerprints(),
        'fitting_source_sha256': {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths},
        'software': {'python': platform.python_version(), 'platform': platform.platform(),
                     'torch': str(torch.__version__), 'numpy': np.__version__, 'pandas': pd.__version__, 'sklearn': sklearn.__version__},
        'synthetic_data': False, 'independent_validation': False, 'public_inference_eligible': False,
        'verified_biological_identity': False, 'verified_wavelengths': False, 'verified_calibration': False,
        'limitations': ['Selection scores are not independent evaluation.', 'Final refits use all 204 candidate specimens.',
                        'Biological identity, wavelengths, units and calibration are unverified.',
                        'No spatial or temporal disease prediction.', 'Softmax scores are uncalibrated.',
                        'Synthetic parity probes are numerical checks only.'],
    }
    output.mkdir(parents=True, exist_ok=False)
    atomic_write_bytes(output / 'fitting_config.json', json_bytes(manifest))
    summaries = {}
    print(f'FINAL SPECTRAL FIT | mode={mode} | candidate runs={len(normalizations)*10} | refits=2', flush=True)
    for architecture in ARCHITECTURES:
        result = fit_final_architecture(dataset, architecture, normalizations, train_config, loader_config)
        # Separate candidate weights, selection evidence and direct in-memory parity reference.
        state = result.pop('state_dict')
        parity = result.pop('parity_reference')
        files = {
            f'{architecture}_candidate_state.json': {'format': 'spectral-final-candidate-state-v1', 'architecture': architecture,
                'mode': mode, 'seed': 42, 'feature_sha256': dataset.dataset_sha256,
                'class_order': list(CLASS_NAMES), 'feature_columns': list(SPECTRAL_COLUMNS),
                'dropout': 0.25, 'selected_epochs': result['selected_epochs'],
                'preprocessing_state': result['preprocessing_state'], 'state_dict': state},
            f'{architecture}_parity_reference.json': parity,
            f'{architecture}_fitting_evidence.json': result,
        }
        checksums = {}
        for name, value in files.items():
            raw = json_bytes(value)
            atomic_write_bytes(output / name, raw)
            checksums[name] = hashlib.sha256(raw).hexdigest()
        summaries[architecture] = {k: result[k] for k in ('parameter_count', 'selected_normalization', 'selected_epochs',
            'selection_mean_macro_f1', 'final_training_loss', 'candidate_training_runs', 'final_refits', 'runtime_seconds')}
        summaries[architecture]['file_sha256'] = checksums
        print(json.dumps(summaries[architecture], indent=2), flush=True)
    if verify_frozen_evaluation() != pins:
        raise RuntimeError('Frozen report fingerprints changed during fitting.')
    summary = {**manifest, 'completed': True, 'final_model_fitted': mode == 'full',
               'candidate_models_fitted': True, 'model_artifacts_exported': False,
               'completed_candidate_training_runs': sum(x['candidate_training_runs'] for x in summaries.values()),
               'completed_final_refits': sum(x['final_refits'] for x in summaries.values()),
               'models': summaries, 'runtime_seconds': round(perf_counter()-start, 3)}
    atomic_write_bytes(output / 'fitting_summary.json', json_bytes(summary))
    print(f'Completed: {output}\nPublic inference eligible: False', flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', required=True, choices=('smoke','full'))
    parser.add_argument('--cpu-threads', type=int, default=4)
    args = parser.parse_args()
    run_final_fit(args.mode, args.cpu_threads)


if __name__ == '__main__':
    main()
