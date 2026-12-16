"""Bounded, checksum-gated non-executable VINIoT neural artifacts."""
from __future__ import annotations
import hashlib
import json
import math
import re
from pathlib import Path
import numpy as np
import torch
from src.ml.deep_learning.spectral_config import SpectralModelConfig
from src.ml.deep_learning.spectral_models import build_spectral_model
from src.ml.deep_learning.spectral_dataset import CLASS_NAMES, SPECTRAL_COLUMNS, EXPECTED_FEATURE_SHA256

FORMAT = 'safe-spectral-neural-json-v1'
MAX_BYTES = 1024 * 1024
DEFINITIONS = {'mlp': ('identity', 23, 7139), 'cnn1d': ('snv', 20, 755)}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha256(raw):
    return hashlib.sha256(raw).hexdigest()


def safe_path(path):
    path = Path(path).absolute()
    require(not any(p.is_symlink() or (hasattr(p, 'is_junction') and p.is_junction()) for p in (path, *path.parents)), 'Unsafe symbolic link or junction.')
    return path


def verified_json(path, checksum, limit=MAX_BYTES):
    path = safe_path(path)
    require(isinstance(checksum, str) and re.fullmatch(r'[0-9a-f]{64}', checksum) is not None, 'Invalid checksum.')
    require(path.is_file(), 'Artifact is unavailable.')
    with path.open('rb') as f:
        raw = f.read(limit + 1)
    require(0 < len(raw) <= limit, 'Invalid artifact size.')
    require(sha256(raw) == checksum, 'Checksum mismatch.')
    def pairs(items):
        result = {}
        for k, v in items:
            require(k not in result, 'Duplicate JSON key.')
            result[k] = v
        return result
    def bad_constant(value):
        raise ValueError('Nonfinite JSON constant.')
    return json.loads(raw.decode('utf-8'), object_pairs_hook=pairs, parse_constant=bad_constant)


def keys(value, expected):
    require(isinstance(value, dict) and set(value) == set(expected), 'Unexpected JSON fields.')


def vector(value, length):
    require(isinstance(value, list) and len(value) == length, 'Invalid vector length.')
    require(all(type(x) in (int, float) for x in value), 'Invalid numeric type.')
    try:
        a = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError('Invalid numeric vector.') from exc
    require(np.isfinite(a).all(), 'Nonfinite numeric vector.')
    return a


def validate_payload(payload):
    keys(payload, ('format','architecture','architecture_version','model_version','framework_version','mode','seed','feature_sha256','class_order','feature_columns','dropout','selected_epochs','preprocessing_state','state_dict','provenance','public_inference_eligible'))
    arch = payload['architecture']
    require(isinstance(arch, str) and arch in DEFINITIONS, 'Unsupported architecture.')
    norm, epochs, count = DEFINITIONS[arch]
    require(payload['format'] == FORMAT and payload['architecture_version'] == '1.0.0' and payload['model_version'] == '1.0.0', 'Unsupported artifact version.')
    require(payload['mode'] == 'full' and type(payload['seed']) is int and payload['seed'] == 42 and payload['dropout'] == 0.25 and type(payload['selected_epochs']) is int and payload['selected_epochs'] == epochs, 'Invalid fitting configuration.')
    require(payload['public_inference_eligible'] is False, 'Public inference must remain disabled.')
    require(payload['feature_sha256'] == EXPECTED_FEATURE_SHA256 and payload['feature_columns'] == list(SPECTRAL_COLUMNS) and payload['class_order'] == list(CLASS_NAMES), 'Dataset or feature/class order mismatch.')
    version = payload['framework_version']
    require(isinstance(version,str) and version.split('.')[:2] == str(torch.__version__).split('.')[:2], 'Incompatible PyTorch version.')
    prov = payload['provenance']
    keys(prov, ('candidate_sha256','fitting_summary_sha256','fitting_evidence_sha256','parity_reference_sha256','source_doi','training_sample_count'))
    require(prov['source_doi'] == '10.17632/b33r2dzng8.1' and type(prov['training_sample_count']) is int and prov['training_sample_count'] == 204, 'Invalid provenance.')
    for k in ('candidate_sha256','fitting_summary_sha256','fitting_evidence_sha256','parity_reference_sha256'):
        require(isinstance(prov[k],str) and re.fullmatch('[0-9a-f]{64}',prov[k]) is not None, 'Invalid provenance checksum.')
    pre = payload['preprocessing_state']
    keys(pre, ('feature_count','normalization','standardize','mean','scale'))
    require(type(pre['feature_count']) is int and pre['feature_count'] == 204 and pre['normalization'] == norm and pre['standardize'] is True, 'Invalid preprocessing configuration.')
    mean, scale = vector(pre['mean'],204), vector(pre['scale'],204)
    require(np.all(scale > 0), 'Invalid preprocessing scale.')
    # Building a model initializes weights; preserve caller RNG state.
    with torch.random.fork_rng(devices=[]):
        model = build_spectral_model(SpectralModelConfig(architecture=arch, dropout=0.25)).cpu()
    expected = model.state_dict()
    state = payload['state_dict']
    keys(state, expected)
    restored = {}
    for name, tensor in expected.items():
        row = state[name]
        keys(row, ('shape','dtype','values'))
        shape = row['shape']
        require(isinstance(shape,list) and all(type(x) is int for x in shape) and shape == list(tensor.shape) and row['dtype'] == 'float32', 'Invalid tensor shape or dtype.')
        values = vector(row['values'],tensor.numel())
        require(np.all(np.abs(values) <= np.finfo(np.float32).max), 'Float32 overflow.')
        restored[name] = torch.from_numpy(values.astype(np.float32)).reshape(tensor.shape)
    require(sum(x.numel() for x in restored.values()) == count, 'Parameter count mismatch.')
    model.load_state_dict(restored, strict=True)
    model.requires_grad_(False).eval()
    return model, mean, scale, norm


def load_neural_artifact(path, checksum):
    payload = verified_json(path, checksum)
    model, mean, scale, norm = validate_payload(payload)
    return payload, model, mean, scale, norm
