"""Numerical spectral inference helper; callers must enforce research-only policy."""
import numpy as np
import torch
from src.ml.deep_learning.spectral_dataset import SPECTRAL_COLUMNS
from src.ml.deep_learning.spectral_preprocessing import normalize_spectra
from src.ml.deep_learning.neural_artifact import require


def predict_neural(loaded, features, *, feature_columns):
    require(tuple(feature_columns) == SPECTRAL_COLUMNS, 'Feature order mismatch.')
    payload, model, mean, scale, norm = loaded
    raw = np.asarray(features)
    require(raw.ndim == 2 and 1 <= raw.shape[0] <= 2048 and raw.shape[1] == 204 and raw.dtype.kind in 'iuf', 'Invalid spectral input.')
    with np.errstate(over='raise', invalid='raise', divide='raise'):
        transformed = ((normalize_spectra(raw, norm) - mean) / scale).astype(np.float32)
    require(np.isfinite(transformed).all(), 'Nonfinite transformed input.')
    require(not model.training, 'Model must be in eval mode.')
    with torch.inference_mode():
        logits = model(torch.from_numpy(transformed))
        probs = torch.softmax(logits, dim=1)
    require(logits.shape == (len(raw),3) and torch.isfinite(logits).all().item() and torch.isfinite(probs).all().item(), 'Invalid neural output.')
    p = probs.numpy().copy()
    ids = logits.argmax(dim=1).numpy().copy()
    require(np.all((p >= 0) & (p <= 1)) and np.allclose(p.sum(axis=1),1,atol=1e-6,rtol=0) and np.array_equal(p.argmax(axis=1),ids), 'Invalid probabilities.')
    return {'preprocessed':transformed,'logits':logits.numpy().copy(),'probabilities':p,'predicted_ids':ids}
