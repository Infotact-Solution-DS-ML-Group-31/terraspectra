from dataclasses import replace
import json

import numpy as np
import pytest
import torch

from src.ml.deep_learning import final_spectral_fit as fit
from src.ml import fit_viniot_spectral_final as runner
from src.ml.deep_learning.spectral_dataset import load_spectral_dataset, build_nested_grouped_folds, EXPECTED_GROUP_COUNTS
from src.ml.deep_learning.spectral_loaders import SpectralLoaderConfig
from src.ml.deep_learning.spectral_trainer import SpectralTrainingConfig
from src.ml.deep_learning.spectral_preprocessing import normalize_spectra


@pytest.fixture(scope='module')
def dataset():
    return load_spectral_dataset()


def candidate(norm, score=.5):
    return {'normalization': norm, 'validation_folds': [
        {'fold': i, 'held_out_group': group, 'best_validation_macro_f1': score, 'best_epoch': epoch}
        for i, (group, epoch) in enumerate(zip(EXPECTED_GROUP_COUNTS, [5,1,4,2,3]), 1)]}


def test_selection_and_median():
    ranked = fit.select_final_candidate([candidate('identity'), candidate('l2', .6)], ('identity','l2'), 10)
    assert ranked[0]['normalization'] == 'l2'
    assert ranked[0]['selected_epochs'] == 3
    assert ranked[0]['mean_validation_macro_f1'] == pytest.approx(.6)


def test_tie_order():
    ranked = fit.select_final_candidate([candidate('snv'), candidate('identity')], ('identity','snv'), 10)
    assert ranked[0]['normalization'] == 'identity'


@pytest.mark.parametrize('defect', ['missing_fold','duplicate_group','duplicate_fold','nan','bad_score','bool_epoch','bad_epoch','missing_candidate','duplicate_candidate'])
def test_invalid_selection(defect):
    rows = [candidate('identity'), candidate('l2')]
    folds = rows[0]['validation_folds']
    if defect == 'missing_fold': folds.pop()
    elif defect == 'duplicate_group': folds[1]['held_out_group'] = folds[0]['held_out_group']
    elif defect == 'duplicate_fold': folds[1]['fold'] = 1
    elif defect == 'nan': folds[0]['best_validation_macro_f1'] = float('nan')
    elif defect == 'bad_score': folds[0]['best_validation_macro_f1'] = 1.1
    elif defect == 'bool_epoch': folds[0]['best_epoch'] = True
    elif defect == 'bad_epoch': folds[0]['best_epoch'] = 11
    elif defect == 'missing_candidate': rows.pop()
    elif defect == 'duplicate_candidate': rows[1] = candidate('identity')
    with pytest.raises(ValueError):
        fit.select_final_candidate(rows, ('identity','l2'), 10)


def test_five_grouped_folds(dataset):
    folds = [x.outer for x in build_nested_grouped_folds(dataset)]
    assert sorted(i for f in folds for i in f.test_indices) == list(range(204))
    assert {f.held_out_group for f in folds} == set(EXPECTED_GROUP_COUNTS)
    for f in folds:
        assert set(f.train_indices).isdisjoint(f.test_indices)
        assert {dataset.groups[i] for i in f.train_indices}.isdisjoint({f.held_out_group})


@pytest.mark.parametrize('norm', ['identity','l2','snv'])
def test_full_preprocessing_and_weights(dataset, norm):
    loader, weights, preprocessor = fit.prepare_full_training(dataset, norm, SpectralLoaderConfig())
    assert len(loader.dataset) == 204
    np.testing.assert_allclose(preprocessor.export_state()['mean'], normalize_spectra(dataset.features, norm).mean(0), rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(weights.numpy(), 204/(3*np.array([80,80,44])), rtol=1e-6)


def test_nonfinite_input(dataset):
    data = dataset.features.copy()
    data[0,0] = np.nan
    with pytest.raises(ValueError, match='Non-finite'):
        fit.prepare_full_training(replace(dataset, features=data), 'identity', SpectralLoaderConfig())


def test_modes():
    assert runner.configuration('smoke')[0] == ('identity',)
    assert runner.configuration('smoke')[1].max_epochs == 2
    assert runner.configuration('full')[0] == ('identity','l2','snv')
    assert runner.configuration('full')[1].max_epochs == 100
    assert runner.FULL_OUTPUT != runner.SMOKE_OUTPUT
    with pytest.raises(ValueError): runner.configuration('unknown')


def test_output_protection(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, 'SMOKE_OUTPUT', tmp_path)
    marker = tmp_path/'keep.txt'
    marker.write_text('preserve')
    with pytest.raises(FileExistsError): runner.run_final_fit('smoke')
    assert marker.read_text() == 'preserve'


def test_seed_rejection(dataset):
    with pytest.raises(ValueError, match='seed 42'):
        fit.fit_final_architecture(dataset, 'mlp', ('identity',), SpectralTrainingConfig(seed=123), SpectralLoaderConfig())


@pytest.fixture(scope='module')
def smoke_results(dataset):
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        return {arch: fit.fit_final_architecture(dataset, arch, ('identity',), SpectralTrainingConfig(max_epochs=1, patience=1), SpectralLoaderConfig(), progress=False) for arch in ('mlp','cnn1d')}
    finally:
        torch.set_num_threads(previous)


@pytest.mark.parametrize('arch,params', [('mlp',7139),('cnn1d',755)])
def test_smoke_architecture(dataset, smoke_results, arch, params):
    result = smoke_results[arch]
    assert result['parameter_count'] == params
    assert result['candidate_training_runs'] == 5 and result['final_refits'] == 1
    assert result['training_sample_count'] == 204
    assert result['selected_epochs'] == len(result['final_history']) == 1
    assert all(set(row) == {'epoch','train_loss'} for row in result['final_history'])
    assert result['independent_validation'] is result['public_inference_eligible'] is False
    assert sum(len(t['values']) for t in result['state_dict'].values()) == params
    parity = result['parity_reference']
    assert np.asarray(parity['preprocessed']).shape == (211,204)
    assert np.asarray(parity['logits']).shape == (211,3)
    np.testing.assert_allclose(np.asarray(parity['probabilities']).sum(1), 1, atol=1e-6, rtol=0)
    assert np.argmax(parity['logits'],axis=1).tolist() == parity['predicted_ids']
    for row in result['candidates'][0]['validation_folds']:
        indices = np.array([g != row['held_out_group'] for g in dataset.groups])
        np.testing.assert_allclose(row['preprocessing_state']['mean'], dataset.features[indices].mean(0), rtol=1e-10, atol=1e-10)
        counts = np.bincount(dataset.targets[indices], minlength=3)
        np.testing.assert_allclose(row['training_class_weights'], indices.sum()/(3*counts), rtol=1e-6)
    json.dumps(result, allow_nan=False)


def test_deterministic_refit(dataset, smoke_results):
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        second = fit.fit_final_architecture(dataset, 'mlp', ('identity',), SpectralTrainingConfig(max_epochs=1, patience=1), SpectralLoaderConfig(), progress=False)
    finally:
        torch.set_num_threads(previous)
    first = smoke_results['mlp']
    assert first['state_dict'] == second['state_dict']
    assert first['final_history'] == second['final_history']
