import pytest
from src.ml.export_viniot_spectral_artifacts import prepare_export,write_exclusive,read_fitting_reports
from src.ml.model_artifacts import ModelArtifactManifest
from src.ml.deep_learning.neural_artifact import sha256,load_neural_artifact


@pytest.fixture(scope='module')
def pending(): return prepare_export()


def test_fitting_pins(): assert len(read_fitting_reports())==8


def test_both_models(pending):
    assert len(pending)==2
    for manifest,raw,manifest_raw,report in pending:
        assert ModelArtifactManifest.model_validate_json(manifest_raw)==manifest
        assert sha256(raw)==manifest.artifact_checksum_sha256
        assert manifest.evaluation is None and manifest.training_sample_count==204
        assert manifest.training_status=='trained_not_validated' and not manifest.inference_eligible
        assert report['parity_passed']
        for name,n in [('training_vectors',204),('synthetic_probes',7)]:
            assert report['parity'][name]['tested_vectors']==n
            assert report['parity'][name]['prediction_mismatches']==0


def test_write_roundtrip(tmp_path,pending):
    files=[(tmp_path/m.artifact_path,raw) for m,raw,_,_ in pending]
    write_exclusive(files)
    for m,raw,_,_ in pending:
        assert load_neural_artifact(tmp_path/m.artifact_path,sha256(raw))[0]['public_inference_eligible'] is False
    with pytest.raises(FileExistsError): write_exclusive(files)
    assert all(p.read_bytes()==raw for p,raw in files)


def test_preflight_no_partial_write(tmp_path):
    a,b=tmp_path/'a',tmp_path/'b'; b.write_bytes(b'existing')
    with pytest.raises(FileExistsError): write_exclusive([(a,b'new'),(b,b'overwrite')])
    assert not a.exists() and b.read_bytes()==b'existing'
