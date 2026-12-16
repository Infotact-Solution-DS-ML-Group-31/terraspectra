import copy
import json
import numpy as np
import pytest
import torch
from src.ml.deep_learning.neural_artifact import FORMAT, DEFINITIONS, validate_payload, load_neural_artifact, sha256, verified_json
from src.ml.deep_learning.neural_runtime import predict_neural
from src.ml.deep_learning.spectral_config import SpectralModelConfig
from src.ml.deep_learning.spectral_models import build_spectral_model
from src.ml.deep_learning.spectral_dataset import CLASS_NAMES,SPECTRAL_COLUMNS,EXPECTED_FEATURE_SHA256


@pytest.fixture(params=['mlp','cnn1d'])
def payload(request):
    arch=request.param; norm,epochs,_=DEFINITIONS[arch]
    model=build_spectral_model(SpectralModelConfig(architecture=arch))
    return dict(format=FORMAT,architecture=arch,architecture_version='1.0.0',model_version='1.0.0',framework_version=str(torch.__version__),mode='full',seed=42,feature_sha256=EXPECTED_FEATURE_SHA256,class_order=list(CLASS_NAMES),feature_columns=list(SPECTRAL_COLUMNS),dropout=.25,selected_epochs=epochs,public_inference_eligible=False,preprocessing_state=dict(feature_count=204,normalization=norm,standardize=True,mean=[0.]*204,scale=[1.]*204),state_dict={k:dict(shape=list(v.shape),dtype='float32',values=v.flatten().tolist()) for k,v in model.state_dict().items()},provenance={**{k:'a'*64 for k in ('candidate_sha256','fitting_summary_sha256','fitting_evidence_sha256','parity_reference_sha256')},'source_doi':'10.17632/b33r2dzng8.1','training_sample_count':204})


def test_roundtrip(payload,tmp_path):
    path=tmp_path/'model.json'; raw=json.dumps(payload).encode(); path.write_bytes(raw)
    loaded=load_neural_artifact(path,sha256(raw)); model=loaded[1]
    assert not model.training
    for k,v in model.state_dict().items():
        assert v.flatten().tolist()==payload['state_dict'][k]['values']
    x=np.random.default_rng(42).normal(size=(4,204))
    a=predict_neural(loaded,x,feature_columns=SPECTRAL_COLUMNS); b=predict_neural(loaded,x,feature_columns=SPECTRAL_COLUMNS)
    assert np.array_equal(a['logits'],b['logits']); assert np.allclose(a['probabilities'].sum(axis=1),1)
    with pytest.raises(ValueError,match='Feature order'):
        predict_neural(loaded,x,feature_columns=SPECTRAL_COLUMNS[::-1])
    x[0,0]=np.nan
    with pytest.raises(ValueError): predict_neural(loaded,x,feature_columns=SPECTRAL_COLUMNS)


@pytest.mark.parametrize('field,value',[('architecture','unknown'),('format','pickle'),('mode','smoke'),('seed',True),('class_order',['oui','non','sain']),('feature_columns',[]),('framework_version','0.0'),('public_inference_eligible',True)])
def test_invalid_metadata(payload,field,value):
    payload[field]=value
    with pytest.raises(ValueError): validate_payload(payload)


@pytest.mark.parametrize('defect',['missing','extra','shape','dtype','nan','overflow','bool','scale'])
def test_invalid_tensors(payload,defect):
    state=payload['state_dict']; name=next(iter(state)); tensor=state[name]
    if defect=='missing': del state[name]
    elif defect=='extra': state['unexpected']=copy.deepcopy(tensor)
    elif defect=='shape': tensor['shape']=[1]
    elif defect=='dtype': tensor['dtype']='float64'
    elif defect=='nan': tensor['values'][0]=float('nan')
    elif defect=='overflow': tensor['values'][0]=1e100
    elif defect=='bool': tensor['values'][0]=True
    else: payload['preprocessing_state']['scale'][0]=0
    with pytest.raises(ValueError): validate_payload(payload)


@pytest.mark.parametrize('raw',[b'{',b'{"a":1,"a":2}',b'{"a":NaN}'])
def test_bad_json(tmp_path,raw):
    p=tmp_path/'bad.json'; p.write_bytes(raw)
    with pytest.raises(ValueError): verified_json(p,sha256(raw))


def test_checksum_and_size(tmp_path):
    p=tmp_path/'data.json'; p.write_bytes(b'{}')
    with pytest.raises(ValueError,match='Checksum mismatch'): verified_json(p,'0'*64)
    with pytest.raises(ValueError,match='size'): verified_json(p,sha256(b'{}'),1)


def test_symlink(tmp_path):
    p=tmp_path/'data.json'; p.write_bytes(b'{}'); link=tmp_path/'link.json'
    try: link.symlink_to(p)
    except OSError: pytest.skip('Symbolic link creation unavailable.')
    with pytest.raises(ValueError,match='Unsafe'): verified_json(link,sha256(b'{}'))
