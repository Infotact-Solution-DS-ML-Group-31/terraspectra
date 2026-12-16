"""Verify frozen final fitting evidence, export both neural models, then register."""
from __future__ import annotations
import argparse
import json
import math
import os
from pathlib import Path
import numpy as np
import torch
from src.ml.deep_learning.neural_artifact import (FORMAT, DEFINITIONS, MAX_BYTES, require, sha256, safe_path, verified_json, load_neural_artifact)
from src.ml.deep_learning.neural_runtime import predict_neural
from src.ml.deep_learning.spectral_dataset import load_spectral_dataset, SPECTRAL_COLUMNS, CLASS_NAMES
from src.ml.deep_learning.spectral_preprocessing import SpectralPreprocessor, SpectralPreprocessingConfig
from src.ml.deep_learning.spectral_loaders import calculate_class_weights
from src.ml.deep_learning.final_spectral_fit import select_final_candidate
from src.ml.fit_viniot_spectral_final import FULL_OUTPUT, verify_frozen_evaluation
from src.ml.train_viniot_spectral import json_bytes, get_source_fingerprints
from src.ml.model_artifacts import ModelArtifactManifest, ARTIFACT_ROOT, MANIFEST_ROOT
from src.ml.inference_runtime import PUBLIC_REAL_INFERENCE_ENABLED

ROOT = Path(__file__).resolve().parents[2]
OUTPUT_REPORT = FULL_OUTPUT.parent / 'viniot_spectral_artifact_export.json'
PINS = {
 'cnn1d_candidate_state.json':'69d96143f292bde274b671f04aed83d41b22db1a102ddb169126ed5656f1a455',
 'cnn1d_fitting_evidence.json':'6b86ee635644e1b957bf5673806213ffc936ab1a3e050adc58d6dc671bd2ff92',
 'cnn1d_parity_reference.json':'bcfce8ed9e524649b9ae88b506d274082764a06bedf73062e1fbda9200efa559',
 'fitting_config.json':'7a303af2ae130df135ed46961f4ef9a318b2a12924184be4d319897fa1ad59d5',
 'fitting_summary.json':'6d885f80ac7df18cff8fac880eaf2c10fff4484d49480d8c6a5b8597e7f96007',
 'mlp_candidate_state.json':'4a39f6d989531d35eb7dd6f61a7b8e3b9b62da7b434245a087a9aef33c1db4ab',
 'mlp_fitting_evidence.json':'e416b45b0830b13adc6d9b411a448cea2df1d2b0a0d20380444be97eb2eb06aa',
 'mlp_parity_reference.json':'71653cfcd31aba904ee7c2f5f09e7170fe8c7b245f861b1030e5482287ea29a9',
}


def read_fitting_reports(root=FULL_OUTPUT):
    return {name:verified_json(root/name, pin, 4*1024*1024) for name,pin in PINS.items()}


def verify_parity(loaded, dataset, reference):
    require(set(reference) == {'specimen_ids','synthetic_vectors','preprocessed','logits','probabilities','predicted_ids'}, 'Invalid parity reference fields.')
    require(reference['specimen_ids'] == list(dataset.specimen_ids), 'Parity specimen order mismatch.')
    probes = np.concatenate([np.zeros((1,204)),np.ones((1,204)),np.linspace(-1,1,204)[None,:],np.random.default_rng(42).normal(size=(4,204))])
    require(np.array_equal(probes,np.asarray(reference['synthetic_vectors'])), 'Parity probes differ.')
    raw = np.concatenate([dataset.features,probes])
    require(raw.shape == (211,204), 'Invalid parity input count.')
    model = loaded[1]
    before = {k:v.clone() for k,v in model.state_dict().items()}
    actual = predict_neural(loaded,raw,feature_columns=SPECTRAL_COLUMNS)
    repeat = predict_neural(loaded,raw,feature_columns=SPECTRAL_COLUMNS)
    require(all(np.array_equal(actual[k],repeat[k]) for k in actual), 'Repeated inference differs.')
    require(all(torch.equal(v,model.state_dict()[k]) for k,v in before.items()), 'Inference mutated model state.')
    report = {}
    for name, segment in [('training_vectors',slice(0,204)),('synthetic_probes',slice(204,211))]:
        row = {'tested_vectors':len(raw[segment])}
        for field, shape in [('preprocessed',(211,204)),('logits',(211,3)),('probabilities',(211,3))]:
            expected = np.asarray(reference[field],dtype=np.float64)
            require(expected.shape == shape and np.isfinite(expected).all(), 'Invalid parity reference array.')
            a,b = actual[field][segment],expected[segment]
            atol,rtol = (1e-6,1e-6) if field=='preprocessed' else (1e-5,1e-5)
            require(np.allclose(a,b,atol=atol,rtol=rtol), f'{name} {field} parity failed.')
            row['max_abs_'+field+'_difference'] = float(np.max(np.abs(a-b)))
        ids = reference['predicted_ids']
        require(isinstance(ids,list) and len(ids)==211 and all(type(x) is int and 0<=x<3 for x in ids), 'Invalid reference class IDs.')
        row['prediction_mismatches'] = int(np.sum(actual['predicted_ids'][segment]!=np.asarray(ids)[segment]))
        require(row['prediction_mismatches']==0,'Prediction parity failed.')
        report[name]=row
    return report


def make_manifest(arch, payload, checksum, evidence):
    norm, epochs, count = DEFINITIONS[arch]
    model_id = f'viniot-spectral-{arch}-fitted'
    return ModelArtifactManifest(model_id=model_id, model_family=f'spectral_{arch}', model_version='1.0.0',
        display_name=f'VINIoT Spectral {"MLP" if arch=="mlp" else "1D-CNN"} (fitted experimental)',
        architecture_config={'architecture':arch,'architecture_version':'1.0.0','configuration':'final_spectral','parameter_count':count,'dropout':0.25,'seed':42,'selected_epochs':epochs,'related_evaluation_model_id':f'viniot-spectral-{arch}-nested','related_evaluation_version':'1.0.0','selection_protocol':'five_fold_leave_one_vineyard_out_for_final_selection','selection_mean_macro_f1':evidence['selection_mean_macro_f1'],'fitting_provenance':payload['provenance']},
        input_dimensions=[204], training_status='trained_not_validated',training_dataset_id='viniot-grapevine-specimen-v1',
        dataset_provenance='VINIoT grapevine, DOI 10.17632/b33r2dzng8.1; 204 candidate specimen mean spectra.',crop_species='grapevine',
        task_definition='Exploratory classification of the original VINIoT labels non, oui and sain.',disease_classes=list(CLASS_NAMES),class_mapping={x:x for x in CLASS_NAMES},training_sample_count=204,
        required_spectral_bands=204,verified_wavelengths_required=True,input_representation='mean_spectrum_v1',
        preprocessing_config={'feature_extractor':'mean_spectrum_v1','feature_columns':list(SPECTRAL_COLUMNS),'feature_sha256':payload['feature_sha256'],'normalization':norm,'scaling':'standard_scaler','dimensionality':'identity','classifier_input_features':204,'scaler':'artifact_spectral_neural_v1'},
        artifact_format=FORMAT,artifact_path=f'{model_id}-1.0.0.json',artifact_checksum_sha256=checksum,framework='pytorch',framework_version=payload['framework_version'],evaluation=None,synthetic_data=False,validation_status='not_validated',inference_eligible=False,
        eligibility_rejection_reasons=['Final fit includes all 204 candidate specimens.','No independent final-artifact evaluation.','Biological identity, wavelength mapping, measurement units and calibration are unverified.','Softmax scores are uncalibrated.','No spatial or temporal disease prediction.','Public inference remains disabled.'])


def prepare_export():
    import tempfile
    require(PUBLIC_REAL_INFERENCE_ENABLED is False,'Public inference must remain disabled.')
    reports = read_fitting_reports()
    config, summary = reports['fitting_config.json'],reports['fitting_summary.json']
    require(all(summary.get(k)==v for k,v in config.items()),'Fitting configuration mismatch.')
    require(summary['mode']=='full' and summary['completed'] is True and summary['final_model_fitted'] is True and summary['completed_candidate_training_runs']==30 and summary['completed_final_refits']==2 and summary['independent_validation'] is False and summary['public_inference_eligible'] is False,'Incomplete fitting evidence.')
    require(verify_frozen_evaluation()==config['frozen_report_sha256'] and get_source_fingerprints()==config['frozen_source_sha256'],'Frozen evaluation mismatch.')
    for path,pin in config['fitting_source_sha256'].items():
        require(sha256((ROOT/path).read_bytes())==pin,'Fitting source checksum mismatch.')
    dataset=load_spectral_dataset()
    require(dataset.dataset_sha256==config['feature_sha256'],'Dataset mismatch.')
    torch.set_num_threads(config['cpu_threads'])
    pending=[]
    for arch,(norm,epochs,count) in DEFINITIONS.items():
        candidate=reports[f'{arch}_candidate_state.json']; evidence=reports[f'{arch}_fitting_evidence.json']; ref=reports[f'{arch}_parity_reference.json']; recorded=summary['models'][arch]
        for name,pin in recorded['file_sha256'].items():
            require(PINS[name]==pin,'Candidate file checksum mismatch.')
        require(candidate['format']=='spectral-final-candidate-state-v1' and candidate['architecture']==arch and evidence['architecture']==arch and evidence['parameter_count']==count and evidence['training_sample_count']==204 and evidence['seed']==42 and evidence['public_inference_eligible'] is False,'Invalid candidate identity.')
        ranked=select_final_candidate(evidence['candidates'],('identity','l2','snv'),100)
        require(ranked[0]['normalization']==norm and ranked[0]['selected_epochs']==epochs and evidence['selected_normalization']==norm and evidence['selected_epochs']==epochs and math.isclose(ranked[0]['mean_validation_macro_f1'],evidence['selection_mean_macro_f1'],abs_tol=1e-12,rel_tol=0),'Selection evidence mismatch.')
        require(len(evidence['final_history'])==epochs and [r['epoch'] for r in evidence['final_history']]==list(range(1,epochs+1)) and all(math.isfinite(r['train_loss']) and r['train_loss']>=0 for r in evidence['final_history']),'Invalid training history.')
        require(candidate['preprocessing_state']==evidence['preprocessing_state'],'Preprocessing evidence mismatch.')
        expected=SpectralPreprocessor(SpectralPreprocessingConfig(normalization=norm)).fit(dataset.features).export_state()
        for field in ('mean','scale'):
            require(np.allclose(expected[field],candidate['preprocessing_state'][field],atol=1e-12,rtol=1e-12),'Full dataset scaler mismatch.')
        require(np.array_equal(calculate_class_weights(dataset.targets).numpy(),np.asarray(evidence['class_weights'],dtype=np.float32)),'Class weights mismatch.')
        payload={**candidate,'format':FORMAT,'architecture_version':'1.0.0','model_version':'1.0.0','framework_version':config['software']['torch'],'public_inference_eligible':False,'provenance':{'candidate_sha256':PINS[f'{arch}_candidate_state.json'],'fitting_summary_sha256':PINS['fitting_summary.json'],'fitting_evidence_sha256':PINS[f'{arch}_fitting_evidence.json'],'parity_reference_sha256':PINS[f'{arch}_parity_reference.json'],'source_doi':config['source_doi'],'training_sample_count':204}}
        raw=json_bytes(payload); checksum=sha256(raw)
        require(len(raw)<=MAX_BYTES,'Artifact too large.')
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'candidate.json'; path.write_bytes(raw)
            loaded=load_neural_artifact(path,checksum)
            parity=verify_parity(loaded,dataset,ref)
        manifest=make_manifest(arch,payload,checksum,evidence)
        manifest_raw=manifest.model_dump_json(indent=2).encode('utf-8')
        report={'model_id':manifest.model_id,'artifact_sha256':checksum,'manifest_sha256':sha256(manifest_raw),'artifact_bytes':len(raw),'normalization':norm,'selected_epochs':epochs,'parameter_count':count,'parity':parity,'parity_passed':True,'public_inference_eligible':False}
        pending.append((manifest,raw,manifest_raw,report))
    require(verify_frozen_evaluation()==config['frozen_report_sha256'],'Frozen reports changed during export.')
    return pending


def write_exclusive(files):
    for path,raw in files:
        safe_path(path)
        if path.exists():
            raise FileExistsError(str(path))
    created=[]
    try:
        for path,raw in files:
            path.parent.mkdir(parents=True,exist_ok=True)
            with path.open('xb') as f:
                created.append(path); f.write(raw); f.flush(); os.fsync(f.fileno())
            require(sha256(path.read_bytes())==sha256(raw),'Written checksum mismatch.')
    except Exception:
        for path in reversed(created):
            path.unlink(missing_ok=True)
        raise


def main():
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--write',action='store_true'); args=parser.parse_args()
    pending=prepare_export()
    report={'format':FORMAT,'candidate_report_sha256':PINS,'registered_model_count':2 if args.write else 0,'models':[r for _,_,_,r in pending],'independent_validation':False,'public_inference_eligible':False,'note':'Numerical parity is not disease accuracy.'}
    if args.write:
        files=[]
        for manifest,raw,manifest_raw,_ in pending:
            files.extend([(ARTIFACT_ROOT/manifest.artifact_path,raw),(MANIFEST_ROOT/manifest.artifact_path,manifest_raw)])
        files.append((OUTPUT_REPORT,json_bytes(report)))
        write_exclusive(files)
    print(json.dumps(report,indent=2))
    print('Registered both artifacts.' if args.write else 'Dry run: no repository files written.')


if __name__=='__main__':
    main()
