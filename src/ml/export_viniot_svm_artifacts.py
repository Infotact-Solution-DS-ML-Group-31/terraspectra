
"""Export baseline and optimized VINIoT multiclass RBF SVM artifacts."""

import json
import time

from pathlib import Path

import numpy as np
import sklearn

from sklearn.metrics import f1_score, make_scorer
from sklearn.model_selection import GridSearchCV, ParameterGrid
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.ml.optimize_viniot_classical import (
    load_dataset,
    build_search_spaces,
    sha256_file,
    CLASSES,
    BANDS,
    N_JOBS,
)

from src.ml.export_viniot_optimized_artifacts import (
    build_verified_splits,
    build_additional_inputs,
    describe_parameters,
)

from src.ml.classical_model_v2 import (
    export_safe_classical_artifact_v2,
    validate_safe_classical_model_v2,
    predict_classical_v2,
)

from src.ml.inference_runtime import (
    _safe_json_load,
    MAX_SAFE_CLASSICAL_ARTIFACT_BYTES,
    PUBLIC_REAL_INFERENCE_ENABLED,
)

from src.ml.model_artifacts import (
    ModelArtifactManifest,
    MANIFEST_ROOT,
    ARTIFACT_ROOT,
)


ROOT = Path(__file__).resolve().parents[2]

REPORT_DIR = ROOT / "data/processed/reports"

CANDIDATE_DIR = (
    REPORT_DIR / "viniot_svm_export_candidates"
)

OUTPUT_REPORT = (
    REPORT_DIR / "viniot_svm_artifact_export.json"
)

BASELINE_SUMMARY = (
    REPORT_DIR / "viniot_classical"
    / "evaluation_summary.json"
)

NESTED_SUMMARY = (
    REPORT_DIR / "viniot_optimized"
    / "optimization_summary.json"
)

VERSION = "1.0.0"

MODEL_FAMILY = "rbf_svm"

MODEL_IDS = {
    "baseline": "viniot-rbf-svm-fitted",
    "optimized": "viniot-rbf-svm-optimized-fitted",
}


def build_baseline_pipeline():

    return Pipeline([
        ("scaler", StandardScaler()),

        ("model", SVC(
            kernel="rbf",
            C=1.0,
            gamma="scale",
            class_weight="balanced",
            decision_function_shape="ovr",
            break_ties=False,
        )),
    ])


def build_manifest(
    configuration,
    candidate,
    checksum,
    feature_hash,
    evaluation_hash,
    pipeline,
    payload,
    parameters,
    sample_count,
):

    model_id = MODEL_IDS[configuration]

    preprocessing = payload["preprocessing"]

    classifier = pipeline.steps[-1][1]

    classes = [
        str(label)
        for label in classifier.classes_
    ]

    related_evaluation_id = (
        "viniot-rbf-svm-baseline"
        if configuration == "baseline"
        else "viniot-rbf-svm-nested"
    )

    return ModelArtifactManifest(
        model_id=model_id,

        model_family=MODEL_FAMILY,

        model_version=VERSION,

        display_name=(
            f"VINIoT RBF SVM "
            f"({configuration} fitted experimental)"
        ),

        training_status="trained_not_validated",

        training_dataset_id="viniot-grapevine-specimen-v1",

        dataset_provenance=(
            "Maxime Ryckewaert, Spectral dataset of "
            "grapevine diseases, Mendeley Data V1, "
            "2022, DOI 10.17632/b33r2dzng8.1, "
            "CC BY 4.0."
        ),

        crop_species="grapevine",

        task_definition=(
            "Exploratory classification of original "
            "VINIoT labels non, oui and sain."
        ),

        disease_classes=classes,

        class_mapping={
            label: label for label in classes
        },

        training_sample_count=sample_count,

        evaluation_sample_count=None,

        evaluation_protocol=None,

        required_spectral_bands=len(BANDS),

        verified_wavelengths_required=True,

        required_wavelengths_nm=None,

        input_representation="mean_spectrum_v1",

        preprocessing_config={
            "feature_extractor": "mean_spectrum_v1",
            "scaler": "artifact_preprocessing_v2",
            "feature_columns": BANDS,
            "feature_sha256": feature_hash,
            "normalization": preprocessing[
                "normalization"
            ]["method"],
            "scaling": preprocessing[
                "scaling"
            ]["method"],
            "dimensionality": preprocessing[
                "dimensionality"
            ]["method"],
            "classifier_input_features": preprocessing[
                "output_feature_count"
            ],
        },

        architecture_config={
            "configuration": configuration,
            "kernel": "rbf",
            "multiclass_strategy": "one_vs_one",
            "decision_function_shape": "ovr",
            "break_ties": False,
            "score_type": "decision_scores",
            "selected_parameters": parameters,
            "fitted_gamma": float(classifier._gamma),
            "support_vector_count": int(
                classifier.n_support_.sum()
            ),
            "support_vectors_per_class": [
                int(value)
                for value in classifier.n_support_
            ],
            "related_evaluation_model_id": (
                related_evaluation_id
            ),
            "related_evaluation_version": VERSION,
            "related_evaluation_sha256": evaluation_hash,
            "final_training_sample_count": sample_count,
            "selection_protocol": (
                "five_vineyard_logo"
                if configuration == "optimized"
                else "fixed_baseline_parameters"
            ),
        },

        artifact_format="safe-classical-json-v2",

        artifact_path=candidate.name,

        artifact_checksum_sha256=checksum,

        framework="scikit-learn",

        framework_version=sklearn.__version__,

        evaluation=None,

        synthetic_data=False,

        validation_status="not_validated",

        inference_eligible=False,

        eligibility_rejection_reasons=[
            "Experimental model fitted on all specimens.",
            "No independent final-artifact validation.",
            "Biological plant identity remains unverified.",
            "Official disease class definitions remain unverified.",
            "Exact spectral wavelengths remain unverified.",
            "Measurement units and calibration remain unverified.",
            "SVM decision scores are not disease probabilities.",
            "No independent promotion review.",
            "Public scientific inference remains disabled.",
        ],
    )


def verify_svm_parity(
    pipeline,
    artifact,
    manifest,
    X,
):

    expected_labels = np.asarray(
        pipeline.predict(X),
        dtype=str,
    )

    expected_scores = pipeline.decision_function(X)

    classes = pipeline.steps[-1][1].classes_

    actual_labels = []
    actual_scores = []

    for spectrum in X:

        label, scores, score_type = (
            predict_classical_v2(
                artifact,
                manifest,
                spectrum,
            )
        )

        if score_type != "decision_scores":
            raise ValueError(
                "Unexpected SVM score type."
            )

        if scores is None:
            raise ValueError(
                "Missing SVM decision scores."
            )

        actual_labels.append(str(label))

        actual_scores.append([
            scores[str(name)]
            for name in classes
        ])

    actual_labels = np.asarray(
        actual_labels,
        dtype=str,
    )

    actual_scores = np.asarray(
        actual_scores,
        dtype=np.float64,
    )

    mismatches = int(
        np.sum(
            expected_labels != actual_labels
        )
    )

    score_parity = bool(
        np.allclose(
            expected_scores,
            actual_scores,
            rtol=1e-7,
            atol=1e-9,
        )
    )

    max_difference = float(
        np.max(
            np.abs(
                expected_scores - actual_scores
            )
        )
    )

    return {
        "tested_vectors": len(X),

        "matching_predictions": len(X) - mismatches,

        "prediction_mismatches": mismatches,

        "prediction_parity": float(
            np.mean(
                expected_labels == actual_labels
            )
        ),

        "decision_score_parity": score_parity,

        "maximum_decision_score_difference": (
            max_difference
        ),

        "score_type": "decision_scores",

        "scores_are_probabilities": False,
    }


def check_destinations():

    paths = [OUTPUT_REPORT]

    for model_id in MODEL_IDS.values():

        filename = (
            f"{model_id}-{VERSION}.json"
        )

        paths.extend([
            CANDIDATE_DIR / filename,
            ARTIFACT_ROOT / filename,
            MANIFEST_ROOT / filename,
        ])

    for path in paths:

        if path.exists() or path.is_symlink():

            raise FileExistsError(
                f"Existing export destination: {path}"
            )


def export_models():

    start = time.perf_counter()

    print("=" * 70)
    print("VINIoT MULTICLASS RBF SVM EXPORT")
    print("=" * 70)

    if PUBLIC_REAL_INFERENCE_ENABLED:

        raise RuntimeError(
            "Public inference must remain disabled."
        )

    check_destinations()

    df, X, y, groups, feature_hash = (
        load_dataset()
    )

    splits, fold_details = build_verified_splits(
        df, X, y, groups
    )

    additional_inputs = (
        build_additional_inputs(X)
    )

    evaluation_hashes = {
        "baseline": sha256_file(BASELINE_SUMMARY),
        "optimized": sha256_file(NESTED_SUMMARY),
    }

    CANDIDATE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    scorer = make_scorer(
        f1_score,
        labels=CLASSES,
        average="macro",
        zero_division=0,
    )

    results = []

    pending_registrations = []

    for configuration in [
        "baseline",
        "optimized",
    ]:

        model_start = time.perf_counter()

        print("\n" + "=" * 70)
        print("CONFIGURATION:", configuration)
        print("=" * 70)

        search = None

        selection_score = None

        selection_fold_scores = None

        configurations = None

        cv_fits = 0

        if configuration == "baseline":

            pipeline = build_baseline_pipeline()

            pipeline.fit(X, y)

            parameters = {
                "spectral": "identity",
                "pca": "identity",
                "classifier__C": 1.0,
                "classifier__gamma": "scale",
                "classifier__class_weight": "balanced",
            }

        else:

            estimator, grid = (
                build_search_spaces()[MODEL_FAMILY]
            )

            configurations = len(
                ParameterGrid(grid)
            )

            cv_fits = (
                configurations * len(splits)
            )

            print(
                "Parameter combinations:",
                configurations,
            )

            print("CV folds:", len(splits))

            print("CV fits:", cv_fits)

            search = GridSearchCV(
                estimator=estimator,
                param_grid=grid,
                scoring=scorer,
                cv=splits,
                refit=True,
                n_jobs=N_JOBS,
                error_score="raise",
                return_train_score=False,
                verbose=1,
            )

            search.fit(X, y)

            pipeline = search.best_estimator_

            selection_score = float(
                search.best_score_
            )

            selection_fold_scores = [
                float(
                    search.cv_results_[
                        f"split{i}_test_score"
                    ][search.best_index_]
                )
                for i in range(len(splits))
            ]

        classifier = pipeline.steps[-1][1]

        model_id = MODEL_IDS[configuration]

        filename = (
            f"{model_id}-{VERSION}.json"
        )

        candidate = CANDIDATE_DIR / filename

        checksum = (
            export_safe_classical_artifact_v2(
                pipeline,
                MODEL_FAMILY,
                candidate,
            )
        )

        payload = _safe_json_load(
            candidate,
            MAX_SAFE_CLASSICAL_ARTIFACT_BYTES,
            checksum,
        )

        if search is not None:

            parameters = describe_parameters(
                search,
                payload,
            )

        manifest = build_manifest(
            configuration=configuration,
            candidate=candidate,
            checksum=checksum,
            feature_hash=feature_hash,
            evaluation_hash=evaluation_hashes[
                configuration
            ],
            pipeline=pipeline,
            payload=payload,
            parameters=parameters,
            sample_count=len(X),
        )

        artifact = (
            validate_safe_classical_model_v2(
                payload,
                manifest,
            )
        )

        training_parity = verify_svm_parity(
            pipeline,
            artifact,
            manifest,
            X,
        )

        additional_parity = verify_svm_parity(
            pipeline,
            artifact,
            manifest,
            additional_inputs,
        )

        passed = all(
            result["prediction_mismatches"] == 0
            and result["decision_score_parity"]
            for result in [
                training_parity,
                additional_parity,
            ]
        )

        preprocessing = payload["preprocessing"]

        support_count = int(
            classifier.n_support_.sum()
        )

        print("Parameters:", parameters)

        print(
            "Selection CV macro F1:",
            selection_score,
        )

        print(
            "Classifier input features:",
            preprocessing["output_feature_count"],
        )

        print("Support vectors:", support_count)

        print(
            "Fitted gamma:",
            float(classifier._gamma),
        )

        print("Training parity:", training_parity)

        print("Additional parity:", additional_parity)

        print("Artifact checksum:", checksum)

        print(
            "Artifact bytes:",
            candidate.stat().st_size,
        )

        print("Parity passed:", passed)

        result = {
            "model_id": model_id,

            "model_family": MODEL_FAMILY,

            "model_version": VERSION,

            "configuration": configuration,

            "artifact_format": "safe-classical-json-v2",

            "parameter_combinations": configurations,

            "cross_validation_fits": cv_fits,

            "selection_parameters": parameters,

            "selection_cv_macro_f1": selection_score,

            "selection_fold_scores": (
                selection_fold_scores
            ),

            "training_sample_count": len(X),

            "input_feature_count": X.shape[1],

            "classifier_input_feature_count": (
                preprocessing["output_feature_count"]
            ),

            "support_vector_count": support_count,

            "support_vectors_per_class": [
                int(value)
                for value in classifier.n_support_
            ],

            "fitted_gamma": float(
                classifier._gamma
            ),

            "artifact_checksum_sha256": checksum,

            "artifact_size_bytes": (
                candidate.stat().st_size
            ),

            "training_vector_parity": training_parity,

            "additional_vector_parity": (
                additional_parity
            ),

            "parity_passed": passed,

            "registered": False,

            "validation_status": "not_validated",

            "public_inference_eligible": False,

            "runtime_seconds": round(
                time.perf_counter() - model_start,
                2,
            ),
        }

        results.append(result)

        if passed:

            pending_registrations.append(
                (candidate, manifest, result)
            )

    created = []

    try:

        if len(pending_registrations) == 2:

            ARTIFACT_ROOT.mkdir(
                parents=True,
                exist_ok=True,
            )

            MANIFEST_ROOT.mkdir(
                parents=True,
                exist_ok=True,
            )

            for candidate, manifest, result in (
                pending_registrations
            ):

                final_artifact = (
                    ARTIFACT_ROOT / candidate.name
                )

                final_manifest = (
                    MANIFEST_ROOT / candidate.name
                )

                with final_artifact.open("xb") as handle:

                    created.append(final_artifact)

                    handle.write(
                        candidate.read_bytes()
                    )

                if sha256_file(final_artifact) != (
                    manifest.artifact_checksum_sha256
                ):

                    raise ValueError(
                        "Registered artifact checksum mismatch."
                    )

                with final_manifest.open(
                    "x",
                    encoding="utf-8",
                ) as handle:

                    created.append(final_manifest)

                    handle.write(
                        manifest.model_dump_json(
                            indent=2
                        )
                    )

                result["registered"] = True

        else:

            print(
                "Registration skipped: "
                "one or more SVM candidates failed parity."
            )

        report = {
            "dataset": "VINIoT grapevine",

            "source_doi": "10.17632/b33r2dzng8.1",

            "feature_sha256": feature_hash,

            "evaluation_summary_sha256": (
                evaluation_hashes
            ),

            "training_sample_count": len(X),

            "spectral_feature_count": X.shape[1],

            "selection_protocol": (
                "LeaveOneGroupOut across five vineyards"
            ),

            "selection_metric": "mean_macro_f1",

            "selection_folds": fold_details,

            "model_count": len(results),

            "registered_model_count": sum(
                result["registered"]
                for result in results
            ),

            "total_cross_validation_fits": sum(
                result["cross_validation_fits"]
                for result in results
            ),

            "final_fit_count": len(results),

            "models": results,

            "sklearn_version": sklearn.__version__,

            "scientific_limitations": [
                "Final models were fitted on all 204 specimens.",
                "Selection scores are not independent test metrics.",
                "Additional parity vectors are interpolated inputs.",
                "Numerical parity is not disease accuracy.",
                "SVM decision scores are not probabilities.",
                "Independent biological validation is unavailable.",
            ],

            "public_inference_eligible": False,

            "runtime_seconds": round(
                time.perf_counter() - start,
                2,
            ),
        }

        with OUTPUT_REPORT.open(
            "x",
            encoding="utf-8",
        ) as handle:

            created.append(OUTPUT_REPORT)

            json.dump(
                report,
                handle,
                indent=2,
                allow_nan=False,
            )

    except Exception:

        # Roll back only files created by this attempt.
        # Existing model versions and candidates remain intact.

        for path in reversed(created):

            path.unlink(missing_ok=True)

        raise

    print("\n" + "=" * 70)
    print("SVM EXPORT SUMMARY")
    print("=" * 70)

    for result in results:

        print(
            result["configuration"],
            "| Registered:",
            result["registered"],
        )

    print(
        "Registered SVM artifacts:",
        report["registered_model_count"],
    )

    print(
        "Total runtime:",
        report["runtime_seconds"],
        "seconds",
    )

    print("Public inference eligible: 0")

    print(
        "Report:",
        OUTPUT_REPORT.relative_to(ROOT),
    )

    if report["registered_model_count"] != 2:

        raise RuntimeError(
            "SVM export did not pass all parity checks."
        )


if __name__ == "__main__":

    export_models()