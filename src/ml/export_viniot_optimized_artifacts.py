
"""Final group-aware VINIoT model selection and safe v2 export."""

from pathlib import Path
import json
import time

import numpy as np
import sklearn

from sklearn.metrics import f1_score, make_scorer
from sklearn.model_selection import (
    GridSearchCV,
    LeaveOneGroupOut,
    ParameterGrid,
)

from src.ml.optimize_viniot_classical import (
    load_dataset,
    build_search_spaces,
    validate_split,
    sha256_file,
    CLASSES,
    BANDS,
    N_JOBS,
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
    REPORT_DIR / "viniot_optimized_export_candidates"
)

OUTPUT_REPORT = (
    REPORT_DIR / "viniot_optimized_artifact_export.json"
)

NESTED_SUMMARY = (
    REPORT_DIR / "viniot_optimized"
    / "optimization_summary.json"
)

VERSION = "1.0.0"

FAMILIES = [
    "logistic_regression",
    "random_forest",
]


def build_verified_splits(df, X, y, groups):

    splitter = LeaveOneGroupOut()

    splits = list(
        splitter.split(X, y, groups)
    )

    if len(splits) != 5:
        raise ValueError(
            "Expected five vineyard-based folds."
        )

    coverage = np.zeros(
        len(X),
        dtype=np.int64,
    )

    fold_details = []

    for index, (train_idx, test_idx) in enumerate(
        splits, start=1
    ):

        validate_split(
            df, y, groups,
            train_idx, test_idx,
        )

        coverage[test_idx] += 1

        fold_details.append({
            "fold": index,
            "held_out_plot": str(groups[test_idx][0]),
            "training_samples": len(train_idx),
            "evaluation_samples": len(test_idx),
        })

    if not np.all(coverage == 1):
        raise ValueError(
            "Invalid cross-validation coverage."
        )

    return splits, fold_details


def describe_parameters(search, payload):

    result = {}

    preprocessing = payload["preprocessing"]

    for key, value in search.best_params_.items():

        if key == "spectral":

            result[key] = preprocessing[
                "normalization"
            ]["method"]

        elif key == "pca":

            result[key] = preprocessing[
                "dimensionality"
            ]["method"]

        elif isinstance(value, np.generic):

            result[key] = value.item()

        else:

            result[key] = value

    return result


def create_manifest(
    family,
    artifact_path,
    checksum,
    feature_hash,
    nested_hash,
    pipeline,
    payload,
    selection_parameters,
    sample_count,
):

    slug = family.replace("_", "-")

    preprocessing = payload["preprocessing"]

    classes = [
        str(label)
        for label in pipeline.steps[-1][1].classes_
    ]

    return ModelArtifactManifest(
        model_id=f"viniot-{slug}-optimized-fitted",

        model_family=family,

        model_version=VERSION,

        display_name=(
            "VINIoT "
            + family.replace("_", " ").title()
            + " (optimized fitted experimental)"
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
            "configuration": "optimized",
            "selection_protocol": "five_vineyard_logo",
            "selection_metric": "mean_macro_f1",
            "selected_parameters": selection_parameters,
            "related_evaluation_model_id": (
                f"viniot-{slug}-nested"
            ),
            "related_evaluation_version": VERSION,
            "nested_evaluation_sha256": nested_hash,
            "final_training_sample_count": sample_count,
        },

        artifact_format="safe-classical-json-v2",

        artifact_path=artifact_path.name,

        artifact_checksum_sha256=checksum,

        framework="scikit-learn",

        framework_version=sklearn.__version__,

        evaluation=None,

        synthetic_data=False,

        validation_status="not_validated",

        inference_eligible=False,

        eligibility_rejection_reasons=[
            "Experimental final model fitted on all specimens.",
            "No independent final-artifact validation.",
            "Biological plant identity remains unverified.",
            "Official disease class definitions remain unverified.",
            "Exact spectral wavelengths remain unverified.",
            "Measurement units and calibration remain unverified.",
            "No independent promotion review.",
            "Public scientific inference remains disabled.",
        ],
    )


def verify_parity(
    pipeline,
    artifact,
    manifest,
    X,
):

    expected_labels = pipeline.predict(X)

    expected_scores = pipeline.predict_proba(X)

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

        if score_type != "uncalibrated_class_probabilities":
            raise ValueError(
                "Unexpected classifier score type."
            )

        actual_labels.append(label)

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

    expected_labels = np.asarray(
        expected_labels,
        dtype=str,
    )

    mismatch_count = int(
        np.sum(expected_labels != actual_labels)
    )

    maximum_difference = float(
        np.max(
            np.abs(
                expected_scores - actual_scores
            )
        )
    )

    probability_parity = bool(
        np.allclose(
            expected_scores,
            actual_scores,
            rtol=1e-7,
            atol=1e-9,
        )
    )

    return {
        "tested_vectors": len(X),
        "matching_predictions": len(X) - mismatch_count,
        "prediction_mismatches": mismatch_count,
        "prediction_parity": float(
            np.mean(expected_labels == actual_labels)
        ),
        "probability_parity": probability_parity,
        "maximum_probability_difference": (
            maximum_difference
        ),
    }


def build_additional_inputs(X):

    # Deterministic interpolated spectra for numerical
    # verification only. These are not biological samples.

    rng = np.random.default_rng(42)

    left = rng.integers(
        0, len(X), size=100
    )

    right = rng.integers(
        0, len(X), size=100
    )

    weights = rng.uniform(
        0.1, 0.9, size=(100, 1)
    )

    return (
        weights * X[left]
        + (1.0 - weights) * X[right]
    )


def check_destinations():

    destinations = []

    for family in FAMILIES:

        slug = family.replace("_", "-")

        filename = (
            f"viniot-{slug}-optimized-fitted"
            f"-{VERSION}.json"
        )

        destinations.extend([
            CANDIDATE_DIR / filename,
            ARTIFACT_ROOT / filename,
            MANIFEST_ROOT / filename,
        ])

    destinations.append(OUTPUT_REPORT)

    for path in destinations:

        if path.exists() or path.is_symlink():

            raise FileExistsError(
                f"Existing export destination: {path}"
            )


def export_models():

    start = time.perf_counter()

    print("=" * 70)
    print("VINIoT FINAL OPTIMIZED MODEL EXPORT")
    print("=" * 70)

    if PUBLIC_REAL_INFERENCE_ENABLED:
        raise RuntimeError(
            "Public inference must remain disabled."
        )

    check_destinations()

    df, X, y, groups, feature_hash = load_dataset()

    nested_hash = sha256_file(NESTED_SUMMARY)

    splits, fold_details = build_verified_splits(
        df, X, y, groups
    )

    additional_inputs = build_additional_inputs(X)

    search_spaces = build_search_spaces()

    scorer = make_scorer(
        f1_score,
        labels=CLASSES,
        average="macro",
        zero_division=0,
    )

    CANDIDATE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    results = []

    pending_registrations = []

    for family in FAMILIES:

        model_start = time.perf_counter()

        print("\n" + "=" * 70)
        print("MODEL:", family)
        print("=" * 70)

        pipeline, grid = search_spaces[family]

        configurations = len(ParameterGrid(grid))

        print("Parameter combinations:", configurations)
        print("CV folds:", len(splits))
        print(
            "CV fits:",
            configurations * len(splits),
        )

        search = GridSearchCV(
            estimator=pipeline,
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

        fitted_pipeline = search.best_estimator_

        slug = family.replace("_", "-")

        model_id = (
            f"viniot-{slug}-optimized-fitted"
        )

        filename = (
            f"{model_id}-{VERSION}.json"
        )

        candidate = CANDIDATE_DIR / filename

        checksum = export_safe_classical_artifact_v2(
            fitted_pipeline,
            family,
            candidate,
        )

        payload = _safe_json_load(
            candidate,
            MAX_SAFE_CLASSICAL_ARTIFACT_BYTES,
            checksum,
        )

        parameters = describe_parameters(
            search,
            payload,
        )

        manifest = create_manifest(
            family,
            candidate,
            checksum,
            feature_hash,
            nested_hash,
            fitted_pipeline,
            payload,
            parameters,
            len(X),
        )

        artifact = validate_safe_classical_model_v2(
            payload,
            manifest,
        )

        training_parity = verify_parity(
            fitted_pipeline,
            artifact,
            manifest,
            X,
        )

        additional_parity = verify_parity(
            fitted_pipeline,
            artifact,
            manifest,
            additional_inputs,
        )

        passed = all(
            result["prediction_mismatches"] == 0
            and result["probability_parity"]
            for result in [
                training_parity,
                additional_parity,
            ]
        )

        preprocessing = payload["preprocessing"]

        selected_fold_scores = [
            float(
                search.cv_results_[
                    f"split{i}_test_score"
                ][search.best_index_]
            )
            for i in range(len(splits))
        ]

        print("Selected parameters:", parameters)

        print(
            "Selection CV macro F1:",
            search.best_score_,
        )

        print(
            "Classifier input features:",
            preprocessing["output_feature_count"],
        )

        print("Training parity:", training_parity)

        print("Additional input parity:", additional_parity)

        print("Artifact checksum:", checksum)

        print("Artifact bytes:", candidate.stat().st_size)

        print("Parity passed:", passed)

        result = {
            "model_id": model_id,
            "model_family": family,
            "model_version": VERSION,
            "artifact_format": "safe-classical-json-v2",
            "parameter_combinations": configurations,
            "cross_validation_fits": (
                configurations * len(splits)
            ),
            "selection_parameters": parameters,
            "selection_cv_macro_f1": float(
                search.best_score_
            ),
            "selection_fold_scores": selected_fold_scores,
            "training_sample_count": len(X),
            "input_feature_count": X.shape[1],
            "classifier_input_feature_count": preprocessing[
                "output_feature_count"
            ],
            "artifact_checksum_sha256": checksum,
            "artifact_size_bytes": candidate.stat().st_size,
            "training_vector_parity": training_parity,
            "additional_vector_parity": additional_parity,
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

    # Register only after both model candidates pass.

    if len(pending_registrations) == len(FAMILIES):

        ARTIFACT_ROOT.mkdir(
            parents=True,
            exist_ok=True,
        )

        MANIFEST_ROOT.mkdir(
            parents=True,
            exist_ok=True,
        )

        created = []

        try:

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
                        manifest.model_dump_json(indent=2)
                    )

                result["registered"] = True

        except Exception:

            # Remove only files created by this
            # registration attempt, never existing versions.

            for path in reversed(created):
                path.unlink(missing_ok=True)

            raise

    else:

        print(
            "Registration skipped: "
            "one or more candidates failed parity."
        )

    report = {
        "dataset": "VINIoT grapevine",
        "source_doi": "10.17632/b33r2dzng8.1",
        "feature_sha256": feature_hash,
        "nested_evaluation_sha256": nested_hash,
        "selection_protocol": (
            "LeaveOneGroupOut across five vineyards"
        ),
        "selection_metric": "mean_macro_f1",
        "selection_folds": fold_details,
        "training_sample_count": len(X),
        "spectral_feature_count": X.shape[1],
        "model_count": len(results),
        "registered_model_count": sum(
            result["registered"]
            for result in results
        ),
        "total_cross_validation_fits": sum(
            result["cross_validation_fits"]
            for result in results
        ),
        "final_refit_count": len(results),
        "models": results,
        "sklearn_version": sklearn.__version__,
        "scientific_limitations": [
            "Selection scores are not independent test metrics.",
            "Final models were refitted on all 204 specimens.",
            "Additional parity vectors are interpolated inputs.",
            "Numerical parity is not disease accuracy.",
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

        json.dump(
            report,
            handle,
            indent=2,
            allow_nan=False,
        )

    print("\n" + "=" * 70)
    print("OPTIMIZED EXPORT SUMMARY")
    print("=" * 70)

    for result in results:

        print(
            result["model_family"],
            "| Registered:",
            result["registered"],
        )

    print(
        "Registered optimized artifacts:",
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

    if report["registered_model_count"] != len(FAMILIES):

        raise RuntimeError(
            "Optimized export did not pass all parity checks."
        )


if __name__ == "__main__":
    export_models()
