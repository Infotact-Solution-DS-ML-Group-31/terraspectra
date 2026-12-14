
from pathlib import Path
import json
import time

import numpy as np
import pandas as pd
import sklearn

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from src.ml.inference_runtime import (
    export_safe_classical_artifact,
    _safe_json_load,
    _validate_safe_classical_model,
    _classical_prediction,
    MAX_SAFE_CLASSICAL_ARTIFACT_BYTES,
    PUBLIC_REAL_INFERENCE_ENABLED
)

from src.ml.model_artifacts import (
    ModelArtifactManifest,
    MANIFEST_ROOT,
    ARTIFACT_ROOT,
    sha256_file
)


ROOT = Path(__file__).resolve().parents[2]

FEATURE_FILE = (
    ROOT / "data/processed/features"
    / "viniot_specimen_features.csv"
)

REPORT_DIR = ROOT / "data/processed/reports"

BASELINE_REPORT = (
    REPORT_DIR / "viniot_classical"
    / "evaluation_summary.json"
)

OUTPUT_REPORT = (
    REPORT_DIR
    / "viniot_baseline_artifact_export.json"
)

BANDS = [f"Var{i}" for i in range(9, 213)]

CLASSES = ["non", "oui", "sain"]

VERSION = "1.0.0"

RANDOM_STATE = 42


def load_training_data():

    baseline = json.loads(
        BASELINE_REPORT.read_text(encoding="utf-8")
    )

    feature_hash = sha256_file(FEATURE_FILE)

    if feature_hash != baseline["feature_sha256"]:
        raise ValueError("Feature dataset checksum mismatch.")

    df = pd.read_csv(
        FEATURE_FILE,
        encoding="utf-8"
    )

    if df.shape != (204, 213):
        raise ValueError("Unexpected dataset dimensions.")

    if df["specimen_id"].duplicated().any():
        raise ValueError("Duplicate specimen IDs.")

    if df[BANDS + ["original_label"]].isna().any().any():
        raise ValueError("Missing training data.")

    df = df.sort_values(
        "specimen_id"
    ).reset_index(drop=True)

    X = df[BANDS].to_numpy(dtype=np.float64)

    y = df["original_label"].to_numpy(dtype=str)

    if not np.isfinite(X).all():
        raise ValueError("Nonfinite spectral features.")

    if set(y) != set(CLASSES):
        raise ValueError("Unexpected class labels.")

    if df["original_label"].value_counts().to_dict() != {
        "non": 80,
        "oui": 80,
        "sain": 44
    }:
        raise ValueError("Unexpected class counts.")

    return X, y, feature_hash


def build_pipelines():

    return {
        "dummy_classifier": Pipeline([
            ("scaler", StandardScaler()),
            ("model", DummyClassifier(
                strategy="most_frequent"
            ))
        ]),

        "logistic_regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(
                C=1.0,
                max_iter=3000,
                class_weight="balanced",
                random_state=RANDOM_STATE
            ))
        ]),

        "random_forest": Pipeline([
            ("scaler", StandardScaler(
                with_mean=False,
                with_std=False
            )),
            ("model", RandomForestClassifier(
                n_estimators=300,
                class_weight="balanced",
                random_state=RANDOM_STATE,
                n_jobs=4
            ))
        ])
    }


def create_manifest(
    family,
    pipeline,
    artifact_path,
    checksum,
    feature_hash
):

    family_slug = family.replace("_", "-")

    model_id = f"viniot-{family_slug}-fitted"

    classes = [
        str(label)
        for label in pipeline.named_steps["model"].classes_
    ]

    baseline_id = f"viniot-{family_slug}-baseline"

    scaler = pipeline.named_steps["scaler"]

    scaler_mode = (
        "identity"
        if not scaler.with_mean and not scaler.with_std
        else "standard"
    )

    return ModelArtifactManifest(
        model_id=model_id,

        model_family=family,

        model_version=VERSION,

        display_name=(
            "VINIoT "
            + family.replace("_", " ").title()
            + " (fitted experimental)"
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

        training_sample_count=204,

        evaluation_sample_count=None,

        evaluation_protocol=None,

        required_spectral_bands=204,

        verified_wavelengths_required=True,

        required_wavelengths_nm=None,

        input_representation="mean_spectrum_v1",

        preprocessing_config={
            "feature_extractor": "mean_spectrum_v1",
            "scaler": "fitted_standard_scaler",
            "scaler_mode": scaler_mode,
            "feature_columns": BANDS,
            "feature_sha256": feature_hash
        },

        architecture_config={
            "configuration": "baseline",
            "related_evaluation_model_id": baseline_id,
            "related_evaluation_version": VERSION,
            "final_training_sample_count": 204
        },

        artifact_format="safe-classical-json-v1",

        artifact_path=artifact_path.name,

        artifact_checksum_sha256=checksum,

        framework="scikit-learn",

        framework_version=sklearn.__version__,

        evaluation=None,

        synthetic_data=False,

        validation_status="not_validated",

        inference_eligible=False,

        eligibility_rejection_reasons=[
            "Experimental model fitted on all 204 specimens.",
            "No independent validation of final fitted artifact.",
            "Biological plant identity remains unverified.",
            "Official class definitions require verification.",
            "Exact spectral wavelengths remain unverified.",
            "Measurement units and calibration remain unverified.",
            "Not independently reviewed or promoted.",
            "Public scientific inference remains disabled."
        ]
    )


def verify_prediction_parity(
    pipeline,
    artifact_path,
    manifest,
    X
):

    artifact = _safe_json_load(
        artifact_path,
        MAX_SAFE_CLASSICAL_ARTIFACT_BYTES,
        manifest.artifact_checksum_sha256
    )

    artifact = _validate_safe_classical_model(
        artifact,
        manifest
    )

    expected_predictions = pipeline.predict(X)

    observed_predictions = []

    observed_scores = []

    for spectrum in X:

        # Numerical verification only.
        # A one-pixel array preserves the mean spectrum
        # without pretending to be a real spatial cube.
        data = spectrum.reshape(1, 1, -1)

        label, scores, score_type = _classical_prediction(
            artifact,
            manifest,
            data,
            None
        )

        observed_predictions.append(label)

        observed_scores.append(scores)

    observed_predictions = np.asarray(
        observed_predictions,
        dtype=str
    )

    expected_predictions = np.asarray(
        expected_predictions,
        dtype=str
    )

    matches = (
        observed_predictions == expected_predictions
    )

    mismatch_count = int((~matches).sum())

    result = {
        "tested_feature_vectors": len(X),
        "matching_predictions": int(matches.sum()),
        "prediction_mismatches": mismatch_count,
        "prediction_parity": float(matches.mean()),
        "maximum_probability_difference": None,
        "probability_parity": None
    }

    if manifest.model_family != "dummy_classifier":

        expected_probabilities = pipeline.predict_proba(X)

        classes = [
            str(label)
            for label in pipeline.named_steps["model"].classes_
        ]

        actual_probabilities = np.asarray([
            [scores[label] for label in classes]
            for scores in observed_scores
        ])

        maximum_difference = float(
            np.max(np.abs(
                expected_probabilities
                - actual_probabilities
            ))
        )

        result["maximum_probability_difference"] = (
            maximum_difference
        )

        result["probability_parity"] = bool(
            np.allclose(
                expected_probabilities,
                actual_probabilities,
                rtol=1e-7,
                atol=1e-9
            )
        )

    return result


def export_models():

    start = time.perf_counter()

    print("=" * 70)
    print("VINIoT EXPERIMENTAL BASELINE ARTIFACT EXPORT")
    print("=" * 70)

    if PUBLIC_REAL_INFERENCE_ENABLED:
        raise RuntimeError(
            "Public inference must remain disabled."
        )

    X, y, feature_hash = load_training_data()

    print("Training feature matrix:", X.shape)
    print("Source feature fingerprint verified.")

    pipelines = build_pipelines()

    # Keep experimental export candidates outside the
    # discovery registry until parity checks pass.
    candidate_dir = (
        REPORT_DIR / "viniot_export_candidates"
    )

    candidate_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    results = []

    for family, pipeline in pipelines.items():

        print("\n" + "=" * 70)
        print("MODEL:", family)
        print("=" * 70)

        pipeline.fit(X, y)

        model_id = (
            "viniot-"
            + family.replace("_", "-")
            + "-fitted"
        )

        filename = f"{model_id}-{VERSION}.json"

        candidate = candidate_dir / filename

        final_artifact = ARTIFACT_ROOT / filename

        final_manifest = MANIFEST_ROOT / filename

        if final_artifact.exists() or final_manifest.exists():
            raise FileExistsError(
                f"Existing version found: {filename}"
            )

        checksum = export_safe_classical_artifact(
            pipeline,
            family,
            candidate
        )

        manifest = create_manifest(
            family,
            pipeline,
            candidate,
            checksum,
            feature_hash
        )

        parity = verify_prediction_parity(
            pipeline,
            candidate,
            manifest,
            X
        )

        passed = (
            parity["prediction_mismatches"] == 0
            and parity["probability_parity"] is not False
        )

        print("Artifact checksum:", checksum)
        print("Artifact size:", candidate.stat().st_size)
        print("Prediction parity:", parity["prediction_parity"])
        print("Mismatches:", parity["prediction_mismatches"])
        print(
            "Probability parity:",
            parity["probability_parity"]
        )
        print(
            "Maximum probability difference:",
            parity["maximum_probability_difference"]
        )

        if passed:

            ARTIFACT_ROOT.mkdir(
                parents=True,
                exist_ok=True
            )

            MANIFEST_ROOT.mkdir(
                parents=True,
                exist_ok=True
            )

            # Exclusive creation prevents overwriting
            # an existing model version.
            with final_artifact.open("xb") as handle:
                handle.write(candidate.read_bytes())

            if sha256_file(final_artifact) != checksum:
                raise ValueError(
                    "Exported artifact checksum mismatch."
                )

            with final_manifest.open(
                "x",
                encoding="utf-8"
            ) as handle:
                handle.write(
                    manifest.model_dump_json(indent=2)
                )

            print("Status: REGISTERED EXPERIMENTAL")

        else:
            print("Status: PARITY FAILED")
            print("Candidate retained outside registry.")

        results.append({
            "model_id": model_id,
            "model_family": family,
            "model_version": VERSION,
            "artifact_checksum_sha256": checksum,
            "artifact_size_bytes": candidate.stat().st_size,
            "training_sample_count": len(X),
            "parity_results": parity,
            "registered": passed,
            "validation_status": "not_validated",
            "public_inference_eligible": False
        })

    report = {
        "dataset": "VINIoT grapevine",
        "source_doi": "10.17632/b33r2dzng8.1",
        "feature_sha256": feature_hash,
        "training_sample_count": len(X),
        "spectral_feature_count": X.shape[1],
        "model_count": len(results),
        "registered_model_count": sum(
            result["registered"]
            for result in results
        ),
        "models": results,
        "sklearn_version": sklearn.__version__,
        "parity_test_scope": (
            "Numerical parity on training feature vectors; "
            "not independent predictive validation."
        ),
        "public_inference_eligible": False,
        "runtime_seconds": round(
            time.perf_counter() - start,
            2
        )
    }

    OUTPUT_REPORT.write_text(
        json.dumps(
            report,
            indent=2,
            allow_nan=False
        ),
        encoding="utf-8"
    )

    print("\n" + "=" * 70)
    print("EXPORT SUMMARY")
    print("=" * 70)

    for result in results:
        print(
            result["model_family"],
            "| Registered:",
            result["registered"]
        )

    print(
        "Registered artifacts:",
        report["registered_model_count"]
    )

    print(
        "Runtime:",
        report["runtime_seconds"],
        "seconds"
    )

    print("Public inference eligible: 0")

    print(
        "Report:",
        OUTPUT_REPORT.relative_to(ROOT)
    )


if __name__ == "__main__":
    export_models()
