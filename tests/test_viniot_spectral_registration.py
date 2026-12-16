
import copy

import json

import pytest

from src.ml.model_artifacts import (
    ModelArtifactManifest,
)

from src.ml.register_viniot_spectral_evaluations import (
    REPORT_ROOT,
    REPORT_PINS,
    read_verified_report,
    create_manifests,
    register_manifests,
)


@pytest.fixture(scope="module")
def manifests():

    return create_manifests()


def test_report_fingerprints():

    for name in REPORT_PINS:

        raw = read_verified_report(name)

        assert len(raw) > 0


def test_unknown_report_rejected():

    with pytest.raises(
        ValueError,
        match="Unknown report",
    ):

        read_verified_report(
            "unknown.json"
        )


def test_modified_report_rejected(
    tmp_path,
):

    name = "evaluation_summary.json"

    raw = (
        REPORT_ROOT / name
    ).read_bytes()

    (tmp_path / name).write_bytes(
        raw + b"\n"
    )

    with pytest.raises(
        ValueError,
        match="fingerprint mismatch",
    ):

        read_verified_report(
            name,
            tmp_path,
        )


def test_expected_manifest_count(manifests):

    assert len(manifests) == 2


def test_expected_model_ids(manifests):

    assert {

        item.model_id

        for item in manifests

    } == {

        "viniot-spectral-mlp-nested",

        "viniot-spectral-cnn1d-nested",
    }


@pytest.mark.parametrize(
    "family,parameters,f1",
    [

        (
            "spectral_mlp",
            7139,
            0.6651620712457932,
        ),

        (
            "spectral_cnn1d",
            755,
            0.4702260980408628,
        ),
    ],
)
def test_model_metrics(
    manifests,
    family,
    parameters,
    f1,
):

    manifest = next(

        item

        for item in manifests

        if item.model_family == family
    )

    assert manifest.architecture_config[
        "parameter_count"
    ] == parameters

    assert manifest.evaluation.metrics.macro_f1 == (
        pytest.approx(f1)
    )


def test_evaluation_provenance(manifests):

    for manifest in manifests:

        assert manifest.training_sample_count is None

        assert manifest.evaluation_sample_count == 204

        assert manifest.training_status == (
            "evaluated_on_real_data"
        )

        evidence = manifest.evaluation

        assert evidence.evaluation_sample_count == 204

        assert evidence.evaluation_prediction_count == 612

        assert evidence.evaluation_seed_count == 3

        assert evidence.evaluation_seeds == [
            42, 123, 2026
        ]

        assert (
            evidence.independent_biological_group_count
            is None
        )

        assert evidence.confusion_matrix is None


def test_seed_confusion_matrices(manifests):

    for manifest in manifests:

        matrices = (
            manifest.evaluation.seed_confusion_matrices
        )

        assert set(matrices) == {
            "42", "123", "2026"
        }

        for matrix in matrices.values():

            assert [
                sum(row)
                for row in matrix
            ] == [80, 80, 44]

            assert sum(
                map(sum, matrix)
            ) == 204


def test_no_fitted_artifact(manifests):

    for manifest in manifests:

        assert manifest.artifact_path is None

        assert manifest.artifact_format is None

        assert manifest.artifact_checksum_sha256 is None


def test_public_inference_disabled(manifests):

    for manifest in manifests:

        assert manifest.validation_status == (
            "not_validated"
        )

        assert manifest.inference_eligible is False

        assert manifest.synthetic_data is False


def test_report_provenance(manifests):

    for manifest in manifests:

        assert manifest.preprocessing_config[
            "evaluation_report_sha256"
        ] == REPORT_PINS


def test_manifest_registration(
    tmp_path,
    manifests,
):

    paths = register_manifests(
        manifests,
        tmp_path,
    )

    assert len(paths) == 2

    assert len(
        list(tmp_path.glob("*.json"))
    ) == 2

    for path, expected in zip(
        paths,
        manifests,
    ):

        restored = (
            ModelArtifactManifest.model_validate_json(
                path.read_bytes()
            )
        )

        assert restored == expected


def test_registration_is_idempotent(
    tmp_path,
    manifests,
):

    paths = register_manifests(
        manifests,
        tmp_path,
    )

    before = {

        path.name: path.read_bytes()

        for path in paths
    }

    register_manifests(
        manifests,
        tmp_path,
    )

    after = {

        path.name: path.read_bytes()

        for path in paths
    }

    assert before == after


def test_different_existing_manifest_rejected(
    tmp_path,
    manifests,
):

    paths = register_manifests(
        manifests,
        tmp_path,
    )

    payload = json.loads(
        paths[0].read_bytes()
    )

    payload["display_name"] = (
        "Different model name"
    )

    paths[0].write_text(

        json.dumps(payload),

        encoding="utf-8",
    )

    with pytest.raises(

        ValueError,

        match="Existing manifest differs",
    ):

        register_manifests(
            manifests,
            tmp_path,
        )
