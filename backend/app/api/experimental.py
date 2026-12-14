
"""Restricted VINIoT experimental prediction API."""

from __future__ import annotations

import os

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    status,
)

from backend.app.schemas.experimental import (
    ExperimentalDatasetStatus,
    ExperimentalModelSummary,
    ExperimentalSpecimenSummary,
    ExperimentalPredictRequest,
    ExperimentalPredictionResult,
)

from backend.app.services.experimental_prediction_service import (
    ExperimentalPredictionService,
    ExperimentalPredictionError,
    experimental_prediction_service,
)


router = APIRouter(
    prefix="/experimental/viniot",
    tags=["VINIoT Experimental Prediction"],
)


EXPERIMENTAL_ENV_VARIABLE = (
    "TERRASPECTRA_ENABLE_VINIOT_EXPERIMENTS"
)


def experimental_api_enabled() -> bool:

    return (
        os.environ.get(
            EXPERIMENTAL_ENV_VARIABLE,
            "",
        ).strip().lower()
        == "true"
    )


def require_experimental_api() -> None:

    if not experimental_api_enabled():

        raise HTTPException(
            status_code=(
                status.HTTP_503_SERVICE_UNAVAILABLE
            ),
            detail={
                "error": "experimental_api_disabled",
                "message": (
                    "VINIoT experimental prediction "
                    "is disabled in this deployment."
                ),
            },
        )


def get_experimental_service(
) -> ExperimentalPredictionService:

    return experimental_prediction_service


def translate_service_error(
    exc: ExperimentalPredictionError,
) -> HTTPException:

    return HTTPException(
        status_code=exc.status_code,
        detail={
            "error": exc.code,
            "message": str(exc),
        },
    )


@router.get(
    "/status",
    response_model=ExperimentalDatasetStatus,
    dependencies=[
        Depends(require_experimental_api),
    ],
)
def get_dataset_status(
    service: ExperimentalPredictionService = Depends(
        get_experimental_service
    ),
) -> ExperimentalDatasetStatus:

    try:

        return service.dataset_status()

    except ExperimentalPredictionError as exc:

        raise translate_service_error(exc) from exc


@router.get(
    "/models",
    response_model=list[ExperimentalModelSummary],
    dependencies=[
        Depends(require_experimental_api),
    ],
)
def get_experimental_models(
    service: ExperimentalPredictionService = Depends(
        get_experimental_service
    ),
) -> list[ExperimentalModelSummary]:

    try:

        return service.list_models()

    except ExperimentalPredictionError as exc:

        raise translate_service_error(exc) from exc


@router.get(
    "/specimens",
    response_model=list[ExperimentalSpecimenSummary],
    dependencies=[
        Depends(require_experimental_api),
    ],
)
def get_experimental_specimens(
    service: ExperimentalPredictionService = Depends(
        get_experimental_service
    ),
) -> list[ExperimentalSpecimenSummary]:

    try:

        return service.list_specimens()

    except ExperimentalPredictionError as exc:

        raise translate_service_error(exc) from exc


@router.post(
    "/predict",
    response_model=ExperimentalPredictionResult,
    dependencies=[
        Depends(require_experimental_api),
    ],
)
def predict_experimental(
    request: ExperimentalPredictRequest,
    service: ExperimentalPredictionService = Depends(
        get_experimental_service
    ),
) -> ExperimentalPredictionResult:

    try:

        return service.predict(request)

    except ExperimentalPredictionError as exc:

        raise translate_service_error(exc) from exc
