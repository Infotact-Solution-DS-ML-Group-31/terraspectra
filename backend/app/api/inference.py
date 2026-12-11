from fastapi import APIRouter, HTTPException

from backend.app.schemas.inference import PredictionResult, PredictRequest
from backend.app.services.inference_service import (
    InferenceServiceError,
    inference_service,
)
from backend.app.services.model_service import model_service
from src.ml.inference_runtime import (
    InferenceRuntimeError,
    PUBLIC_REAL_INFERENCE_ENABLED,
)


router = APIRouter(prefix="/inference", tags=["Inference"])


@router.post("/predict", response_model=PredictionResult)
def predict(request: PredictRequest):
    model = model_service.get_model(request.model_id, request.model_version)
    if model is None:
        raise HTTPException(
            status_code=404,
            detail={"error": "model_not_found", "message": "The model ID or version is not recognized."},
        )
    if (
        not PUBLIC_REAL_INFERENCE_ENABLED
        or model.get("inference_eligible") is not True
        or model.get("availability_status") != "evaluated_on_real_data"
        or model.get("synthetic_data") is True
    ):
        raise HTTPException(
            status_code=503,
            detail={
                "error": "model_unavailable",
                "model_id": request.model_id,
                "model_version": model.get("model_version"),
                "availability_status": model.get("availability_status"),
                "eligibility_rejection_reasons": model.get("eligibility_rejection_reasons", []),
                "message": "No independently reviewed, eligible real model is available for public inference.",
            },
        )
    effective_request = request
    if request.model_version is None:
        effective_request = request.model_copy(update={"model_version": model.get("model_version")})
    try:
        return inference_service.predict(effective_request)
    except InferenceServiceError as exc:
        raise HTTPException(
            status_code=exc.status_code,
            detail={"error": exc.code, "message": str(exc)},
        ) from exc
    except InferenceRuntimeError as exc:
        status = 422 if exc.code == "incompatible_input" else 503
        raise HTTPException(
            status_code=status,
            detail={"error": exc.code, "message": str(exc)},
        ) from exc


@router.get("/results/{result_id}", response_model=PredictionResult)
def get_result(result_id: str):
    try:
        result = inference_service.get_public_result(result_id)
    except InferenceServiceError as exc:
        raise HTTPException(
            status_code=exc.status_code,
            detail={"error": exc.code, "message": str(exc)},
        ) from exc
    if result is None:
        raise HTTPException(
            status_code=404,
            detail={"error": "result_not_found", "message": "No public real-model prediction result exists for this ID."},
        )
    return result
