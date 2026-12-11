from fastapi import APIRouter, HTTPException, Query

from backend.app.schemas.models import (
    ModelDetailResponse,
    ModelEvaluationResponse,
    ModelResponse,
    ModelStatusResponse,
)
from backend.app.services.model_service import model_service


router = APIRouter(prefix="/models", tags=["Models"])


@router.get("", response_model=list[ModelResponse])
def list_models():
    return model_service.list_models()


@router.get("/status", response_model=ModelStatusResponse)
def model_status():
    return model_service.get_status()


@router.get("/{model_id}", response_model=ModelDetailResponse)
def get_model(model_id: str, version: str | None = Query(default=None)):
    model = model_service.get_model(model_id, version)
    if model is None:
        raise HTTPException(status_code=404, detail=f"Model '{model_id}' was not found.")
    model["versions"] = sorted({
        item.get("model_version")
        for item in model_service.list_models()
        if item["model_id"] == model_id and item.get("model_version")
    })
    return model


@router.get("/{model_id}/evaluation", response_model=ModelEvaluationResponse)
def get_model_evaluation(model_id: str, version: str | None = Query(default=None)):
    evaluation = model_service.get_evaluation(model_id, version)
    if evaluation is None:
        raise HTTPException(status_code=404, detail=f"Model '{model_id}' was not found.")
    return evaluation
