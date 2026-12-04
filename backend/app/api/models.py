from fastapi import APIRouter, HTTPException

from backend.app.services.model_service import model_service


router = APIRouter(prefix="/models", tags=["Models"])


@router.get("")
def list_models():
    return model_service.list_models()


@router.get("/status")
def model_status():
    models = model_service.list_models()
    eligible = [
        model["model_id"]
        for model in models
        if model["availability_status"] == "evaluated_on_real_data"
    ]
    return {
        "eligible_trained_model_count": len(eligible),
        "eligible_model_ids": eligible,
        "model_count": len(models),
        "scientific_inference_available": False,
    }


@router.get("/{model_id}")
def get_model(model_id: str):
    model = model_service.get_model(model_id)
    if model is None:
        raise HTTPException(status_code=404, detail=f"Model '{model_id}' was not found.")
    return model


@router.get("/{model_id}/evaluation")
def get_model_evaluation(model_id: str):
    evaluation = model_service.get_evaluation(model_id)
    if evaluation is None:
        raise HTTPException(status_code=404, detail=f"Model '{model_id}' was not found.")
    return evaluation
