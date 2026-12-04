from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from backend.app.services.model_service import model_service
from backend.app.services.upload_service import upload_service


router = APIRouter(prefix="/inference", tags=["Inference"])


class PredictRequest(BaseModel):
    model_id: str
    upload_id: str | None = None
    catalog_dataset_id: str | None = None


@router.post("/predict")
def predict(request: PredictRequest):
    model = model_service.get_model(request.model_id)
    if model is None:
        raise HTTPException(status_code=404, detail={"error": "model_not_found", "message": "The model ID is not recognized."})
    if model["availability_status"] != "evaluated_on_real_data":
        raise HTTPException(
            status_code=503,
            detail={
                "error": "model_unavailable",
                "model_id": request.model_id,
                "availability_status": model["availability_status"],
                "message": "No eligible real trained model is available.",
            },
        )
    if request.upload_id is not None:
        upload = upload_service.get(request.upload_id)
        if upload is None:
            raise HTTPException(status_code=404, detail={"error": "upload_not_found", "message": "Upload was not found."})
        if upload["status"] != "validated":
            raise HTTPException(status_code=422, detail={"error": "upload_not_validated", "message": "Upload validation must complete first."})
    if request.catalog_dataset_id is not None:
        raise HTTPException(status_code=422, detail={"error": "catalog_prediction_not_implemented", "message": "Catalog dataset inference requires an eligible trained model."})
    raise HTTPException(status_code=503, detail={"error": "model_unavailable", "message": "No eligible real trained model is available."})


@router.get("/results/{result_id}")
def get_result(result_id: str):
    raise HTTPException(
        status_code=404,
        detail={"error": "result_not_found", "message": "No prediction result exists because real inference is unavailable."},
    )
