"""Read-only endpoints for the approved synthetic spatial run."""

from fastapi import APIRouter, Depends, HTTPException, Response

from backend.app.schemas.spatial_demo import SpatialDemoEvaluation, SpatialDemoMap, SpatialDemoStatus
from backend.app.services.spatial_demo_service import (
    PROVENANCE, SpatialDemoBundle, SpatialDemoService, SpatialDemoUnavailable,
)


router = APIRouter(prefix="/spatial-demo", tags=["Synthetic Spatial Demo"])
_service = SpatialDemoService()


def get_spatial_demo_service() -> SpatialDemoService:
    return _service


def require_verified_demo(service: SpatialDemoService = Depends(get_spatial_demo_service)) -> SpatialDemoBundle:
    try:
        return service.load()
    except SpatialDemoUnavailable as exc:
        raise HTTPException(status_code=503, detail={
            "error": exc.code,
            "message": "Verified synthetic demonstration evidence is unavailable.",
            **PROVENANCE,
        }) from None


@router.get("/status", response_model=SpatialDemoStatus)
def demo_status(service: SpatialDemoService = Depends(get_spatial_demo_service)) -> SpatialDemoStatus:
    try:
        bundle = service.load()
    except SpatialDemoUnavailable as exc:
        return SpatialDemoStatus(
            **PROVENANCE, available=False, available_architectures=[],
            report_availability="missing" if exc.code == "report_missing" else "invalid",
        )
    return SpatialDemoStatus(
        **PROVENANCE, available=True, report_availability="verified",
        available_architectures=[model.architecture for model in bundle.evaluation.models.values()],
    )


@router.get("/evaluation", response_model=SpatialDemoEvaluation)
def demo_evaluation(bundle: SpatialDemoBundle = Depends(require_verified_demo)) -> SpatialDemoEvaluation:
    return bundle.evaluation


@router.get("/prediction-map", response_model=SpatialDemoMap)
def demo_prediction_map(bundle: SpatialDemoBundle = Depends(require_verified_demo)) -> SpatialDemoMap:
    return bundle.prediction_map


@router.get("/prediction-map/image", response_class=Response, responses={200: {"content": {"image/png": {}}}})
def demo_prediction_image(bundle: SpatialDemoBundle = Depends(require_verified_demo)) -> Response:
    return Response(content=bundle.image, media_type="image/png", headers={
        "X-Data-Provenance": "synthetic_only",
        "X-Scientific-Validation": "false",
        "X-Independent-Real-Validation": "false",
        "X-Public-Inference-Eligible": "false",
        "X-Content-Type-Options": "nosniff",
    })
