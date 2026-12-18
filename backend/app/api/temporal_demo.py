"""Read-only endpoints for the pinned synthetic temporal experiment."""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Path

from backend.app.schemas.temporal_demo import (
    TemporalEvaluation, TemporalObservation, TemporalProjection, TemporalStatus, TemporalTimeline,
)
from backend.app.services.temporal_demo_service import TemporalDemoBundle, TemporalDemoService, TemporalDemoUnavailable
from src.ml.temporal_demo import EVIDENCE, PROVENANCE


router = APIRouter(prefix="/temporal-demo", tags=["Synthetic Temporal Demo"])
_service = TemporalDemoService()


def get_temporal_demo_service() -> TemporalDemoService:
    return _service


def require_verified_demo(service: TemporalDemoService = Depends(get_temporal_demo_service)) -> TemporalDemoBundle:
    try:
        return service.load()
    except TemporalDemoUnavailable as exc:
        raise HTTPException(status_code=503, detail={
            "error": exc.code,
            "message": "Verified synthetic temporal evidence is unavailable.",
            **PROVENANCE,
        }) from None


VerifiedDemo = Annotated[TemporalDemoBundle, Depends(require_verified_demo)]


@router.get("/status", response_model=TemporalStatus)
def demo_status(service: TemporalDemoService = Depends(get_temporal_demo_service)) -> TemporalStatus:
    try:
        bundle = service.load()
    except TemporalDemoUnavailable as exc:
        return TemporalStatus(**EVIDENCE, available=False,
                              report_availability="missing" if exc.code == "report_missing" else "invalid")
    return TemporalStatus(**EVIDENCE, available=True, report_availability="verified", sequence_id=bundle.timeline.sequence_id)


@router.get("/timeline", response_model=TemporalTimeline)
def demo_timeline(bundle: VerifiedDemo) -> TemporalTimeline:
    return bundle.timeline


@router.get("/observations/{day}", response_model=TemporalObservation)
def demo_observation(day: Annotated[str, Path(pattern=r"^(0|[1-9][0-9]{0,2})$")], bundle: VerifiedDemo) -> TemporalObservation:
    observation = bundle.observations.get(int(day))
    if observation is None:
        raise HTTPException(status_code=404, detail={
            "error": "historical_observation_not_found",
            "message": "No verified historical observation is available for this simulation day.",
            **PROVENANCE,
        })
    return observation


@router.get("/projection", response_model=TemporalProjection)
def demo_projection(bundle: VerifiedDemo) -> TemporalProjection:
    return bundle.projection


@router.get("/evaluation", response_model=TemporalEvaluation)
def demo_evaluation(bundle: VerifiedDemo) -> TemporalEvaluation:
    return bundle.evaluation
