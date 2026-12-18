"""Observability endpoints exposing operational metrics and tracked errors."""

from fastapi import APIRouter, Query

from app.observability.metrics import metrics_tracker
from app.schemas import (
    ObservabilityErrorsResponse,
    ObservabilityMetricsResponse,
    TrackedErrorRead,
)

router = APIRouter(prefix="/api/observability", tags=["Observability"])


@router.get("/metrics", response_model=ObservabilityMetricsResponse)
def get_metrics() -> ObservabilityMetricsResponse:
    """Return live HTTP request latency, error counts, and LangGraph agent telemetry."""
    return ObservabilityMetricsResponse(**metrics_tracker.snapshot())


@router.get("/errors", response_model=ObservabilityErrorsResponse)
def get_recent_errors(
    limit: int = Query(default=20, ge=1, le=50, description="Max recent errors to return."),
) -> ObservabilityErrorsResponse:
    """Return recent tracked server errors with correlated request IDs."""
    errors = metrics_tracker.get_recent_errors(limit=limit)
    return ObservabilityErrorsResponse(
        total_errors=metrics_tracker.total_errors,
        errors=[TrackedErrorRead(**item) for item in errors],
    )
