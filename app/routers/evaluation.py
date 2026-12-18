"""Evaluation API endpoints for running benchmarks and serving reports to the dashboard."""

from fastapi import APIRouter, HTTPException, Query, status

from app.eval import runner
from app.schemas import EvalDatasetCase, EvalReportResponse, EvalRunRequest

router = APIRouter(prefix="/api/eval", tags=["Evaluation"])


@router.get("/dataset", response_model=list[EvalDatasetCase])
def list_eval_dataset(
    category: str | None = Query(
        default=None,
        description="Optional category filter (policy_rag, tool_accuracy, hitl_and_escalation, hallucination_probes, safety_and_auth).",
    ),
) -> list[EvalDatasetCase]:
    """List representative evaluation scenarios from the agent benchmark dataset."""
    try:
        cases = runner.load_agent_eval_dataset()
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc

    if category:
        target = category.strip().lower()
        cases = [c for c in cases if c.get("category", "").lower() == target]

    return [EvalDatasetCase(**c) for c in cases]


@router.post("/run", response_model=EvalReportResponse)
def run_evaluation(payload: EvalRunRequest | None = None) -> EvalReportResponse:
    """Execute the unified retrieval + agent evaluation suite and persist the report."""
    req = payload or EvalRunRequest()
    try:
        report = runner.run_evaluation_suite(
            mode=req.mode,
            categories=req.categories,
            top_k=req.top_k,
        )
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    return EvalReportResponse(**report)


@router.get("/latest", response_model=EvalReportResponse)
def get_latest_evaluation() -> EvalReportResponse:
    """Return the most recently persisted evaluation report."""
    report = runner.load_latest_report()
    if report is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No evaluation report found yet. Trigger POST /api/eval/run first.",
        )
    return EvalReportResponse(**report)
