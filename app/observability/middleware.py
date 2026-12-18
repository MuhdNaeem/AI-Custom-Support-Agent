"""FastAPI middleware for request-ID propagation, latency timing, and error tracking."""

import time
from uuid import uuid4

from fastapi import Request
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

from app.observability.logging import get_logger, request_id_var
from app.observability.metrics import metrics_tracker

logger = get_logger("app.http")


class ObservabilityMiddleware(BaseHTTPMiddleware):
    """Attach `X-Request-ID`, log structured request JSON, and capture unhandled errors."""

    async def dispatch(self, request: Request, call_next):
        incoming_id = request.headers.get("X-Request-ID", "").strip()
        req_id = incoming_id or f"req-{uuid4().hex[:12]}"
        token = request_id_var.set(req_id)
        start = time.perf_counter()

        try:
            response = await call_next(request)
        except Exception as exc:
            duration_ms = (time.perf_counter() - start) * 1000.0
            metrics_tracker.record_request(
                method=request.method,
                path=request.url.path,
                status_code=500,
                duration_ms=duration_ms,
            )
            metrics_tracker.record_error(
                request_id=req_id,
                method=request.method,
                path=request.url.path,
                status_code=500,
                error_type=type(exc).__name__,
                message=str(exc),
            )
            logger.exception(
                "Unhandled exception during HTTP request",
                extra={
                    "context": {
                        "method": request.method,
                        "path": request.url.path,
                        "status_code": 500,
                        "duration_ms": round(duration_ms, 2),
                    }
                },
            )
            request_id_var.reset(token)
            return JSONResponse(
                status_code=500,
                content={
                    "detail": "Internal server error.",
                    "request_id": req_id,
                },
                headers={
                    "X-Request-ID": req_id,
                    "X-Process-Time-Ms": f"{duration_ms:.2f}",
                },
            )

        duration_ms = (time.perf_counter() - start) * 1000.0
        response.headers["X-Request-ID"] = req_id
        response.headers["X-Process-Time-Ms"] = f"{duration_ms:.2f}"

        metrics_tracker.record_request(
            method=request.method,
            path=request.url.path,
            status_code=response.status_code,
            duration_ms=duration_ms,
        )

        if response.status_code >= 500:
            metrics_tracker.record_error(
                request_id=req_id,
                method=request.method,
                path=request.url.path,
                status_code=response.status_code,
                error_type="HTTPServerError",
                message=f"Server returned HTTP {response.status_code}",
            )

        logger.info(
            "http_request",
            extra={
                "context": {
                    "method": request.method,
                    "path": request.url.path,
                    "status_code": response.status_code,
                    "duration_ms": round(duration_ms, 2),
                }
            },
        )
        request_id_var.reset(token)
        return response
