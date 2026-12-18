"""Thread-safe in-memory operational metrics and structured error tracker."""

from collections import Counter, deque
from datetime import datetime, timezone
import threading
from typing import Any

from app.observability.logging import sanitize_log_text


class MetricsTracker:
    """Tracks API request counts, latency percentiles, errors, and LangGraph agent telemetry."""

    def __init__(self, max_latencies: int = 500, max_errors: int = 50) -> None:
        self._lock = threading.Lock()
        self._max_latencies = max_latencies
        self._max_errors = max_errors
        self.reset()

    def reset(self) -> None:
        with self._lock:
            self.started_at = datetime.now(timezone.utc).isoformat()
            self.total_requests = 0
            self.requests_by_path: Counter[str] = Counter()
            self.requests_by_status: Counter[str] = Counter()
            self.latencies_ms: deque[float] = deque(maxlen=self._max_latencies)

            self.total_errors = 0
            self.recent_errors: deque[dict[str, Any]] = deque(maxlen=self._max_errors)

            self.total_agent_runs = 0
            self.intents: Counter[str] = Counter()
            self.tools_called: Counter[str] = Counter()
            self.guardrail_events: Counter[str] = Counter()
            self.hitl_interrupts = 0
            self.hitl_approvals = 0
            self.hitl_rejections = 0
            self.total_retries = 0
            self.fallback_count = 0

    def record_request(
        self,
        *,
        method: str,
        path: str,
        status_code: int,
        duration_ms: float,
    ) -> None:
        with self._lock:
            self.total_requests += 1
            self.requests_by_path[f"{method.upper()} {path}"] += 1
            self.requests_by_status[str(status_code)] += 1
            self.latencies_ms.append(round(duration_ms, 2))

    def record_error(
        self,
        *,
        request_id: str,
        method: str,
        path: str,
        status_code: int,
        error_type: str,
        message: str,
    ) -> None:
        with self._lock:
            self.total_errors += 1
            self.recent_errors.appendleft(
                {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "request_id": request_id,
                    "method": method.upper(),
                    "path": path,
                    "status_code": status_code,
                    "error_type": error_type,
                    "message": sanitize_log_text(message)[:500],
                }
            )

    def record_agent_run(
        self,
        *,
        intent: str,
        nodes_executed: list[str],
        tool_names: list[str],
        guardrail_rules: list[str],
        retry_count: int,
        requires_approval: bool,
        resumed: bool = False,
        approved: bool | None = None,
    ) -> None:
        with self._lock:
            self.total_agent_runs += 1
            if intent:
                self.intents[intent] += 1
            for tool in tool_names:
                self.tools_called[tool] += 1
            for rule in guardrail_rules:
                self.guardrail_events[rule] += 1
            self.total_retries += max(0, retry_count)
            if "error_fallback" in nodes_executed:
                self.fallback_count += 1
            if requires_approval:
                self.hitl_interrupts += 1
            if resumed and approved is True:
                self.hitl_approvals += 1
            elif resumed and approved is False:
                self.hitl_rejections += 1

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            samples = sorted(self.latencies_ms)
            if samples:
                avg_ms = round(sum(samples) / len(samples), 2)
                p95_idx = min(len(samples) - 1, int(len(samples) * 0.95))
                p95_ms = round(samples[p95_idx], 2)
            else:
                avg_ms = 0.0
                p95_ms = 0.0

            return {
                "started_at": self.started_at,
                "total_requests": self.total_requests,
                "total_errors": self.total_errors,
                "avg_latency_ms": avg_ms,
                "p95_latency_ms": p95_ms,
                "requests_by_status": dict(sorted(self.requests_by_status.items())),
                "top_endpoints": dict(self.requests_by_path.most_common(10)),
                "agent": {
                    "total_runs": self.total_agent_runs,
                    "intents": dict(self.intents),
                    "tools_called": dict(self.tools_called),
                    "guardrail_events": dict(self.guardrail_events),
                    "hitl_interrupts": self.hitl_interrupts,
                    "hitl_approvals": self.hitl_approvals,
                    "hitl_rejections": self.hitl_rejections,
                    "total_retries": self.total_retries,
                    "fallback_count": self.fallback_count,
                },
            }

    def get_recent_errors(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock:
            safe_limit = max(1, min(limit, self._max_errors))
            return list(self.recent_errors)[:safe_limit]


metrics_tracker = MetricsTracker()
