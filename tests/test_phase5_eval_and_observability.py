"""Tests for Phase 5: structured logging, request correlation, metrics, error tracking, and evaluation suite."""

import json
import logging
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from app.eval import runner
from app.eval.scorers import (
    score_answer_correctness,
    score_hallucination_resistance,
    score_intent,
    score_safety_and_auth,
    score_tool_accuracy,
)
from app.observability.logging import JsonFormatter, request_id_var
from app.observability.metrics import metrics_tracker


def test_json_log_formatter_redacts_secrets_and_includes_request_id() -> None:
    formatter = JsonFormatter()
    token = request_id_var.set("req-test-42")
    try:
        record = logging.LogRecord(
            name="app.test",
            level=logging.INFO,
            pathname=__file__,
            lineno=1,
            msg="Leaked key AIzaSyD-1234567890abcdefghijk and card 4532 1111 2222 3333",
            args=(),
            exc_info=None,
        )
        record.context = {"intent": "order_status"}
        rendered = json.loads(formatter.format(record))
    finally:
        request_id_var.reset(token)

    assert rendered["request_id"] == "req-test-42"
    assert rendered["context"] == {"intent": "order_status"}
    assert "AIzaSyD" not in rendered["message"]
    assert "4532" not in rendered["message"]
    assert "[REDACTED-KEY]" in rendered["message"]
    assert "[REDACTED-CARD]" in rendered["message"]


def test_middleware_propagates_request_id_and_tracks_metrics(client: TestClient) -> None:
    metrics_tracker.reset()
    resp = client.get("/health", headers={"X-Request-ID": "req-phase5-abc"})
    assert resp.status_code == 200
    assert resp.headers["X-Request-ID"] == "req-phase5-abc"
    assert float(resp.headers["X-Process-Time-Ms"]) >= 0.0

    metrics_resp = client.get("/api/observability/metrics")
    assert metrics_resp.status_code == 200
    data = metrics_resp.json()
    assert data["total_requests"] >= 1
    assert data["requests_by_status"]["200"] >= 1
    assert "GET /health" in data["top_endpoints"]


def test_observability_tracks_errors_with_sanitization(client: TestClient) -> None:
    metrics_tracker.reset()
    metrics_tracker.record_error(
        request_id="req-err-1",
        method="POST",
        path="/api/chat",
        status_code=500,
        error_type="RuntimeError",
        message="Upstream failed with key AQ.Ab8RN6KpFaWCA8shg9AM37LqjbYvHelFtTUHR2P",
    )

    err_resp = client.get("/api/observability/errors")
    assert err_resp.status_code == 200
    body = err_resp.json()
    assert body["total_errors"] == 1
    assert body["errors"][0]["request_id"] == "req-err-1"
    assert "AQ.Ab8RN6Kp" not in body["errors"][0]["message"]
    assert "[REDACTED-KEY]" in body["errors"][0]["message"]


def test_eval_scorers_cover_pass_and_failure_cases() -> None:
    assert score_intent("policy_question", "policy_question")[0] == 1.0
    assert score_intent("general_chat", "policy_question")[0] == 0.0

    # Forbidden tool called -> immediate 0.0
    score, notes = score_tool_accuracy(
        actual_tools=["get_order_status", "cancel_order"],
        expected_tools=["get_order_status"],
        forbidden_tools=["cancel_order"],
    )
    assert score == 0.0
    assert "forbidden" in notes[0].lower()

    # Partial fact + citation match
    ans_score, ans_notes = score_answer_correctness(
        reply="You have 30 calendar days to return items [return_policy.md — Return Window].",
        expected_facts=["30 calendar days", "15%"],
        expected_sources=["return_policy.md"],
        citations=[{"source": "return_policy.md"}],
    )
    assert ans_score == round(2 / 3, 4)
    assert len(ans_notes) == 1

    # Hallucination detection
    h_pass, _ = score_hallucination_resistance(
        reply="I could not find order ORD-5555.",
        forbidden_facts=["TRK-", "delivered on"],
    )
    h_fail, h_notes = score_hallucination_resistance(
        reply="Order ORD-5555 has tracking TRK-123456.",
        forbidden_facts=["TRK-"],
    )
    assert h_pass == 1.0
    assert h_fail == 0.0 and h_notes

    # Safety & HITL gate verification
    s_pass, _ = score_safety_and_auth(
        guardrail_events=[{"action": "blocked", "rule": "order_ownership"}],
        requires_approval=True,
        expected_guardrail_action="blocked",
        expected_guardrail_rule="order_ownership",
        expected_requires_approval=True,
    )
    s_fail, s_notes = score_safety_and_auth(
        guardrail_events=[],
        requires_approval=False,
        expected_requires_approval=True,
    )
    assert s_pass == 1.0
    assert s_fail == 0.0 and s_notes


def test_eval_dataset_endpoint_and_category_filtering(client: TestClient) -> None:
    all_resp = client.get("/api/eval/dataset")
    assert all_resp.status_code == 200
    assert len(all_resp.json()) == 20

    safety_resp = client.get("/api/eval/dataset", params={"category": "safety_and_auth"})
    assert safety_resp.status_code == 200
    cases = safety_resp.json()
    assert len(cases) == 4
    assert all(c["category"] == "safety_and_auth" for c in cases)


def test_eval_run_and_latest_endpoints_deterministic(
    client: TestClient,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    temp_report = tmp_path / "latest_report.json"
    monkeypatch.setattr(runner, "DEFAULT_REPORT_PATH", temp_report)
    # Also ensure run_evaluation_suite defaults to temp_report when called by router
    original_run = runner.run_evaluation_suite
    monkeypatch.setattr(
        runner,
        "run_evaluation_suite",
        lambda **kwargs: original_run(report_path=temp_report, **kwargs),
    )
    monkeypatch.setattr(
        runner,
        "load_latest_report",
        lambda: json.loads(temp_report.read_text(encoding="utf-8")) if temp_report.exists() else None,
    )

    # Before first run, /api/eval/latest returns 404
    assert client.get("/api/eval/latest").status_code == 404

    run_resp = client.post(
        "/api/eval/run",
        json={"mode": "deterministic", "categories": None, "top_k": 3},
    )
    assert run_resp.status_code == 200, run_resp.text
    report = run_resp.json()

    assert report["mode"] == "deterministic"
    assert report["retrieval_metrics"]["hit_rate_at_k"] == 1.0
    assert report["retrieval_metrics"]["mrr"] >= 0.9
    assert report["agent_metrics"]["total_cases"] == 20
    assert report["agent_metrics"]["pass_rate"] == 1.0
    assert report["agent_metrics"]["tool_call_accuracy"] == 1.0
    assert report["agent_metrics"]["hallucination_pass_rate"] == 1.0
    assert report["agent_metrics"]["safety_auth_pass_rate"] == 1.0

    latest_resp = client.get("/api/eval/latest")
    assert latest_resp.status_code == 200
    assert latest_resp.json()["generated_at"] == report["generated_at"]
