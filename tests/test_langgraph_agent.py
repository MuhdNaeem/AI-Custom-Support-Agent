"""Tests for Phase 3 LangGraph agent: intent routing, tool loop, escalation, retries, and fallback."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient
from google.genai import errors as genai_errors
from google.genai import types
import pytest

from app.agent.classifier import IntentClassification, heuristic_classify
from app.agent.retry import call_with_retry, is_retryable_error


def _make_fake_response(
    *,
    text: str = "",
    function_calls: list[SimpleNamespace] | None = None,
) -> SimpleNamespace:
    fcs = function_calls or []
    parts = []
    for fc in fcs:
        parts.append(
            types.Part(
                function_call=types.FunctionCall(
                    id=fc.id,
                    name=fc.name,
                    args=fc.args,
                )
            )
        )
    if text:
        parts.append(types.Part.from_text(text=text))
    candidate = SimpleNamespace(content=types.Content(role="model", parts=parts))
    return SimpleNamespace(text=text, function_calls=fcs, candidates=[candidate])


def test_agent_graph_endpoint_returns_topology_and_mermaid(client: TestClient) -> None:
    resp = client.get("/api/agent/graph")
    assert resp.status_code == 200
    body = resp.json()
    assert set(body["nodes"]) == {
        "guardrail_check",
        "classify_intent",
        "retrieve_policy",
        "handle_escalation",
        "agent_reason",
        "execute_tools",
        "error_fallback",
    }
    assert len(body["edges"]) >= 10
    assert "classify_intent" in body["mermaid"]


def test_agent_classify_endpoint_and_context_extraction(client: TestClient) -> None:
    with patch("app.routers.agent.classify_intent", side_effect=heuristic_classify):
        r1 = client.post(
            "/api/agent/classify",
            json={"message": "Cancel my order #ord-1024 please"},
        )
        assert r1.status_code == 200
        assert r1.json()["intent"] == "cancel_order"
        assert r1.json()["order_id"] == "ORD-1024"

        r2 = client.post(
            "/api/agent/classify",
            json={"message": "What is your return shipping cost?"},
        )
        assert r2.status_code == 200
        assert r2.json()["intent"] == "policy_question"
        assert r2.json()["policy_category"] == "returns"

    # Follow-up message inherits order_id from prior conversation history
    follow_up = heuristic_classify(
        "Yes, please cancel it",
        history=[{"role": "user", "content": "I want to cancel ORD-1027"}],
    )
    assert follow_up.intent == "cancel_order"
    assert follow_up.order_id == "ORD-1027"


def test_langgraph_policy_question_pre_retrieves_and_cites(client: TestClient) -> None:
    fake_client = MagicMock()
    fake_client.models.generate_content.return_value = _make_fake_response(
        text="You have 30 calendar days from delivery to return items [return_policy.md — Return Window]."
    )

    with (
        patch("app.agent.nodes.classify_intent", side_effect=heuristic_classify),
        patch(
            "app.services.gemini_service._build_client",
            return_value=(fake_client, "gemini-4-hydrogen"),
        ),
    ):
        resp = client.post(
            "/api/chat",
            json={"message": "What is your return window?", "customer_id": "CUST-101"},
        )
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["intent"] == "policy_question"
        assert body["nodes_executed"] == [
            "guardrail_check",
            "classify_intent",
            "retrieve_policy",
            "agent_reason",
        ]
        assert len(body["citations"]) >= 1
        assert any(c["source"] == "return_policy.md" for c in body["citations"])


def test_langgraph_cancel_order_tool_loop_persists_cancellation(
    client: TestClient,
) -> None:
    fake_client = MagicMock()
    tool_call_resp = _make_fake_response(
        function_calls=[
            SimpleNamespace(
                id="cancel-1",
                name="cancel_order",
                args={"order_id": "ORD-1024", "reason": "Confirmed by customer"},
            )
        ]
    )
    final_resp = _make_fake_response(
        text="Your order ORD-1024 has been successfully cancelled."
    )
    fake_client.models.generate_content.side_effect = [tool_call_resp, final_resp]

    with (
        patch("app.agent.nodes.classify_intent", side_effect=heuristic_classify),
        patch(
            "app.services.gemini_service._build_client",
            return_value=(fake_client, "gemini-4-hydrogen"),
        ),
    ):
        resp = client.post(
            "/api/chat",
            json={
                "message": "Yes, please cancel my order ORD-1024",
                "customer_id": "CUST-101",
            },
        )
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["intent"] == "cancel_order"
        assert body["requires_approval"] is True
        assert body["pending_action"]["action"] == "cancel_order"
        assert body["pending_action"]["order_id"] == "ORD-1024"

        # Before approval, order must remain 'processing' in SQLite!
        before = client.get("/api/orders/ORD-1024")
        assert before.status_code == 200
        assert before.json()["status"] == "processing"

        # Approve via the explicit HITL resume endpoint
        approve_resp = client.post(
            f"/api/chat/{body['conversation_id']}/approve",
            json={"approved": True, "comment": "Confirmed by customer"},
        )
        assert approve_resp.status_code == 200, approve_resp.text
        resumed = approve_resp.json()
        assert resumed["requires_approval"] is False
        assert resumed["nodes_executed"] == [
            "guardrail_check",
            "classify_intent",
            "agent_reason",
            "execute_tools",
            "agent_reason",
        ]
        assert resumed["tool_calls"][0]["name"] == "cancel_order"
        assert resumed["tool_calls"][0]["result"]["success"] is True

    # Verify cancellation actually persisted in SQLite after approval
    order_resp = client.get("/api/orders/ORD-1024")
    assert order_resp.status_code == 200
    assert order_resp.json()["status"] == "cancelled"


def test_langgraph_human_escalation_creates_high_priority_ticket(
    client: TestClient,
) -> None:
    with patch("app.agent.nodes.classify_intent", side_effect=heuristic_classify):
        resp = client.post(
            "/api/chat",
            json={
                "message": "Please connect me to a human representative about ORD-1025",
                "customer_id": "CUST-101",
            },
        )
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["intent"] == "human_escalation"
        assert body["nodes_executed"] == [
            "guardrail_check",
            "classify_intent",
            "handle_escalation",
        ]
        assert len(body["tool_calls"]) == 1
        assert body["tool_calls"][0]["name"] == "create_support_ticket"
        ticket_id = body["tool_calls"][0]["result"]["ticket"]["id"]
        assert ticket_id in body["reply"]

    ticket_resp = client.get(f"/api/tickets/{ticket_id}")
    assert ticket_resp.status_code == 200
    assert ticket_resp.json()["priority"] == "high"
    assert ticket_resp.json()["status"] == "escalated"
    assert ticket_resp.json()["order_id"] == "ORD-1025"


def test_call_with_retry_handles_transient_vs_permanent_errors() -> None:
    transient = genai_errors.APIError(503, {"error": {"message": "high demand"}})
    permanent = genai_errors.APIError(400, {"error": {"message": "invalid request"}})
    assert is_retryable_error(transient) is True
    assert is_retryable_error(permanent) is False

    attempts = {"count": 0}

    def flaky() -> str:
        attempts["count"] += 1
        if attempts["count"] < 2:
            raise transient
        return "recovered"

    result, retries = call_with_retry(flaky, max_attempts=3, sleep_fn=lambda _: None)
    assert result == "recovered"
    assert retries == 1

    with pytest.raises(genai_errors.APIError):
        call_with_retry(lambda: (_ for _ in ()).throw(permanent), max_attempts=3, sleep_fn=lambda _: None)


def test_langgraph_retries_transient_503_and_recovers(client: TestClient) -> None:
    transient = genai_errors.APIError(503, {"error": {"message": "high demand"}})
    fake_client = MagicMock()
    fake_client.models.generate_content.side_effect = [
        transient,
        _make_fake_response(text="Hello! How can I help you today?"),
    ]

    with (
        patch("app.agent.nodes.classify_intent", side_effect=heuristic_classify),
        patch(
            "app.services.gemini_service._build_client",
            return_value=(fake_client, "gemini-4-hydrogen"),
        ),
        patch("app.agent.retry.time.sleep", return_value=None),
    ):
        resp = client.post("/api/chat", json={"message": "Hello there!"})
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["retry_count"] == 1
        assert body["nodes_executed"] == [
            "guardrail_check",
            "classify_intent",
            "agent_reason",
        ]
        assert "help you" in body["reply"].lower()


def test_langgraph_error_fallback_triggers_when_retries_exhausted(
    client: TestClient,
) -> None:
    transient = genai_errors.APIError(503, {"error": {"message": "temporarily unavailable"}})
    fake_client = MagicMock()
    fake_client.models.generate_content.side_effect = transient

    with (
        patch(
            "app.agent.nodes.classify_intent",
            return_value=IntentClassification(
                intent="policy_question",
                confidence=0.95,
                policy_category="returns",
                reasoning="test",
            ),
        ),
        patch(
            "app.services.gemini_service._build_client",
            return_value=(fake_client, "gemini-4-hydrogen"),
        ),
        patch("app.agent.retry.time.sleep", return_value=None),
    ):
        resp = client.post(
            "/api/chat",
            json={"message": "What is your return policy?"},
        )
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["nodes_executed"] == [
            "guardrail_check",
            "classify_intent",
            "retrieve_policy",
            "agent_reason",
            "error_fallback",
        ]
        assert len(body["citations"]) >= 1
        assert "return_policy.md" in body["reply"]


def test_langgraph_execute_tools_isolates_unexpected_tool_exception(
    client: TestClient,
) -> None:
    fake_client = MagicMock()
    tool_call_resp = _make_fake_response(
        function_calls=[
            SimpleNamespace(
                id="boom-1",
                name="get_order_status",
                args={"order_id": "ORD-1024"},
            )
        ]
    )
    recovery_resp = _make_fake_response(
        text="I ran into a quick issue checking that order. Could you verify the order ID?"
    )
    fake_client.models.generate_content.side_effect = [tool_call_resp, recovery_resp]

    with (
        patch("app.agent.nodes.classify_intent", side_effect=heuristic_classify),
        patch("app.agent.nodes.execute_tool", side_effect=RuntimeError("db timeout")),
        patch(
            "app.services.gemini_service._build_client",
            return_value=(fake_client, "gemini-4-hydrogen"),
        ),
    ):
        resp = client.post(
            "/api/chat",
            json={"message": "Where is my order ORD-1024?"},
        )
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["nodes_executed"] == [
            "guardrail_check",
            "classify_intent",
            "agent_reason",
            "execute_tools",
            "agent_reason",
        ]
        assert "db timeout" in body["tool_calls"][0]["result"]["error"]
