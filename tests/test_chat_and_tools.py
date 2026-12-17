"""Tests for conversation history, tool execution, and Gemini function-calling chat."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient
from google.genai import types
from sqlalchemy.orm import Session

from app.agent.classifier import heuristic_classify
from app.services.tool_executor import execute_tool


def _make_fake_response(
    *,
    text: str = "",
    function_calls: list[SimpleNamespace] | None = None,
) -> SimpleNamespace:
    """Construct a minimal fake Gemini GenerateContentResponse for unit testing."""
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
    return SimpleNamespace(
        text=text,
        function_calls=fcs,
        candidates=[candidate],
    )


def test_tool_executor_order_lookup_and_ticket_creation(db_session: Session) -> None:
    lookup = execute_tool(db_session, "get_order_status", {"order_id": "#ord-1025"})
    assert lookup["found"] is True
    assert lookup["order"]["status"] == "shipped"
    assert lookup["order"]["cancellable"] is False

    ticket_res = execute_tool(
        db_session,
        "create_support_ticket",
        {
            "subject": "Damaged monitor screen",
            "description": "Screen arrived with dead pixels on the left side.",
            "order_id": "ORD-1026",
            "category": "damaged_item",
            "priority": "high",
        },
    )
    assert ticket_res["created"] is True
    assert ticket_res["ticket"]["id"] == "TKT-2002"
    assert ticket_res["ticket"]["customer_id"] == "CUST-102"


def test_chat_executes_gemini_function_calls_and_persists_history(
    client: TestClient,
) -> None:
    fake_client = MagicMock()
    # Turn 1: Gemini requests get_order_status("ORD-1024"), then responds with status details.
    first_round = _make_fake_response(
        function_calls=[
            SimpleNamespace(
                id="call-1",
                name="get_order_status",
                args={"order_id": "ORD-1024"},
            )
        ]
    )
    second_round = _make_fake_response(
        text="Your order ORD-1024 is currently processing and eligible for cancellation."
    )
    # Turn 2: Gemini creates a support ticket and replies with the ticket ID.
    third_round = _make_fake_response(
        function_calls=[
            SimpleNamespace(
                id="call-2",
                name="create_support_ticket",
                args={
                    "subject": "Headphones arrived damaged",
                    "description": "Customer reported a broken hinge on delivery.",
                    "order_id": "ORD-1024",
                    "category": "damaged_item",
                    "priority": "high",
                },
            )
        ]
    )
    fourth_round = _make_fake_response(
        text="I have created support ticket TKT-2002 for your damaged item."
    )

    fake_client.models.generate_content.side_effect = [
        first_round,
        second_round,
        third_round,
        fourth_round,
    ]

    with (
        patch("app.agent.nodes.classify_intent", side_effect=heuristic_classify),
        patch(
            "app.services.gemini_service._build_client",
            return_value=(fake_client, "gemini-4-hydrogen"),
        ),
    ):
        r1 = client.post(
            "/api/chat",
            json={
                "message": "Where is my order ORD-1024?",
                "customer_id": "CUST-101",
            },
        )
        assert r1.status_code == 200, r1.text
        body1 = r1.json()
        conv_id = body1["conversation_id"]
        assert body1["history_length"] == 2
        assert len(body1["tool_calls"]) == 1
        assert body1["tool_calls"][0]["name"] == "get_order_status"
        assert body1["tool_calls"][0]["result"]["order"]["status"] == "processing"

        r2 = client.post(
            "/api/chat",
            json={
                "message": "Actually, open a support ticket because my item is damaged.",
                "conversation_id": conv_id,
            },
        )
        assert r2.status_code == 200, r2.text
        body2 = r2.json()
        assert body2["history_length"] == 4
        assert len(body2["tool_calls"]) == 1
        assert body2["tool_calls"][0]["name"] == "create_support_ticket"
        created_ticket_id = body2["tool_calls"][0]["result"]["ticket"]["id"]

    # Verify the ticket was genuinely persisted in SQLite
    ticket_resp = client.get(f"/api/tickets/{created_ticket_id}")
    assert ticket_resp.status_code == 200
    assert ticket_resp.json()["order_id"] == "ORD-1024"

    # Verify conversation history endpoints
    list_resp = client.get("/api/conversations", params={"customer_id": "CUST-101"})
    assert list_resp.status_code == 200
    assert any(c["id"] == conv_id and c["message_count"] == 4 for c in list_resp.json())

    detail_resp = client.get(f"/api/conversations/{conv_id}")
    assert detail_resp.status_code == 200
    assert [m["role"] for m in detail_resp.json()["messages"]] == [
        "user",
        "assistant",
        "user",
        "assistant",
    ]

    del_resp = client.delete(f"/api/conversations/{conv_id}")
    assert del_resp.status_code == 204
    assert client.get(f"/api/conversations/{conv_id}").status_code == 404
