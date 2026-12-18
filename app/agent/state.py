"""Shared LangGraph agent state schema and intent type definitions."""

from typing import Any, Literal, TypedDict

IntentType = Literal[
    "policy_question",
    "order_status",
    "cancel_order",
    "damaged_or_issue",
    "human_escalation",
    "general_chat",
]

PolicyCategory = Literal[
    "returns",
    "shipping",
    "cancellation",
    "warranty",
    "refunds",
    "faq",
]


class AgentState(TypedDict, total=False):
    """Typed, checkpoint-serializable state flowing through the LangGraph workflow."""

    # Request & conversation context
    conversation_id: str
    customer_id: str | None
    user_message: str
    history: list[dict[str, str]]

    # Conversation memory (windowed turns + summary + recalled IDs)
    memory_summary: str | None
    remembered_order_ids: list[str]
    remembered_ticket_ids: list[str]

    # Intent classification & extracted entities
    intent: IntentType
    intent_confidence: float
    intent_reasoning: str
    extracted_order_id: str | None
    policy_category: PolicyCategory | None

    # Retrieval & tool-calling state (stored as JSON-safe dicts for SqliteSaver)
    retrieved_chunks: list[dict[str, Any]]
    gemini_contents: list[dict[str, Any]]
    pending_function_calls: list[dict[str, Any]]
    tool_round: int
    tool_calls: list[dict[str, Any]]
    citations: list[dict[str, Any]]

    # Observability, guardrails, retries & output
    blocked: bool
    guardrail_events: list[dict[str, Any]]
    nodes_executed: list[str]
    retry_count: int
    error: str | None
    model: str
    reply: str
