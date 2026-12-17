"""Compiled LangGraph StateGraph and public execution entrypoint."""

from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

from langgraph.graph import END, START, StateGraph
from sqlalchemy.orm import Session

from app.agent.nodes import (
    agent_reason_node,
    classify_intent_node,
    error_fallback_node,
    execute_tools_node,
    handle_escalation_node,
    retrieve_policy_node,
    route_after_reason,
    route_by_intent,
)
from app.agent.state import AgentState
from app.config import get_settings
from app.schemas import Citation, ToolCallRecord


@dataclass
class AgentRunResult:
    """Structured output returned after running the compiled LangGraph workflow."""

    reply: str
    model: str
    intent: str
    nodes_executed: list[str] = field(default_factory=list)
    tool_calls: list[ToolCallRecord] = field(default_factory=list)
    citations: list[Citation] = field(default_factory=list)
    retry_count: int = 0
    error: str | None = None


@lru_cache(maxsize=1)
def get_compiled_graph():
    """Build and compile the customer support LangGraph StateGraph."""
    builder = StateGraph(AgentState)

    builder.add_node("classify_intent", classify_intent_node)
    builder.add_node("retrieve_policy", retrieve_policy_node)
    builder.add_node("handle_escalation", handle_escalation_node)
    builder.add_node("agent_reason", agent_reason_node)
    builder.add_node("execute_tools", execute_tools_node)
    builder.add_node("error_fallback", error_fallback_node)

    builder.add_edge(START, "classify_intent")
    builder.add_conditional_edges(
        "classify_intent",
        route_by_intent,
        {
            "retrieve_policy": "retrieve_policy",
            "handle_escalation": "handle_escalation",
            "agent_reason": "agent_reason",
        },
    )
    builder.add_edge("retrieve_policy", "agent_reason")
    builder.add_edge("handle_escalation", END)
    builder.add_conditional_edges(
        "agent_reason",
        route_after_reason,
        {
            "execute_tools": "execute_tools",
            "error_fallback": "error_fallback",
            "end": END,
        },
    )
    builder.add_edge("execute_tools", "agent_reason")
    builder.add_edge("error_fallback", END)

    return builder.compile()


def get_graph_topology() -> dict[str, Any]:
    """Return nodes, edges, and Mermaid diagram for the compiled LangGraph workflow."""
    compiled = get_compiled_graph()
    drawable = compiled.get_graph()
    nodes = [name for name in drawable.nodes if name not in ("__start__", "__end__")]
    edges = [
        {
            "source": edge.source,
            "target": edge.target,
            "conditional": str(bool(edge.conditional)).lower(),
        }
        for edge in drawable.edges
    ]
    return {
        "nodes": nodes,
        "edges": edges,
        "mermaid": drawable.draw_mermaid(),
    }


def run_support_agent(
    db: Session,
    *,
    conversation_id: str,
    user_message: str,
    history: list[dict[str, str]],
    customer_id: str | None = None,
) -> AgentRunResult:
    """Execute the compiled LangGraph customer support agent for one conversation turn."""
    compiled = get_compiled_graph()
    initial_state: AgentState = {
        "conversation_id": conversation_id,
        "customer_id": customer_id,
        "user_message": user_message,
        "history": history,
        "retrieved_chunks": [],
        "gemini_contents": [],
        "pending_function_calls": [],
        "tool_round": 0,
        "tool_calls": [],
        "citations": [],
        "nodes_executed": [],
        "retry_count": 0,
        "error": None,
        "model": get_settings().gemini_model,
        "reply": "",
    }

    final_state: AgentState = compiled.invoke(
        initial_state,
        config={"configurable": {"db": db}},
    )

    return AgentRunResult(
        reply=final_state.get("reply", ""),
        model=final_state.get("model") or get_settings().gemini_model,
        intent=final_state.get("intent", "general_chat"),
        nodes_executed=list(final_state.get("nodes_executed") or []),
        tool_calls=list(final_state.get("tool_calls") or []),
        citations=list(final_state.get("citations") or []),
        retry_count=int(final_state.get("retry_count") or 0),
        error=final_state.get("error"),
    )
