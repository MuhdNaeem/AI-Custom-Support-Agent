"""Compiled LangGraph StateGraph with SQLite checkpointing, memory, and HITL resume."""

from dataclasses import dataclass, field
from pathlib import Path
import sqlite3
from typing import Any

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command
from sqlalchemy.orm import Session

from app.agent.memory import build_memory_context
from app.agent.nodes import (
    agent_reason_node,
    classify_intent_node,
    error_fallback_node,
    execute_tools_node,
    guardrail_check_node,
    handle_escalation_node,
    retrieve_policy_node,
    route_after_guardrail,
    route_after_reason,
    route_by_intent,
)
from app.agent.state import AgentState
from app.config import get_settings
from app.observability.logging import get_logger
from app.observability.metrics import metrics_tracker
from app.schemas import Citation, GuardrailEvent, PendingAction, ToolCallRecord

logger = get_logger("app.agent")
_GRAPH_CACHE: dict[str, tuple[sqlite3.Connection, Any]] = {}


@dataclass
class AgentRunResult:
    """Structured output returned after running or resuming the compiled LangGraph workflow."""

    reply: str
    model: str
    intent: str
    nodes_executed: list[str] = field(default_factory=list)
    tool_calls: list[ToolCallRecord] = field(default_factory=list)
    citations: list[Citation] = field(default_factory=list)
    guardrail_events: list[GuardrailEvent] = field(default_factory=list)
    requires_approval: bool = False
    pending_action: PendingAction | None = None
    memory_summary: str | None = None
    retry_count: int = 0
    error: str | None = None


def _build_state_graph() -> StateGraph:
    builder = StateGraph(AgentState)

    builder.add_node("guardrail_check", guardrail_check_node)
    builder.add_node("classify_intent", classify_intent_node)
    builder.add_node("retrieve_policy", retrieve_policy_node)
    builder.add_node("handle_escalation", handle_escalation_node)
    builder.add_node("agent_reason", agent_reason_node)
    builder.add_node("execute_tools", execute_tools_node)
    builder.add_node("error_fallback", error_fallback_node)

    builder.add_edge(START, "guardrail_check")
    builder.add_conditional_edges(
        "guardrail_check",
        route_after_guardrail,
        {
            "blocked": END,
            "classify_intent": "classify_intent",
        },
    )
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

    return builder


def reset_graph_cache() -> None:
    """Close cached SQLite checkpointer connections and clear compiled graph cache."""
    for conn, _ in _GRAPH_CACHE.values():
        try:
            conn.close()
        except Exception:
            pass
    _GRAPH_CACHE.clear()


def get_compiled_graph(checkpoint_db_path: str | Path | None = None):
    """Build and cache the LangGraph StateGraph backed by a persistent SqliteSaver."""
    resolved = str(Path(checkpoint_db_path or get_settings().checkpoint_db_path))
    if resolved in _GRAPH_CACHE:
        return _GRAPH_CACHE[resolved][1]

    if resolved != ":memory:":
        Path(resolved).parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(resolved, check_same_thread=False)
    checkpointer = SqliteSaver(conn)
    checkpointer.setup()
    compiled = _build_state_graph().compile(checkpointer=checkpointer)
    _GRAPH_CACHE[resolved] = (conn, compiled)
    return compiled


def get_graph_topology(checkpoint_db_path: str | Path | None = None) -> dict[str, Any]:
    """Return nodes, edges, and Mermaid diagram for the compiled LangGraph workflow."""
    compiled = get_compiled_graph(checkpoint_db_path)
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


def _extract_interrupt_action(
    result: dict[str, Any] | None = None,
    snapshot: Any = None,
) -> PendingAction | None:
    """Extract a PendingAction payload from a LangGraph interrupt result or state snapshot."""
    raw_value: Any = None

    if result and result.get("__interrupt__"):
        first = result["__interrupt__"][0]
        raw_value = getattr(first, "value", first)
    elif snapshot is not None and getattr(snapshot, "tasks", None):
        for task in snapshot.tasks:
            interrupts = getattr(task, "interrupts", None) or ()
            if interrupts:
                raw_value = getattr(interrupts[0], "value", interrupts[0])
                break

    if not isinstance(raw_value, dict):
        return None

    try:
        return PendingAction(**raw_value)
    except Exception:
        return None


def _state_to_run_result(
    final_state: dict[str, Any],
    *,
    pending_action: PendingAction | None = None,
) -> AgentRunResult:
    tool_calls = [
        ToolCallRecord.model_validate(item)
        for item in (final_state.get("tool_calls") or [])
    ]
    citations = [
        Citation.model_validate(item)
        for item in (final_state.get("citations") or [])
    ]
    guardrail_events = [
        GuardrailEvent.model_validate(item)
        for item in (final_state.get("guardrail_events") or [])
    ]

    if pending_action is not None:
        reply = pending_action.prompt
    else:
        reply = str(final_state.get("reply") or "")

    return AgentRunResult(
        reply=reply,
        model=str(final_state.get("model") or get_settings().gemini_model),
        intent=str(final_state.get("intent") or "general_chat"),
        nodes_executed=list(final_state.get("nodes_executed") or []),
        tool_calls=tool_calls,
        citations=citations,
        guardrail_events=guardrail_events,
        requires_approval=(pending_action is not None),
        pending_action=pending_action,
        memory_summary=final_state.get("memory_summary"),
        retry_count=int(final_state.get("retry_count") or 0),
        error=final_state.get("error"),
    )


def get_thread_state(
    conversation_id: str,
    *,
    checkpoint_db_path: str | Path | None = None,
) -> dict[str, Any]:
    """Inspect persisted LangGraph SQLite checkpoint state for a conversation thread."""
    compiled = get_compiled_graph(checkpoint_db_path)
    snapshot = compiled.get_state(
        config={"configurable": {"thread_id": conversation_id}}
    )
    values = dict(snapshot.values) if snapshot and snapshot.values else {}
    checkpoint_id = None
    if snapshot and snapshot.config:
        checkpoint_id = (snapshot.config.get("configurable") or {}).get("checkpoint_id")

    pending_action = _extract_interrupt_action(snapshot=snapshot)
    next_nodes = list(snapshot.next) if snapshot and snapshot.next else []

    return {
        "conversation_id": conversation_id,
        "has_checkpoint": bool(values),
        "checkpoint_id": checkpoint_id,
        "next_nodes": next_nodes,
        "requires_approval": pending_action is not None,
        "pending_action": pending_action,
        "intent": values.get("intent"),
        "memory_summary": values.get("memory_summary"),
        "remembered_order_ids": list(values.get("remembered_order_ids") or []),
        "nodes_executed": list(values.get("nodes_executed") or []),
    }


def run_support_agent(
    db: Session,
    *,
    conversation_id: str,
    user_message: str,
    history: list[dict[str, str]],
    customer_id: str | None = None,
    checkpoint_db_path: str | Path | None = None,
) -> AgentRunResult:
    """Execute the checkpointed LangGraph support agent for one conversation turn."""
    compiled = get_compiled_graph(checkpoint_db_path)
    memory = build_memory_context(history)

    initial_state: AgentState = {
        "conversation_id": conversation_id,
        "customer_id": customer_id,
        "user_message": user_message,
        "history": memory.recent_history,
        "memory_summary": memory.summary,
        "remembered_order_ids": memory.remembered_order_ids,
        "remembered_ticket_ids": memory.remembered_ticket_ids,
        "retrieved_chunks": [],
        "gemini_contents": [],
        "pending_function_calls": [],
        "tool_round": 0,
        "tool_calls": [],
        "citations": [],
        "blocked": False,
        "guardrail_events": [],
        "nodes_executed": [],
        "retry_count": 0,
        "error": None,
        "model": get_settings().gemini_model,
        "reply": "",
    }

    config = {"configurable": {"thread_id": conversation_id, "db": db}}
    result = compiled.invoke(initial_state, config=config)
    snapshot = compiled.get_state(config={"configurable": {"thread_id": conversation_id}})
    pending_action = _extract_interrupt_action(result=result, snapshot=snapshot)
    run_result = _state_to_run_result(result, pending_action=pending_action)

    metrics_tracker.record_agent_run(
        intent=run_result.intent,
        nodes_executed=run_result.nodes_executed,
        tool_names=[tc.name for tc in run_result.tool_calls],
        guardrail_rules=[ge.rule for ge in run_result.guardrail_events],
        retry_count=run_result.retry_count,
        requires_approval=run_result.requires_approval,
    )
    logger.info(
        "agent_run_completed",
        extra={
            "context": {
                "conversation_id": conversation_id,
                "intent": run_result.intent,
                "nodes_executed": run_result.nodes_executed,
                "tools_called": [tc.name for tc in run_result.tool_calls],
                "guardrail_rules": [ge.rule for ge in run_result.guardrail_events],
                "citations_count": len(run_result.citations),
                "retry_count": run_result.retry_count,
                "requires_approval": run_result.requires_approval,
            }
        },
    )
    return run_result


def resume_support_agent(
    db: Session,
    *,
    conversation_id: str,
    approved: bool,
    comment: str | None = None,
    checkpoint_db_path: str | Path | None = None,
) -> AgentRunResult:
    """Resume a paused HITL checkpoint with an explicit approve/reject decision."""
    compiled = get_compiled_graph(checkpoint_db_path)
    state_info = get_thread_state(
        conversation_id,
        checkpoint_db_path=checkpoint_db_path,
    )
    if not state_info["requires_approval"]:
        raise LookupError(
            f"Conversation '{conversation_id}' does not have a pending approval request."
        )

    config = {"configurable": {"thread_id": conversation_id, "db": db}}
    result = compiled.invoke(
        Command(resume={"approved": approved, "comment": comment}),
        config=config,
    )
    snapshot = compiled.get_state(config={"configurable": {"thread_id": conversation_id}})
    pending_action = _extract_interrupt_action(result=result, snapshot=snapshot)
    run_result = _state_to_run_result(result, pending_action=pending_action)

    metrics_tracker.record_agent_run(
        intent=run_result.intent,
        nodes_executed=run_result.nodes_executed,
        tool_names=[tc.name for tc in run_result.tool_calls],
        guardrail_rules=[ge.rule for ge in run_result.guardrail_events],
        retry_count=run_result.retry_count,
        requires_approval=run_result.requires_approval,
        resumed=True,
        approved=approved,
    )
    logger.info(
        "agent_hitl_resumed",
        extra={
            "context": {
                "conversation_id": conversation_id,
                "approved": approved,
                "nodes_executed": run_result.nodes_executed,
                "tools_called": [tc.name for tc in run_result.tool_calls],
            }
        },
    )
    return run_result
