"""LangGraph workflow nodes and conditional routing functions."""

from typing import Any

from google.genai import errors as genai_errors
from google.genai import types
from langchain_core.runnables import RunnableConfig
from sqlalchemy.orm import Session

from app.agent.classifier import classify_intent
from app.agent.retry import call_with_retry
from app.agent.state import AgentState
from app.config import get_settings
from app.rag.retriever import search_knowledge_base
from app.schemas import Citation, TicketCreate, ToolCallRecord
from app.services import gemini_service, ticket_service
from app.services.tool_executor import SUPPORT_TOOLS, execute_tool

MAX_TOOL_ROUNDS = 5


def _get_db(config: RunnableConfig) -> Session | None:
    configurable = config.get("configurable") or {}
    return configurable.get("db")


def _append_node(state: AgentState, node_name: str) -> list[str]:
    return [*state.get("nodes_executed", []), node_name]


def _merge_citations(
    existing: list[Citation],
    incoming: list[Citation],
) -> list[Citation]:
    by_key: dict[tuple[str, str], Citation] = {
        (c.source, c.section): c for c in existing
    }
    for citation in incoming:
        key = (citation.source, citation.section)
        current = by_key.get(key)
        if current is None or citation.score > current.score:
            by_key[key] = citation
    return sorted(by_key.values(), key=lambda c: c.score, reverse=True)


def _history_to_gemini_contents(history: list[dict[str, str]]) -> list[types.Content]:
    contents: list[types.Content] = []
    for turn in history:
        gemini_role = "model" if turn.get("role") == "assistant" else "user"
        contents.append(
            types.Content(
                role=gemini_role,
                parts=[types.Part.from_text(text=turn.get("content", ""))],
            )
        )
    return contents


def _build_node_system_instruction(state: AgentState) -> str:
    base = gemini_service._build_system_instruction(state.get("customer_id"))
    additions: list[str] = []

    intent = state.get("intent")
    if intent:
        additions.append(f"Detected customer intent: `{intent}`.")
    order_id = state.get("extracted_order_id")
    if order_id:
        additions.append(f"Order ID mentioned in conversation: `{order_id}`.")

    retrieved = state.get("retrieved_chunks") or []
    if retrieved:
        excerpt_lines = [
            "Pre-retrieved company policy excerpts (ground your policy answer strictly in these and cite `[source — Section]`):"
        ]
        for idx, chunk in enumerate(retrieved, start=1):
            excerpt_lines.append(
                f"{idx}. [{chunk['source']} — {chunk['section']}] (score={chunk['score']}):\n{chunk['text']}"
            )
        additions.append("\n".join(excerpt_lines))

    if not additions:
        return base
    return f"{base}\n\n" + "\n\n".join(additions)


def classify_intent_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
    """Classify the latest customer message and extract order/policy entities."""
    classification = classify_intent(
        message=state["user_message"],
        history=state.get("history"),
    )
    return {
        "intent": classification.intent,
        "intent_confidence": classification.confidence,
        "intent_reasoning": classification.reasoning,
        "extracted_order_id": classification.order_id,
        "policy_category": classification.policy_category,
        "nodes_executed": _append_node(state, "classify_intent"),
    }


def route_by_intent(state: AgentState) -> str:
    """Conditional edge routing after `classify_intent`."""
    intent = state.get("intent", "general_chat")
    if intent == "policy_question":
        return "retrieve_policy"
    if intent == "human_escalation":
        return "handle_escalation"
    return "agent_reason"


def retrieve_policy_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
    """Retrieve grounded policy excerpts via hybrid ChromaDB search before reasoning."""
    query = state["user_message"]
    category = state.get("policy_category")
    chunks = search_knowledge_base(
        query=query,
        top_k=4,
        category=category,
        min_score=0.2,
        use_hybrid=True,
    )
    if not chunks and category is not None:
        chunks = search_knowledge_base(
            query=query,
            top_k=4,
            category=None,
            min_score=0.2,
            use_hybrid=True,
        )

    serialized = [
        {
            "source": c.source,
            "title": c.title,
            "section": c.section,
            "category": c.category,
            "score": c.score,
            "text": c.text,
        }
        for c in chunks
    ]
    new_citations = [
        Citation(
            source=c.source,
            title=c.title,
            section=c.section,
            category=c.category,
            score=c.score,
            snippet=gemini_service._format_snippet(c.text),
        )
        for c in chunks
    ]
    return {
        "retrieved_chunks": serialized,
        "citations": _merge_citations(state.get("citations", []), new_citations),
        "nodes_executed": _append_node(state, "retrieve_policy"),
    }


def handle_escalation_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
    """Create a high-priority escalation ticket and hand off cleanly to a human specialist."""
    db = _get_db(config)
    settings = get_settings()
    customer_id = state.get("customer_id")
    order_id = state.get("extracted_order_id")
    user_msg = state["user_message"].strip()

    tool_calls = list(state.get("tool_calls", []))
    created_ticket_id: str | None = None

    if db is not None:
        ticket_args = {
            "subject": "Human support escalation request",
            "description": f"Customer requested human assistance: {user_msg}",
            "order_id": order_id,
            "customer_id": customer_id,
            "category": "general",
            "priority": "high",
        }
        try:
            ticket = ticket_service.create_ticket(
                db,
                TicketCreate(
                    subject=ticket_args["subject"],
                    description=ticket_args["description"],
                    order_id=order_id,
                    customer_id=customer_id,
                    category="general",
                    priority="high",
                ),
            )
            created_ticket_id = ticket.id
            tool_calls.append(
                ToolCallRecord(
                    name="create_support_ticket",
                    arguments={k: v for k, v in ticket_args.items() if v is not None},
                    result={"created": True, "ticket": ticket.model_dump(mode="json")},
                )
            )
        except ValueError:
            # If the extracted order_id/customer_id is invalid, still open the escalation ticket unlinked.
            ticket = ticket_service.create_ticket(
                db,
                TicketCreate(
                    subject=ticket_args["subject"],
                    description=ticket_args["description"],
                    order_id=None,
                    customer_id=None,
                    category="general",
                    priority="high",
                ),
            )
            created_ticket_id = ticket.id
            tool_calls.append(
                ToolCallRecord(
                    name="create_support_ticket",
                    arguments={
                        "subject": ticket_args["subject"],
                        "description": ticket_args["description"],
                        "category": "general",
                        "priority": "high",
                    },
                    result={"created": True, "ticket": ticket.model_dump(mode="json")},
                )
            )

    if created_ticket_id:
        reply = (
            f"I've escalated your request to a human support specialist and created high-priority "
            f"ticket **{created_ticket_id}**. Human specialists are available **Monday–Friday, "
            f"9:00 AM – 6:00 PM EST** and will follow up with you as soon as possible "
            f"[faq_and_escalation.md — When We Escalate to a Human Specialist]."
        )
    else:
        reply = (
            "I'm escalating your request to a human support specialist. Our human support team "
            "is available Monday–Friday, 9:00 AM – 6:00 PM EST and will follow up shortly."
        )

    return {
        "reply": reply,
        "model": settings.gemini_model,
        "tool_calls": tool_calls,
        "nodes_executed": _append_node(state, "handle_escalation"),
    }


def agent_reason_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
    """Call Gemini (with retry) to either invoke tools or synthesize the final reply."""
    db = _get_db(config)
    nodes = _append_node(state, "agent_reason")
    contents = list(state.get("gemini_contents") or [])
    if not contents:
        contents = _history_to_gemini_contents(state.get("history") or [])

    try:
        client, model_name = gemini_service._build_client()
    except gemini_service.GeminiConfigError as exc:
        return {
            "error": str(exc),
            "model": get_settings().gemini_model,
            "nodes_executed": nodes,
        }

    gen_config = types.GenerateContentConfig(
        system_instruction=_build_node_system_instruction(state),
        temperature=0.3,
        thinking_config=types.ThinkingConfig(
            thinking_level=types.ThinkingLevel.LOW
        ),
        tools=[SUPPORT_TOOLS] if db is not None else None,
        automatic_function_calling=types.AutomaticFunctionCallingConfig(
            disable=True
        ),
    )

    try:
        response, retries_used = call_with_retry(
            lambda: client.models.generate_content(
                model=model_name,
                contents=contents,
                config=gen_config,
            )
        )
    except genai_errors.APIError as exc:
        return {
            "error": f"Gemini API error ({exc.code}): {exc.message}",
            "model": model_name,
            "retry_count": state.get("retry_count", 0) + 2,
            "nodes_executed": nodes,
        }
    except Exception as exc:
        return {
            "error": f"Failed to reach Gemini API: {exc}",
            "model": model_name,
            "retry_count": state.get("retry_count", 0) + 2,
            "nodes_executed": nodes,
        }

    total_retries = state.get("retry_count", 0) + retries_used
    function_calls = response.function_calls or []

    if function_calls and db is not None and state.get("tool_round", 0) < MAX_TOOL_ROUNDS:
        if response.candidates and response.candidates[0].content:
            contents.append(response.candidates[0].content)

        pending = [
            {
                "id": getattr(fc, "id", None),
                "name": fc.name or "",
                "args": dict(fc.args) if fc.args else {},
            }
            for fc in function_calls
        ]
        return {
            "model": model_name,
            "gemini_contents": contents,
            "pending_function_calls": pending,
            "retry_count": total_retries,
            "error": None,
            "nodes_executed": nodes,
        }

    reply_text = (response.text or "").strip()
    if not reply_text:
        reply_text = (
            "I'm sorry, I wasn't able to generate a response just now. "
            "Could you please rephrase your question?"
        )

    return {
        "model": model_name,
        "gemini_contents": contents,
        "pending_function_calls": [],
        "reply": reply_text,
        "retry_count": total_retries,
        "error": None,
        "nodes_executed": nodes,
    }


def route_after_reason(state: AgentState) -> str:
    """Conditional edge routing after `agent_reason`."""
    if state.get("error"):
        return "error_fallback"
    if state.get("pending_function_calls") and state.get("tool_round", 0) < MAX_TOOL_ROUNDS:
        return "execute_tools"
    return "end"


def execute_tools_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
    """Execute pending Gemini function calls with isolated error handling."""
    db = _get_db(config)
    nodes = _append_node(state, "execute_tools")
    contents = list(state.get("gemini_contents") or [])
    tool_calls = list(state.get("tool_calls", []))
    customer_id = state.get("customer_id")
    pending = state.get("pending_function_calls") or []

    response_parts: list[types.Part] = []
    new_records: list[ToolCallRecord] = []

    for fc in pending:
        tool_name = str(fc.get("name") or "")
        tool_args = dict(fc.get("args") or {})
        try:
            if db is None:
                tool_result: dict[str, Any] = {"error": "Database session unavailable."}
            else:
                tool_result = execute_tool(
                    db=db,
                    name=tool_name,
                    arguments=tool_args,
                    default_customer_id=customer_id,
                )
        except Exception as exc:
            tool_result = {"error": f"Tool '{tool_name}' failed: {exc}"}

        record = ToolCallRecord(
            name=tool_name,
            arguments=tool_args,
            result=tool_result,
        )
        new_records.append(record)
        tool_calls.append(record)
        response_parts.append(
            types.Part.from_function_response(
                name=tool_name,
                response=tool_result,
                id=fc.get("id"),
            )
        )

    contents.append(types.Content(role="user", parts=response_parts))
    extracted_citations = gemini_service._extract_citations(new_records)
    merged_citations = _merge_citations(state.get("citations", []), extracted_citations)

    return {
        "gemini_contents": contents,
        "pending_function_calls": [],
        "tool_calls": tool_calls,
        "citations": merged_citations,
        "tool_round": state.get("tool_round", 0) + 1,
        "nodes_executed": nodes,
    }


def error_fallback_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
    """Return a graceful, safe customer-facing message if the LLM cannot be reached."""
    nodes = _append_node(state, "error_fallback")
    citations = state.get("citations") or []

    if citations:
        top = citations[0]
        reply = (
            "I'm experiencing a brief connection issue with our AI service right now, "
            f"but I found a relevant policy excerpt for you: {top.snippet} "
            f"[{top.source} — {top.section}]. Please try again in a moment or let me know "
            "if you'd like to speak with a human specialist."
        )
    else:
        reply = (
            "I'm sorry — I'm experiencing a temporary connection issue right now and couldn't "
            "complete your request. Please try again in a moment, or reply that you'd like to "
            "speak with a human specialist and I'll open an escalation ticket for you immediately."
        )

    return {
        "reply": reply,
        "model": state.get("model") or get_settings().gemini_model,
        "nodes_executed": nodes,
    }
