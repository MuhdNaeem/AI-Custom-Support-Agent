"""LangGraph workflow nodes, guardrails, HITL approval interrupts, and conditional routing."""

from typing import Any

from google.genai import errors as genai_errors
from google.genai import types
from langchain_core.runnables import RunnableConfig
from langgraph.types import interrupt
from sqlalchemy.orm import Session

from app.agent.classifier import classify_intent
from app.agent.guardrails import (
    authorize_order_access,
    check_input_guardrails,
    check_output_guardrails,
)
from app.agent.retry import call_with_retry
from app.agent.state import AgentState
from app.config import get_settings
from app.rag.retriever import search_knowledge_base
from app.schemas import Citation, GuardrailEvent, TicketCreate, ToolCallRecord
from app.services import gemini_service, order_service, ticket_service
from app.services.tool_executor import SUPPORT_TOOLS, execute_tool

MAX_TOOL_ROUNDS = 5


def _get_db(config: RunnableConfig) -> Session | None:
    configurable = config.get("configurable") or {}
    return configurable.get("db")


def _append_node(state: AgentState, node_name: str) -> list[str]:
    return [*state.get("nodes_executed", []), node_name]


def _serialize_content(content: types.Content) -> dict[str, Any]:
    return content.model_dump(mode="json", exclude_none=True)


def _deserialize_contents(raw_contents: list[dict[str, Any]]) -> list[types.Content]:
    return [types.Content.model_validate(item) for item in raw_contents]


def _merge_citation_dicts(
    existing: list[dict[str, Any]],
    incoming: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    by_key: dict[tuple[str, str], dict[str, Any]] = {
        (str(c.get("source", "")), str(c.get("section", ""))): c for c in existing
    }
    for citation in incoming:
        key = (str(citation.get("source", "")), str(citation.get("section", "")))
        current = by_key.get(key)
        if current is None or float(citation.get("score", 0.0)) > float(current.get("score", 0.0)):
            by_key[key] = citation
    return sorted(by_key.values(), key=lambda c: float(c.get("score", 0.0)), reverse=True)


def _history_to_serialized_contents(history: list[dict[str, str]]) -> list[dict[str, Any]]:
    contents: list[dict[str, Any]] = []
    for turn in history:
        gemini_role = "model" if turn.get("role") == "assistant" else "user"
        content = types.Content(
            role=gemini_role,
            parts=[types.Part.from_text(text=turn.get("content", ""))],
        )
        contents.append(_serialize_content(content))
    return contents


def _build_node_system_instruction(state: AgentState) -> str:
    base = gemini_service._build_system_instruction(state.get("customer_id"))
    additions: list[str] = []

    memory_summary = state.get("memory_summary")
    if memory_summary:
        additions.append(f"Earlier conversation memory summary:\n{memory_summary}")

    remembered_orders = state.get("remembered_order_ids") or []
    if remembered_orders:
        additions.append(
            f"Orders mentioned earlier in this conversation: {', '.join(remembered_orders)}."
        )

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


def guardrail_check_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
    """Run input prompt-injection and PII redaction guardrails before intent classification."""
    result = check_input_guardrails(state["user_message"])
    events = [
        *state.get("guardrail_events", []),
        *(e.model_dump() for e in result.events),
    ]
    nodes = _append_node(state, "guardrail_check")

    updated_history = list(state.get("history") or [])
    if updated_history and updated_history[-1].get("role") == "user":
        updated_history[-1] = {
            **updated_history[-1],
            "content": result.sanitized_message,
        }

    if result.blocked:
        return {
            "blocked": True,
            "user_message": result.sanitized_message,
            "history": updated_history,
            "guardrail_events": events,
            "intent": "general_chat",
            "reply": result.block_reply or "I cannot process that request.",
            "model": get_settings().gemini_model,
            "nodes_executed": nodes,
        }

    return {
        "blocked": False,
        "user_message": result.sanitized_message,
        "history": updated_history,
        "guardrail_events": events,
        "nodes_executed": nodes,
    }


def route_after_guardrail(state: AgentState) -> str:
    """Conditional edge routing after `guardrail_check`."""
    return "blocked" if state.get("blocked") else "classify_intent"


def classify_intent_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
    """Classify the latest customer message and extract order/policy entities."""
    classification = classify_intent(
        message=state["user_message"],
        history=state.get("history"),
    )
    order_id = classification.order_id
    if not order_id and state.get("remembered_order_ids"):
        # Carry forward the most recently discussed order ID when intent is order-related.
        if classification.intent in ("order_status", "cancel_order", "damaged_or_issue"):
            order_id = state["remembered_order_ids"][-1]

    return {
        "intent": classification.intent,
        "intent_confidence": classification.confidence,
        "intent_reasoning": classification.reasoning,
        "extracted_order_id": order_id,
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
        ).model_dump()
        for c in chunks
    ]
    return {
        "retrieved_chunks": serialized,
        "citations": _merge_citation_dicts(state.get("citations", []), new_citations),
        "nodes_executed": _append_node(state, "retrieve_policy"),
    }


def handle_escalation_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
    """Create a high-priority escalated ticket with conversation context and hand off to a human."""
    db = _get_db(config)
    settings = get_settings()
    customer_id = state.get("customer_id")
    order_id = state.get("extracted_order_id")
    user_msg = state["user_message"].strip()
    history = state.get("history") or []
    guardrail_events = list(state.get("guardrail_events", []))

    recent_turns = [
        f"{t.get('role', 'user')}: {t.get('content', '').strip()}"
        for t in history[-4:]
        if t.get("content", "").strip()
    ]
    context_summary = " | ".join(recent_turns) if recent_turns else user_msg
    description = (
        f"Escalation requested in conversation {state.get('conversation_id', 'N/A')}.\n"
        f"Latest message: {user_msg}\n"
        f"Recent context: {context_summary}"
    )[:2000]

    tool_calls = list(state.get("tool_calls", []))
    created_ticket_id: str | None = None

    if db is not None:
        safe_order_id = order_id
        if safe_order_id and customer_id:
            linked = order_service.get_order(db, safe_order_id)
            if linked is not None:
                auth_event = authorize_order_access(
                    authenticated_customer_id=customer_id,
                    order_customer_id=linked.customer_id,
                    order_id=linked.id,
                    action="escalate_order",
                )
                if auth_event is not None:
                    guardrail_events.append(auth_event.model_dump())
                    safe_order_id = None

        ticket_args = {
            "subject": "Human support escalation request",
            "description": description,
            "order_id": safe_order_id,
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
                    order_id=safe_order_id,
                    customer_id=customer_id,
                    category="general",
                    priority="high",
                ),
                initial_status="escalated",
            )
            created_ticket_id = ticket.id
            tool_calls.append(
                ToolCallRecord(
                    name="create_support_ticket",
                    arguments={k: v for k, v in ticket_args.items() if v is not None},
                    result={"created": True, "ticket": ticket.model_dump(mode="json")},
                ).model_dump()
            )
        except ValueError:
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
                initial_status="escalated",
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
                ).model_dump()
            )

    if created_ticket_id:
        reply = (
            f"I've escalated your request to a human support specialist and created high-priority "
            f"escalated ticket **{created_ticket_id}**. Human specialists are available "
            f"**Monday–Friday, 9:00 AM – 6:00 PM EST** and will follow up with you as soon as "
            f"possible [faq_and_escalation.md — When We Escalate to a Human Specialist]."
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
        "guardrail_events": guardrail_events,
        "nodes_executed": _append_node(state, "handle_escalation"),
    }


def agent_reason_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
    """Call Gemini (with retry) to either invoke tools or synthesize the final reply."""
    db = _get_db(config)
    nodes = _append_node(state, "agent_reason")
    serialized_contents = list(state.get("gemini_contents") or [])
    if not serialized_contents:
        serialized_contents = _history_to_serialized_contents(state.get("history") or [])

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

    typed_contents = _deserialize_contents(serialized_contents)

    try:
        response, retries_used = call_with_retry(
            lambda: client.models.generate_content(
                model=model_name,
                contents=typed_contents,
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
            serialized_contents.append(_serialize_content(response.candidates[0].content))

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
            "gemini_contents": serialized_contents,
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

    reply_text, output_events = check_output_guardrails(reply_text)
    all_guardrail_events = [
        *state.get("guardrail_events", []),
        *(e.model_dump() for e in output_events),
    ]

    return {
        "model": model_name,
        "gemini_contents": serialized_contents,
        "pending_function_calls": [],
        "reply": reply_text,
        "retry_count": total_retries,
        "guardrail_events": all_guardrail_events,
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
    """Execute pending Gemini function calls with runtime HITL gating on `cancel_order`."""
    db = _get_db(config)
    nodes = _append_node(state, "execute_tools")
    serialized_contents = list(state.get("gemini_contents") or [])
    tool_calls = list(state.get("tool_calls", []))
    customer_id = state.get("customer_id")
    pending = state.get("pending_function_calls") or []

    response_parts: list[types.Part] = []
    new_records: list[ToolCallRecord] = []
    guardrail_events = list(state.get("guardrail_events", []))

    for fc in pending:
        tool_name = str(fc.get("name") or "")
        tool_args = dict(fc.get("args") or {})
        tool_result: dict[str, Any]

        # Runtime Human-in-the-Loop approval gate before mutating an eligible order.
        if tool_name == "cancel_order" and db is not None:
            raw_order_id = str(tool_args.get("order_id", "")).strip()
            existing_order = (
                order_service.get_order(db, raw_order_id) if raw_order_id else None
            )
            auth_event = (
                authorize_order_access(
                    authenticated_customer_id=customer_id,
                    order_customer_id=existing_order.customer_id,
                    order_id=existing_order.id,
                    action="cancel_order",
                )
                if existing_order is not None
                else None
            )

            if existing_order is not None and auth_event is None and existing_order.status == "processing":
                reason = tool_args.get("reason")
                decision = interrupt(
                    {
                        "action": "cancel_order",
                        "order_id": existing_order.id,
                        "items_summary": existing_order.items_summary,
                        "total_amount": existing_order.total_amount,
                        "reason": str(reason) if reason else None,
                        "prompt": (
                            f"Approval required: Please confirm you want to cancel order "
                            f"**{existing_order.id}** ({existing_order.items_summary}, "
                            f"${existing_order.total_amount:.2f}). Reply **yes** to confirm, "
                            f"**no** to keep the order, or call `/api/chat/{state.get('conversation_id')}/approve`."
                        ),
                    }
                )
                approved = bool(
                    decision.get("approved")
                    if isinstance(decision, dict)
                    else decision
                )
                comment = (
                    decision.get("comment") if isinstance(decision, dict) else None
                )
                if not approved:
                    tool_result = {
                        "success": False,
                        "rejected_by_human": True,
                        "message": (
                            f"Cancellation of order {existing_order.id} was rejected; "
                            "the order remains active."
                        ),
                        "order": existing_order.model_dump(mode="json"),
                    }
                else:
                    if not tool_args.get("reason") and comment:
                        tool_args["reason"] = str(comment)
                    tool_result = execute_tool(
                        db=db,
                        name=tool_name,
                        arguments=tool_args,
                        default_customer_id=customer_id,
                    )
            else:
                tool_result = execute_tool(
                    db=db,
                    name=tool_name,
                    arguments=tool_args,
                    default_customer_id=customer_id,
                )
        else:
            try:
                if db is None:
                    tool_result = {"error": "Database session unavailable."}
                else:
                    tool_result = execute_tool(
                        db=db,
                        name=tool_name,
                        arguments=tool_args,
                        default_customer_id=customer_id,
                    )
            except Exception as exc:
                tool_result = {"error": f"Tool '{tool_name}' failed: {exc}"}

        raw_event = tool_result.get("guardrail_event")
        if isinstance(raw_event, dict):
            guardrail_events.append(GuardrailEvent(**raw_event).model_dump())

        record = ToolCallRecord(
            name=tool_name,
            arguments=tool_args,
            result=tool_result,
        )
        new_records.append(record)
        tool_calls.append(record.model_dump())
        try:
            fr_part = types.Part.from_function_response(
                name=tool_name,
                response=tool_result,
                id=fc.get("id"),
            )
        except TypeError:
            fr_part = types.Part.from_function_response(
                name=tool_name,
                response=tool_result,
            )
        response_parts.append(fr_part)

    serialized_contents.append(
        _serialize_content(types.Content(role="user", parts=response_parts))
    )
    extracted_citations = [
        c.model_dump() for c in gemini_service._extract_citations(new_records)
    ]
    merged_citations = _merge_citation_dicts(
        state.get("citations", []),
        extracted_citations,
    )

    return {
        "gemini_contents": serialized_contents,
        "pending_function_calls": [],
        "tool_calls": tool_calls,
        "citations": merged_citations,
        "guardrail_events": guardrail_events,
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
            f"but I found a relevant policy excerpt for you: {top['snippet']} "
            f"[{top['source']} — {top['section']}]. Please try again in a moment or let me know "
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
