"""Chat, HITL approval, and conversation history/checkpoint endpoints."""

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from sqlalchemy.orm import Session

from app.agent.graph import (
    get_thread_state,
    resume_support_agent,
    run_support_agent,
)
from app.agent.guardrails import redact_sensitive_pii
from app.agent.memory import parse_approval_reply
from app.database import get_db
from app.schemas import (
    ApprovalRequest,
    ChatRequest,
    ChatResponse,
    ConversationDetail,
    ConversationStateResponse,
    ConversationSummary,
)
from app.services import conversation_service

router = APIRouter(prefix="/api")


@router.post("/chat", response_model=ChatResponse, tags=["Chat"])
def chat(
    payload: ChatRequest,
    db: Session = Depends(get_db),
) -> ChatResponse:
    """Send a customer message through the checkpointed LangGraph agent and persist history."""
    user_message = payload.message.strip()
    if not user_message:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Message cannot be blank.",
        )

    stored_user_message, _ = redact_sensitive_pii(user_message)

    try:
        conversation = conversation_service.get_or_create_conversation(
            db,
            conversation_id=payload.conversation_id,
            customer_id=payload.customer_id,
            initial_message=stored_user_message,
        )
    except LookupError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    conversation_service.append_message(
        db,
        conversation_id=conversation.id,
        role="user",
        content=stored_user_message,
    )

    history = conversation_service.get_messages(db, conversation.id)
    serialized_history = [
        {"role": msg.role, "content": msg.content} for msg in history
    ]

    # Check if this conversation is paused on a LangGraph HITL interrupt.
    thread_state = get_thread_state(conversation.id)
    if thread_state["requires_approval"]:
        decision = parse_approval_reply(stored_user_message)
        if decision is None:
            pending = thread_state["pending_action"]
            reminder = (
                f"You still have a pending approval request for order **{pending.order_id}**. "
                f"Please reply **yes** to confirm or **no** to keep the order, or call "
                f"`POST /api/chat/{conversation.id}/approve`."
            )
            conversation_service.append_message(
                db,
                conversation_id=conversation.id,
                role="assistant",
                content=reminder,
            )
            return ChatResponse(
                conversation_id=conversation.id,
                reply=reminder,
                model="",
                intent=thread_state.get("intent") or "cancel_order",
                nodes_executed=thread_state.get("nodes_executed") or [],
                retry_count=0,
                history_length=len(history) + 1,
                requires_approval=True,
                pending_action=pending,
                memory_summary=thread_state.get("memory_summary"),
            )

        agent_result = resume_support_agent(
            db=db,
            conversation_id=conversation.id,
            approved=decision,
            comment=stored_user_message,
        )
    else:
        agent_result = run_support_agent(
            db=db,
            conversation_id=conversation.id,
            user_message=user_message,
            history=serialized_history,
            customer_id=conversation.customer_id,
        )

    conversation_service.append_message(
        db,
        conversation_id=conversation.id,
        role="assistant",
        content=agent_result.reply,
    )

    return ChatResponse(
        conversation_id=conversation.id,
        reply=agent_result.reply,
        model=agent_result.model,
        intent=agent_result.intent,
        nodes_executed=agent_result.nodes_executed,
        retry_count=agent_result.retry_count,
        history_length=len(history) + 1,
        requires_approval=agent_result.requires_approval,
        pending_action=agent_result.pending_action,
        memory_summary=agent_result.memory_summary,
        tool_calls=agent_result.tool_calls,
        citations=agent_result.citations,
        guardrail_events=agent_result.guardrail_events,
    )


@router.post(
    "/chat/{conversation_id}/approve",
    response_model=ChatResponse,
    tags=["Chat"],
)
def approve_pending_action(
    conversation_id: str,
    payload: ApprovalRequest,
    db: Session = Depends(get_db),
) -> ChatResponse:
    """Explicitly approve or reject a paused Human-in-the-Loop action and resume the graph."""
    detail = conversation_service.get_conversation_detail(db, conversation_id)
    if detail is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Conversation '{conversation_id}' not found.",
        )

    try:
        agent_result = resume_support_agent(
            db=db,
            conversation_id=conversation_id,
            approved=payload.approved,
            comment=payload.comment,
        )
    except LookupError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc

    decision_label = "APPROVED" if payload.approved else "REJECTED"
    audit_note = (
        f"[HITL Decision: {decision_label}] {payload.comment}"
        if payload.comment
        else f"[HITL Decision: {decision_label}]"
    )
    conversation_service.append_message(
        db,
        conversation_id=conversation_id,
        role="user",
        content=audit_note,
    )
    conversation_service.append_message(
        db,
        conversation_id=conversation_id,
        role="assistant",
        content=agent_result.reply,
    )
    updated_history = conversation_service.get_messages(db, conversation_id)

    return ChatResponse(
        conversation_id=conversation_id,
        reply=agent_result.reply,
        model=agent_result.model,
        intent=agent_result.intent,
        nodes_executed=agent_result.nodes_executed,
        retry_count=agent_result.retry_count,
        history_length=len(updated_history),
        requires_approval=agent_result.requires_approval,
        pending_action=agent_result.pending_action,
        memory_summary=agent_result.memory_summary,
        tool_calls=agent_result.tool_calls,
        citations=agent_result.citations,
        guardrail_events=agent_result.guardrail_events,
    )


@router.get(
    "/conversations",
    response_model=list[ConversationSummary],
    tags=["Conversations"],
)
def list_conversations(
    customer_id: str | None = Query(
        default=None, description="Filter conversations by customer ID"
    ),
    db: Session = Depends(get_db),
) -> list[ConversationSummary]:
    """List saved customer support conversations."""
    return conversation_service.list_conversations(db, customer_id=customer_id)


@router.get(
    "/conversations/{conversation_id}",
    response_model=ConversationDetail,
    tags=["Conversations"],
)
def get_conversation(
    conversation_id: str,
    db: Session = Depends(get_db),
) -> ConversationDetail:
    """Retrieve a conversation and its full message history."""
    detail = conversation_service.get_conversation_detail(db, conversation_id)
    if detail is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Conversation '{conversation_id}' not found.",
        )
    return detail


@router.get(
    "/conversations/{conversation_id}/state",
    response_model=ConversationStateResponse,
    tags=["Conversations"],
)
def get_conversation_state(
    conversation_id: str,
    db: Session = Depends(get_db),
) -> ConversationStateResponse:
    """Inspect persisted LangGraph SQLite checkpoint state and any pending HITL approval."""
    detail = conversation_service.get_conversation_detail(db, conversation_id)
    if detail is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Conversation '{conversation_id}' not found.",
        )
    state_info = get_thread_state(conversation_id)
    return ConversationStateResponse(**state_info)


@router.delete(
    "/conversations/{conversation_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    tags=["Conversations"],
)
def delete_conversation(
    conversation_id: str,
    db: Session = Depends(get_db),
) -> Response:
    """Delete a conversation and all of its messages."""
    deleted = conversation_service.delete_conversation(db, conversation_id)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Conversation '{conversation_id}' not found.",
        )
    return Response(status_code=status.HTTP_204_NO_CONTENT)
