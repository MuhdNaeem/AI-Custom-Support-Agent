"""Chat and conversation history endpoints."""

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from sqlalchemy.orm import Session

from app.database import get_db
from app.schemas import (
    ChatRequest,
    ChatResponse,
    ConversationDetail,
    ConversationSummary,
)
from app.services import conversation_service, gemini_service

router = APIRouter(prefix="/api")


@router.post("/chat", response_model=ChatResponse, tags=["Chat"])
def chat(
    payload: ChatRequest,
    db: Session = Depends(get_db),
) -> ChatResponse:
    """Send a customer message, persist conversation history, and return Gemini's reply."""
    user_message = payload.message.strip()
    if not user_message:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Message cannot be blank.",
        )

    try:
        conversation = conversation_service.get_or_create_conversation(
            db,
            conversation_id=payload.conversation_id,
            customer_id=payload.customer_id,
            initial_message=user_message,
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
        content=user_message,
    )

    history = conversation_service.get_messages(db, conversation.id)

    try:
        gemini_reply = gemini_service.generate_support_reply(
            history,
            db=db,
            customer_id=conversation.customer_id,
        )
    except gemini_service.GeminiConfigError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except gemini_service.GeminiAPIError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc),
        ) from exc

    conversation_service.append_message(
        db,
        conversation_id=conversation.id,
        role="assistant",
        content=gemini_reply.text,
    )

    return ChatResponse(
        conversation_id=conversation.id,
        reply=gemini_reply.text,
        model=gemini_reply.model,
        history_length=len(history) + 1,
        tool_calls=gemini_reply.tool_calls,
        citations=gemini_reply.citations,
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
