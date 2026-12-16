"""Conversation and message persistence service."""

from uuid import uuid4

from sqlalchemy import func, select
from sqlalchemy.orm import Session, selectinload

from app.models import Conversation, Customer, Message, utc_now
from app.schemas import ConversationDetail, ConversationSummary, MessageRead


def _build_title(initial_message: str | None) -> str:
    """Create a concise conversation title from the first customer message."""
    if not initial_message:
        return "New support conversation"
    cleaned = " ".join(initial_message.strip().split())
    if len(cleaned) <= 60:
        return cleaned
    return f"{cleaned[:57]}..."


def get_or_create_conversation(
    db: Session,
    conversation_id: str | None = None,
    customer_id: str | None = None,
    initial_message: str | None = None,
) -> Conversation:
    """Fetch an existing conversation by ID, or create a new one if ID is omitted."""
    if conversation_id:
        conversation = db.get(Conversation, conversation_id.strip())
        if conversation is None:
            raise LookupError(f"Conversation '{conversation_id}' not found.")
        return conversation

    normalized_customer_id = customer_id.strip().upper() if customer_id else None
    if normalized_customer_id is not None:
        customer = db.get(Customer, normalized_customer_id)
        if customer is None:
            raise ValueError(f"Customer '{normalized_customer_id}' does not exist.")

    conversation = Conversation(
        id=f"CONV-{uuid4().hex[:8].upper()}",
        customer_id=normalized_customer_id,
        title=_build_title(initial_message),
    )
    db.add(conversation)
    db.commit()
    db.refresh(conversation)
    return conversation


def append_message(
    db: Session,
    conversation_id: str,
    role: str,
    content: str,
) -> Message:
    """Persist a single user or assistant message and bump conversation.updated_at."""
    conversation = db.get(Conversation, conversation_id)
    if conversation is None:
        raise LookupError(f"Conversation '{conversation_id}' not found.")

    message = Message(
        conversation_id=conversation_id,
        role=role,
        content=content,
    )
    conversation.updated_at = utc_now()
    db.add(message)
    db.commit()
    db.refresh(message)
    return message


def get_messages(db: Session, conversation_id: str) -> list[Message]:
    """Return all messages in a conversation ordered chronologically."""
    stmt = (
        select(Message)
        .where(Message.conversation_id == conversation_id)
        .order_by(Message.id.asc())
    )
    return list(db.scalars(stmt).all())


def list_conversations(
    db: Session,
    customer_id: str | None = None,
) -> list[ConversationSummary]:
    """List conversations ordered by most recently updated, with message counts."""
    count_subq = (
        select(Message.conversation_id, func.count(Message.id).label("message_count"))
        .group_by(Message.conversation_id)
        .subquery()
    )
    stmt = (
        select(
            Conversation,
            func.coalesce(count_subq.c.message_count, 0).label("message_count"),
        )
        .outerjoin(count_subq, Conversation.id == count_subq.c.conversation_id)
        .order_by(Conversation.updated_at.desc())
    )
    if customer_id:
        stmt = stmt.where(Conversation.customer_id == customer_id.strip().upper())

    rows = db.execute(stmt).all()
    return [
        ConversationSummary(
            id=conv.id,
            customer_id=conv.customer_id,
            title=conv.title,
            message_count=int(msg_count),
            created_at=conv.created_at,
            updated_at=conv.updated_at,
        )
        for conv, msg_count in rows
    ]


def get_conversation_detail(
    db: Session,
    conversation_id: str,
) -> ConversationDetail | None:
    """Return a conversation along with its full ordered message history."""
    stmt = (
        select(Conversation)
        .options(selectinload(Conversation.messages))
        .where(Conversation.id == conversation_id.strip())
    )
    conversation = db.scalar(stmt)
    if conversation is None:
        return None
    return ConversationDetail(
        id=conversation.id,
        customer_id=conversation.customer_id,
        title=conversation.title,
        messages=[MessageRead.model_validate(m) for m in conversation.messages],
        created_at=conversation.created_at,
        updated_at=conversation.updated_at,
    )


def delete_conversation(db: Session, conversation_id: str) -> bool:
    """Delete a conversation and its messages. Returns True if deleted."""
    conversation = db.get(Conversation, conversation_id.strip())
    if conversation is None:
        return False
    db.delete(conversation)
    db.commit()
    return True
