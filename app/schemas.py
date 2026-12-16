"""Pydantic request and response schemas."""

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


OrderStatus = Literal["processing", "shipped", "delivered", "cancelled"]
TicketCategory = Literal[
    "damaged_item",
    "delivery_issue",
    "refund_request",
    "cancellation",
    "general",
]
TicketPriority = Literal["low", "medium", "high"]
TicketStatus = Literal["open", "in_progress", "escalated", "resolved"]
MessageRole = Literal["user", "assistant"]


class HealthResponse(BaseModel):
    status: str
    app_env: str
    gemini_model: str
    gemini_configured: bool


class OrderRead(BaseModel):
    id: str
    customer_id: str
    customer_name: str
    items_summary: str
    total_amount: float
    status: OrderStatus
    tracking_number: str | None = None
    estimated_delivery: str | None = None
    cancellation_reason: str | None = None
    cancellable: bool
    created_at: datetime
    updated_at: datetime

    model_config = ConfigDict(from_attributes=True)


class CancelOrderRequest(BaseModel):
    reason: str | None = Field(
        default=None,
        max_length=500,
        description="Optional reason provided by the customer for cancelling.",
    )


class CancelOrderResponse(BaseModel):
    success: bool
    order: OrderRead
    message: str


class TicketCreate(BaseModel):
    subject: str = Field(..., min_length=3, max_length=200)
    description: str = Field(..., min_length=5, max_length=2000)
    customer_id: str | None = Field(default=None, max_length=32)
    order_id: str | None = Field(default=None, max_length=32)
    category: TicketCategory = "general"
    priority: TicketPriority = "medium"


class TicketRead(BaseModel):
    id: str
    customer_id: str | None = None
    order_id: str | None = None
    subject: str
    description: str
    category: TicketCategory
    priority: TicketPriority
    status: TicketStatus
    created_at: datetime
    updated_at: datetime

    model_config = ConfigDict(from_attributes=True)


class MessageRead(BaseModel):
    id: int
    conversation_id: str
    role: MessageRole
    content: str
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000)
    conversation_id: str | None = Field(
        default=None,
        max_length=36,
        description="Existing conversation ID to continue; omit to start a new conversation.",
    )
    customer_id: str | None = Field(
        default=None,
        max_length=32,
        description="Optional customer ID (e.g. CUST-101) associated with a new conversation.",
    )


class ToolCallRecord(BaseModel):
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    result: dict[str, Any] = Field(default_factory=dict)


class ChatResponse(BaseModel):
    conversation_id: str
    reply: str
    model: str
    history_length: int
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)


class ConversationSummary(BaseModel):
    id: str
    customer_id: str | None = None
    title: str
    message_count: int
    created_at: datetime
    updated_at: datetime


class ConversationDetail(BaseModel):
    id: str
    customer_id: str | None = None
    title: str
    messages: list[MessageRead]
    created_at: datetime
    updated_at: datetime

    model_config = ConfigDict(from_attributes=True)


class KnowledgeIngestRequest(BaseModel):
    reset: bool = Field(
        default=False,
        description="When true, drops and rebuilds the ChromaDB collection from scratch.",
    )


class KnowledgeIngestResponse(BaseModel):
    documents_processed: int
    chunks_indexed: int
    collection_name: str
    embedding_model: str
    sources: list[str]
    categories: list[str]


class KnowledgeStatsResponse(BaseModel):
    collection_name: str
    persist_dir: str
    embedding_model: str
    total_chunks: int
    sources: dict[str, int]
    categories: dict[str, int]
