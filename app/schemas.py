"""Pydantic request and response schemas."""

from datetime import datetime
from typing import Literal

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
