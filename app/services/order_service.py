"""Order lookup and cancellation business logic."""

from sqlalchemy import select
from sqlalchemy.orm import Session, joinedload

from app.models import Order
from app.schemas import OrderRead


def normalize_order_id(order_id: str) -> str:
    """Normalize user-provided IDs like '#ord-1024' to 'ORD-1024'."""
    return order_id.strip().lstrip("#").upper()


def to_order_read(order: Order) -> OrderRead:
    """Convert an Order ORM model into an OrderRead schema."""
    return OrderRead(
        id=order.id,
        customer_id=order.customer_id,
        customer_name=order.customer.name if order.customer else "Unknown Customer",
        items_summary=order.items_summary,
        total_amount=order.total_amount,
        status=order.status,
        tracking_number=order.tracking_number,
        estimated_delivery=order.estimated_delivery,
        cancellation_reason=order.cancellation_reason,
        cancellable=(order.status == "processing"),
        created_at=order.created_at,
        updated_at=order.updated_at,
    )


def list_orders(
    db: Session,
    customer_id: str | None = None,
    status: str | None = None,
) -> list[OrderRead]:
    """Return orders optionally filtered by customer_id and/or status."""
    stmt = select(Order).options(joinedload(Order.customer)).order_by(Order.id)
    if customer_id:
        stmt = stmt.where(Order.customer_id == customer_id.strip().upper())
    if status:
        stmt = stmt.where(Order.status == status.strip().lower())
    orders = db.scalars(stmt).all()
    return [to_order_read(order) for order in orders]


def get_order(db: Session, order_id: str) -> OrderRead | None:
    """Look up a single order by ID."""
    normalized = normalize_order_id(order_id)
    stmt = (
        select(Order)
        .options(joinedload(Order.customer))
        .where(Order.id == normalized)
    )
    order = db.scalar(stmt)
    if order is None:
        return None
    return to_order_read(order)


def cancel_order(
    db: Session,
    order_id: str,
    reason: str | None = None,
) -> tuple[bool, OrderRead | None, str]:
    """Cancel an order if eligible (only 'processing' orders may be cancelled)."""
    normalized = normalize_order_id(order_id)
    stmt = (
        select(Order)
        .options(joinedload(Order.customer))
        .where(Order.id == normalized)
    )
    order = db.scalar(stmt)
    if order is None:
        return False, None, f"Order {normalized} was not found."

    if order.status == "cancelled":
        return (
            False,
            to_order_read(order),
            f"Order {order.id} is already cancelled.",
        )

    if order.status != "processing":
        return (
            False,
            to_order_read(order),
            (
                f"Order {order.id} cannot be cancelled because its status is "
                f"'{order.status}'. Please initiate a return request instead."
            ),
        )

    order.status = "cancelled"
    order.cancellation_reason = reason or "Cancelled by customer request"
    db.commit()
    db.refresh(order)
    return (
        True,
        to_order_read(order),
        f"Order {order.id} has been successfully cancelled.",
    )
