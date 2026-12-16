"""Mock e-commerce order endpoints."""

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from app.database import get_db
from app.schemas import CancelOrderRequest, CancelOrderResponse, OrderRead
from app.services import order_service

router = APIRouter(prefix="/api/orders", tags=["Orders"])


@router.get("", response_model=list[OrderRead])
def list_orders(
    customer_id: str | None = Query(default=None, description="Filter by customer ID"),
    order_status: str | None = Query(
        default=None, alias="status", description="Filter by order status"
    ),
    db: Session = Depends(get_db),
) -> list[OrderRead]:
    """List mock e-commerce orders."""
    return order_service.list_orders(db, customer_id=customer_id, status=order_status)


@router.get("/{order_id}", response_model=OrderRead)
def get_order(order_id: str, db: Session = Depends(get_db)) -> OrderRead:
    """Look up a specific order by ID (e.g. ORD-1024)."""
    order = order_service.get_order(db, order_id)
    if order is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Order '{order_id}' not found.",
        )
    return order


@router.post("/{order_id}/cancel", response_model=CancelOrderResponse)
def cancel_order(
    order_id: str,
    payload: CancelOrderRequest | None = None,
    db: Session = Depends(get_db),
) -> CancelOrderResponse:
    """Cancel an order if it is still in 'processing' status."""
    reason = payload.reason if payload else None
    success, order, message = order_service.cancel_order(db, order_id, reason=reason)
    if order is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=message,
        )
    if not success:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=message,
        )
    return CancelOrderResponse(success=True, order=order, message=message)
