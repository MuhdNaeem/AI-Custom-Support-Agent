"""Support ticket endpoints."""

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from app.database import get_db
from app.schemas import TicketCreate, TicketRead
from app.services import ticket_service

router = APIRouter(prefix="/api/tickets", tags=["Tickets"])


@router.get("", response_model=list[TicketRead])
def list_tickets(
    ticket_status: str | None = Query(
        default=None, alias="status", description="Filter by ticket status"
    ),
    order_id: str | None = Query(default=None, description="Filter by order ID"),
    db: Session = Depends(get_db),
) -> list[TicketRead]:
    """List support tickets."""
    return ticket_service.list_tickets(db, status=ticket_status, order_id=order_id)


@router.get("/{ticket_id}", response_model=TicketRead)
def get_ticket(ticket_id: str, db: Session = Depends(get_db)) -> TicketRead:
    """Look up a specific support ticket by ID (e.g. TKT-2001)."""
    ticket = ticket_service.get_ticket(db, ticket_id)
    if ticket is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Ticket '{ticket_id}' not found.",
        )
    return ticket


@router.post("", response_model=TicketRead, status_code=status.HTTP_201_CREATED)
def create_ticket(
    payload: TicketCreate,
    db: Session = Depends(get_db),
) -> TicketRead:
    """Create a new customer support ticket."""
    try:
        return ticket_service.create_ticket(db, payload)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
