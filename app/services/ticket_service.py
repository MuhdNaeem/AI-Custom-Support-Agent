"""Support ticket lookup and creation business logic."""

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import Customer, Order, Ticket
from app.schemas import TicketCreate, TicketRead, TicketStatus, TicketUpdate
from app.services.order_service import normalize_order_id


def _next_ticket_id(db: Session) -> str:
    """Generate the next sequential TKT-XXXX identifier."""
    existing_ids = db.scalars(select(Ticket.id)).all()
    max_num = 2000
    for tid in existing_ids:
        if tid.startswith("TKT-"):
            suffix = tid.removeprefix("TKT-")
            if suffix.isdigit():
                max_num = max(max_num, int(suffix))
    return f"TKT-{max_num + 1}"


def list_tickets(
    db: Session,
    status: str | None = None,
    order_id: str | None = None,
) -> list[TicketRead]:
    """Return support tickets optionally filtered by status or order_id."""
    stmt = select(Ticket).order_by(Ticket.created_at.desc(), Ticket.id.desc())
    if status:
        stmt = stmt.where(Ticket.status == status.strip().lower())
    if order_id:
        stmt = stmt.where(Ticket.order_id == normalize_order_id(order_id))
    tickets = db.scalars(stmt).all()
    return [TicketRead.model_validate(ticket) for ticket in tickets]


def get_ticket(db: Session, ticket_id: str) -> TicketRead | None:
    """Look up a single support ticket by ID."""
    normalized = ticket_id.strip().lstrip("#").upper()
    ticket = db.get(Ticket, normalized)
    if ticket is None:
        return None
    return TicketRead.model_validate(ticket)


def create_ticket(
    db: Session,
    payload: TicketCreate,
    *,
    initial_status: TicketStatus = "open",
) -> TicketRead:
    """Create and persist a new support ticket."""
    normalized_order_id: str | None = None
    normalized_customer_id: str | None = (
        payload.customer_id.strip().upper() if payload.customer_id else None
    )

    if payload.order_id:
        normalized_order_id = normalize_order_id(payload.order_id)
        order = db.get(Order, normalized_order_id)
        if order is None:
            raise ValueError(f"Order {normalized_order_id} does not exist.")
        if normalized_customer_id is None:
            normalized_customer_id = order.customer_id

    if normalized_customer_id is not None:
        customer = db.get(Customer, normalized_customer_id)
        if customer is None:
            raise ValueError(f"Customer {normalized_customer_id} does not exist.")

    ticket = Ticket(
        id=_next_ticket_id(db),
        customer_id=normalized_customer_id,
        order_id=normalized_order_id,
        subject=payload.subject.strip(),
        description=payload.description.strip(),
        category=payload.category,
        priority=payload.priority,
        status=initial_status,
    )
    db.add(ticket)
    db.commit()
    db.refresh(ticket)
    return TicketRead.model_validate(ticket)


def update_ticket(
    db: Session,
    ticket_id: str,
    payload: TicketUpdate,
) -> TicketRead | None:
    """Update a support ticket's status and/or priority."""
    normalized = ticket_id.strip().lstrip("#").upper()
    ticket = db.get(Ticket, normalized)
    if ticket is None:
        return None

    if payload.status is not None:
        ticket.status = payload.status
    if payload.priority is not None:
        ticket.priority = payload.priority

    db.commit()
    db.refresh(ticket)
    return TicketRead.model_validate(ticket)
