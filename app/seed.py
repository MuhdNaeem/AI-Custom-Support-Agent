"""Idempotent seed data for the simulated e-commerce database."""

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.models import Customer, Order, Ticket


def seed_database(db: Session) -> None:
    """Populate initial customers, orders, and tickets if the database is empty."""
    existing_customers = db.scalar(select(func.count()).select_from(Customer)) or 0
    if existing_customers > 0:
        return

    customers = [
        Customer(
            id="CUST-101",
            name="Ayesha Khan",
            email="ayesha.khan@example.com",
        ),
        Customer(
            id="CUST-102",
            name="Daniel Rivera",
            email="daniel.rivera@example.com",
        ),
        Customer(
            id="CUST-103",
            name="Priya Patel",
            email="priya.patel@example.com",
        ),
    ]

    orders = [
        Order(
            id="ORD-1024",
            customer_id="CUST-101",
            items_summary="Wireless Noise-Cancelling Headphones (x1)",
            total_amount=189.99,
            status="processing",
            tracking_number=None,
            estimated_delivery="2026-12-22",
        ),
        Order(
            id="ORD-1025",
            customer_id="CUST-101",
            items_summary="Mechanical Keyboard (x1), Extended Desk Mat (x1)",
            total_amount=145.50,
            status="shipped",
            tracking_number="TRK-8841209",
            estimated_delivery="2026-12-19",
        ),
        Order(
            id="ORD-1026",
            customer_id="CUST-102",
            items_summary='27" 4K USB-C Monitor (x1)',
            total_amount=429.00,
            status="delivered",
            tracking_number="TRK-7730194",
            estimated_delivery="2026-12-10",
        ),
        Order(
            id="ORD-1027",
            customer_id="CUST-103",
            items_summary="Ergonomic Standing Desk Converter (x1)",
            total_amount=259.00,
            status="processing",
            tracking_number=None,
            estimated_delivery="2026-12-23",
        ),
        Order(
            id="ORD-1028",
            customer_id="CUST-102",
            items_summary="USB-C Multiport Hub (x2)",
            total_amount=68.00,
            status="cancelled",
            tracking_number=None,
            estimated_delivery=None,
            cancellation_reason="Customer ordered wrong connector type",
        ),
    ]

    tickets = [
        Ticket(
            id="TKT-2001",
            customer_id="CUST-102",
            order_id="ORD-1026",
            subject="Scratch on monitor stand",
            description="The monitor works great, but the metal stand arrived with a noticeable scratch on the base.",
            category="damaged_item",
            priority="medium",
            status="open",
        ),
    ]

    db.add_all(customers)
    db.flush()
    db.add_all(orders)
    db.flush()
    db.add_all(tickets)
    db.commit()
