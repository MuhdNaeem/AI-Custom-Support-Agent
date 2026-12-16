"""Tests for system health, mock e-commerce order APIs, and support ticket APIs."""

from fastapi.testclient import TestClient


def test_health_endpoint(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert "gemini_model" in body


def test_list_and_filter_orders(client: TestClient) -> None:
    all_orders = client.get("/api/orders")
    assert all_orders.status_code == 200
    assert len(all_orders.json()) == 5

    cust_orders = client.get("/api/orders", params={"customer_id": "CUST-101"})
    assert cust_orders.status_code == 200
    assert {o["id"] for o in cust_orders.json()} == {"ORD-1024", "ORD-1025"}

    shipped = client.get("/api/orders", params={"status": "shipped"})
    assert shipped.status_code == 200
    assert [o["id"] for o in shipped.json()] == ["ORD-1025"]


def test_get_order_normalizes_id_and_handles_not_found(client: TestClient) -> None:
    response = client.get("/api/orders/ord-1024")
    assert response.status_code == 200
    order = response.json()
    assert order["id"] == "ORD-1024"
    assert order["status"] == "processing"
    assert order["cancellable"] is True

    missing = client.get("/api/orders/ORD-9999")
    assert missing.status_code == 404


def test_cancel_processing_order_succeeds(client: TestClient) -> None:
    response = client.post(
        "/api/orders/ORD-1024/cancel",
        json={"reason": "Ordered by mistake"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["success"] is True
    assert body["order"]["status"] == "cancelled"
    assert body["order"]["cancellable"] is False
    assert body["order"]["cancellation_reason"] == "Ordered by mistake"

    # Re-cancelling an already cancelled order should return 409 Conflict
    second = client.post("/api/orders/ORD-1024/cancel")
    assert second.status_code == 409


def test_cancel_shipped_order_rejected(client: TestClient) -> None:
    response = client.post("/api/orders/ORD-1025/cancel")
    assert response.status_code == 409
    assert "return request" in response.json()["detail"].lower()


def test_create_and_fetch_support_ticket(client: TestClient) -> None:
    create_resp = client.post(
        "/api/tickets",
        json={
            "subject": "Cracked headphones box",
            "description": "The headphones arrived with a cracked earcup.",
            "order_id": "ORD-1024",
            "category": "damaged_item",
            "priority": "high",
        },
    )
    assert create_resp.status_code == 201
    ticket = create_resp.json()
    assert ticket["id"] == "TKT-2002"
    assert ticket["customer_id"] == "CUST-101"  # Auto-linked from ORD-1024
    assert ticket["order_id"] == "ORD-1024"
    assert ticket["status"] == "open"

    get_resp = client.get(f"/api/tickets/{ticket['id']}")
    assert get_resp.status_code == 200
    assert get_resp.json()["subject"] == "Cracked headphones box"


def test_create_ticket_rejects_unknown_order(client: TestClient) -> None:
    response = client.post(
        "/api/tickets",
        json={
            "subject": "Missing order",
            "description": "Cannot find order ORD-9999.",
            "order_id": "ORD-9999",
        },
    )
    assert response.status_code == 400
