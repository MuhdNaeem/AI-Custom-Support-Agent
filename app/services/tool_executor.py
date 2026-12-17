"""Gemini function-calling declarations and tool execution dispatcher."""

from typing import Any

from google.genai import types
from pydantic import ValidationError
from sqlalchemy.orm import Session

from app.rag.retriever import search_knowledge_base
from app.schemas import TicketCreate
from app.services import order_service, ticket_service

SUPPORT_TOOLS = types.Tool(
    function_declarations=[
        types.FunctionDeclaration(
            name="search_company_policies",
            description=(
                "Search the company's official policy knowledge base (returns, shipping, "
                "cancellations, warranty, damaged items, refunds, payments, price matching, "
                "support hours, and human escalation guidelines). Always call this tool "
                "before answering policy or FAQ questions so answers are grounded and cited."
            ),
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Natural-language search query describing the policy question.",
                    },
                    "category": {
                        "type": "string",
                        "enum": [
                            "returns",
                            "shipping",
                            "cancellation",
                            "warranty",
                            "refunds",
                            "faq",
                        ],
                        "description": "Optional policy category metadata filter.",
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "Number of policy excerpts to retrieve (1-6, default 3).",
                    },
                },
                "required": ["query"],
            },
        ),
        types.FunctionDeclaration(
            name="get_order_status",
            description=(
                "Look up a customer's order details by order ID (for example 'ORD-1024'), "
                "including items, total, status, tracking number, estimated delivery, and "
                "whether the order is eligible for cancellation."
            ),
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "order_id": {
                        "type": "string",
                        "description": "The order identifier, e.g. ORD-1024.",
                    }
                },
                "required": ["order_id"],
            },
        ),
        types.FunctionDeclaration(
            name="list_customer_orders",
            description=(
                "List all orders belonging to a specific customer ID (for example 'CUST-101'). "
                "Use this when the customer asks about their orders without giving an order ID."
            ),
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "customer_id": {
                        "type": "string",
                        "description": "The customer identifier, e.g. CUST-101.",
                    }
                },
                "required": ["customer_id"],
            },
        ),
        types.FunctionDeclaration(
            name="cancel_order",
            description=(
                "Cancel an order if it is eligible (status must be 'processing'). "
                "Only call this AFTER checking get_order_status and AFTER the customer "
                "has explicitly confirmed they want to cancel."
            ),
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "order_id": {
                        "type": "string",
                        "description": "The order identifier to cancel, e.g. ORD-1024.",
                    },
                    "reason": {
                        "type": "string",
                        "description": "Optional reason for cancellation.",
                    },
                },
                "required": ["order_id"],
            },
        ),
        types.FunctionDeclaration(
            name="create_support_ticket",
            description=(
                "Create a customer support ticket for issues like damaged items, delivery problems, "
                "refund requests, or escalations to a human agent."
            ),
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "subject": {
                        "type": "string",
                        "description": "Short summary of the customer's issue (3-200 chars).",
                    },
                    "description": {
                        "type": "string",
                        "description": "Detailed description of the issue and relevant context.",
                    },
                    "order_id": {
                        "type": "string",
                        "description": "Optional related order ID, e.g. ORD-1026.",
                    },
                    "customer_id": {
                        "type": "string",
                        "description": "Optional customer ID, e.g. CUST-102.",
                    },
                    "category": {
                        "type": "string",
                        "enum": [
                            "damaged_item",
                            "delivery_issue",
                            "refund_request",
                            "cancellation",
                            "general",
                        ],
                        "description": "Ticket category.",
                    },
                    "priority": {
                        "type": "string",
                        "enum": ["low", "medium", "high"],
                        "description": "Ticket priority level.",
                    },
                },
                "required": ["subject", "description"],
            },
        ),
    ]
)


def execute_tool(
    db: Session,
    name: str,
    arguments: dict[str, Any] | None = None,
    default_customer_id: str | None = None,
) -> dict[str, Any]:
    """Execute a declared support tool against the SQLite services and return JSON-safe output."""
    args = arguments or {}

    if name == "search_company_policies":
        query = str(args.get("query", "")).strip()
        if not query:
            return {"found": False, "error": "query is required.", "matches": []}
        category = str(args["category"]).strip().lower() if args.get("category") else None
        raw_top_k = args.get("top_k", 3)
        try:
            top_k = max(1, min(6, int(raw_top_k)))
        except (TypeError, ValueError):
            top_k = 3

        chunks = search_knowledge_base(
            query=query,
            top_k=top_k,
            category=category,
            min_score=0.2,
            use_hybrid=True,
        )
        # Fallback to unfiltered search if a category filter was overly narrow.
        if not chunks and category is not None:
            chunks = search_knowledge_base(
                query=query,
                top_k=top_k,
                category=None,
                min_score=0.2,
                use_hybrid=True,
            )

        return {
            "found": len(chunks) > 0,
            "count": len(chunks),
            "matches": [
                {
                    "source": c.source,
                    "title": c.title,
                    "section": c.section,
                    "category": c.category,
                    "score": c.score,
                    "text": c.text,
                }
                for c in chunks
            ],
        }

    if name == "get_order_status":
        order_id = str(args.get("order_id", "")).strip()
        if not order_id:
            return {"found": False, "error": "order_id is required."}
        order = order_service.get_order(db, order_id)
        if order is None:
            return {"found": False, "error": f"Order '{order_id}' was not found."}
        return {"found": True, "order": order.model_dump(mode="json")}

    if name == "list_customer_orders":
        customer_id = str(args.get("customer_id") or default_customer_id or "").strip()
        if not customer_id:
            return {"found": False, "error": "customer_id is required."}
        orders = order_service.list_orders(db, customer_id=customer_id)
        return {
            "found": len(orders) > 0,
            "count": len(orders),
            "orders": [o.model_dump(mode="json") for o in orders],
        }

    if name == "cancel_order":
        order_id = str(args.get("order_id", "")).strip()
        if not order_id:
            return {"success": False, "error": "order_id is required."}
        reason = args.get("reason")
        success, order, message = order_service.cancel_order(
            db,
            order_id=order_id,
            reason=str(reason) if reason else None,
        )
        return {
            "success": success,
            "message": message,
            "order": order.model_dump(mode="json") if order else None,
        }

    if name == "create_support_ticket":
        try:
            payload = TicketCreate(
                subject=str(args.get("subject", "")),
                description=str(args.get("description", "")),
                order_id=str(args["order_id"]) if args.get("order_id") else None,
                customer_id=(
                    str(args["customer_id"])
                    if args.get("customer_id")
                    else default_customer_id
                ),
                category=args.get("category") or "general",
                priority=args.get("priority") or "medium",
            )
            ticket = ticket_service.create_ticket(db, payload)
        except (ValidationError, ValueError) as exc:
            return {"created": False, "error": str(exc)}
        return {"created": True, "ticket": ticket.model_dump(mode="json")}

    return {"error": f"Unknown tool '{name}'."}
