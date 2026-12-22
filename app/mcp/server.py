"""Model Context Protocol (MCP v2) server exposing selected business tools and policy resources.

Run standalone over stdio:
    python -m app.mcp.server
"""

from pathlib import Path
from typing import Any

try:
    from mcp.server.mcpserver import MCPServer
except ImportError:  # mcp 1.x compatibility
    from mcp.server.fastmcp import FastMCP as MCPServer

from app.config import get_settings
from app.database import SessionLocal, init_db
from app.seed import seed_database
from app.services.tool_executor import execute_tool

mcp = MCPServer(
    "ai-customer-support-agent",
    instructions=(
        "Expose safe read-only order lookup, company policy RAG search, and support ticket "
        "creation tools for the AI Customer Support Agent. Destructive mutations such as "
        "order cancellation are intentionally excluded here and gated via Human-in-the-Loop "
        "approval in the LangGraph chat workflow."
    ),
)


def _ensure_db_ready() -> None:
    init_db()
    with SessionLocal() as db:
        seed_database(db)


@mcp.tool()
def get_order_status(order_id: str, customer_id: str | None = None) -> dict[str, Any]:
    """Look up an e-commerce order's status, items, tracking number, and cancellation eligibility."""
    _ensure_db_ready()
    with SessionLocal() as db:
        return execute_tool(
            db,
            "get_order_status",
            {"order_id": order_id},
            default_customer_id=customer_id,
        )


@mcp.tool()
def list_customer_orders(customer_id: str) -> dict[str, Any]:
    """List all orders belonging to a given customer ID (e.g. CUST-101)."""
    _ensure_db_ready()
    with SessionLocal() as db:
        return execute_tool(
            db,
            "list_customer_orders",
            {"customer_id": customer_id},
            default_customer_id=customer_id,
        )


@mcp.tool()
def create_support_ticket(
    subject: str,
    description: str,
    order_id: str | None = None,
    customer_id: str | None = None,
    category: str = "general",
    priority: str = "medium",
) -> dict[str, Any]:
    """Create a customer support ticket for damaged items, delivery issues, or refund requests."""
    _ensure_db_ready()
    with SessionLocal() as db:
        return execute_tool(
            db,
            "create_support_ticket",
            {
                "subject": subject,
                "description": description,
                "order_id": order_id,
                "customer_id": customer_id,
                "category": category,
                "priority": priority,
            },
            default_customer_id=customer_id,
        )


@mcp.tool()
def search_company_policies(
    query: str,
    category: str | None = None,
    top_k: int = 3,
) -> dict[str, Any]:
    """Search official company policy documents using hybrid ChromaDB retrieval."""
    _ensure_db_ready()
    with SessionLocal() as db:
        return execute_tool(
            db,
            "search_company_policies",
            {"query": query, "category": category, "top_k": top_k},
        )


@mcp.resource("policies://catalog")
def list_policy_documents() -> str:
    """List all company policy Markdown documents available in the knowledge base."""
    kb_dir = Path(get_settings().knowledge_base_dir).resolve()
    if not kb_dir.exists():
        return "No policy documents found."
    files = sorted(p.name for p in kb_dir.glob("*.md") if p.is_file())
    return "\n".join(f"policies://{name}" for name in files)


@mcp.resource("policies://{filename}")
def read_policy_document(filename: str) -> str:
    """Read a single company policy Markdown document safely (path-traversal protected)."""
    kb_dir = Path(get_settings().knowledge_base_dir).resolve()
    candidate = (kb_dir / filename).resolve()
    if candidate.parent != kb_dir or candidate.suffix != ".md" or not candidate.is_file():
        raise ValueError(f"Policy document '{filename}' not found.")
    return candidate.read_text(encoding="utf-8")


def get_mcp_manifest() -> dict[str, Any]:
    """Return a JSON-serializable summary of tools and resources exposed by this MCP server."""
    tools = [
        {
            "name": "get_order_status",
            "description": "Look up an e-commerce order's status, items, tracking number, and cancellation eligibility.",
        },
        {
            "name": "list_customer_orders",
            "description": "List all orders belonging to a given customer ID (e.g. CUST-101).",
        },
        {
            "name": "create_support_ticket",
            "description": "Create a customer support ticket for damaged items, delivery issues, or refund requests.",
        },
        {
            "name": "search_company_policies",
            "description": "Search official company policy documents using hybrid ChromaDB retrieval.",
        },
    ]
    resources = [
        {
            "uri": "policies://catalog",
            "description": "List all company policy Markdown documents available in the knowledge base.",
        },
        {
            "uri": "policies://{filename}",
            "description": "Read a single company policy Markdown document safely.",
        },
    ]
    return {
        "server_name": "ai-customer-support-agent",
        "transport": "stdio (python -m app.mcp.server)",
        "excluded_tools": ["cancel_order (gated behind LangGraph HITL approval)"],
        "tools": tools,
        "resources": resources,
    }


if __name__ == "__main__":
    _ensure_db_ready()
    mcp.run(transport="stdio")
