"""Agent inspection, graph topology, and MCP manifest endpoints."""

from fastapi import APIRouter

from app.agent.classifier import classify_intent
from app.agent.graph import get_graph_topology
from app.mcp.server import get_mcp_manifest
from app.schemas import (
    AgentGraphEdge,
    AgentGraphResponse,
    IntentClassifyRequest,
    IntentClassifyResponse,
    McpManifestResponse,
    McpResourceInfo,
    McpToolInfo,
)

router = APIRouter(prefix="/api")


@router.post("/agent/classify", response_model=IntentClassifyResponse, tags=["Agent"])
def classify_message_intent(payload: IntentClassifyRequest) -> IntentClassifyResponse:
    """Classify a customer message into a structured support intent with entity extraction."""
    result = classify_intent(payload.message)
    return IntentClassifyResponse(
        intent=result.intent,
        confidence=result.confidence,
        order_id=result.order_id,
        policy_category=result.policy_category,
        reasoning=result.reasoning,
    )


@router.get("/agent/graph", response_model=AgentGraphResponse, tags=["Agent"])
def get_agent_graph() -> AgentGraphResponse:
    """Inspect the compiled LangGraph workflow nodes, conditional edges, and Mermaid diagram."""
    topology = get_graph_topology()
    return AgentGraphResponse(
        nodes=topology["nodes"],
        edges=[AgentGraphEdge(**edge) for edge in topology["edges"]],
        mermaid=topology["mermaid"],
    )


@router.get("/mcp/manifest", response_model=McpManifestResponse, tags=["MCP"])
def mcp_manifest() -> McpManifestResponse:
    """Inspect the tools and resources exposed by the local Model Context Protocol (MCP) server."""
    manifest = get_mcp_manifest()
    return McpManifestResponse(
        server_name=manifest["server_name"],
        transport=manifest["transport"],
        excluded_tools=manifest["excluded_tools"],
        tools=[McpToolInfo(**t) for t in manifest["tools"]],
        resources=[McpResourceInfo(**r) for r in manifest["resources"]],
    )
