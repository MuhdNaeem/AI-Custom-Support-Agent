"""Agent inspection & diagnostic endpoints (intent classification and graph topology)."""

from fastapi import APIRouter

from app.agent.classifier import classify_intent
from app.agent.graph import get_graph_topology
from app.schemas import (
    AgentGraphEdge,
    AgentGraphResponse,
    IntentClassifyRequest,
    IntentClassifyResponse,
)

router = APIRouter(prefix="/api/agent", tags=["Agent"])


@router.post("/classify", response_model=IntentClassifyResponse)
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


@router.get("/graph", response_model=AgentGraphResponse)
def get_agent_graph() -> AgentGraphResponse:
    """Inspect the compiled LangGraph workflow nodes, conditional edges, and Mermaid diagram."""
    topology = get_graph_topology()
    return AgentGraphResponse(
        nodes=topology["nodes"],
        edges=[AgentGraphEdge(**edge) for edge in topology["edges"]],
        mermaid=topology["mermaid"],
    )
