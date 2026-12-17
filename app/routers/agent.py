"""Agent inspection & diagnostic endpoints (intent classification and graph topology)."""

from fastapi import APIRouter

from app.agent.classifier import classify_intent
from app.schemas import IntentClassifyRequest, IntentClassifyResponse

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
