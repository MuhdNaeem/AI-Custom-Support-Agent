"""Structured intent classification and entity extraction using Gemini JSON output."""

import re

from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from app.agent.state import IntentType, PolicyCategory
from app.config import get_settings

_ORDER_ID_RE = re.compile(r"#?\b(ORD-\d+)\b", re.IGNORECASE)

CLASSIFIER_SYSTEM_PROMPT = """You are an intent classifier for an e-commerce AI customer support agent.
Classify the customer's latest message (using recent conversation history for context on follow-ups) into exactly one intent:

- `policy_question`: Questions about return windows, restocking fees, shipping tiers/costs, cancellation rules in general, warranties, refund timelines, payment methods, price matching, or support hours.
- `order_status`: Checking the status, tracking number, delivery date, or list of orders (e.g. "Where is my order ORD-1025?").
- `cancel_order`: Requesting or confirming cancellation of a specific order (including follow-ups like "Yes, please cancel it" when prior context discussed cancelling an order).
- `damaged_or_issue`: Reporting a damaged, defective, missing, or lost item/package, or asking to open a support ticket.
- `human_escalation`: Explicitly asking to speak with a human agent/representative, or reporting fraud/unauthorized charges/billing disputes over $500.
- `general_chat`: Greetings, thanks, small talk, or anything that does not fit the above categories.

Also extract:
- `order_id`: Normalized order ID (e.g. `ORD-1024`) if mentioned in the latest message or clearly referenced from recent history; otherwise `null`.
- `policy_category`: One of `returns`, `shipping`, `cancellation`, `warranty`, `refunds`, `faq` when `intent` is `policy_question` (or when a specific policy category is clearly relevant); otherwise `null`.
- `confidence`: Float between 0.0 and 1.0.
- `reasoning`: One short sentence explaining the classification.
"""


class IntentClassification(BaseModel):
    """Structured Pydantic output returned by the intent classifier."""

    intent: IntentType
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)
    order_id: str | None = Field(
        default=None,
        description="Extracted order ID normalized as ORD-XXXX, if present.",
    )
    policy_category: PolicyCategory | None = Field(
        default=None,
        description="Optional policy category when the message relates to company policies.",
    )
    reasoning: str = Field(
        default="",
        description="Brief explanation for why this intent was chosen.",
    )


def _extract_order_id_regex(text: str) -> str | None:
    match = _ORDER_ID_RE.search(text)
    if not match:
        return None
    return match.group(1).upper()


def heuristic_classify(
    message: str,
    history: list[dict[str, str]] | None = None,
) -> IntentClassification:
    """Fast deterministic fallback classifier used if Gemini structured output fails."""
    lower = message.lower()
    explicit_order_id = _extract_order_id_regex(message)
    inherited_order_id: str | None = None
    if explicit_order_id is None and history:
        for turn in reversed(history[-4:]):
            found = _extract_order_id_regex(turn.get("content", ""))
            if found:
                inherited_order_id = found
                break
    order_id = explicit_order_id or inherited_order_id

    if any(
        kw in lower
        for kw in ("human", "representative", "real person", "speak to someone", "fraud", "unauthorized charge")
    ):
        return IntentClassification(
            intent="human_escalation",
            confidence=0.85,
            order_id=order_id,
            policy_category="faq",
            reasoning="Fallback heuristic matched human escalation keywords.",
        )

    is_general_policy_phrasing = (
        explicit_order_id is None
        and "ticket" not in lower
        and any(
            phrase in lower
            for phrase in (
                "how many days",
                "is there a",
                "restocking fee",
                "what is your",
                "what are your",
                "do you offer",
                "how long",
                "policy",
            )
        )
    )

    if not is_general_policy_phrasing and any(
        kw in lower
        for kw in (
            "damaged",
            "broken",
            "cracked",
            "defective",
            "dead pixel",
            "ticket",
            "lost package",
            "missing",
        )
    ):
        return IntentClassification(
            intent="damaged_or_issue",
            confidence=0.8,
            order_id=order_id,
            policy_category="warranty" if any(w in lower for w in ("damaged", "broken", "cracked", "defective")) else None,
            reasoning="Fallback heuristic matched damaged item or support issue keywords.",
        )

    if "cancel" in lower:
        if order_id or any(kw in lower for kw in ("my order", "cancel it", "please cancel")):
            return IntentClassification(
                intent="cancel_order",
                confidence=0.8,
                order_id=order_id,
                policy_category="cancellation",
                reasoning="Fallback heuristic matched order cancellation request.",
            )
        return IntentClassification(
            intent="policy_question",
            confidence=0.75,
            order_id=None,
            policy_category="cancellation",
            reasoning="Fallback heuristic matched general cancellation policy question.",
        )

    if explicit_order_id or any(
        kw in lower for kw in ("where is my order", "order status", "tracking", "my orders")
    ):
        return IntentClassification(
            intent="order_status",
            confidence=0.8,
            order_id=order_id,
            policy_category=None,
            reasoning="Fallback heuristic matched order status or tracking query.",
        )

    policy_keywords: list[tuple[PolicyCategory, tuple[str, ...]]] = [
        ("returns", ("return", "restocking", "rma", "non-returnable")),
        ("shipping", ("shipping", "delivery", "overnight", "express", "carrier")),
        ("warranty", ("warranty", "doa", "replacement")),
        ("refunds", ("refund", "payment", "paypal", "price match", "credit card")),
        ("faq", ("hours", "support hours", "contact", "escalat", "policy")),
    ]
    for category, keywords in policy_keywords:
        if any(kw in lower for kw in keywords):
            return IntentClassification(
                intent="policy_question",
                confidence=0.8,
                order_id=None,
                policy_category=category,
                reasoning=f"Fallback heuristic matched {category} policy keywords.",
            )

    return IntentClassification(
        intent="general_chat",
        confidence=0.7,
        order_id=order_id,
        policy_category=None,
        reasoning="Fallback heuristic defaulted to general chat.",
    )


def classify_intent(
    message: str,
    history: list[dict[str, str]] | None = None,
) -> IntentClassification:
    """Classify customer intent quickly; use Gemini structured output only when ambiguous."""
    fast_result = heuristic_classify(message, history=history)
    # Fast-path unambiguous high-confidence intents to save a full LLM round-trip & quota.
    if fast_result.confidence >= 0.8:
        return fast_result

    settings = get_settings()
    if not settings.is_gemini_configured:
        return fast_result

    context_lines: list[str] = []
    if history:
        for turn in history[-4:]:
            role = turn.get("role", "user")
            content = turn.get("content", "").strip()
            if content:
                context_lines.append(f"{role}: {content}")

    prompt_parts: list[str] = []
    if context_lines:
        prompt_parts.append("Recent conversation:\n" + "\n".join(context_lines))
    prompt_parts.append(f"Latest customer message:\n{message.strip()}")
    prompt = "\n\n".join(prompt_parts)

    try:
        client = genai.Client(
            api_key=settings.gemini_api_key,
            http_options=types.HttpOptions(timeout=12_000),
        )
        response = client.models.generate_content(
            model=settings.gemini_model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=CLASSIFIER_SYSTEM_PROMPT,
                temperature=0.0,
                thinking_config=types.ThinkingConfig(
                    thinking_level=types.ThinkingLevel.LOW
                ),
                automatic_function_calling=types.AutomaticFunctionCallingConfig(
                    disable=True
                ),
                response_mime_type="application/json",
                response_schema=IntentClassification,
            ),
        )
        raw_text = (response.text or "").strip()
        if not raw_text:
            return fast_result

        result = IntentClassification.model_validate_json(raw_text)
        if result.order_id:
            result.order_id = result.order_id.strip().lstrip("#").upper()
        else:
            result.order_id = _extract_order_id_regex(message)
        return result
    except Exception:
        return fast_result
