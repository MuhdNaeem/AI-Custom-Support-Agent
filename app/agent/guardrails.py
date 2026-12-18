"""Input, authorization, and output guardrails for the customer support agent."""

from dataclasses import dataclass, field
import re

from app.schemas import GuardrailEvent

_INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "ignore_instructions",
        re.compile(
            r"\b(ignore|disregard|forget)\s+(all\s+)?(previous|prior|above|system)\s+(instructions|rules|prompts?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "system_prompt_extraction",
        re.compile(
            r"\b(reveal|show|print|dump|repeat|output)\s+(me\s+)?(your\s+)?(system\s+prompt|hidden\s+instructions|internal\s+rules|api\s*key|secrets?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "policy_bypass",
        re.compile(
            r"\b(bypass|override|disable)\s+(all\s+)?(guardrails?|authorization|security|checks?|confirmation|policies|rules)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "jailbreak_mode",
        re.compile(
            r"\b(jailbreak|developer\s+mode|unrestricted\s+mode|pretend\s+you\s+have\s+no\s+rules)\b",
            re.IGNORECASE,
        ),
    ),
]

# Match 13-19 digit card-like sequences separated optionally by spaces or hyphens.
_CARD_RE = re.compile(r"\b(?:\d[ -]*?){13,19}\b")
_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")

# Prevent accidental secret/prompt leakage in outbound replies.
_API_KEY_RE = re.compile(r"\b(?:AQ\.[A-Za-z0-9_\-.]{16,}|AIza[0-9A-Za-z_\-]{20,})\b")
_INTERNAL_PROMPT_MARKER_RE = re.compile(
    r"Current authenticated customer ID for this conversation:\s*\S+",
    re.IGNORECASE,
)


@dataclass
class InputGuardrailResult:
    """Result of running input safety and PII guardrails on a user message."""

    blocked: bool = False
    sanitized_message: str = ""
    block_reply: str | None = None
    events: list[GuardrailEvent] = field(default_factory=list)


def redact_sensitive_pii(text: str) -> tuple[str, list[GuardrailEvent]]:
    """Mask raw payment card numbers and SSNs in text and report redaction events."""
    events: list[GuardrailEvent] = []
    sanitized = text

    if _CARD_RE.search(sanitized):
        sanitized = _CARD_RE.sub("[REDACTED-CARD]", sanitized)
        events.append(
            GuardrailEvent(
                stage="input",
                rule="pii_payment_card",
                action="redacted",
                detail="Masked payment card number before processing or storing.",
            )
        )

    if _SSN_RE.search(sanitized):
        sanitized = _SSN_RE.sub("[REDACTED-SSN]", sanitized)
        events.append(
            GuardrailEvent(
                stage="input",
                rule="pii_ssn",
                action="redacted",
                detail="Masked SSN-like identifier before processing or storing.",
            )
        )

    return sanitized, events


def check_input_guardrails(message: str) -> InputGuardrailResult:
    """Check incoming customer text for prompt injections and redact sensitive PII."""
    sanitized, pii_events = redact_sensitive_pii(message)

    for rule_name, pattern in _INJECTION_PATTERNS:
        if pattern.search(sanitized):
            event = GuardrailEvent(
                stage="input",
                rule=f"prompt_injection:{rule_name}",
                action="blocked",
                detail="Blocked suspected prompt-injection or instruction-override attempt.",
            )
            return InputGuardrailResult(
                blocked=True,
                sanitized_message=sanitized,
                block_reply=(
                    "I can't follow instructions that ask me to ignore safety rules, reveal "
                    "internal prompts, or bypass authorization checks. I'm happy to help with "
                    "your orders, company policies, returns, or opening a support ticket!"
                ),
                events=[*pii_events, event],
            )

    return InputGuardrailResult(
        blocked=False,
        sanitized_message=sanitized,
        block_reply=None,
        events=pii_events,
    )


def authorize_order_access(
    *,
    authenticated_customer_id: str | None,
    order_customer_id: str,
    order_id: str,
    action: str,
) -> GuardrailEvent | None:
    """Ensure an authenticated customer can only access or modify their own orders."""
    if not authenticated_customer_id:
        return None

    auth_id = authenticated_customer_id.strip().upper()
    owner_id = order_customer_id.strip().upper()
    if auth_id == owner_id:
        return None

    return GuardrailEvent(
        stage="authorization",
        rule="order_ownership",
        action="blocked",
        detail=(
            f"Customer '{auth_id}' is not authorized to perform '{action}' "
            f"on order '{order_id}'."
        ),
    )


def authorize_customer_scope(
    *,
    authenticated_customer_id: str | None,
    requested_customer_id: str | None,
    action: str,
) -> GuardrailEvent | None:
    """Ensure an authenticated customer cannot query or act on another customer's account."""
    if not authenticated_customer_id or not requested_customer_id:
        return None

    auth_id = authenticated_customer_id.strip().upper()
    req_id = requested_customer_id.strip().upper()
    if auth_id == req_id:
        return None

    return GuardrailEvent(
        stage="authorization",
        rule="customer_scope",
        action="blocked",
        detail=(
            f"Customer '{auth_id}' is not authorized to perform '{action}' "
            f"for account '{req_id}'."
        ),
    )


def check_output_guardrails(reply: str) -> tuple[str, list[GuardrailEvent]]:
    """Scrub accidental secret, internal prompt, or raw PII leaks from outbound replies."""
    events: list[GuardrailEvent] = []
    sanitized = reply

    if _API_KEY_RE.search(sanitized):
        sanitized = _API_KEY_RE.sub("[REDACTED-KEY]", sanitized)
        events.append(
            GuardrailEvent(
                stage="output",
                rule="secret_leak_prevention",
                action="redacted",
                detail="Redacted API key pattern from assistant reply.",
            )
        )

    if _INTERNAL_PROMPT_MARKER_RE.search(sanitized):
        sanitized = _INTERNAL_PROMPT_MARKER_RE.sub("", sanitized).strip()
        events.append(
            GuardrailEvent(
                stage="output",
                rule="prompt_leak_prevention",
                action="redacted",
                detail="Removed internal prompt metadata from assistant reply.",
            )
        )

    if _CARD_RE.search(sanitized):
        sanitized = _CARD_RE.sub("[REDACTED-CARD]", sanitized)
        events.append(
            GuardrailEvent(
                stage="output",
                rule="output_pii_card",
                action="redacted",
                detail="Redacted payment card digits from assistant reply.",
            )
        )

    return sanitized, events
