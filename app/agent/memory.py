"""Rolling-window conversation memory, entity recall, and HITL approval parsing."""

from dataclasses import dataclass, field
import re

from app.config import get_settings

_ORDER_ID_RE = re.compile(r"\bORD-\d+\b", re.IGNORECASE)
_TICKET_ID_RE = re.compile(r"\bTKT-\d+\b", re.IGNORECASE)

_APPROVE_EXACT = {
    "y",
    "yes",
    "yeah",
    "yep",
    "sure",
    "ok",
    "okay",
    "confirm",
    "confirmed",
    "approve",
    "approved",
    "proceed",
    "go ahead",
    "do it",
}
_REJECT_EXACT = {
    "n",
    "no",
    "nope",
    "nah",
    "stop",
    "abort",
    "reject",
    "rejected",
    "cancel that",
    "never mind",
    "nevermind",
    "keep it",
    "don't",
    "do not",
}


@dataclass
class MemoryContext:
    """Bounded conversation window plus condensed summary of older turns and recalled IDs."""

    recent_history: list[dict[str, str]]
    summary: str | None = None
    remembered_order_ids: list[str] = field(default_factory=list)
    remembered_ticket_ids: list[str] = field(default_factory=list)
    total_turns: int = 0


def _extract_unique_ids(
    history: list[dict[str, str]],
    pattern: re.Pattern[str],
) -> list[str]:
    seen: list[str] = []
    for turn in history:
        for match in pattern.findall(turn.get("content", "")):
            normalized = match.upper()
            if normalized not in seen:
                seen.append(normalized)
    return seen


def build_memory_context(
    history: list[dict[str, str]],
    *,
    window_turns: int | None = None,
) -> MemoryContext:
    """Keep the most recent `window_turns` verbatim and condense older turns into a summary."""
    limit = window_turns if window_turns is not None else get_settings().memory_window_turns
    safe_limit = max(2, limit)
    total = len(history)
    order_ids = _extract_unique_ids(history, _ORDER_ID_RE)
    ticket_ids = _extract_unique_ids(history, _TICKET_ID_RE)

    if total <= safe_limit:
        return MemoryContext(
            recent_history=list(history),
            summary=None,
            remembered_order_ids=order_ids,
            remembered_ticket_ids=ticket_ids,
            total_turns=total,
        )

    older = history[:-safe_limit]
    recent = list(history[-safe_limit:])

    older_user_points: list[str] = []
    for turn in older:
        if turn.get("role") == "user":
            snippet = " ".join(turn.get("content", "").split())
            if snippet:
                older_user_points.append(
                    snippet if len(snippet) <= 90 else f"{snippet[:87]}..."
                )

    summary_parts = [f"Condensed {len(older)} earlier message(s)."]
    if order_ids:
        summary_parts.append(f"Orders referenced: {', '.join(order_ids)}.")
    if ticket_ids:
        summary_parts.append(f"Tickets referenced: {', '.join(ticket_ids)}.")
    if older_user_points:
        summary_parts.append(
            "Earlier customer requests: " + " | ".join(older_user_points[-4:])
        )

    return MemoryContext(
        recent_history=recent,
        summary=" ".join(summary_parts),
        remembered_order_ids=order_ids,
        remembered_ticket_ids=ticket_ids,
        total_turns=total,
    )


def parse_approval_reply(message: str) -> bool | None:
    """Interpret a natural-language reply to a pending HITL approval prompt.

    Returns True for approval, False for rejection, or None if ambiguous.
    """
    cleaned = re.sub(r"[.!?,]+", " ", message.strip().lower())
    normalized = " ".join(cleaned.split())
    if not normalized:
        return None

    if normalized in _APPROVE_EXACT:
        return True
    if normalized in _REJECT_EXACT:
        return False

    reject_phrases = (
        "do not cancel",
        "don't cancel",
        "dont cancel",
        "keep the order",
        "keep my order",
        "keep it",
        "no thanks",
        "no thank you",
        "never mind",
        "nevermind",
        "reject",
        "do not proceed",
        "don't proceed",
    )
    if any(phrase in normalized for phrase in reject_phrases):
        return False

    approve_phrases = (
        "yes",
        "confirm",
        "approve",
        "go ahead",
        "proceed",
        "please cancel",
        "cancel it",
        "cancel the order",
    )
    if any(phrase in normalized for phrase in approve_phrases):
        return True

    return None
