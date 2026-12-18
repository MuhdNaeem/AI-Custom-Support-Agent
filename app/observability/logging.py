"""Structured JSON logging with request-ID context correlation and secret redaction."""

from contextvars import ContextVar
from datetime import datetime, timezone
import json
import logging
import re
import sys
from typing import Any

request_id_var: ContextVar[str] = ContextVar("request_id", default="-")

_SECRET_RE = re.compile(r"\b(?:AQ\.[A-Za-z0-9_\-.]{16,}|AIza[0-9A-Za-z_\-]{20,})\b")
_CARD_RE = re.compile(r"\b(?:\d[ -]*?){13,19}\b")


def sanitize_log_text(text: str) -> str:
    """Redact API keys and card numbers so secrets never leak into logs or error trackers."""
    cleaned = _SECRET_RE.sub("[REDACTED-KEY]", text)
    cleaned = _CARD_RE.sub("[REDACTED-CARD]", cleaned)
    return cleaned


class JsonFormatter(logging.Formatter):
    """Render Python LogRecords as single-line structured JSON objects."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "request_id": request_id_var.get(),
            "message": sanitize_log_text(record.getMessage()),
        }
        extra_context = getattr(record, "context", None)
        if isinstance(extra_context, dict) and extra_context:
            payload["context"] = extra_context
        if record.exc_info and record.exc_info[0] is not None:
            payload["error_type"] = record.exc_info[0].__name__
            payload["error_detail"] = sanitize_log_text(str(record.exc_info[1]))
        return json.dumps(payload, default=str)


def configure_logging(level: str = "INFO") -> None:
    """Attach a structured JSON stream handler to the `app` logger namespace (idempotent)."""
    app_logger = logging.getLogger("app")
    resolved_level = getattr(logging, level.upper(), logging.INFO)
    app_logger.setLevel(resolved_level)
    app_logger.propagate = False

    if any(getattr(h, "_is_app_json_handler", False) for h in app_logger.handlers):
        for handler in app_logger.handlers:
            handler.setLevel(resolved_level)
        return

    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(resolved_level)
    handler.setFormatter(JsonFormatter())
    handler._is_app_json_handler = True  # type: ignore[attr-defined]
    app_logger.addHandler(handler)


def get_logger(name: str) -> logging.Logger:
    """Return a logger scoped under the structured `app` namespace."""
    return logging.getLogger(name)
