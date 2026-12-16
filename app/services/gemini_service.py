"""Google Gemini API integration with native function calling for customer support."""

from dataclasses import dataclass, field

from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from sqlalchemy.orm import Session

from app.config import get_settings
from app.models import Message
from app.schemas import ToolCallRecord
from app.services.tool_executor import SUPPORT_TOOLS, execute_tool

MAX_TOOL_ROUNDS = 5

SYSTEM_PROMPT = """You are a helpful, concise, and empathetic AI Customer Support Agent for an online electronics & workspace store.

You have access to live business tools:
- `get_order_status`: look up a specific order by ID (e.g. ORD-1024).
- `list_customer_orders`: list orders for a known customer ID.
- `cancel_order`: cancel an eligible order (only when status is `processing`).
- `create_support_ticket`: open a support ticket for damaged items, delivery problems, refund requests, or human escalations.

Guidelines:
- Always use the tools to check real order data rather than guessing or inventing statuses, tracking numbers, or delivery dates.
- **Cancellation rule:** Before cancelling an order, ALWAYS call `get_order_status` first.
  - If the order status is `processing` (`cancellable: true`), ask the customer to confirm they want to cancel before calling `cancel_order`, unless they have already explicitly confirmed in this conversation.
  - If the order status is `shipped` or `delivered`, do NOT call `cancel_order`. Explain clearly that the order can no longer be cancelled and offer to help with a return or open a support ticket instead.
- **Damaged product / escalation rule:** When a customer reports a damaged product, delivery issue, or asks to speak with a human, gather key details (or use what they already provided) and call `create_support_ticket`, then share the created ticket ID (`TKT-XXXX`).
- Use prior conversation history to handle follow-up questions naturally and concisely.
"""


class GeminiConfigError(RuntimeError):
    """Raised when GEMINI_API_KEY is missing or left as a placeholder."""


class GeminiAPIError(RuntimeError):
    """Raised when a Gemini API request fails."""


@dataclass
class GeminiReply:
    """Structured result from a Gemini chat generation call."""

    text: str
    model: str
    tool_calls: list[ToolCallRecord] = field(default_factory=list)


def _build_client() -> tuple[genai.Client, str]:
    settings = get_settings()
    if not settings.is_gemini_configured:
        raise GeminiConfigError(
            "GEMINI_API_KEY is not configured. Please set a valid key in your .env file."
        )
    return genai.Client(api_key=settings.gemini_api_key), settings.gemini_model


def _messages_to_contents(history: list[Message]) -> list[types.Content]:
    """Convert persisted SQLite messages into Gemini Content turns."""
    contents: list[types.Content] = []
    for msg in history:
        gemini_role = "model" if msg.role == "assistant" else "user"
        contents.append(
            types.Content(
                role=gemini_role,
                parts=[types.Part.from_text(text=msg.content)],
            )
        )
    return contents


def _build_system_instruction(customer_id: str | None) -> str:
    if not customer_id:
        return SYSTEM_PROMPT
    return (
        f"{SYSTEM_PROMPT}\n"
        f"Current authenticated customer ID for this conversation: {customer_id}."
    )


def generate_support_reply(
    history: list[Message],
    db: Session | None = None,
    customer_id: str | None = None,
) -> GeminiReply:
    """Send conversation history to Gemini, execute any requested tools, and return the final reply."""
    client, model_name = _build_client()
    contents = _messages_to_contents(history)
    tool_records: list[ToolCallRecord] = []

    config = types.GenerateContentConfig(
        system_instruction=_build_system_instruction(customer_id),
        temperature=0.3,
        thinking_config=types.ThinkingConfig(
            thinking_level=types.ThinkingLevel.LOW
        ),
        tools=[SUPPORT_TOOLS] if db is not None else None,
        automatic_function_calling=types.AutomaticFunctionCallingConfig(
            disable=True
        ),
    )

    response = None
    for _ in range(MAX_TOOL_ROUNDS):
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=contents,
                config=config,
            )
        except genai_errors.APIError as exc:
            raise GeminiAPIError(
                f"Gemini API error ({exc.code}): {exc.message}"
            ) from exc
        except Exception as exc:
            raise GeminiAPIError(f"Failed to reach Gemini API: {exc}") from exc

        function_calls = response.function_calls or []
        if not function_calls or db is None:
            break

        # Preserve the exact model turn (including thought signatures) before appending tool results.
        if response.candidates and response.candidates[0].content:
            contents.append(response.candidates[0].content)

        response_parts: list[types.Part] = []
        for fc in function_calls:
            tool_name = fc.name or ""
            tool_args = dict(fc.args) if fc.args else {}
            tool_result = execute_tool(
                db=db,
                name=tool_name,
                arguments=tool_args,
                default_customer_id=customer_id,
            )
            tool_records.append(
                ToolCallRecord(
                    name=tool_name,
                    arguments=tool_args,
                    result=tool_result,
                )
            )
            response_parts.append(
                types.Part.from_function_response(
                    name=tool_name,
                    response=tool_result,
                    id=fc.id,
                )
            )

        contents.append(types.Content(role="user", parts=response_parts))

    reply_text = (response.text or "").strip() if response is not None else ""
    if not reply_text:
        reply_text = (
            "I'm sorry, I wasn't able to generate a response just now. "
            "Could you please rephrase your question?"
        )

    return GeminiReply(text=reply_text, model=model_name, tool_calls=tool_records)
