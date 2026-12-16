"""Google Gemini API integration for customer support chat."""

from dataclasses import dataclass

from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from app.config import get_settings
from app.models import Message

SYSTEM_PROMPT = """You are a helpful, concise, and empathetic AI Customer Support Agent for an online electronics & workspace store.

Guidelines:
- Be polite, clear, and solution-oriented.
- Use prior conversation history to handle follow-up questions naturally.
- Never invent or fabricate order statuses, tracking numbers, refund approvals, or policy exceptions.
- If a customer asks about a specific order, cancellation, or damaged product and you do not yet have access to live order lookup or ticket creation tools, ask for any missing details (such as order ID) and clearly let them know what information is needed to assist them.
- If a request is outside your scope or the customer asks for a human representative, acknowledge it politely and let them know you can escalate their case to a human support specialist.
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


def generate_support_reply(history: list[Message]) -> GeminiReply:
    """Send the conversation history to Gemini and return the assistant reply."""
    client, model_name = _build_client()
    contents = _messages_to_contents(history)

    try:
        response = client.models.generate_content(
            model=model_name,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                temperature=0.3,
                thinking_config=types.ThinkingConfig(
                    thinking_level=types.ThinkingLevel.LOW
                ),
            ),
        )
    except genai_errors.APIError as exc:
        raise GeminiAPIError(f"Gemini API error ({exc.code}): {exc.message}") from exc
    except Exception as exc:
        raise GeminiAPIError(f"Failed to reach Gemini API: {exc}") from exc

    reply_text = (response.text or "").strip()
    if not reply_text:
        reply_text = (
            "I'm sorry, I wasn't able to generate a response just now. "
            "Could you please rephrase your question?"
        )

    return GeminiReply(text=reply_text, model=model_name)
