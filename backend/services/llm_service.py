"""Phase 3: Provider-agnostic LLM service (Gemini or OpenAI).

Design principle:
All API calls go through this single module. Switching from Gemini to OpenAI
only requires changing LLM_PROVIDER in your .env file—no UI or agent changes.
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Sequence

from backend.utils.config import get_llm_status, get_setting
from backend.utils.logger import get_logger

logger = get_logger(__name__)


class LLMServiceError(RuntimeError):
    """Raised when an LLM request cannot be configured or completed."""


@dataclass(frozen=True)
class LLMResponse:
    """Standardized response returned regardless of LLM provider."""

    text: str
    provider: str
    model: str
    latency_ms: int


SYSTEM_PROMPT_PHASE3 = """You are InsightX, a senior AI Data Analyst assistant.

CRITICAL HONESTY & GROUNDING RULES (Phase 3):
1. You ONLY have access to the dataset profile, column summaries, overall descriptive
   statistics, data-quality report, and (optionally) a small sample of rows.
2. You do NOT yet have Pandas or SQL execution tools attached (those arrive in Phase 4).
3. Answer ONLY using facts present in the provided DATASET CONTEXT.
4. NEVER invent, guess, or fabricate exact filtered totals, month-over-month deltas,
   or business root causes that are not explicitly shown in the context.
5. If a question requires filtering, grouping, or comparing subsets (for example,
   sales in a specific state last month), clearly state:
   - What you CAN confirm from the schema and quality report right now.
   - Which exact columns and analysis steps (filtering, grouping, comparison) are needed
     once Phase 4 Pandas/SQL tools are connected.
6. Communicate clearly in simple business language with short bullet points.
"""


def _format_history(chat_history: Sequence[dict[str, str]] | None, max_turns: int = 6) -> str:
    """Format recent session chat turns for follow-up question continuity."""
    if not chat_history:
        return ""

    recent = chat_history[-max_turns:]
    lines = ["RECENT CONVERSATION HISTORY:"]
    for msg in recent:
        role = msg.get("role", "user").upper()
        content = msg.get("content", "").strip()
        if content:
            lines.append(f"{role}: {content[:800]}")
    return "\n".join(lines)


def build_dataset_prompt(
    question: str,
    dataset_context: str,
    chat_history: Sequence[dict[str, str]] | None = None,
) -> str:
    """Combine dataset metadata, recent chat history, and the user's question."""
    parts = [
        "=== DATASET CONTEXT ===",
        dataset_context,
    ]
    history_block = _format_history(chat_history)
    if history_block:
        parts.extend(["", history_block])

    parts.extend(
        [
            "",
            "=== USER QUESTION ===",
            question.strip(),
        ]
    )
    return "\n".join(parts)


def _friendly_api_error(provider: str, exc: Exception) -> str:
    """Translate raw provider exceptions into beginner-friendly messages (no secrets)."""
    raw = str(exc)
    lowered = raw.lower()

    if "api key" in lowered or "unauthenticated" in lowered or "401" in lowered:
        return (
            f"Authentication failed for {provider}. "
            "Double-check your API key in .env and restart the app."
        )
    if "quota" in lowered or "rate limit" in lowered or "429" in lowered:
        return (
            f"Rate limit or quota reached for {provider}. "
            "Wait a moment and try again, or check your provider billing/free-tier quota."
        )
    if "not found" in lowered or "404" in lowered:
        return (
            f"The configured {provider} model was not found. "
            "Check GEMINI_MODEL or OPENAI_MODEL in your .env file."
        )
    if "timeout" in lowered or "connection" in lowered or "name resolution" in lowered:
        return f"Network error while contacting {provider}. Check your internet connection."
    return f"{provider} request failed: {raw}"


def _call_gemini(prompt: str, system_instruction: str, temperature: float) -> tuple[str, str]:
    """Call Google Gemini via the official google-genai SDK."""
    try:
        from google import genai
        from google.genai import types
    except ImportError as exc:
        raise LLMServiceError(
            "Missing package 'google-genai'. Run: pip install -r requirements.txt"
        ) from exc

    api_key = get_setting("GEMINI_API_KEY", "")
    model_name = get_setting("GEMINI_MODEL", "gemini-3.5-flash-lite")
    if not api_key:
        raise LLMServiceError("GEMINI_API_KEY is missing in .env or Streamlit Cloud Secrets.")

    try:
        client = genai.Client(api_key=api_key)
        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=temperature,
        )
        response = client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=config,
        )
    except Exception as exc:
        raise LLMServiceError(_friendly_api_error("Gemini", exc)) from exc

    text = (getattr(response, "text", None) or "").strip()
    if not text:
        raise LLMServiceError("Gemini returned an empty response. Please try rephrasing.")
    return text, model_name


def _call_openai(prompt: str, system_instruction: str, temperature: float) -> tuple[str, str]:
    """Call OpenAI via the official openai SDK."""
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise LLMServiceError(
            "Missing package 'openai'. Run: pip install -r requirements.txt"
        ) from exc

    api_key = get_setting("OPENAI_API_KEY", "")
    model_name = get_setting("OPENAI_MODEL", "gpt-4o-mini")
    if not api_key:
        raise LLMServiceError("OPENAI_API_KEY is missing in .env or Streamlit Cloud Secrets.")

    try:
        client = OpenAI(api_key=api_key)
        response = client.chat.completions.create(
            model=model_name,
            temperature=temperature,
            messages=[
                {"role": "system", "content": system_instruction},
                {"role": "user", "content": prompt},
            ],
        )
    except Exception as exc:
        raise LLMServiceError(_friendly_api_error("OpenAI", exc)) from exc

    choice = response.choices[0] if response.choices else None
    text = (choice.message.content if choice and choice.message else "") or ""
    text = text.strip()
    if not text:
        raise LLMServiceError("OpenAI returned an empty response. Please try rephrasing.")
    return text, model_name


def _is_retryable_error(exc: Exception) -> bool:
    """Return True only for transient rate-limit/timeout/network failures."""
    msg = str(exc).lower()
    return any(tok in msg for tok in ("429", "rate limit", "quota", "timeout", "temporarily", "connection"))


def generate_text(
    prompt: str,
    system_instruction: str = SYSTEM_PROMPT_PHASE3,
    temperature: float | None = None,
    max_retries: int = 2,
) -> LLMResponse:
    """Send a prompt to the configured LLM provider with transient-error retries."""
    status = get_llm_status()
    if not status["configured"]:
        raise LLMServiceError(str(status["message"]))

    provider = get_setting("LLM_PROVIDER", "gemini").lower()
    temp = float(get_setting("LLM_TEMPERATURE", "0.2")) if temperature is None else temperature
    last_error: LLMServiceError | None = None

    for attempt in range(max_retries + 1):
        start = time.perf_counter()
        try:
            if provider == "gemini":
                text, model_used = _call_gemini(prompt, system_instruction, temp)
            elif provider == "openai":
                text, model_used = _call_openai(prompt, system_instruction, temp)
            else:
                raise LLMServiceError(f"Unsupported LLM_PROVIDER='{provider}'.")

            latency_ms = int((time.perf_counter() - start) * 1000)
            logger.info(
                "LLM response received (provider=%s, model=%s, attempt=%d, latency=%d ms, chars=%d)",
                provider,
                model_used,
                attempt + 1,
                latency_ms,
                len(text),
            )
            return LLMResponse(
                text=text,
                provider=provider,
                model=model_used,
                latency_ms=latency_ms,
            )
        except LLMServiceError as exc:
            last_error = exc
            if attempt < max_retries and _is_retryable_error(exc):
                backoff = 1.5 * (attempt + 1)
                logger.warning("Transient LLM error (attempt %d/%d). Retrying in %.1fs...", attempt + 1, max_retries + 1, backoff)
                time.sleep(backoff)
                continue
            raise

    assert last_error is not None
    raise last_error


def answer_dataset_question(
    question: str,
    dataset_context: str,
    chat_history: Sequence[dict[str, str]] | None = None,
) -> LLMResponse:
    """Answer a natural-language question grounded in the dataset profile."""
    if not question or not question.strip():
        raise LLMServiceError("Please enter a question before submitting.")

    prompt = build_dataset_prompt(
        question=question,
        dataset_context=dataset_context,
        chat_history=chat_history,
    )
    return generate_text(prompt=prompt, system_instruction=SYSTEM_PROMPT_PHASE3)
