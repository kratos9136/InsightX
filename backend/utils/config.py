"""Central configuration for InsightX loaded from environment variables."""

import os
from pathlib import Path

from dotenv import load_dotenv

# Base directory = project root (3 levels up from backend/utils/config.py)
BASE_DIR: Path = Path(__file__).resolve().parent.parent.parent

# Load variables from .env in the project root (does nothing if .env doesn't exist yet)
load_dotenv(BASE_DIR / ".env")

# Important project folders
SAMPLE_DATA_DIR: Path = BASE_DIR / "sample_data"
REPORTS_DIR: Path = BASE_DIR / "reports"

# Application settings
APP_NAME: str = "InsightX"
APP_ENV: str = os.getenv("APP_ENV", "development")
LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO").upper()

# Upload security & validation limits
ALLOWED_EXTENSIONS: frozenset[str] = frozenset({".csv", ".xlsx"})
MAX_UPLOAD_SIZE_MB: int = int(os.getenv("MAX_UPLOAD_SIZE_MB", "25"))
MAX_UPLOAD_SIZE_BYTES: int = MAX_UPLOAD_SIZE_MB * 1024 * 1024

# LLM configuration (activated in Phase 3)
LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "gemini").strip().lower()
GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "").strip()
OPENAI_MODEL: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip()
LLM_TEMPERATURE: float = float(os.getenv("LLM_TEMPERATURE", "0.2"))

_PLACEHOLDER_MARKERS = ("your_", "replace_me", "changeme")


def _has_real_key(value: str) -> bool:
    """Return True if an API key is non-empty and not an obvious placeholder."""
    if not value:
        return False
    lowered = value.lower()
    return not any(marker in lowered for marker in _PLACEHOLDER_MARKERS)


def get_llm_status() -> dict[str, str | bool]:
    """Return non-sensitive LLM configuration status (never returns the API key)."""
    if LLM_PROVIDER == "gemini":
        ready = _has_real_key(GEMINI_API_KEY)
        return {
            "provider": "gemini",
            "model": GEMINI_MODEL,
            "configured": ready,
            "message": (
                f"Ready (Gemini · {GEMINI_MODEL})"
                if ready
                else "Set GEMINI_API_KEY in .env to enable AI Q&A."
            ),
        }
    if LLM_PROVIDER == "openai":
        ready = _has_real_key(OPENAI_API_KEY)
        return {
            "provider": "openai",
            "model": OPENAI_MODEL,
            "configured": ready,
            "message": (
                f"Ready (OpenAI · {OPENAI_MODEL})"
                if ready
                else "Set OPENAI_API_KEY in .env to enable AI Q&A."
            ),
        }
    return {
        "provider": LLM_PROVIDER or "unknown",
        "model": "",
        "configured": False,
        "message": f"Unsupported LLM_PROVIDER='{LLM_PROVIDER}'. Use 'gemini' or 'openai'.",
    }
