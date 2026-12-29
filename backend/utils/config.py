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

def get_setting(key: str, default: str = "") -> str:
    """Read a setting dynamically from env vars, falling back to Streamlit Secrets.

    Also checks one-level nested TOML sections inside st.secrets in case a user
    wrapped keys under [secrets] or [general] on Streamlit Community Cloud.
    """
    value = os.getenv(key)
    if value is not None and value.strip() != "":
        return value.strip()
    try:
        import streamlit as st

        if key in st.secrets and st.secrets[key] is not None:
            return str(st.secrets[key]).strip()
        for section_val in st.secrets.values():
            if hasattr(section_val, "get") and section_val.get(key) is not None:
                return str(section_val.get(key)).strip()
    except Exception:
        # Safe fallback when running outside Streamlit (Pytest, CLI, Docker, etc.)
        pass
    return default


def _list_secret_key_names() -> list[str]:
    """Return ONLY key names (never values!) present in Streamlit Secrets for debugging."""
    try:
        import streamlit as st

        names = sorted(str(k) for k in st.secrets.keys())
        return names
    except Exception:
        return []


# Backward-compatible alias
_get_setting = get_setting


# Application settings
APP_NAME: str = "InsightX"
APP_ENV: str = get_setting("APP_ENV", "development")
LOG_LEVEL: str = get_setting("LOG_LEVEL", "INFO").upper()

# Upload security & validation limits
ALLOWED_EXTENSIONS: frozenset[str] = frozenset({".csv", ".xlsx"})
MAX_UPLOAD_SIZE_MB: int = int(get_setting("MAX_UPLOAD_SIZE_MB", "25"))
MAX_UPLOAD_SIZE_BYTES: int = MAX_UPLOAD_SIZE_MB * 1024 * 1024

# LLM configuration defaults (functions also read dynamically via get_setting)
LLM_PROVIDER: str = get_setting("LLM_PROVIDER", "gemini").lower()
GEMINI_API_KEY: str = get_setting("GEMINI_API_KEY", "")
GEMINI_MODEL: str = get_setting("GEMINI_MODEL", "gemini-3.5-flash-lite")
OPENAI_API_KEY: str = get_setting("OPENAI_API_KEY", "")
OPENAI_MODEL: str = get_setting("OPENAI_MODEL", "gpt-4o-mini")
LLM_TEMPERATURE: float = float(get_setting("LLM_TEMPERATURE", "0.2"))

_PLACEHOLDER_MARKERS = ("your_", "replace_me", "changeme")


def _has_real_key(value: str) -> bool:
    """Return True if an API key is non-empty and not an obvious placeholder."""
    if not value:
        return False
    lowered = value.lower()
    return not any(marker in lowered for marker in _PLACEHOLDER_MARKERS)


def _missing_key_hint(expected_key: str, current_val: str) -> str:
    """Return a secret-safe hint explaining why a key wasn't accepted."""
    if current_val and not _has_real_key(current_val):
        return f"{expected_key} looks like a placeholder value. Replace it with your real key."
    secret_names = _list_secret_key_names()
    if secret_names:
        return (
            f"Set {expected_key} in .env or Streamlit Cloud Secrets. "
            f"(Found secret key name(s): {', '.join(secret_names)})"
        )
    return f"Set {expected_key} in .env (local) or Streamlit Cloud Secrets to enable AI Q&A."


def get_llm_status() -> dict[str, str | bool]:
    """Return non-sensitive LLM configuration status (never returns the API key)."""
    provider = get_setting("LLM_PROVIDER", "gemini").lower()
    if provider == "gemini":
        key = get_setting("GEMINI_API_KEY", "")
        model = get_setting("GEMINI_MODEL", "gemini-3.5-flash-lite")
        ready = _has_real_key(key)
        return {
            "provider": "gemini",
            "model": model,
            "configured": ready,
            "message": f"Ready (Gemini · {model})" if ready else _missing_key_hint("GEMINI_API_KEY", key),
        }
    if provider == "openai":
        key = get_setting("OPENAI_API_KEY", "")
        model = get_setting("OPENAI_MODEL", "gpt-4o-mini")
        ready = _has_real_key(key)
        return {
            "provider": "openai",
            "model": model,
            "configured": ready,
            "message": f"Ready (OpenAI · {model})" if ready else _missing_key_hint("OPENAI_API_KEY", key),
        }
    return {
        "provider": provider or "unknown",
        "model": "",
        "configured": False,
        "message": f"Unsupported LLM_PROVIDER='{provider}'. Use 'gemini' or 'openai'.",
    }
