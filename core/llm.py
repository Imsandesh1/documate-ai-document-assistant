"""Local Ollama LLM wrapper for DocuMate.

This module has no Streamlit dependency so it can be unit-tested directly.
All inference runs locally against Ollama (no paid APIs, no credentials).
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import ollama

from config import OLLAMA_HOST, OLLAMA_MODEL, OLLAMA_TIMEOUT

logger = logging.getLogger(__name__)


class LLMError(Exception):
    """Base exception for user-facing local LLM errors."""


class OllamaConnectionError(LLMError):
    """Raised when the local Ollama server cannot be reached."""


class ModelNotFoundError(LLMError):
    """Raised when the configured model is not pulled locally in Ollama."""


class LLMResponseError(LLMError):
    """Raised when Ollama returns an error, times out, or returns empty text."""


def _make_client(host: str = OLLAMA_HOST, timeout: float = OLLAMA_TIMEOUT) -> ollama.Client:
    return ollama.Client(host=host, timeout=timeout)


def _extract_model_names(response: Any) -> List[str]:
    """Handle both dict and typed object responses from ollama.list()."""
    if isinstance(response, dict):
        items = response.get("models", [])
    else:
        items = getattr(response, "models", []) or []

    names: List[str] = []
    for item in items:
        if isinstance(item, dict):
            name = item.get("model") or item.get("name")
        else:
            name = getattr(item, "model", None) or getattr(item, "name", None)
        if name:
            names.append(str(name))
    return names


def _is_model_available(target: str, available: List[str]) -> bool:
    if target in available:
        return True
    # Allow matching "gemma3" against "gemma3:latest"
    if ":" not in target and f"{target}:latest" in available:
        return True
    return False


def check_ollama(
    model: str = OLLAMA_MODEL,
    host: str = OLLAMA_HOST,
    timeout: float = 2.0,
) -> Dict[str, Any]:
    """Check whether Ollama is reachable and the target model is installed."""
    try:
        client = _make_client(host=host, timeout=timeout)
        response = client.list()
    except Exception as exc:
        logger.warning("Could not connect to Ollama at %s: %s", host, exc)
        return {
            "ok": False,
            "running": False,
            "model_installed": False,
            "model": model,
            "available_models": [],
            "message": (
                f"Ollama is not reachable at `{host}`. "
                "Start the Ollama app or run `ollama serve` in a terminal."
            ),
        }

    available = _extract_model_names(response)
    installed = _is_model_available(model, available)

    if not installed:
        return {
            "ok": False,
            "running": True,
            "model_installed": False,
            "model": model,
            "available_models": available,
            "message": (
                f"Ollama is running, but model `{model}` is not installed. "
                f"Run: `ollama pull {model}`"
            ),
        }

    return {
        "ok": True,
        "running": True,
        "model_installed": True,
        "model": model,
        "available_models": available,
        "message": f"Connected to Ollama (`{model}` ready).",
    }


def generate(
    messages: List[Dict[str, str]],
    model: str = OLLAMA_MODEL,
    host: str = OLLAMA_HOST,
    timeout: float = OLLAMA_TIMEOUT,
    client: Optional[Any] = None,
) -> str:
    """Send chat messages to local Ollama and return the assistant reply text."""
    if not messages:
        raise ValueError("messages must not be empty.")

    ollama_client = client or _make_client(host=host, timeout=timeout)

    try:
        response = ollama_client.chat(model=model, messages=messages)
    except ollama.ResponseError as exc:
        logger.exception("Ollama ResponseError for model %s", model)
        error_text = str(exc).lower()
        if exc.status_code == 404 or "not found" in error_text:
            raise ModelNotFoundError(
                f"Model `{model}` is not installed in Ollama. "
                f"Run: `ollama pull {model}`"
            ) from exc
        if "memory" in error_text or "ram" in error_text or "out of memory" in error_text:
            raise LLMResponseError(
                f"Not enough memory to run `{model}`. "
                "Try a smaller model such as `gemma3:1b` (`ollama pull gemma3:1b`) "
                "and set `DOCUMATE_OLLAMA_MODEL=gemma3:1b`."
            ) from exc
        raise LLMResponseError(
            f"Ollama returned an error while running `{model}`: {exc.error}"
        ) from exc
    except Exception as exc:
        logger.exception("Failed calling Ollama at %s with model %s", host, model)
        exc_name = type(exc).__name__.lower()
        exc_msg = str(exc).lower()
        if "timeout" in exc_name or "timed out" in exc_msg:
            raise LLMResponseError(
                f"The local model `{model}` timed out. Try again or switch to a smaller "
                "model like `gemma3:1b`."
            ) from exc
        if "connect" in exc_name or "connection" in exc_msg or "refused" in exc_msg:
            raise OllamaConnectionError(
                f"Could not connect to Ollama at `{host}`. "
                "Make sure Ollama is running (`ollama serve`)."
            ) from exc
        raise LLMResponseError(
            "An unexpected error occurred while communicating with Ollama."
        ) from exc

    if isinstance(response, dict):
        content = response.get("message", {}).get("content", "")
    else:
        message = getattr(response, "message", None)
        content = getattr(message, "content", "") if message is not None else ""

    cleaned = (content or "").strip()
    if not cleaned:
        raise LLMResponseError(
            f"Model `{model}` returned an empty response. Please try again."
        )
    return cleaned
