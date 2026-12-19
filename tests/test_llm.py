"""Unit tests for core.llm (mocked client, no Ollama required)."""

from unittest.mock import MagicMock, patch

import ollama
import pytest

from core.llm import (
    LLMResponseError,
    ModelNotFoundError,
    OllamaConnectionError,
    check_ollama,
    generate,
)


def test_check_ollama_ready():
    fake_client = MagicMock()
    fake_client.list.return_value = {"models": [{"model": "gemma3:4b"}]}
    with patch("core.llm._make_client", return_value=fake_client):
        status = check_ollama(model="gemma3:4b")
    assert status["ok"] is True
    assert status["running"] is True
    assert status["model_installed"] is True


def test_check_ollama_missing_model():
    fake_client = MagicMock()
    fake_client.list.return_value = {"models": [{"model": "other:1b"}]}
    with patch("core.llm._make_client", return_value=fake_client):
        status = check_ollama(model="gemma3:4b")
    assert status["ok"] is False
    assert status["running"] is True
    assert status["model_installed"] is False
    assert "ollama pull gemma3:4b" in status["message"]


def test_check_ollama_server_down():
    fake_client = MagicMock()
    fake_client.list.side_effect = ConnectionError("refused")
    with patch("core.llm._make_client", return_value=fake_client):
        status = check_ollama(model="gemma3:4b")
    assert status["ok"] is False
    assert status["running"] is False
    assert "ollama serve" in status["message"]


def test_generate_success():
    fake_client = MagicMock()
    fake_client.chat.return_value = {"message": {"content": "  Hello world!  "}}
    reply = generate(
        [{"role": "user", "content": "Say hello"}],
        model="gemma3:4b",
        client=fake_client,
    )
    assert reply == "Hello world!"


def test_generate_model_not_found():
    fake_client = MagicMock()
    fake_client.chat.side_effect = ollama.ResponseError("model not found", status_code=404)
    with pytest.raises(ModelNotFoundError):
        generate(
            [{"role": "user", "content": "hi"}],
            model="gemma3:4b",
            client=fake_client,
        )


def test_generate_connection_error():
    fake_client = MagicMock()
    fake_client.chat.side_effect = ConnectionError("Connection refused")
    with pytest.raises(OllamaConnectionError):
        generate(
            [{"role": "user", "content": "hi"}],
            model="gemma3:4b",
            client=fake_client,
        )


def test_generate_empty_response():
    fake_client = MagicMock()
    fake_client.chat.return_value = {"message": {"content": "   "}}
    with pytest.raises(LLMResponseError):
        generate(
            [{"role": "user", "content": "hi"}],
            model="gemma3:4b",
            client=fake_client,
        )
