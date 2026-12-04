"""
Unit tests for the approved Phase 2 Groq fixes:

  item 2 -> gpt-oss reasoning options (reasoning_format=parsed,
            reasoning_effort=low) are sent for JSON mode; json_validate_failed
            is retried once WITHOUT response_format.
  item 3 -> permanent errors (auth, non-retryable 400) raise immediately;
            only transient errors (408/409/429/5xx/connection) are retried
            with backoff.

No network calls: the underlying Groq client is replaced by a MagicMock.
"""
import os
from unittest.mock import MagicMock, patch

import httpx
import pytest
from groq import (
    AuthenticationError,
    BadRequestError,
    GroqError,
    InternalServerError,
    RateLimitError,
)

os.environ.setdefault("GROQ_API_KEY", "test-key-groq")

from services.groq_client import GroqClient


def _status_error(cls, status: int, body) -> GroqError:
    req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    return cls("simulated error", response=httpx.Response(status, request=req), body=body)


def _json_validate_failed_error() -> GroqError:
    return _status_error(
        BadRequestError,
        400,
        {
            "code": "json_validate_failed",
            "message": "Failed to validate JSON. Please adjust your prompt.",
            "failed_generation": "",
        },
    )


def _ok_response(text: str = '{"ok": true}'):
    resp = MagicMock()
    choice = MagicMock()
    choice.message.content = text
    resp.choices = [choice]
    return resp


@pytest.fixture
def groq_client():
    with patch.dict(os.environ, {"GROQ_API_KEY": "test-key-groq"}):
        client = GroqClient(model="openai/gpt-oss-20b", temperature=0.2, max_retries=3)
    client.client = MagicMock()  # never hit the network
    return client


# ------------------------------------------------------------------ item 2
def test_json_mode_sends_gpt_oss_reasoning_options(groq_client):
    groq_client.client.chat.completions.create.return_value = _ok_response('{"a": 1}')

    out = groq_client.generate_json("sys", "user", max_tokens=3000)

    assert out == '{"a": 1}'
    kwargs = groq_client.client.chat.completions.create.call_args.kwargs
    assert kwargs["response_format"] == {"type": "json_object"}
    assert kwargs["reasoning_format"] == "parsed"
    assert kwargs["reasoning_effort"] == "low"
    assert kwargs["max_tokens"] == 3000


def test_json_validate_failed_retries_once_without_response_format(groq_client):
    groq_client.client.chat.completions.create.side_effect = [
        _json_validate_failed_error(),
        _ok_response('{"recovered": true}'),
    ]

    with patch("services.groq_client.time.sleep") as sleep:
        out = groq_client.generate_json("sys", "user")

    assert out == '{"recovered": true}'
    assert groq_client.client.chat.completions.create.call_count == 2
    first_kwargs = groq_client.client.chat.completions.create.call_args_list[0].kwargs
    second_kwargs = groq_client.client.chat.completions.create.call_args_list[1].kwargs
    assert "response_format" in first_kwargs
    assert "response_format" not in second_kwargs
    # The fallback is immediate — no backoff sleep for a validation rejection
    sleep.assert_not_called()


def test_non_reasoning_model_gets_no_reasoning_kwargs():
    with patch.dict(os.environ, {"GROQ_API_KEY": "test-key-groq"}):
        client = GroqClient(model="llama-3.3-70b-versatile")
    client.client = MagicMock()
    client.client.chat.completions.create.return_value = _ok_response()

    client.generate_json("sys", "user")

    kwargs = client.client.chat.completions.create.call_args.kwargs
    assert "reasoning_format" not in kwargs
    assert "reasoning_effort" not in kwargs
    assert kwargs["response_format"] == {"type": "json_object"}


# ------------------------------------------------------------------ item 3
def test_json_retries_transient_rate_limit_then_succeeds(groq_client):
    groq_client.client.chat.completions.create.side_effect = [
        _status_error(RateLimitError, 429, {"code": "rate_limit_exceeded"}),
        _status_error(RateLimitError, 429, {"code": "rate_limit_exceeded"}),
        _ok_response('{"ok": true}'),
    ]

    with patch("services.groq_client.time.sleep") as sleep:
        out = groq_client.generate_json("sys", "user")

    assert out == '{"ok": true}'
    assert groq_client.client.chat.completions.create.call_count == 3
    assert sleep.call_count == 2  # exponential backoff between transient attempts


def test_json_retries_transient_server_error(groq_client):
    groq_client.client.chat.completions.create.side_effect = [
        _status_error(InternalServerError, 500, {"error": "boom"}),
        _ok_response('{"ok": true}'),
    ]

    with patch("services.groq_client.time.sleep"):
        out = groq_client.generate_json("sys", "user")

    assert out == '{"ok": true}'
    assert groq_client.client.chat.completions.create.call_count == 2


def test_json_permanent_auth_error_raises_immediately(groq_client):
    groq_client.client.chat.completions.create.side_effect = _status_error(
        AuthenticationError, 401, {"code": "invalid_api_key"}
    )

    with patch("services.groq_client.time.sleep") as sleep:
        with pytest.raises(GroqError):
            groq_client.generate_json("sys", "user")

    assert groq_client.client.chat.completions.create.call_count == 1
    sleep.assert_not_called()  # permanent errors must not be retried


def test_json_non_retryable_400_raises_immediately(groq_client):
    groq_client.client.chat.completions.create.side_effect = _status_error(
        BadRequestError, 400, {"code": "invalid_request_error"}
    )

    with patch("services.groq_client.time.sleep") as sleep:
        with pytest.raises(GroqError):
            groq_client.generate_json("sys", "user")

    assert groq_client.client.chat.completions.create.call_count == 1
    sleep.assert_not_called()


def test_json_exhausts_transient_retries_then_raises(groq_client):
    groq_client.client.chat.completions.create.side_effect = _status_error(
        RateLimitError, 429, {"code": "rate_limit_exceeded"}
    )

    with patch("services.groq_client.time.sleep") as sleep:
        with pytest.raises(GroqError):
            groq_client.generate_json("sys", "user")

    # max_retries=3 -> exactly three attempts, two backoff sleeps
    assert groq_client.client.chat.completions.create.call_count == 3
    assert sleep.call_count == 2


def test_text_mode_never_sends_response_format(groq_client):
    groq_client.client.chat.completions.create.return_value = _ok_response("plain text")

    out = groq_client.generate_text("sys", "user", max_tokens=300)

    assert out == "plain text"
    kwargs = groq_client.client.chat.completions.create.call_args.kwargs
    assert "response_format" not in kwargs
    assert kwargs["max_tokens"] == 300


def test_text_mode_permanent_error_raises_immediately(groq_client):
    groq_client.client.chat.completions.create.side_effect = _status_error(
        AuthenticationError, 401, {"code": "invalid_api_key"}
    )

    with patch("services.groq_client.time.sleep") as sleep:
        with pytest.raises(GroqError):
            groq_client.generate_text("sys", "user")

    assert groq_client.client.chat.completions.create.call_count == 1
    sleep.assert_not_called()
