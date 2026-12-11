"""Tests for the Anthropic provider client and LLM Gateway endpoints."""

import json
import os
from collections.abc import Iterator

os.environ.setdefault("ANTHROPIC_API_KEY", "test-api-key")
os.environ.setdefault("DEFAULT_MODEL", "claude-sonnet-4-20250514")

import httpx  # noqa: E402
import pytest  # noqa: E402
import respx  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app.config import Settings, get_settings  # noqa: E402
from app.main import app  # noqa: E402
from app.providers.anthropic import ProviderError, ProviderResult, chat  # noqa: E402


@pytest.fixture
def test_settings() -> Settings:
    return Settings(
        anthropic_api_key="test-api-key",
        default_model="claude-sonnet-4-20250514",
        request_timeout_s=30.0,
    )


@pytest.fixture
def client(test_settings: Settings) -> Iterator[TestClient]:
    app.dependency_overrides[get_settings] = lambda: test_settings
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


@respx.mock
async def test_provider_chat_success() -> None:
    route = respx.post("https://api.anthropic.com/v1/messages").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "msg_01ABC",
                "type": "message",
                "role": "assistant",
                "content": [{"type": "text", "text": "Hello from Claude!"}],
                "model": "claude-sonnet-4-20250514",
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 12, "output_tokens": 6},
            },
        )
    )

    result = await chat(prompt="Say hi.", model="claude-sonnet-4-20250514", api_key="secret-key")

    assert isinstance(result, ProviderResult)
    assert result.text == "Hello from Claude!"
    assert result.input_tokens == 12
    assert result.output_tokens == 6
    assert isinstance(result.latency_ms, float)
    assert result.latency_ms >= 0.0
    assert route.called
    request = route.calls[0].request
    assert request.headers["x-api-key"] == "secret-key"
    assert request.headers["anthropic-version"] == "2023-06-01"
    assert request.headers["content-type"] == "application/json"
    assert json.loads(request.content.decode("utf-8")) == {
        "model": "claude-sonnet-4-20250514",
        "max_tokens": 1024,
        "messages": [{"role": "user", "content": "Say hi."}],
    }


@respx.mock
async def test_provider_chat_timeout_raises_provider_error() -> None:
    respx.post("https://api.anthropic.com/v1/messages").mock(
        side_effect=httpx.ReadTimeout("timed out")
    )

    with pytest.raises(ProviderError) as exc_info:
        await chat(prompt="Hello", model="claude-sonnet-4-20250514", api_key="secret-key")

    assert exc_info.value.status_code == 504
    assert "timed out" in exc_info.value.message.lower()


@respx.mock
async def test_provider_chat_non_200_raises_provider_error() -> None:
    respx.post("https://api.anthropic.com/v1/messages").mock(
        return_value=httpx.Response(500, json={"error": {"message": "Internal failure"}})
    )

    with pytest.raises(ProviderError) as exc_info:
        await chat(prompt="Hello", model="claude-sonnet-4-20250514", api_key="secret-key")

    assert exc_info.value.status_code == 502
    assert "Internal failure" in exc_info.value.message


@respx.mock
async def test_provider_chat_network_error_raises_provider_error() -> None:
    respx.post("https://api.anthropic.com/v1/messages").mock(
        side_effect=httpx.ConnectError("connection refused")
    )

    with pytest.raises(ProviderError) as exc_info:
        await chat(prompt="Hello", model="claude-sonnet-4-20250514", api_key="secret-key")

    assert exc_info.value.status_code == 502


def test_health_endpoint(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


@respx.mock
def test_endpoint_chat_success(client: TestClient) -> None:
    respx.post("https://api.anthropic.com/v1/messages").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "msg_01ABC",
                "model": "claude-sonnet-4-20250514",
                "content": [{"type": "text", "text": "Hello from Claude!"}],
                "usage": {"input_tokens": 18, "output_tokens": 6},
            },
        )
    )

    response = client.post("/v1/chat", json={"prompt": "Say hi in 5 words"})

    assert response.status_code == 200
    body = response.json()
    assert body["reply"] == "Hello from Claude!"
    assert body["model"] == "claude-sonnet-4-20250514"
    assert body["input_tokens"] == 18
    assert body["output_tokens"] == 6
    assert isinstance(body["latency_ms"], int)
    assert body["latency_ms"] >= 0


def test_endpoint_chat_missing_api_key_returns_502() -> None:
    app.dependency_overrides[get_settings] = lambda: Settings(
        anthropic_api_key="",
        default_model="claude-sonnet-4-20250514",
    )
    try:
        with TestClient(app) as test_client:
            response = test_client.post("/v1/chat", json={"prompt": "Hello"})
        assert response.status_code == 502
        assert "ANTHROPIC_API_KEY" in response.json()["detail"]
    finally:
        app.dependency_overrides.clear()


@respx.mock
def test_endpoint_chat_upstream_500_returns_502(client: TestClient) -> None:
    respx.post("https://api.anthropic.com/v1/messages").mock(
        return_value=httpx.Response(500, json={"error": {"message": "Upstream internal error"}})
    )

    response = client.post("/v1/chat", json={"prompt": "Hello"})

    assert response.status_code == 502
    assert "Upstream internal error" in response.json()["detail"]


def test_endpoint_chat_empty_prompt_returns_422(client: TestClient) -> None:
    response = client.post("/v1/chat", json={"prompt": ""})
    assert response.status_code == 422


def test_endpoint_chat_rejects_oversized_prompt(client: TestClient) -> None:
    response = client.post("/v1/chat", json={"prompt": "x" * 20_001})
    assert response.status_code == 422
