"""Anthropic Messages API provider client."""

import time
from dataclasses import dataclass
from typing import Any

import httpx

from app.config import get_settings

ANTHROPIC_MESSAGES_URL = "https://api.anthropic.com/v1/messages"
ANTHROPIC_VERSION = "2023-06-01"


class ProviderError(Exception):
    """Raised when an upstream provider call fails, times out, or returns non-200."""

    def __init__(self, message: str, status_code: int = 502) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


@dataclass(frozen=True, slots=True)
class ProviderResult:
    """Normalized result returned by a provider chat call."""

    text: str
    input_tokens: int
    output_tokens: int
    latency_ms: float


def _extract_error_detail(response: httpx.Response) -> str:
    try:
        payload = response.json()
    except ValueError:
        return response.text

    if isinstance(payload, dict):
        error_obj = payload.get("error")
        if isinstance(error_obj, dict):
            message = error_obj.get("message")
            if isinstance(message, str):
                return message
    return response.text


def _parse_response(data: Any, latency_ms: float) -> ProviderResult:
    if not isinstance(data, dict):
        raise ProviderError("Unexpected response format from Anthropic API.", status_code=502)

    content = data.get("content")
    usage = data.get("usage")
    if not isinstance(content, list) or not isinstance(usage, dict):
        raise ProviderError(
            "Anthropic response missing 'content' or 'usage' fields.",
            status_code=502,
        )

    text_parts = [
        block["text"]
        for block in content
        if isinstance(block, dict)
        and block.get("type") == "text"
        and isinstance(block.get("text"), str)
    ]

    try:
        input_tokens = int(usage["input_tokens"])
        output_tokens = int(usage["output_tokens"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ProviderError(
            "Anthropic response contained invalid token usage.",
            status_code=502,
        ) from exc

    return ProviderResult(
        text="".join(text_parts),
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        latency_ms=latency_ms,
    )


async def chat(
    prompt: str,
    model: str,
    *,
    max_tokens: int = 1024,
    client: httpx.AsyncClient | None = None,
    api_key: str | None = None,
    timeout_s: float | None = None,
) -> ProviderResult:
    """Send a prompt to Anthropic's Messages API and return normalized output and latency."""
    app_settings = get_settings()
    resolved_api_key = app_settings.anthropic_api_key if api_key is None else api_key
    resolved_timeout_s = app_settings.request_timeout_s if timeout_s is None else timeout_s

    if not resolved_api_key:
        raise ProviderError("ANTHROPIC_API_KEY is not configured.", status_code=503)

    headers = {
        "x-api-key": resolved_api_key,
        "anthropic-version": ANTHROPIC_VERSION,
        "content-type": "application/json",
    }
    payload = {
        "model": model,
        "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": prompt}],
    }

    async def _post(http_client: httpx.AsyncClient) -> tuple[httpx.Response, float]:
        start = time.perf_counter()
        response = await http_client.post(
            ANTHROPIC_MESSAGES_URL,
            headers=headers,
            json=payload,
            timeout=resolved_timeout_s,
        )
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return response, elapsed_ms

    try:
        if client is not None:
            response, latency_ms = await _post(client)
        else:
            async with httpx.AsyncClient(timeout=resolved_timeout_s) as owned_client:
                response, latency_ms = await _post(owned_client)
    except httpx.TimeoutException as exc:
        raise ProviderError(
            f"Anthropic request timed out after {resolved_timeout_s}s.",
            status_code=504,
        ) from exc
    except httpx.HTTPError as exc:
        raise ProviderError(
            f"Anthropic request failed: {exc}",
            status_code=502,
        ) from exc

    if response.status_code != 200:
        detail = _extract_error_detail(response)
        mapped_status = (
            502
            if response.status_code >= 500 or response.status_code < 400
            else response.status_code
        )
        raise ProviderError(
            f"Anthropic API error ({response.status_code}): {detail}",
            status_code=mapped_status,
        )

    try:
        data = response.json()
    except ValueError as exc:
        raise ProviderError("Anthropic returned invalid JSON.", status_code=502) from exc

    return _parse_response(data, latency_ms=latency_ms)
