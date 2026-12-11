"""Pydantic request and response schemas for the gateway API."""

from typing import Literal

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    """Normalized chat completion request."""

    prompt: str = Field(min_length=1, max_length=20_000)
    model: str | None = None


class ChatResponse(BaseModel):
    """Normalized chat completion response."""

    reply: str
    model: str
    input_tokens: int
    output_tokens: int
    latency_ms: int


class HealthResponse(BaseModel):
    """Service health check payload."""

    status: Literal["ok"] = "ok"
