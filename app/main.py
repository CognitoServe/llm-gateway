"""FastAPI application entrypoint and route definitions."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated

import httpx
from fastapi import Depends, FastAPI, HTTPException, Request

from app.config import Settings, get_settings, settings
from app.providers.anthropic import ProviderError
from app.providers.anthropic import chat as anthropic_chat
from app.schemas import ChatRequest, ChatResponse, HealthResponse


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Manage shared HTTP client lifecycle across requests."""
    async with httpx.AsyncClient(timeout=settings.request_timeout_s) as client:
        app.state.http_client = client
        yield


app = FastAPI(
    title="LLM Gateway",
    version="0.1.0",
    lifespan=lifespan,
)


def get_http_client(request: Request) -> httpx.AsyncClient | None:
    """Retrieve the shared HTTP client from app state if initialized."""
    return getattr(request.app.state, "http_client", None)


@app.get("/health", response_model=HealthResponse, tags=["system"])
async def health() -> HealthResponse:
    """Return service health status."""
    return HealthResponse(status="ok")


@app.post("/v1/chat", response_model=ChatResponse, tags=["chat"])
async def chat(
    payload: ChatRequest,
    app_settings: Annotated[Settings, Depends(get_settings)],
    client: Annotated[httpx.AsyncClient | None, Depends(get_http_client)],
) -> ChatResponse:
    """Proxy a chat completion request to Anthropic."""
    model = payload.model or app_settings.default_model
    try:
        result = await anthropic_chat(
            prompt=payload.prompt,
            model=model,
            client=client,
            api_key=app_settings.anthropic_api_key,
            timeout_s=app_settings.request_timeout_s,
        )
    except ProviderError as exc:
        raise HTTPException(status_code=502, detail=exc.message) from exc

    return ChatResponse(
        reply=result.text,
        model=model,
        input_tokens=result.input_tokens,
        output_tokens=result.output_tokens,
        latency_ms=round(result.latency_ms),
    )
