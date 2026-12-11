# llm-gateway

A lightweight FastAPI gateway service that exposes a unified HTTP API in front of LLM providers (starting with the Anthropic Messages API), reporting normalized replies, token usage, and request latency.

## Prerequisites

- Python 3.12+ and [`uv`](https://docs.astral.sh/uv/)
- Or Docker & Docker Compose
- An Anthropic API key

## Running Locally

1. Create your local environment file from the example template and set your real `ANTHROPIC_API_KEY`:

   ```bash
   cp .env.example .env
   ```

2. Install dependencies and start the server:

   ```bash
   uv sync
   uv run uvicorn app.main:app --reload
   ```

## Running with Docker Compose

Starts the `api` service on port `8000` once the `db` (`postgres:16`) service passes its healthcheck:

```bash
cp .env.example .env
docker compose up --build
```

## Sample Requests

Health check:

```bash
curl http://localhost:8000/health
```

Chat completion:

```bash
curl -X POST http://localhost:8000/v1/chat \
  -H "Content-Type: application/json" \
  -d '{"prompt":"Say hi in 5 words"}'
```

Example response:

```json
{
  "reply": "Hello there, nice meeting you!",
  "model": "claude-sonnet-4-20250514",
  "input_tokens": 14,
  "output_tokens": 9,
  "latency_ms": 412
}
```

## Checks

```bash
uv run pytest -v
uv run ruff check .
uv run mypy app
```
