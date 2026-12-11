"""Application configuration loaded from environment variables."""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for the LLM Gateway service."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    anthropic_api_key: str
    default_model: str
    request_timeout_s: float = 30.0
    database_url: str = "postgresql+asyncpg://gateway:gateway@db:5432/gateway"


settings = Settings()  # type: ignore[call-arg]


def get_settings() -> Settings:
    """FastAPI dependency returning the loaded application settings."""
    return settings
