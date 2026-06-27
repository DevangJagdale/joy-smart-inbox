"""Runtime configuration, loaded from the environment.

Secrets (the Anthropic API key) never live in code — they come from the
environment / a secrets manager. In a HIPAA context this is table stakes.
"""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    anthropic_api_key: str = ""

    # Triage is a high-volume, latency-sensitive classification task, so we
    # default to Haiku — the cheapest/fastest tier that still supports
    # structured outputs. Swap to claude-sonnet-4-6 (or claude-opus-4-8) via
    # this env var when a harder case needs deeper reasoning.
    triage_model: str = "claude-haiku-4-5"

    # When true the API runs without calling Anthropic — it returns a
    # deterministic stub. Lets the UI and Docker image run with no API key,
    # and keeps CI green without spending tokens.
    demo_mode: bool = False

    # Comma-separated CORS origins for the React dev server.
    cors_origins: str = "http://localhost:5173,http://localhost:3000"

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
