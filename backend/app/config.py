"""Runtime configuration, loaded from the environment.

Secrets (the Gemini API key) never live in code — they come from the environment
/ a secrets manager. In a HIPAA context this is table stakes.
"""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Google Gemini API key (free tier via Google AI Studio — no credit card).
    gemini_api_key: str = ""

    # Triage is a high-volume, latency-sensitive task, so we default to Flash —
    # Gemini's cheapest/fastest tier (and the one the free tier serves). Swap to
    # gemini-2.5-pro via this env var when a harder case needs deeper reasoning.
    triage_model: str = "gemini-2.5-flash"

    # When true the API runs without calling Gemini — it returns a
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
