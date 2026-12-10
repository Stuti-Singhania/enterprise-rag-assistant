"""Application configuration using environment variables."""

from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings."""

    app_env: str = "development"
    database_url: str = "sqlite:///./app.db"

    # LLM usage and cost tracking
    groq_billing_tier: Literal[
        "free", "developer", "enterprise"
    ] = "free"

    groq_input_cost_per_million_tokens: float = Field(
        default=0.075,
        ge=0,
    )

    groq_output_cost_per_million_tokens: float = Field(
        default=0.30,
        ge=0,
    )

    secret_key: SecretStr = SecretStr("")
    jwt_algorithm: Literal["HS256"] = "HS256"
    jwt_issuer: str = "enterprise-rag-assistant"

    access_token_expire_minutes: int = Field(
        default=30,
        gt=0,
        le=1440,
    )

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )


settings = Settings()
