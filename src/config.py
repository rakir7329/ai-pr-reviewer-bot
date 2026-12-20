"""Environment-backed application settings via Pydantic Settings."""

from __future__ import annotations

from typing import Any

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables and optional `.env` file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    github_token: SecretStr | None = None
    github_api_url: str = "https://api.github.com"
    github_repository: str | None = None
    pr_number: int | None = Field(default=None, ge=1)

    llm_base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai"
    llm_api_key: SecretStr | None = None
    llm_model: str = "gemini-2.5-flash"

    max_diff_chars: int = Field(default=60_000, ge=500)
    chunk_char_budget: int = Field(default=15_000, ge=500)
    max_comments: int = Field(default=10, ge=1)
    max_retries: int = Field(default=3, ge=0, le=10)
    backoff_base_seconds: float = Field(default=1.0, ge=0.0)
    max_backoff_seconds: float = Field(default=30.0, ge=0.0)
    http_timeout_seconds: float = Field(default=30.0, gt=0.0)
    fail_on_high: bool = False

    @field_validator(
        "github_token",
        "github_repository",
        "pr_number",
        "llm_api_key",
        mode="before",
    )
    @classmethod
    def _empty_str_to_none(cls, value: Any) -> Any:
        """Treat blank environment strings (such as from `.env.example`) as unset."""
        if isinstance(value, str) and not value.strip():
            return None
        return value

    def parsed_repository(self, repo_override: str | None = None) -> tuple[str, str]:
        """Split `owner/repo` string into `(owner, repo)` or raise `ValueError`."""
        repo = (repo_override or self.github_repository or "").strip()
        if "/" not in repo:
            raise ValueError(
                "Repository must be specified as 'owner/repo' via --repo or GITHUB_REPOSITORY."
            )
        owner, name = repo.split("/", 1)
        if not owner or not name or "/" in name:
            raise ValueError(f"Invalid repository format '{repo}'. Expected 'owner/repo'.")
        return owner, name
