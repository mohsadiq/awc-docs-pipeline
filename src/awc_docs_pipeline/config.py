from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Config(BaseSettings):
    """Read from environment variables or .env. Shared names match the agent's settings."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    data_dir: Path = Path("data")
    chroma_dir: Path = Path(".chroma")
    reports_dir: Path = Path("reports")

    embedding_provider: Literal["ollama", "openai"] = "ollama"
    embedding_model: str = "nomic-embed-text"
    ollama_base_url: str = "http://localhost:11434"
    openai_api_key: SecretStr = SecretStr("")

    # Leave blank to publish without a retrieval check.
    questions_file: Path | None = Path("evals/retrieval.jsonl")
    # The measured baseline is 18/18, each with the right document in first place. Losing a document
    # can cost as little as one question (94%), so a lower minimum could let that through.
    min_hit_rate: float = Field(default=1.0, ge=0, le=1)

    @field_validator("questions_file", mode="before")
    @classmethod
    def _blank_means_none(cls, value: object) -> object:
        return None if value == "" else value
