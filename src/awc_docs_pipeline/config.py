from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Config(BaseSettings):
    """Read from environment variables or .env. Shared names match the agent's settings."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    data_dir: Path = Path("data")
    chroma_dir: Path = Path(".chroma")
    reports_dir: Path = Path("reports")

    ollama_base_url: str = "http://localhost:11434"
    embedding_model: str = "nomic-embed-text"

    # Leave blank to publish without a retrieval check.
    questions_file: Path | None = Path("evals/retrieval.jsonl")
    # The first measured baseline was 12/12, each with the right document in first place. Losing a
    # document costs at most one question (92%), so anything lower would let that through.
    min_hit_rate: float = Field(default=1.0, ge=0, le=1)

    @field_validator("questions_file", mode="before")
    @classmethod
    def _blank_means_none(cls, value: object) -> object:
        return None if value == "" else value
