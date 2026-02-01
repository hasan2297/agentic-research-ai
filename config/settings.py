"""Configuration settings using Pydantic for validation and environment variable management."""

import os
from pathlib import Path
from typing import Literal, Optional
from pydantic_settings import BaseSettings, SettingsConfigDict
from functools import lru_cache


class Settings(BaseSettings):
    """Application settings with validation."""

    # LLM Configuration
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3"
    temperature: float = 0.7
    max_tokens: int = 2048

    # Google Search API
    google_api_key: str = ""
    google_cse_id: str = ""

    # LangSmith Tracing
    langchain_tracing_v2: bool = True
    langchain_api_key: str = ""
    langchain_project: str = "research-agent"
    langchain_endpoint: str = "https://api.smith.langchain.com"

    # Vector Store Configuration
    vector_store_type: Literal["faiss", "chromadb"] = "faiss"
    embeddings_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    chunk_size: int = 1000
    chunk_overlap: int = 200

    # Agent Configuration
    max_iterations: int = 10
    reflection_enabled: bool = True

    # Data Configuration
    arxiv_dataset: str = "arxiv-cs-papers"
    arxiv_max_papers: int = 1000
    data_dir: Path = Path("./data")

    # Streamlit Configuration
    streamlit_server_port: int = 8501
    streamlit_server_address: str = "localhost"

    # Project paths
    base_dir: Path = Path(__file__).parent.parent

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore"
    )

    @property
    def vector_store_path(self) -> Path:
        """Path to vector store directory."""
        return self.base_dir / "data" / "vectorstore"

    @property
    def arxiv_data_path(self) -> Path:
        """Path to ArXiv papers directory."""
        return self.base_dir / "data" / "arxiv_papers"

    @property
    def logs_dir(self) -> Path:
        """Path to logs directory."""
        return self.base_dir / "logs"

    def validate_api_keys(self) -> dict[str, bool]:
        """Validate that required API keys are set."""
        return {
            "google_api_key": bool(self.google_api_key and self.google_api_key != "your_google_api_key_here"),
            "langsmith_api_key": bool(self.langchain_api_key and self.langchain_api_key != "your_langsmith_api_key_here"),
        }

    def ensure_directories(self) -> None:
        """Ensure all required directories exist."""
        directories = [
            self.data_dir,
            self.vector_store_path,
            self.arxiv_data_path,
            self.logs_dir,
        ]
        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)


@lru_cache()
def get_settings() -> Settings:
    """
    Get cached settings instance.

    Returns:
        Settings: Cached settings object
    """
    settings = Settings()
    settings.ensure_directories()
    return settings


# Export settings instance for convenience
settings = get_settings()
