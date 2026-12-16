from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Reads settings from .env and checks their data types."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Vector Database
    qdrant_local_path: str = "./qdrant_storage"
    qdrant_url: str | None = None
    qdrant_api_key: str | None = None
    qdrant_collection_name: str = "indian_tax_kb"

    # Embedding Models
    dense_model_name: str = "BAAI/bge-small-en-v1.5"
    dense_vector_size: int = 384
    sparse_model_name: str = "Qdrant/bm25"

    # Chunking & Search
    chunk_size: int = 700
    chunk_overlap: int = 100
    prefetch_limit: int = 15
    top_k_results: int = 4

    # LLM Provider
    llm_base_url: str = "https://api.openai.com/v1"
    llm_api_key: str = ""
    llm_model: str = "gpt-4o-mini"
    llm_temperature: float = 0.1


@lru_cache
def get_settings() -> Settings:
    """Loads Settings once and reuses it instead of re-reading .env every time."""
    return Settings()