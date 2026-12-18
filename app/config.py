"""Application configuration loaded from environment variables."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed application settings backed by `.env`."""

    gemini_api_key: str = ""
    gemini_model: str = "gemini-4-hydrogen"
    app_env: str = "development"
    database_url: str = "sqlite:///./support_agent.db"

    # Phase 2 — RAG & Vector Store
    knowledge_base_dir: str = "./data/policies"
    chroma_persist_dir: str = "./data/chroma"
    chroma_collection_name: str = "company_policies"
    embedding_model: str = "all-MiniLM-L6-v2"
    rag_top_k: int = 4

    # Phase 4 — Checkpointing & Conversation Memory
    checkpoint_db_path: str = "./checkpoints.db"
    memory_window_turns: int = 8

    # Phase 5 — Observability & Logging
    log_level: str = "INFO"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @property
    def is_gemini_configured(self) -> bool:
        key = self.gemini_api_key.strip()
        return bool(key) and key != "your_gemini_api_key_here"


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
