"""Local sentence-transformers embedding wrapper with caching."""

import os
from functools import lru_cache

from sentence_transformers import SentenceTransformer

from app.config import get_settings


@lru_cache(maxsize=2)
def get_embedding_model(model_name: str | None = None) -> SentenceTransformer:
    """Load and cache a local SentenceTransformer model, preferring local cache first."""
    resolved = model_name or get_settings().embedding_model
    device = os.getenv("EMBEDDING_DEVICE") or "cpu"
    try:
        return SentenceTransformer(resolved, device=device, local_files_only=True)
    except Exception:
        return SentenceTransformer(resolved, device=device)


def embed_texts(texts: list[str], model_name: str | None = None) -> list[list[float]]:
    """Generate L2-normalized embedding vectors for a batch of texts."""
    if not texts:
        return []
    model = get_embedding_model(model_name)
    vectors = model.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return vectors.tolist()


def embed_query(query: str, model_name: str | None = None) -> list[float]:
    """Generate a single L2-normalized embedding vector for a search query."""
    return embed_texts([query], model_name=model_name)[0]
