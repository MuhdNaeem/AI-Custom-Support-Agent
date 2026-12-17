"""Persistent ChromaDB vector store management."""

from pathlib import Path
from typing import Any

import chromadb
from chromadb.api.models.Collection import Collection

from app.config import get_settings
from app.rag.chunker import DocumentChunk


def get_chroma_client(persist_dir: str | Path | None = None) -> chromadb.ClientAPI:
    """Return a persistent ChromaDB client backed by the configured directory."""
    target_dir = Path(persist_dir or get_settings().chroma_persist_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(target_dir))


def get_collection(
    persist_dir: str | Path | None = None,
    collection_name: str | None = None,
    reset: bool = False,
) -> Collection:
    """Fetch or create the cosine-similarity ChromaDB collection."""
    settings = get_settings()
    name = collection_name or settings.chroma_collection_name
    client = get_chroma_client(persist_dir)

    if reset:
        existing_names = [c.name for c in client.list_collections()]
        if name in existing_names:
            client.delete_collection(name=name)

    return client.get_or_create_collection(
        name=name,
        metadata={"hnsw:space": "cosine"},
    )


def upsert_chunks(
    chunks: list[DocumentChunk],
    embeddings: list[list[float]],
    persist_dir: str | Path | None = None,
    collection_name: str | None = None,
    reset: bool = False,
) -> int:
    """Idempotently upsert document chunks and their embeddings into ChromaDB."""
    collection = get_collection(
        persist_dir=persist_dir,
        collection_name=collection_name,
        reset=reset,
    )
    if not chunks:
        return 0

    collection.upsert(
        ids=[chunk.id for chunk in chunks],
        documents=[chunk.text for chunk in chunks],
        embeddings=embeddings,
        metadatas=[chunk.metadata for chunk in chunks],
    )
    return len(chunks)


def get_store_stats(
    persist_dir: str | Path | None = None,
    collection_name: str | None = None,
) -> dict[str, Any]:
    """Return summary statistics about the indexed ChromaDB collection."""
    settings = get_settings()
    resolved_dir = str(persist_dir or settings.chroma_persist_dir)
    resolved_name = collection_name or settings.chroma_collection_name
    collection = get_collection(
        persist_dir=resolved_dir,
        collection_name=resolved_name,
        reset=False,
    )
    total = collection.count()
    sources: dict[str, int] = {}
    categories: dict[str, int] = {}

    if total > 0:
        data = collection.get(include=["metadatas"])
        for meta in data.get("metadatas") or []:
            if not meta:
                continue
            src = str(meta.get("source", "unknown"))
            cat = str(meta.get("category", "unknown"))
            sources[src] = sources.get(src, 0) + 1
            categories[cat] = categories.get(cat, 0) + 1

    return {
        "collection_name": resolved_name,
        "persist_dir": resolved_dir,
        "embedding_model": settings.embedding_model,
        "total_chunks": total,
        "sources": dict(sorted(sources.items())),
        "categories": dict(sorted(categories.items())),
    }
