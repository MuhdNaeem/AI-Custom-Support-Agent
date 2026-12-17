"""Similarity search, metadata filtering, and hybrid retrieval over ChromaDB."""

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any

from app.config import get_settings
from app.rag.embeddings import embed_query
from app.rag.vector_store import get_collection

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
    "for", "from", "how", "i", "if", "in", "is", "it", "me", "my", "of",
    "on", "or", "our", "the", "their", "this", "to", "what", "when", "where",
    "which", "who", "will", "with", "you", "your",
}


@dataclass
class RetrievedChunk:
    """A retrieved policy chunk with semantic, lexical, and combined scores."""

    id: str
    text: str
    source: str
    title: str
    category: str
    section: str
    chunk_index: int
    semantic_score: float
    keyword_score: float
    score: float


def _tokenize(text: str) -> set[str]:
    tokens = {tok for tok in _TOKEN_RE.findall(text.lower()) if len(tok) > 1}
    filtered = tokens - _STOPWORDS
    return filtered or tokens


def _compute_keyword_score(query: str, document_text: str, section: str) -> float:
    """Compute a normalized [0, 1] lexical overlap score between query and chunk."""
    query_tokens = _tokenize(query)
    if not query_tokens:
        return 0.0

    doc_tokens = _tokenize(document_text)
    section_tokens = _tokenize(section)

    body_matches = len(query_tokens & doc_tokens)
    section_matches = len(query_tokens & section_tokens)

    base_overlap = body_matches / len(query_tokens)
    section_bonus = 0.15 * (section_matches / len(query_tokens))
    return min(1.0, round(base_overlap + section_bonus, 4))


def _build_where_filter(
    category: str | None = None,
    source: str | None = None,
) -> dict[str, Any] | None:
    """Build a ChromaDB `where` metadata filter dictionary."""
    clauses: list[dict[str, str]] = []
    if category and category.strip():
        clauses.append({"category": category.strip().lower()})
    if source and source.strip():
        clauses.append({"source": source.strip()})

    if not clauses:
        return None
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}


def search_knowledge_base(
    query: str,
    *,
    top_k: int | None = None,
    category: str | None = None,
    source: str | None = None,
    min_score: float = 0.0,
    use_hybrid: bool = True,
    semantic_weight: float = 0.75,
    persist_dir: str | Path | None = None,
    collection_name: str | None = None,
    embedding_model: str | None = None,
) -> list[RetrievedChunk]:
    """Search ChromaDB with optional metadata filtering and hybrid re-ranking."""
    cleaned_query = query.strip()
    if not cleaned_query:
        return []

    settings = get_settings()
    k = top_k if top_k is not None else settings.rag_top_k
    if k <= 0:
        return []

    collection = get_collection(
        persist_dir=persist_dir,
        collection_name=collection_name,
        reset=False,
    )
    total_count = collection.count()
    if total_count == 0:
        return []

    where = _build_where_filter(category=category, source=source)

    # Determine available matching docs so ChromaDB never receives n_results > matching_count.
    if where is not None:
        matched = collection.get(where=where, include=[])
        available_count = len(matched.get("ids") or [])
    else:
        available_count = total_count

    if available_count == 0:
        return []

    candidate_k = min(max(k * 3, 10) if use_hybrid else k, available_count)
    query_vector = embed_query(cleaned_query, model_name=embedding_model)

    raw = collection.query(
        query_embeddings=[query_vector],
        n_results=candidate_k,
        where=where,
        include=["documents", "metadatas", "distances"],
    )

    ids = (raw.get("ids") or [[]])[0]
    documents = (raw.get("documents") or [[]])[0]
    metadatas = (raw.get("metadatas") or [[]])[0]
    distances = (raw.get("distances") or [[]])[0]

    keyword_weight = 1.0 - semantic_weight
    results: list[RetrievedChunk] = []

    for chunk_id, doc_text, meta, dist in zip(ids, documents, metadatas, distances):
        meta = meta or {}
        # Chroma cosine distance is in [0, 2]; similarity = 1 - distance clamped to [0, 1].
        semantic_score = max(0.0, min(1.0, round(1.0 - float(dist), 4)))
        section = str(meta.get("section", ""))
        keyword_score = _compute_keyword_score(cleaned_query, doc_text, section)
        combined_score = (
            round(semantic_weight * semantic_score + keyword_weight * keyword_score, 4)
            if use_hybrid
            else semantic_score
        )

        if combined_score < min_score:
            continue

        results.append(
            RetrievedChunk(
                id=str(chunk_id),
                text=str(doc_text),
                source=str(meta.get("source", "unknown")),
                title=str(meta.get("title", "")),
                category=str(meta.get("category", "unknown")),
                section=section,
                chunk_index=int(meta.get("chunk_index", 0)),
                semantic_score=semantic_score,
                keyword_score=keyword_score,
                score=combined_score,
            )
        )

    results.sort(key=lambda item: item.score, reverse=True)
    return results[:k]
