"""Knowledge base management endpoints (ingestion & vector store stats)."""

from fastapi import APIRouter, HTTPException, status

from app.rag.ingest import ingest_knowledge_base
from app.rag.vector_store import get_store_stats
from app.schemas import (
    KnowledgeIngestRequest,
    KnowledgeIngestResponse,
    KnowledgeStatsResponse,
)

router = APIRouter(prefix="/api/knowledge", tags=["Knowledge Base"])


@router.get("/stats", response_model=KnowledgeStatsResponse)
def knowledge_stats() -> KnowledgeStatsResponse:
    """Inspect indexed documents, categories, and chunk counts in ChromaDB."""
    stats = get_store_stats()
    return KnowledgeStatsResponse(**stats)


@router.post("/ingest", response_model=KnowledgeIngestResponse)
def ingest_knowledge(
    payload: KnowledgeIngestRequest | None = None,
) -> KnowledgeIngestResponse:
    """Chunk, embed, and index company policy documents into ChromaDB."""
    reset = payload.reset if payload else False
    try:
        result = ingest_knowledge_base(reset=reset)
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc

    return KnowledgeIngestResponse(
        documents_processed=result.documents_processed,
        chunks_indexed=result.chunks_indexed,
        collection_name=result.collection_name,
        embedding_model=result.embedding_model,
        sources=result.sources,
        categories=result.categories,
    )
