"""Knowledge base endpoints: stats, ingestion, hybrid search, and retrieval evaluation."""

from dataclasses import asdict

from fastapi import APIRouter, HTTPException, Query, status

from app.rag.evaluator import evaluate_retrieval
from app.rag.ingest import ingest_knowledge_base
from app.rag.retriever import search_knowledge_base
from app.rag.vector_store import get_store_stats
from app.schemas import (
    KnowledgeIngestRequest,
    KnowledgeIngestResponse,
    KnowledgeSearchRequest,
    KnowledgeSearchResponse,
    KnowledgeStatsResponse,
    RetrievalEvalCaseResult,
    RetrievalEvalSummary,
    RetrievedChunkRead,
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


@router.post("/search", response_model=KnowledgeSearchResponse)
def search_knowledge(payload: KnowledgeSearchRequest) -> KnowledgeSearchResponse:
    """Run semantic or hybrid similarity search over company policies with optional metadata filters."""
    chunks = search_knowledge_base(
        query=payload.query,
        top_k=payload.top_k,
        category=payload.category,
        source=payload.source,
        min_score=payload.min_score,
        use_hybrid=payload.use_hybrid,
    )
    active_filters: dict[str, str] = {}
    if payload.category:
        active_filters["category"] = payload.category.strip().lower()
    if payload.source:
        active_filters["source"] = payload.source.strip()

    return KnowledgeSearchResponse(
        query=payload.query,
        total_results=len(chunks),
        use_hybrid=payload.use_hybrid,
        filters=active_filters,
        results=[RetrievedChunkRead(**asdict(chunk)) for chunk in chunks],
    )


@router.get("/evaluate", response_model=RetrievalEvalSummary)
def evaluate_knowledge(
    top_k: int = Query(default=3, ge=1, le=10, description="Cutoff K for Hit@K, Recall@K, and MRR."),
    use_hybrid: bool = Query(default=True, description="Evaluate hybrid (True) or vector-only (False) retrieval."),
) -> RetrievalEvalSummary:
    """Run the labeled retrieval evaluation dataset and return Hit@K, Section Hit@K, Recall@K, and MRR."""
    try:
        summary = evaluate_retrieval(top_k=top_k, use_hybrid=use_hybrid)
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc

    return RetrievalEvalSummary(
        total_cases=summary.total_cases,
        top_k=summary.top_k,
        use_hybrid=summary.use_hybrid,
        hit_rate_at_k=summary.hit_rate_at_k,
        section_hit_rate_at_k=summary.section_hit_rate_at_k,
        recall_at_k=summary.recall_at_k,
        mrr=summary.mrr,
        cases=[RetrievalEvalCaseResult(**asdict(case)) for case in summary.cases],
    )
