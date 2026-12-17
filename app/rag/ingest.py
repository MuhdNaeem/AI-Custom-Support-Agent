"""Knowledge base ingestion orchestrator (callable via API or `python -m app.rag.ingest`)."""

from dataclasses import dataclass
from pathlib import Path

from app.config import get_settings
from app.rag.chunker import load_and_chunk_directory
from app.rag.embeddings import embed_texts
from app.rag.vector_store import upsert_chunks


@dataclass
class IngestResult:
    """Summary of a completed knowledge base ingestion run."""

    documents_processed: int
    chunks_indexed: int
    collection_name: str
    embedding_model: str
    sources: list[str]
    categories: list[str]


def ingest_knowledge_base(
    knowledge_dir: str | Path | None = None,
    persist_dir: str | Path | None = None,
    collection_name: str | None = None,
    embedding_model: str | None = None,
    reset: bool = False,
) -> IngestResult:
    """Load policy Markdown files, chunk, embed locally, and persist to ChromaDB."""
    settings = get_settings()
    resolved_kb_dir = Path(knowledge_dir or settings.knowledge_base_dir)
    resolved_collection = collection_name or settings.chroma_collection_name
    resolved_model = embedding_model or settings.embedding_model

    files, chunks = load_and_chunk_directory(resolved_kb_dir)
    embeddings = embed_texts([c.text for c in chunks], model_name=resolved_model)
    indexed = upsert_chunks(
        chunks=chunks,
        embeddings=embeddings,
        persist_dir=persist_dir,
        collection_name=resolved_collection,
        reset=reset,
    )

    categories = sorted({str(c.metadata["category"]) for c in chunks})
    sources = sorted(f.name for f in files)
    return IngestResult(
        documents_processed=len(files),
        chunks_indexed=indexed,
        collection_name=resolved_collection,
        embedding_model=resolved_model,
        sources=sources,
        categories=categories,
    )


if __name__ == "__main__":
    result = ingest_knowledge_base(reset=True)
    print(
        f"Ingested {result.documents_processed} documents -> "
        f"{result.chunks_indexed} chunks into '{result.collection_name}' "
        f"using {result.embedding_model}."
    )
    print(f"Sources: {result.sources}")
    print(f"Categories: {result.categories}")
