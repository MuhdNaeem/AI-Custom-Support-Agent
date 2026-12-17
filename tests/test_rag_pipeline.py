"""Tests for the Phase 2 RAG pipeline: chunking, ChromaDB search, evaluation, and grounded chat."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient
from google.genai import types

from app.agent.classifier import heuristic_classify
from app.rag.chunker import chunk_markdown_file
from app.rag.evaluator import evaluate_retrieval
from app.rag.ingest import ingest_knowledge_base
from app.rag.retriever import search_knowledge_base
from app.rag.vector_store import get_store_stats


def _make_fake_response(
    *,
    text: str = "",
    function_calls: list[SimpleNamespace] | None = None,
) -> SimpleNamespace:
    fcs = function_calls or []
    parts = []
    for fc in fcs:
        parts.append(
            types.Part(
                function_call=types.FunctionCall(
                    id=fc.id,
                    name=fc.name,
                    args=fc.args,
                )
            )
        )
    if text:
        parts.append(types.Part.from_text(text=text))
    candidate = SimpleNamespace(content=types.Content(role="model", parts=parts))
    return SimpleNamespace(text=text, function_calls=fcs, candidates=[candidate])


def test_markdown_chunker_extracts_frontmatter_and_sections() -> None:
    policy_path = Path("data/policies/return_policy.md")
    chunks = chunk_markdown_file(policy_path)
    assert len(chunks) >= 4
    assert chunks[0].id == "return_policy::chunk-000"
    assert chunks[0].metadata["source"] == "return_policy.md"
    assert chunks[0].metadata["category"] == "returns"
    assert chunks[0].metadata["section"] == "Return Window"
    assert chunks[0].text.startswith("[Return Policy — Return Window]")


def test_ingest_search_and_metadata_filtering(tmp_path: Path) -> None:
    chroma_dir = tmp_path / "chroma"
    result = ingest_knowledge_base(
        knowledge_dir="data/policies",
        persist_dir=chroma_dir,
        collection_name="test_policies",
        reset=True,
    )
    assert result.documents_processed == 6
    assert result.chunks_indexed >= 20

    stats = get_store_stats(persist_dir=chroma_dir, collection_name="test_policies")
    assert stats["total_chunks"] == result.chunks_indexed
    assert "return_policy.md" in stats["sources"]
    assert "warranty" in stats["categories"]

    # Unfiltered hybrid search
    hits = search_knowledge_base(
        "What is the 15% restocking fee for missing accessories?",
        top_k=3,
        use_hybrid=True,
        persist_dir=chroma_dir,
        collection_name="test_policies",
    )
    assert hits
    assert hits[0].source == "return_policy.md"
    assert hits[0].section == "Item Condition Requirements"

    # Metadata filter by category
    warranty_hits = search_knowledge_base(
        "damaged monitor replacement",
        top_k=3,
        category="warranty",
        persist_dir=chroma_dir,
        collection_name="test_policies",
    )
    assert warranty_hits
    assert all(h.category == "warranty" for h in warranty_hits)

    # Metadata filter by exact source filename
    shipping_hits = search_knowledge_base(
        "express delivery cost",
        top_k=2,
        source="shipping_policy.md",
        persist_dir=chroma_dir,
        collection_name="test_policies",
    )
    assert shipping_hits
    assert all(h.source == "shipping_policy.md" for h in shipping_hits)


def test_retrieval_evaluation_meets_quality_bar(tmp_path: Path) -> None:
    chroma_dir = tmp_path / "chroma_eval"
    ingest_knowledge_base(
        knowledge_dir="data/policies",
        persist_dir=chroma_dir,
        collection_name="eval_policies",
        reset=True,
    )
    summary = evaluate_retrieval(
        top_k=3,
        use_hybrid=True,
        persist_dir=chroma_dir,
        collection_name="eval_policies",
    )
    assert summary.total_cases == 12
    assert summary.hit_rate_at_k >= 0.9
    assert summary.section_hit_rate_at_k >= 0.9
    assert summary.mrr >= 0.9


def test_knowledge_endpoints_stats_search_and_evaluate(client: TestClient) -> None:
    stats_resp = client.get("/api/knowledge/stats")
    assert stats_resp.status_code == 200
    assert stats_resp.json()["total_chunks"] >= 20

    search_resp = client.post(
        "/api/knowledge/search",
        json={
            "query": "How long do PayPal refunds take?",
            "top_k": 2,
            "category": "refunds",
            "use_hybrid": True,
        },
    )
    assert search_resp.status_code == 200
    body = search_resp.json()
    assert body["total_results"] >= 1
    assert body["filters"] == {"category": "refunds"}
    assert body["results"][0]["source"] == "refund_and_payment_policy.md"

    eval_resp = client.get("/api/knowledge/evaluate", params={"top_k": 3, "use_hybrid": True})
    assert eval_resp.status_code == 200
    ev = eval_resp.json()
    assert ev["total_cases"] == 12
    assert ev["hit_rate_at_k"] >= 0.9


def test_chat_rag_tool_returns_grounded_reply_and_citations(
    client: TestClient,
) -> None:
    fake_client = MagicMock()
    tool_request = _make_fake_response(
        function_calls=[
            SimpleNamespace(
                id="rag-1",
                name="search_company_policies",
                args={"query": "return window and restocking fee", "category": "returns"},
            )
        ]
    )
    grounded_answer = _make_fake_response(
        text=(
            "You can return most items within 30 calendar days of delivery "
            "[return_policy.md — Return Window]. Missing accessories may incur a "
            "15% restocking fee [return_policy.md — Item Condition Requirements]."
        )
    )
    fake_client.models.generate_content.side_effect = [tool_request, grounded_answer]

    with (
        patch("app.agent.nodes.classify_intent", side_effect=heuristic_classify),
        patch(
            "app.services.gemini_service._build_client",
            return_value=(fake_client, "gemini-4-hydrogen"),
        ),
    ):
        resp = client.post(
            "/api/chat",
            json={
                "message": "What is your return policy and restocking fee?",
                "customer_id": "CUST-101",
            },
        )
        assert resp.status_code == 200, resp.text
        data = resp.json()

        assert len(data["tool_calls"]) == 1
        assert data["tool_calls"][0]["name"] == "search_company_policies"
        assert data["tool_calls"][0]["result"]["found"] is True

        assert len(data["citations"]) >= 1
        assert any(c["source"] == "return_policy.md" for c in data["citations"])
        assert all(c["snippet"] and not c["snippet"].startswith("[") for c in data["citations"])
        assert "[return_policy.md — Return Window]" in data["reply"]
