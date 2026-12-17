"""Retrieval evaluation runner computing Hit@K, Section Hit@K, Recall@K, and MRR."""

from dataclasses import dataclass
import json
from pathlib import Path

from app.rag.retriever import search_knowledge_base

DEFAULT_EVAL_DATASET = Path("./data/eval/retrieval_eval.json")


@dataclass
class EvalCaseResult:
    id: str
    query: str
    category_filter: str | None
    expected_sources: list[str]
    expected_sections: list[str]
    retrieved_sources: list[str]
    retrieved_sections: list[str]
    top_score: float
    hit: bool
    section_hit: bool
    reciprocal_rank: float


@dataclass
class EvalSummary:
    total_cases: int
    top_k: int
    use_hybrid: bool
    hit_rate_at_k: float
    section_hit_rate_at_k: float
    recall_at_k: float
    mrr: float
    cases: list[EvalCaseResult]


def evaluate_retrieval(
    dataset_path: str | Path = DEFAULT_EVAL_DATASET,
    *,
    top_k: int = 3,
    use_hybrid: bool = True,
    persist_dir: str | Path | None = None,
    collection_name: str | None = None,
    embedding_model: str | None = None,
) -> EvalSummary:
    """Evaluate retrieval quality against a labeled JSON dataset."""
    path = Path(dataset_path)
    if not path.exists():
        raise FileNotFoundError(f"Evaluation dataset not found: {path}")

    raw_cases = json.loads(path.read_text(encoding="utf-8"))
    case_results: list[EvalCaseResult] = []
    recalls: list[float] = []

    for item in raw_cases:
        expected_sources: list[str] = item["expected_sources"]
        expected_sections: list[str] = item.get("expected_sections") or []
        category_filter: str | None = item.get("category_filter")

        retrieved = search_knowledge_base(
            item["query"],
            top_k=top_k,
            category=category_filter,
            use_hybrid=use_hybrid,
            persist_dir=persist_dir,
            collection_name=collection_name,
            embedding_model=embedding_model,
        )

        retrieved_sources = [chunk.source for chunk in retrieved]
        retrieved_sections = [chunk.section for chunk in retrieved]
        top_score = retrieved[0].score if retrieved else 0.0

        expected_source_set = set(expected_sources)
        retrieved_source_set = set(retrieved_sources)
        hit = bool(expected_source_set & retrieved_source_set)

        # Recall@K over expected sources
        recall = (
            len(expected_source_set & retrieved_source_set) / len(expected_source_set)
            if expected_source_set
            else 1.0
        )
        recalls.append(recall)

        # Reciprocal rank of the first retrieved chunk matching an expected source
        # (and expected section when specified).
        rr = 0.0
        section_hit = False
        expected_sec_lower = [s.lower() for s in expected_sections]
        for rank, chunk in enumerate(retrieved, start=1):
            source_ok = chunk.source in expected_source_set
            section_ok = (
                not expected_sec_lower
                or any(sec in chunk.section.lower() for sec in expected_sec_lower)
            )
            if source_ok and section_ok:
                section_hit = True
                if rr == 0.0:
                    rr = round(1.0 / rank, 4)
            elif source_ok and rr == 0.0 and not expected_sec_lower:
                rr = round(1.0 / rank, 4)

        # Fallback MRR on source match if section didn't match at rank
        if rr == 0.0 and hit:
            for rank, chunk in enumerate(retrieved, start=1):
                if chunk.source in expected_source_set:
                    rr = round(1.0 / rank, 4)
                    break

        case_results.append(
            EvalCaseResult(
                id=item["id"],
                query=item["query"],
                category_filter=category_filter,
                expected_sources=expected_sources,
                expected_sections=expected_sections,
                retrieved_sources=retrieved_sources,
                retrieved_sections=retrieved_sections,
                top_score=top_score,
                hit=hit,
                section_hit=section_hit,
                reciprocal_rank=rr,
            )
        )

    total = len(case_results)
    hit_rate = round(sum(1 for c in case_results if c.hit) / total, 4) if total else 0.0
    sec_hit_rate = (
        round(sum(1 for c in case_results if c.section_hit) / total, 4) if total else 0.0
    )
    avg_recall = round(sum(recalls) / total, 4) if total else 0.0
    mrr = round(sum(c.reciprocal_rank for c in case_results) / total, 4) if total else 0.0

    return EvalSummary(
        total_cases=total,
        top_k=top_k,
        use_hybrid=use_hybrid,
        hit_rate_at_k=hit_rate,
        section_hit_rate_at_k=sec_hit_rate,
        recall_at_k=avg_recall,
        mrr=mrr,
        cases=case_results,
    )


if __name__ == "__main__":
    for mode in (False, True):
        summary = evaluate_retrieval(top_k=3, use_hybrid=mode)
        label = "Hybrid (vector + keyword)" if mode else "Vector-only"
        print(
            f"[{label}] cases={summary.total_cases} | "
            f"Hit@3={summary.hit_rate_at_k:.2%} | "
            f"SectionHit@3={summary.section_hit_rate_at_k:.2%} | "
            f"Recall@3={summary.recall_at_k:.2%} | "
            f"MRR={summary.mrr:.4f}"
        )
