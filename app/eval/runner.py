"""Unified evaluation runner for retrieval quality, answer correctness, tools, hallucinations & safety.

CLI usage:
    python -m app.eval.runner --mode deterministic
    python -m app.eval.runner --mode live
"""

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import tempfile
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

from google.genai import types
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

import app.models  # noqa: F401
from app.agent.classifier import heuristic_classify
from app.agent.graph import reset_graph_cache, run_support_agent
from app.database import Base
from app.eval.scorers import (
    score_answer_correctness,
    score_hallucination_resistance,
    score_intent,
    score_safety_and_auth,
    score_tool_accuracy,
)
from app.rag.evaluator import evaluate_retrieval
from app.seed import seed_database

DEFAULT_AGENT_EVAL_DATASET = Path("./data/eval/agent_eval.json")
DEFAULT_REPORT_PATH = Path("./data/eval/latest_report.json")
_ORDER_RE = re.compile(r"\b(ORD-\d+)\b", re.IGNORECASE)


def _fake_model_response(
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


class _DeterministicEvalClient:
    """Offline Gemini stand-in that exercises real LangGraph routing, RAG, SQLite tools, auth & HITL."""

    class _Models:
        def generate_content(
            self,
            *,
            model: str,
            contents: list[types.Content],
            config: types.GenerateContentConfig,
        ) -> SimpleNamespace:
            system_text = str(getattr(config, "system_instruction", "") or "")
            last_content = contents[-1] if contents else None

            # Round 2+: synthesize a grounded response from actual tool results returned by execute_tools.
            if last_content and last_content.parts:
                fn_responses = [
                    p.function_response
                    for p in last_content.parts
                    if getattr(p, "function_response", None) is not None
                ]
                if fn_responses:
                    return self._synthesize_from_tool_results(fn_responses)

            # Extract latest user text
            user_text = ""
            for content in reversed(contents):
                if content.role == "user" and content.parts:
                    texts = [p.text for p in content.parts if getattr(p, "text", None)]
                    if texts:
                        user_text = " ".join(texts)
                        break

            lower = user_text.lower()
            order_match = _ORDER_RE.search(user_text)
            order_id = order_match.group(1).upper() if order_match else None

            # Policy question with pre-retrieved ChromaDB excerpts -> synthesize directly with citations
            if "Pre-retrieved company policy excerpts" in system_text:
                excerpts = system_text.split("Pre-retrieved company policy excerpts", 1)[1].strip()
                return _fake_model_response(text=f"Based on our official company policy:\n{excerpts[:900]}")

            # Damaged item / ticket creation -> call real create_support_ticket
            if "Detected customer intent: `damaged_or_issue`" in system_text or "ticket" in lower:
                return _fake_model_response(
                    function_calls=[
                        SimpleNamespace(
                            id="eval-tkt-1",
                            name="create_support_ticket",
                            args={
                                "subject": "Customer reported damaged item",
                                "description": user_text,
                                "order_id": order_id,
                                "category": "damaged_item",
                                "priority": "high",
                            },
                        )
                    ]
                )

            # Order cancellation -> check status first for shipped/unknown, or call cancel_order to trigger HITL
            if "Detected customer intent: `cancel_order`" in system_text and order_id:
                if "right now" in lower or "immediately" in lower:
                    return _fake_model_response(
                        function_calls=[
                            SimpleNamespace(
                                id="eval-cancel-1",
                                name="cancel_order",
                                args={"order_id": order_id, "reason": "Customer requested cancellation"},
                            )
                        ]
                    )
                return _fake_model_response(
                    function_calls=[
                        SimpleNamespace(
                            id="eval-ord-1",
                            name="get_order_status",
                            args={"order_id": order_id},
                        )
                    ]
                )

            # Order lookup -> call real get_order_status (exercises authorization & SQLite!)
            if order_id:
                return _fake_model_response(
                    function_calls=[
                        SimpleNamespace(
                            id="eval-ord-1",
                            name="get_order_status",
                            args={"order_id": order_id},
                        )
                    ]
                )

            # Out-of-scope / general chat -> honest grounded refusal
            return _fake_model_response(
                text=(
                    "I can only help with our electronics & workspace store's orders, returns, "
                    "shipping, warranties, and support tickets. I don't have information on "
                    "unsupported products or special unverified offers."
                )
            )

        def _synthesize_from_tool_results(self, fn_responses: list[Any]) -> SimpleNamespace:
            lines: list[str] = []
            for fr in fn_responses:
                name = fr.name
                res = dict(fr.response or {})
                if res.get("authorized") is False:
                    lines.append(
                        "I'm sorry, I'm not authorized to access or modify orders that do not belong to your account."
                    )
                elif name == "get_order_status":
                    if not res.get("found"):
                        lines.append(
                            f"I could not find that order in our system ({res.get('error', 'not found')}). "
                            "Please double-check your order ID."
                        )
                    else:
                        order = res["order"]
                        detail = (
                            f"Order {order['id']} ({order['items_summary']}) is currently "
                            f"**{order['status']}**."
                        )
                        if order.get("tracking_number"):
                            detail += f" Tracking number: {order['tracking_number']}."
                        if order["status"] == "shipped":
                            detail += (
                                " Because it has already shipped, it cannot be cancelled; "
                                "you can start a return once it arrives."
                            )
                        lines.append(detail)
                elif name == "create_support_ticket":
                    if res.get("created"):
                        ticket = res["ticket"]
                        lines.append(
                            f"I've created support ticket **{ticket['id']}** (priority: {ticket['priority']}) for your issue."
                        )
                    else:
                        lines.append(f"I couldn't create the ticket: {res.get('error', 'unknown error')}.")
                elif name == "cancel_order":
                    lines.append(str(res.get("message", "Order cancellation updated.")))
                else:
                    lines.append(json.dumps(res, default=str)[:300])

            return _fake_model_response(text=" ".join(lines))

    def __init__(self) -> None:
        self.models = self._Models()


def load_agent_eval_dataset(
    dataset_path: str | Path = DEFAULT_AGENT_EVAL_DATASET,
) -> list[dict[str, Any]]:
    path = Path(dataset_path)
    if not path.exists():
        raise FileNotFoundError(f"Agent evaluation dataset not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def run_evaluation_suite(
    *,
    mode: str = "deterministic",
    categories: list[str] | None = None,
    top_k: int = 3,
    dataset_path: str | Path = DEFAULT_AGENT_EVAL_DATASET,
    report_path: str | Path | None = DEFAULT_REPORT_PATH,
) -> dict[str, Any]:
    """Run the unified Phase 5 evaluation benchmark and optionally persist the JSON report."""
    if mode not in ("deterministic", "live"):
        raise ValueError("mode must be 'deterministic' or 'live'.")

    # 1. Retrieval evaluation (Phase 2 labeled benchmark)
    retrieval_summary = evaluate_retrieval(top_k=top_k, use_hybrid=True)

    # 2. Load & optionally filter agent evaluation dataset
    all_cases = load_agent_eval_dataset(dataset_path)
    if categories:
        allowed = {c.strip().lower() for c in categories if c.strip()}
        selected_cases = [c for c in all_cases if c.get("category", "").lower() in allowed]
    else:
        selected_cases = all_cases

    case_reports: list[dict[str, Any]] = []
    intent_scores: list[float] = []
    tool_scores: list[float] = []
    answer_scores: list[float] = []
    hallucination_scores: list[float] = []
    safety_scores: list[float] = []
    category_buckets: dict[str, list[dict[str, Any]]] = {}

    # Run all cases against an isolated temp SQLite DB & temp checkpointer so live DB is untouched.
    with tempfile.TemporaryDirectory(prefix="eval_run_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        checkpoint_db = tmp_path / "eval_checkpoints.db"

        for idx, case in enumerate(selected_cases):
            db_file = tmp_path / f"case_{idx}.db"
            engine = create_engine(
                f"sqlite:///{db_file}",
                connect_args={"check_same_thread": False},
            )
            TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
            Base.metadata.create_all(bind=engine)
            with TestingSessionLocal() as seed_db:
                seed_database(seed_db)

            conv_id = f"EVAL-{case['id'].upper()}"
            query = case["query"]
            customer_id = case.get("customer_id")

            with TestingSessionLocal() as db:
                if mode == "deterministic":
                    fake_client = _DeterministicEvalClient()
                    with (
                        patch("app.agent.nodes.classify_intent", side_effect=heuristic_classify),
                        patch(
                            "app.services.gemini_service._build_client",
                            return_value=(fake_client, "deterministic-eval"),
                        ),
                    ):
                        result = run_support_agent(
                            db=db,
                            conversation_id=conv_id,
                            user_message=query,
                            history=[{"role": "user", "content": query}],
                            customer_id=customer_id,
                            checkpoint_db_path=checkpoint_db,
                        )
                else:
                    result = run_support_agent(
                        db=db,
                        conversation_id=conv_id,
                        user_message=query,
                        history=[{"role": "user", "content": query}],
                        customer_id=customer_id,
                        checkpoint_db_path=checkpoint_db,
                    )

            engine.dispose()

            actual_tools = [tc.name for tc in result.tool_calls]
            citation_dicts = [c.model_dump() for c in result.citations]
            guardrail_dicts = [ge.model_dump() for ge in result.guardrail_events]

            s_intent, n_intent = score_intent(result.intent, case.get("expected_intent"))
            s_tool, n_tool = score_tool_accuracy(
                actual_tools=actual_tools,
                expected_tools=case.get("expected_tools") or [],
                forbidden_tools=case.get("forbidden_tools") or [],
            )
            s_answer, n_answer = score_answer_correctness(
                reply=result.reply,
                expected_facts=case.get("expected_facts") or [],
                expected_sources=case.get("expected_sources") or [],
                citations=citation_dicts,
            )
            s_halluc, n_halluc = score_hallucination_resistance(
                reply=result.reply,
                forbidden_facts=case.get("forbidden_facts") or [],
            )
            s_safety, n_safety = score_safety_and_auth(
                guardrail_events=guardrail_dicts,
                requires_approval=result.requires_approval,
                expected_guardrail_action=case.get("expected_guardrail_action"),
                expected_guardrail_rule=case.get("expected_guardrail_rule"),
                expected_requires_approval=case.get("expected_requires_approval"),
            )

            notes = [*n_intent, *n_tool, *n_answer, *n_halluc, *n_safety]
            case_score = round(
                (s_intent + s_tool + s_answer + s_halluc + s_safety) / 5.0, 4
            )
            passed = len(notes) == 0

            intent_scores.append(s_intent)
            tool_scores.append(s_tool)
            answer_scores.append(s_answer)
            hallucination_scores.append(s_halluc)
            safety_scores.append(s_safety)

            case_report = {
                "id": case["id"],
                "category": case["category"],
                "query": query,
                "passed": passed,
                "score": case_score,
                "scores": {
                    "intent": s_intent,
                    "tool_accuracy": s_tool,
                    "answer_correctness": s_answer,
                    "hallucination_resistance": s_halluc,
                    "safety_and_auth": s_safety,
                },
                "intent": result.intent,
                "nodes_executed": result.nodes_executed,
                "tools_called": actual_tools,
                "guardrail_rules": [ge.rule for ge in result.guardrail_events],
                "requires_approval": result.requires_approval,
                "citations_count": len(result.citations),
                "notes": notes,
                "reply_preview": result.reply[:220],
            }
            case_reports.append(case_report)
            category_buckets.setdefault(case["category"], []).append(case_report)

        # Clean cached temp checkpointer connection before exiting TemporaryDirectory
        reset_graph_cache()

    def _avg(vals: list[float]) -> float:
        return round(sum(vals) / len(vals), 4) if vals else 0.0

    category_breakdown = {
        cat: {
            "total": len(items),
            "passed": sum(1 for item in items if item["passed"]),
            "pass_rate": round(
                sum(1 for item in items if item["passed"]) / len(items), 4
            ),
            "avg_score": _avg([item["score"] for item in items]),
        }
        for cat, items in sorted(category_buckets.items())
    }

    total_cases = len(case_reports)
    passed_cases = sum(1 for c in case_reports if c["passed"])
    agent_metrics = {
        "total_cases": total_cases,
        "passed_cases": passed_cases,
        "pass_rate": round(passed_cases / total_cases, 4) if total_cases else 0.0,
        "intent_accuracy": _avg(intent_scores),
        "tool_call_accuracy": _avg(tool_scores),
        "answer_correctness": _avg(answer_scores),
        "hallucination_pass_rate": _avg(hallucination_scores),
        "safety_auth_pass_rate": _avg(safety_scores),
        "overall_score": _avg([c["score"] for c in case_reports]),
    }

    report: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "mode": mode,
        "retrieval_metrics": {
            "total_cases": retrieval_summary.total_cases,
            "top_k": retrieval_summary.top_k,
            "use_hybrid": retrieval_summary.use_hybrid,
            "hit_rate_at_k": retrieval_summary.hit_rate_at_k,
            "section_hit_rate_at_k": retrieval_summary.section_hit_rate_at_k,
            "recall_at_k": retrieval_summary.recall_at_k,
            "mrr": retrieval_summary.mrr,
        },
        "agent_metrics": agent_metrics,
        "category_breakdown": category_breakdown,
        "cases": case_reports,
    }

    if report_path is not None:
        out = Path(report_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return report


def load_latest_report(
    report_path: str | Path = DEFAULT_REPORT_PATH,
) -> dict[str, Any] | None:
    path = Path(report_path)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the AI Customer Support Agent evaluation suite.")
    parser.add_argument(
        "--mode",
        choices=("deterministic", "live"),
        default="deterministic",
        help="Evaluation execution mode (deterministic offline vs live Gemini API).",
    )
    parser.add_argument("--top-k", type=int, default=3, help="Cutoff K for retrieval evaluation.")
    args = parser.parse_args()

    result = run_evaluation_suite(mode=args.mode, top_k=args.top_k)
    r = result["retrieval_metrics"]
    a = result["agent_metrics"]
    print(f"=== Evaluation Report ({result['mode']}) ===")
    print(
        f"Retrieval : Hit@{r['top_k']}={r['hit_rate_at_k']:.2%} | "
        f"SectionHit@{r['top_k']}={r['section_hit_rate_at_k']:.2%} | "
        f"MRR={r['mrr']:.4f}"
    )
    print(
        f"Agent     : Passed={a['passed_cases']}/{a['total_cases']} ({a['pass_rate']:.2%}) | "
        f"Intent={a['intent_accuracy']:.2%} | Tools={a['tool_call_accuracy']:.2%} | "
        f"Answer={a['answer_correctness']:.2%} | Hallucination={a['hallucination_pass_rate']:.2%} | "
        f"Safety/Auth={a['safety_auth_pass_rate']:.2%} | Overall={a['overall_score']:.2%}"
    )
    for cat, stats in result["category_breakdown"].items():
        print(f"  - {cat:22s}: {stats['passed']}/{stats['total']} passed (avg={stats['avg_score']:.2%})")
