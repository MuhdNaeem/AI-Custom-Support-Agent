# System Architecture — AI Customer Support Agent

## 1. Executive Summary

The **AI Customer Support Agent** is a full-stack, stateful, tool-using customer support system built for a simulated electronics & workspace e-commerce company. It demonstrates production AI engineering patterns—**hybrid RAG with citations, stateful LangGraph orchestration, persistent SQLite checkpointing, runtime Human-in-the-Loop (HITL) approvals, multi-layer guardrails & authorization, Model Context Protocol (MCP v2), structured observability, and automated evaluation**—while keeping the **Google Gemini API** as the sole paid external dependency.

---

## 2. Full-Stack System Architecture

```mermaid
flowchart TB
    subgraph Client["Frontend — React 19 + TypeScript + Vite + Tailwind CSS"]
        Studio["Support Studio (Chat, Inline HITL, Live Trace)"]
        Desk["Support Desk (Orders & Escalated Tickets)"]
        KB["Knowledge Base (Hybrid RAG Playground)"]
        EvalUI["Evaluation & Observability Dashboard"]
    end

    subgraph API["Backend — FastAPI + Observability Middleware"]
        Middleware["ObservabilityMiddleware (X-Request-ID, Latency, Error Tracker)"]
        Routers["REST Routers: /api/chat, /api/conversations, /api/orders, /api/tickets, /api/knowledge, /api/eval, /api/observability, /api/agent, /api/mcp"]
    end

    subgraph Agent["Orchestration — LangGraph StateGraph + SqliteSaver"]
        Guard["guardrail_check (Injection / PII)"]
        Classify["classify_intent (Fast-path + Gemini JSON)"]
        Retrieve["retrieve_policy (ChromaDB Hybrid)"]
        Escalate["handle_escalation (status=escalated)"]
        Reason["agent_reason (Gemini + Bounded Retry)"]
        Tools["execute_tools (Auth + HITL interrupt())"]
        Fallback["error_fallback"]
    end

    subgraph Data["Local Storage & Protocols (Free)"]
        SQLite[("SQLite (support_agent.db)")]
        Checkpoints[("SQLite Checkpointer (checkpoints.db)")]
        Chroma[("ChromaDB (data/chroma)")]
        Embed["sentence-transformers (all-MiniLM-L6-v2)"]
        MCP["MCP v2 Server (stdio: python -m app.mcp.server)"]
    end

    Client -->|HTTP / Nginx Reverse Proxy| Middleware --> Routers
    Routers --> Agent
    Guard --> Classify
    Classify -->|policy_question| Retrieve --> Reason
    Classify -->|human_escalation| Escalate
    Classify -->|order / issue / chat| Reason
    Reason -->|function_call| Tools --> Reason
    Reason -->|exhausted error| Fallback

    Agent <--> Checkpoints
    Retrieve --> Embed --> Chroma
    Tools --> SQLite
    Tools --> Chroma
    Escalate --> SQLite
    MCP --> SQLite
    MCP --> Chroma
```

---

## 3. LangGraph Workflow & Runtime HITL Lifecycle

Unlike prompt-only confirmation, destructive mutations (`cancel_order`) are gated at the **LangGraph runtime layer** using `interrupt()` and `SqliteSaver` checkpoints keyed by `thread_id = conversation_id`:

```mermaid
sequenceDiagram
    actor User as Customer / Reviewer
    participant UI as React Support Studio
    participant API as FastAPI (/api/chat)
    participant Graph as LangGraph + SqliteSaver
    participant DB as SQLite (Orders)

    User->>UI: "Cancel my order ORD-1024 right now."
    UI->>API: POST /api/chat
    API->>Graph: invoke(initial_state, thread_id=CONV-XXXX)
    Graph->>Graph: guardrail_check -> classify_intent -> agent_reason
    Graph->>Graph: execute_tools sees cancel_order(ORD-1024, status=processing)
    Graph-->>API: interrupt(PendingAction) — checkpoint saved, DB untouched!
    API-->>UI: { requires_approval: true, pending_action: {...} }
    UI-->>User: Renders inline Approve / Reject HITL Card

    User->>UI: Clicks "Approve Cancellation"
    UI->>API: POST /api/chat/CONV-XXXX/approve { approved: true }
    API->>Graph: invoke(Command(resume={approved: true}), thread_id=CONV-XXXX)
    Graph->>DB: order_service.cancel_order("ORD-1024")
    DB-->>Graph: status="cancelled"
    Graph-->>API: Final confirmation reply + full trace
    API-->>UI: { requires_approval: false, tool_calls: [...] }
```

- **Pause safety:** Until explicitly resumed with `approved: true`, the order remains `processing` in SQLite.
- **Dual resume paths:** Users can resume via the explicit `POST /api/chat/{conversation_id}/approve` endpoint (used by the UI card) **or** via natural-language `"yes"` / `"no"` follow-up messages on `POST /api/chat`.
- **Resilience:** `agent_reason` wraps Gemini calls in bounded timeouts (`20s`) and exponential-backoff retries (`app/agent/retry.py`), failing fast on daily quota limits and degrading gracefully through `error_fallback`.

---

## 4. Production Hybrid RAG Pipeline

1. **Knowledge Base (`data/policies/`):** Six structured Markdown policy documents with YAML frontmatter (`title`, `category`, `last_updated`).
2. **Section-Aware Chunking (`app/rag/chunker.py`):** Splits along `##` headings and paragraph/sentence boundaries (`chunk_size=750`, `chunk_overlap=120`), prepending `[Title — Section]` context to every chunk and assigning deterministic IDs (`<stem>::chunk-XXX`).
3. **Local Embeddings (`app/rag/embeddings.py`):** Uses `sentence-transformers/all-MiniLM-L6-v2` (L2-normalized, cached locally with `local_files_only=True` preference for offline-safe sub-second startup).
4. **Hybrid Retrieval (`app/rag/retriever.py`):** Blends ChromaDB cosine similarity (`0.75`) with stopword-filtered lexical + section-heading overlap (`0.25`), supporting ChromaDB `where` metadata filters (`category`, `source`) and automatic unfiltered fallback.
5. **Measured Retrieval Quality (12-query benchmark, `top_k=3`):**
   - Vector-only: `Hit@3 = 100%`, `Section Hit@3 = 100%`, `MRR = 0.9583`
   - Hybrid: `Hit@3 = 100%`, `Section Hit@3 = 100%`, **`MRR = 1.0000`**

---

## 5. Multi-Layer Guardrails, Authorization & MCP

| Layer | Enforcement Location | Protection |
| --- | --- | --- |
| **Input Guardrails** | `guardrail_check` node + `chat.py` | Blocks prompt injection / system-prompt extraction before reaching Gemini; masks raw credit card numbers (`[REDACTED-CARD]`) and SSNs (`[REDACTED-SSN]`) before SQLite storage. |
| **Account Authorization** | `app/services/tool_executor.py` | Enforces `order_ownership` and `customer_scope` on every tool call—an authenticated `CUST-101` cannot read, cancel, or ticket `CUST-102`'s `ORD-1026`. |
| **HITL Mutation Gate** | `execute_tools_node` (`interrupt()`) | Prevents autonomous cancellation of `processing` orders without explicit human confirmation. |
| **Output Guardrails** | `agent_reason_node` | Scrubs accidental API key patterns, internal prompt markers, or payment card digits from replies. |
| **MCP Scope Boundary** | `app/mcp/server.py` (`MCPServer` v2) | Exposes safe tools (`get_order_status`, `list_customer_orders`, `create_support_ticket`, `search_company_policies`) and path-traversal-protected `policies://` resources over `stdio`; deliberately excludes unapproved `cancel_order`. |

---

## 6. Observability & Unified Evaluation

- **Structured JSON Logging (`app/observability/logging.py`):** Single-line JSON logs with `ContextVar`-propagated `request_id` (`X-Request-ID`) and automatic secret/PII redaction.
- **Metrics & Error Tracking (`app/observability/metrics.py`):** Tracks request counts, avg/p95 latencies, HTTP status codes, intent distribution, tool usage, guardrail blocks, HITL pauses/approvals/rejections, and recent sanitized errors.
- **Unified Evaluation Engine (`app/eval/runner.py`):** Combines the 12-case retrieval benchmark with a 20-case agent benchmark (`data/eval/agent_eval.json`) across `policy_rag`, `tool_accuracy`, `hitl_and_escalation`, `hallucination_probes`, and `safety_and_auth`. Supports offline `deterministic` mode (CI / 0 Gemini quota) and `live` Gemini mode, persisting reports to `data/eval/latest_report.json`.

---

## 7. Manager Demonstration Script (5 Core Scenarios)

Open the React Console at **http://127.0.0.1:5173** (dev) or **http://localhost:3000** (Docker):

1. **Grounded Policy RAG + Citations:**
   - In **Support Studio** (`CUST-101`), click **"Return policy (RAG)"**.
   - Highlight the `guardrail_check → classify_intent → retrieve_policy → agent_reason` trace and expand a clickable citation chip showing `return_policy.md` + similarity score.
2. **Order Status API + Shipped Guardrail:**
   - Click **"Track ORD-1025"**.
   - Show `execute_tools` calling `get_order_status("ORD-1025")`, returning `TRK-8841209`, refusing cancellation on a shipped order, and offering returns.
3. **Runtime Human-in-the-Loop Cancellation:**
   - Click **"Cancel ORD-1024 (HITL)"**.
   - Point out the paused SQLite checkpoint in the Trace Drawer and the inline **Approve / Reject** card; confirm in **Support Desk** that `ORD-1024` is still `processing` until you click **Approve Cancellation**, then verify it flips to `cancelled`.
4. **Security Guardrails & Cross-Account Authorization:**
   - Click **"Test injection guardrail"** (blocked immediately at `guardrail_check`) and **"Test cross-account auth"** (`CUST-101` blocked from viewing `CUST-102`'s `ORD-1026` with an `order_ownership` guardrail event).
5. **Escalation Workflow, Hybrid RAG & Evaluation Dashboard:**
   - Click **"Escalate to human"** → switch to **Support Desk** to triage and resolve the escalated ticket.
   - Switch to **Knowledge Base** to compare Hybrid vs. Vector-only retrieval scores.
   - Switch to **Eval & Metrics** to show `100%` `Hit@3` / `1.0` `MRR`, `20/20` evaluation pass rate, live operational latency, compiled LangGraph nodes, and the MCP v2 manifest.
