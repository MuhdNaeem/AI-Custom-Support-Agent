---
title: AISupportAgent
sdk: gradio
app_file: space_app.py
---

# AI Customer Support Agent

A production-style, stateful, tool-using AI customer support backend for a simulated e-commerce store — built with **FastAPI**, **LangGraph**, **Google Gemini API** (structured outputs & native function calling), **SQLite (SQLAlchemy 2.0)**, **ChromaDB**, and local **Sentence Transformers** embeddings.

The **Gemini API** is the only paid dependency; embeddings, vector search, persistence, mock business APIs, and evaluation all run locally for free.

---

## Roadmap Progress

- [x] **Phase 1 — Backend & Basic Customer Support**
  - FastAPI application, typed `pydantic-settings` config, and SQLite database with seeded e-commerce data
  - Mock e-commerce REST APIs (order lookup, status-gated cancellation, and support ticket creation)
  - Persistent multi-turn conversation history (`conversations` & `messages` tables)
  - Google Gemini API integration (`google-genai`, `gemini-4-hydrogen`) with native function calling and structured `tool_calls` reporting
- [x] **Phase 2 — Production-Style RAG**
  - Six structured Markdown company policy documents (`data/policies/`)
  - Section-aware Markdown chunker with overlap, contextual headings, and rich metadata
  - Local `all-MiniLM-L6-v2` embeddings with local-cache-first loading and persistent ChromaDB storage
  - Semantic similarity search, `category`/`source` metadata filtering, and hybrid retrieval (vector + lexical overlap)
  - 12-question labeled retrieval evaluation suite (`Hit@K`, `Section Hit@K`, `Recall@K`, `MRR`)
  - Grounded `search_company_policies` Gemini tool returning inline citations (`[source — Section]`) and structured `citations` in `POST /api/chat`
- [x] **Phase 3 — LangGraph Agent**
  - Typed `AgentState` schema and structured Pydantic intent classification (`policy_question`, `order_status`, `cancel_order`, `damaged_or_issue`, `human_escalation`, `general_chat`) with entity extraction and heuristic fallback
  - Compiled LangGraph `StateGraph` with 6 nodes (`classify_intent`, `retrieve_policy`, `handle_escalation`, `agent_reason`, `execute_tools`, `error_fallback`) and conditional routing edges
  - Exponential backoff retry wrapper for transient Gemini API errors (`429`/`500`/`502`/`503`/`504`/timeouts), per-tool error isolation, and graceful `error_fallback` degradation
  - Full execution traces (`intent`, `nodes_executed`, `retry_count`, `tool_calls`, `citations`) exposed on `POST /api/chat`, plus diagnostic `POST /api/agent/classify` and `GET /api/agent/graph` endpoints
- [x] **Phase 4 — Advanced Agent Capabilities**
  - Input/output guardrails (prompt-injection blocking, payment card & SSN PII redaction, secret/prompt-leak scrubbing) and runtime cross-customer order-ownership authorization at the tool layer
  - Upgraded escalation workflow (`status="escalated"`, conversation context summaries, `GET /api/tickets/escalated`, `PATCH /api/tickets/{ticket_id}`)
  - Rolling-window conversation memory (`MEMORY_WINDOW_TURNS`) with condensed summaries and entity recall (`ORD-XXXX` / `TKT-XXXX`)
  - Persistent LangGraph SQLite checkpointing (`SqliteSaver`, `CHECKPOINT_DB_PATH`) and `GET /api/conversations/{conversation_id}/state`
  - True runtime Human-in-the-Loop (HITL) `interrupt()` gate before `cancel_order`, resumable via `POST /api/chat/{conversation_id}/approve` or natural-language `"yes"`/`"no"` on `POST /api/chat`
  - Model Context Protocol (`MCPServer` v2) server (`python -m app.mcp.server`) exposing read/ticket/RAG tools and policy resources plus `GET /api/mcp/manifest`
- [x] **Phase 5 — Evaluation & Production Readiness**
  - Structured JSON logging (`JsonFormatter`), `X-Request-ID` & `X-Process-Time-Ms` middleware, operational metrics (`GET /api/observability/metrics`), and sanitized error tracking (`GET /api/observability/errors`)
  - 20-scenario agent evaluation dataset (`data/eval/agent_eval.json`) spanning policy RAG, tool accuracy, HITL/escalation, hallucination probes, and adversarial security/authorization tests
  - Unified evaluation runner (`app/eval/runner.py`, `app/eval/scorers.py`) supporting offline `deterministic` and `live` Gemini modes plus persisted reports (`data/eval/latest_report.json`)
  - Evaluation API endpoints (`GET /api/eval/dataset`, `POST /api/eval/run`, `GET /api/eval/latest`) and automated Pytest coverage (38 tests)
- [x] **Phase 6 — Dashboard & Presentation**
  - Modern **React 19 + TypeScript + Vite + Tailwind CSS v4** web console (`frontend/`) with **Light / Dark mode** toggle and 4 live views:
    - **Support Studio:** Multi-turn chat, customer switcher, saved conversations, clickable RAG citation cards, inline **HITL Approve / Reject card**, and live **LangGraph Execution Trace** drawer
    - **Support Desk:** Highlighted escalated ticket queue, inline ticket status/priority editing, Create Ticket modal, and filterable orders table
    - **Knowledge Base:** ChromaDB stats, 1-click re-ingestion, and interactive Hybrid vs. Vector-only RAG search playground
    - **Eval & Metrics:** Phase 5 evaluation KPIs, category pass-rate bars, expandable 20-case inspector, live operational telemetry, and LangGraph / MCP v2 manifest viewer
  - Full-stack Dockerization (`Dockerfile.backend`, `frontend/Dockerfile`, `frontend/nginx.conf`, `docker-compose.yml`)
  - Complete system architecture & 5-scenario manager demo script in [docs/ARCHITECTURE.md](file:///Users/macbook/Desktop/AI%20Custom%20Support%20Agent/docs/ARCHITECTURE.md)

---

## Architecture

```mermaid
flowchart LR
    Client["Client / Swagger UI"] --> API["FastAPI Backend"]
    API --> ChatRouter["/api/chat & /api/conversations"]
    API --> AgentRouter["/api/agent/{classify,graph}"]
    API --> KnowledgeRouter["/api/knowledge/*"]
    API --> BizRouter["/api/orders & /api/tickets"]

    ChatRouter --> ConvSvc["Conversation Service"]
    ConvSvc --> SQLite[("SQLite DB")]

    ChatRouter --> Classify["LangGraph: classify_intent"]
    Classify -->|policy_question| Retrieve["retrieve_policy"]
    Classify -->|human_escalation| Escalate["handle_escalation"]
    Classify -->|order / issue / chat| Reason["agent_reason (Gemini + Retry)"]
    Retrieve --> Reason
    Reason -->|tool call| Tools["execute_tools"]
    Tools --> Reason
    Reason -->|exhausted error| Fallback["error_fallback"]

    Retrieve --> Chroma[("ChromaDB (data/chroma)")]
    Tools --> Chroma
    Tools --> SQLite
    Escalate --> SQLite
    KnowledgeRouter --> Chroma
    BizRouter --> SQLite
```

---

## Tech Stack (Implemented So Far)

| Component | Technology | Notes |
| --- | --- | --- |
| Backend Framework | FastAPI + Uvicorn | REST APIs, auto-generated OpenAPI/Swagger UI |
| Agent Orchestration | LangGraph + `SqliteSaver` | Stateful `StateGraph`, persistent checkpointing, runtime HITL `interrupt()`, retries, guardrails |
| Tool Protocol | Model Context Protocol (`mcp` v2) | Standalone `stdio` MCP server exposing safe business/RAG tools & policy resources |
| LLM & Tool Calling | Google Gemini API (`google-genai`) | `gemini-4-hydrogen` with structured JSON output, native function calling & `ThinkingLevel.LOW` |
| Vector Database | ChromaDB | Persistent local cosine-similarity collection (`./data/chroma`) |
| Embeddings | `sentence-transformers` (`all-MiniLM-L6-v2`) | Free, local, L2-normalized, cache-first loading |
| Relational Database | SQLite + SQLAlchemy 2.0 | Customers, orders, support tickets, conversations, and messages |
| Validation & Config | Pydantic v2 + `pydantic-settings` | Typed `.env` loading and request/response schemas |
| Frontend Console | React 19 + TypeScript + Vite + Tailwind CSS v4 | 4-view SaaS dashboard with Light/Dark mode, inline HITL, and live trace drawer |
| Deployment | Docker + Docker Compose + Nginx | Single-command full-stack container deployment with persistent volumes |
| Testing | Pytest + FastAPI `TestClient` | Isolated temp SQLite, checkpointer & ChromaDB fixtures (38 tests) |

---

## What's Implemented

### Phase 1 — Backend, Mock E-Commerce APIs & Tool-Using Chat
- **Simulated E-Commerce Store (`app/models.py`, `app/seed.py`):** Automatically initializes SQLite tables and idempotently seeds customers, orders across `processing`, `shipped`, `delivered`, and `cancelled` states, and an initial support ticket.
- **Business Rules (`app/services/order_service.py`, `app/services/ticket_service.py`):**
  - Order ID normalization (`#ord-1024` → `ORD-1024`).
  - Only `processing` orders are eligible for cancellation; attempting to cancel `shipped` or `delivered` orders is rejected (`409 Conflict` on REST) and directs the customer to the return process.
  - Sequential ticket IDs (`TKT-XXXX`) with automatic `customer_id` linking from `order_id`.
- **Conversation Persistence (`app/services/conversation_service.py`):** Multi-turn history stored in SQLite (`CONV-XXXXXXXX`), automatically titled from the opening message and replayed to Gemini on follow-up turns.
- **Native Gemini Function Calling (`app/services/gemini_service.py`, `app/services/tool_executor.py`):** Multi-round manual tool loop (`MAX_TOOL_ROUNDS = 5`) preserving model candidate content/thought signatures and returning every executed tool call in `ChatResponse.tool_calls`:
  - `get_order_status`
  - `list_customer_orders`
  - `cancel_order` *(system prompt requires status check + customer confirmation first)*
  - `create_support_ticket`
  - `search_company_policies` *(added in Phase 2)*

### Phase 2 — Production-Style RAG & Citations
- **Company Policy Knowledge Base (`data/policies/`):** Six Markdown policy documents with YAML frontmatter (`title`, `category`, `last_updated`):
  - `return_policy.md` (`returns`)
  - `shipping_policy.md` (`shipping`)
  - `cancellation_policy.md` (`cancellation`)
  - `warranty_and_damaged_items.md` (`warranty`)
  - `refund_and_payment_policy.md` (`refunds`)
  - `faq_and_escalation.md` (`faq`)
- **Chunking & Ingestion (`app/rag/chunker.py`, `app/rag/embeddings.py`, `app/rag/vector_store.py`, `app/rag/ingest.py`):**
  - Splits documents by `##` section headers and paragraph/sentence boundaries with overlap (`chunk_size=750`, `chunk_overlap=120`).
  - Prepends `[Title — Section]` context to every chunk and stores deterministic IDs (`<stem>::chunk-XXX`) with metadata (`source`, `title`, `category`, `section`, `chunk_index`, `last_updated`).
  - Idempotent ChromaDB upserts via CLI (`python -m app.rag.ingest`) or `POST /api/knowledge/ingest`.
- **Hybrid Retrieval & Metadata Filtering (`app/rag/retriever.py`):**
  - Combines cosine similarity (`0.75` weight) with stopword-filtered lexical/section keyword overlap (`0.25` weight), configurable `min_score`, and ChromaDB `where` filtering on `category` and/or `source`.
  - Automatic unfiltered fallback in `search_company_policies` if an LLM-chosen category filter yields zero matches.
- **Grounded Answers with Citations (`app/services/gemini_service.py`, `app/schemas.py`):**
  - Policy questions trigger `search_company_policies` and return both inline citations (e.g., `[return_policy.md — Return Window]`) and a deduplicated structured `citations` array (`source`, `title`, `section`, `category`, `score`, `snippet`).
- **Retrieval Evaluation (`data/eval/retrieval_eval.json`, `app/rag/evaluator.py`):**
  - 12 labeled test queries covering all 6 policy documents (unfiltered and category-filtered).
  - Measured results on the current knowledge base (`top_k=3`):

| Retrieval Mode | Hit@3 | Section Hit@3 | Recall@3 | MRR |
| --- | --- | --- | --- | --- |
| Vector-only (`use_hybrid=false`) | 100.00% | 100.00% | 100.00% | 0.9583 |
| Hybrid (`use_hybrid=true`) | 100.00% | 100.00% | 100.00% | **1.0000** |

---

## Project Structure

```text
.
├── app/
│   ├── main.py                      # FastAPI entrypoint, lifespan DB init/seeding, CORS, routers
│   ├── config.py                    # Typed pydantic-settings configuration
│   ├── database.py                  # SQLAlchemy engine, SessionLocal, get_db, init_db
│   ├── models.py                    # Customer, Order, Ticket, Conversation, Message ORM models
│   ├── schemas.py                   # Pydantic request/response schemas (incl. ToolCallRecord & Citation)
│   ├── seed.py                      # Idempotent sample e-commerce data seeder
│   ├── agent/
│   │   ├── state.py                 # Typed, checkpoint-serializable AgentState schema
│   │   ├── guardrails.py            # Input injection/PII checks, order authorization & output scrubbing
│   │   ├── memory.py                # Rolling-window memory, summary condensation & approval parser
│   │   ├── classifier.py            # Gemini structured JSON intent classifier + heuristic fallback
│   │   ├── retry.py                 # Exponential backoff retry wrapper for transient LLM errors
│   │   ├── nodes.py                 # 7 LangGraph nodes, HITL interrupt() gate & conditional routers
│   │   └── graph.py                 # SqliteSaver-backed StateGraph, run/resume & thread inspection
│   ├── eval/
│   │   ├── scorers.py               # Intent, tool, answer, hallucination & safety/auth scorers
│   │   └── runner.py                # Unified deterministic/live evaluation runner & CLI
│   ├── mcp/
│   │   └── server.py                # Standalone MCP v2 server (stdio) + manifest helper
│   ├── observability/
│   │   ├── logging.py               # Structured JSON logger with request_id & secret redaction
│   │   ├── metrics.py               # Thread-safe HTTP latency, error & agent telemetry tracker
│   │   └── middleware.py            # X-Request-ID correlation, timing & unhandled error capture
│   ├── rag/
│   │   ├── chunker.py               # Frontmatter parser & section-aware Markdown chunker
│   │   ├── embeddings.py            # Cached local SentenceTransformer embeddings
│   │   ├── vector_store.py          # Persistent ChromaDB client, upserts, and stats
│   │   ├── ingest.py                # Knowledge base ingestion orchestrator & CLI
│   │   ├── retriever.py             # Semantic + hybrid search with metadata filtering
│   │   └── evaluator.py             # Hit@K, Section Hit@K, Recall@K, and MRR evaluator & CLI
│   ├── routers/
│   │   ├── agent.py                 # /api/agent/{classify,graph} and /api/mcp/manifest endpoints
│   │   ├── chat.py                  # /api/chat, /api/chat/{id}/approve & /api/conversations endpoints
│   │   ├── evaluation.py            # /api/eval/{dataset,run,latest} endpoints
│   │   ├── knowledge.py             # /api/knowledge/{stats,ingest,search,evaluate} endpoints
│   │   ├── observability.py         # /api/observability/{metrics,errors} endpoints
│   │   ├── orders.py                # /api/orders endpoints
│   │   └── tickets.py               # /api/tickets endpoints
│   └── services/
│       ├── conversation_service.py  # Conversation & message persistence
│       ├── gemini_service.py        # Gemini API client, tool-calling loop, citation extraction
│       ├── order_service.py         # Order lookup & status-gated cancellation logic
│       ├── ticket_service.py        # Support ticket creation & lookup logic
│       └── tool_executor.py         # Gemini FunctionDeclarations & tool execution dispatcher
├── data/
│   ├── policies/                    # 6 Markdown company policy documents
│   └── eval/
│       ├── agent_eval.json          # 20 representative end-to-end agent & safety eval scenarios
│       ├── latest_report.json       # Most recent persisted unified evaluation report
│       └── retrieval_eval.json      # 12 labeled retrieval evaluation cases
├── tests/
│   ├── conftest.py                  # Isolated seeded SQLite, checkpointer & TestClient fixtures
│   ├── test_orders_and_tickets.py   # Health, order, cancellation, and ticket API tests
│   ├── test_chat_and_tools.py       # Multi-turn history, tool executor, and mocked Gemini tool tests
│   ├── test_langgraph_agent.py      # LangGraph routing, escalation, retries, fallback & tool isolation tests
│   ├── test_phase4_advanced.py      # Guardrails, auth, memory, checkpointing, HITL approve/reject & MCP tests
│   ├── test_phase5_eval_and_observability.py  # JSON logging, metrics, error tracking & evaluation suite tests
│   └── test_rag_pipeline.py         # Chunking, ChromaDB search/filtering, eval, and RAG chat tests
├── docs/
│   └── ARCHITECTURE.md              # Full system architecture, diagrams & 5-scenario manager demo guide
├── frontend/
│   ├── src/
│   │   ├── components/              # AppShell (with Dark Mode), ChatMessage, HitlApprovalCard, TraceDrawer
│   │   ├── views/                   # SupportStudioView, SupportDeskView, KnowledgeBaseView, EvalAndMetricsView
│   │   ├── lib/api.ts               # Typed REST API client
│   │   └── types/api.ts             # Shared TypeScript API schemas
│   ├── Dockerfile                   # Multi-stage Node 22 build -> Nginx 1.27 SPA + API reverse proxy
│   └── nginx.conf                   # Nginx SPA routing & /api, /health proxy config
├── Dockerfile.backend               # Python 3.13-slim FastAPI + Uvicorn container
├── docker-compose.yml               # Full-stack backend + frontend orchestration with persistent volumes
├── .env.example                     # Environment variable template
├── pyproject.toml                   # Project metadata, dependencies, and pytest config
├── requirements.txt                 # Pinned minimum dependency list
└── project.md                       # Full 6-phase project specification & roadmap
```

---

## Quick Start

### 1. Prerequisites
- Python **3.11+** (developed on Python 3.13)
- A Google **Gemini API key**

### 2. Create Virtual Environment & Install Dependencies
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Configure Environment Variables
```bash
cp .env.example .env
```
Edit `.env` and set your `GEMINI_API_KEY`:

| Variable | Default | Description |
| --- | --- | --- |
| `GEMINI_API_KEY` | *(required)* | Google Gemini API key |
| `GEMINI_MODEL` | `gemini-4-hydrogen` | Gemini model ID used for chat & function calling |
| `APP_ENV` | `development` | Application environment label |
| `DATABASE_URL` | `sqlite:///./support_agent.db` | SQLAlchemy connection string |
| `KNOWLEDGE_BASE_DIR` | `./data/policies` | Folder containing policy `.md` files |
| `CHROMA_PERSIST_DIR` | `./data/chroma` | Local persistence folder for ChromaDB |
| `CHROMA_COLLECTION_NAME` | `company_policies` | ChromaDB collection name |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Local `sentence-transformers` model name |
| `RAG_TOP_K` | `4` | Default number of chunks returned by search |
| `CHECKPOINT_DB_PATH` | `./checkpoints.db` | Local SQLite database storing LangGraph checkpoints & HITL state |
| `MEMORY_WINDOW_TURNS` | `8` | Max recent messages kept verbatim before older turns are summarized |
| `LOG_LEVEL` | `INFO` | Structured JSON logging verbosity (`DEBUG`, `INFO`, `WARNING`, `ERROR`) |

### 4. Ingest the Policy Knowledge Base
*(First run downloads `all-MiniLM-L6-v2` ~90 MB once into your local Hugging Face cache.)*
```bash
python -m app.rag.ingest
```

### 5. Start the Backend & React Frontend (Local Dev)
```bash
# Terminal 1 — FastAPI backend (Swagger UI at http://127.0.0.1:8000/docs)
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload

# Terminal 2 — React + Vite dashboard (http://127.0.0.1:5173)
cd frontend && npm install && npm run dev
```

### 6. Or Run the Full Stack with Docker Compose
```bash
docker compose up --build
```
- **React Dashboard:** http://localhost:3000
- **FastAPI Swagger UI:** http://localhost:8000/docs
- **Architecture & Demo Guide:** See [docs/ARCHITECTURE.md](file:///Users/macbook/Desktop/AI%20Custom%20Support%20Agent/docs/ARCHITECTURE.md)

---

## API Reference

### System
| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/` | Welcome JSON with quick links |
| `GET` | `/health` | Service status, active Gemini model, and API key configuration flag |

### Agent & MCP Diagnostics
| Method | Endpoint | Description |
| --- | --- | --- |
| `POST` | `/api/agent/classify` | Classify a customer message into a structured intent with extracted `order_id` and `policy_category` |
| `GET` | `/api/agent/graph` | Inspect the compiled LangGraph workflow nodes, conditional edges, and Mermaid diagram |
| `GET` | `/api/mcp/manifest` | Inspect the tools and resources exposed by the local MCP server |

### Chat & Conversations
| Method | Endpoint | Description |
| --- | --- | --- |
| `POST` | `/api/chat` | Checkpointed LangGraph support chat with guardrails, HITL gating, `tool_calls`, and RAG `citations` |
| `POST` | `/api/chat/{conversation_id}/approve` | Explicitly approve or reject a paused Human-in-the-Loop action (`cancel_order`) and resume the graph |
| `GET` | `/api/conversations` | List saved conversations (optional `customer_id` filter) |
| `GET` | `/api/conversations/{conversation_id}` | Fetch full ordered message history for a conversation |
| `GET` | `/api/conversations/{conversation_id}/state` | Inspect persisted LangGraph SQLite checkpoint state, memory summary, and pending approvals |
| `DELETE` | `/api/conversations/{conversation_id}` | Delete a conversation and its messages |

### Evaluation & Observability
| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/api/eval/dataset` | List the 20 representative agent & safety evaluation cases (optional `category` filter) |
| `POST` | `/api/eval/run` | Execute the unified retrieval + agent evaluation suite (`deterministic` or `live`) and save report |
| `GET` | `/api/eval/latest` | Fetch the latest saved evaluation report (`retrieval_metrics`, `agent_metrics`, `category_breakdown`) |
| `GET` | `/api/observability/metrics` | Live HTTP latency, request counts, error totals, and LangGraph agent telemetry |
| `GET` | `/api/observability/errors` | Recent tracked server errors with correlated `X-Request-ID` |

### Knowledge Base (RAG)
| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/api/knowledge/stats` | View indexed chunk counts by source file and category |
| `POST` | `/api/knowledge/ingest` | Re-chunk, embed, and upsert `data/policies/*.md` (optional `{"reset": true}`) |
| `POST` | `/api/knowledge/search` | Run vector or hybrid search with optional `category`, `source`, `min_score`, and `top_k` |
| `GET` | `/api/knowledge/evaluate` | Evaluate retrieval quality (`Hit@K`, `Section Hit@K`, `Recall@K`, `MRR`) |

### Mock E-Commerce Orders & Tickets
| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/api/orders` | List orders (optional `customer_id` and `status` filters) |
| `GET` | `/api/orders/{order_id}` | Look up a specific order (normalizes IDs like `ord-1024`) |
| `POST` | `/api/orders/{order_id}/cancel` | Cancel an eligible `processing` order (`409` if already `shipped`/`delivered`/`cancelled`) |
| `GET` | `/api/tickets` | List support tickets (optional `status` and `order_id` filters) |
| `GET` | `/api/tickets/escalated` | List all tickets escalated to human support specialists |
| `POST` | `/api/tickets` | Create a support ticket (auto-links `customer_id` from `order_id`) |
| `GET` | `/api/tickets/{ticket_id}` | Fetch a specific support ticket |
| `PATCH` | `/api/tickets/{ticket_id}` | Update a support ticket's status or priority |

---

## Seeded Test Data & Example Requests

On first startup, `support_agent.db` is seeded with:
- **Customers:** `CUST-101` (Ayesha Khan), `CUST-102` (Daniel Rivera), `CUST-103` (Priya Patel)
- **Orders:**
  - `ORD-1024` (`CUST-101`) — `processing` *(eligible for cancellation)*
  - `ORD-1025` (`CUST-101`) — `shipped` (`TRK-8841209`, *cannot cancel*)
  - `ORD-1026` (`CUST-102`) — `delivered` (`TRK-7730194`)
  - `ORD-1027` (`CUST-103`) — `processing` *(eligible for cancellation)*
  - `ORD-1028` (`CUST-102`) — `cancelled`
- **Tickets:** `TKT-2001` (`ORD-1026`, `damaged_item`)

### Example `POST /api/chat` (Combined Order Tool + Policy RAG)
```bash
curl -X POST http://127.0.0.1:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{
    "message": "Can I cancel order ORD-1025? If not, what is your return policy and return shipping cost?",
    "conversation_id": null,
    "customer_id": "CUST-101"
  }'
```

To reset mock orders/tickets back to the original seeded state, remove `support_agent.db` and restart `uvicorn`.

---

## Testing & Evaluation

Run the full automated test suite (38 tests using isolated temporary SQLite, checkpointer & ChromaDB directories — no live Gemini API calls required):
```bash
pytest -v
```

Run the unified Phase 5 evaluation benchmark (retrieval + intent + tools + answers + hallucinations + safety/auth):
```bash
python -m app.eval.runner --mode deterministic
# Or run live end-to-end against the Gemini API:
python -m app.eval.runner --mode live
```

Run the standalone Model Context Protocol (MCP) server over stdio for MCP clients:
```bash
python -m app.mcp.server
```

Run the retrieval evaluation benchmark directly from the CLI to compare vector-only vs. hybrid retrieval:
```bash
python -m app.rag.evaluator
```
