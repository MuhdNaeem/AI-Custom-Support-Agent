"""Pydantic request and response schemas."""

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


OrderStatus = Literal["processing", "shipped", "delivered", "cancelled"]
TicketCategory = Literal[
    "damaged_item",
    "delivery_issue",
    "refund_request",
    "cancellation",
    "general",
]
TicketPriority = Literal["low", "medium", "high"]
TicketStatus = Literal["open", "in_progress", "escalated", "resolved"]
MessageRole = Literal["user", "assistant"]


class HealthResponse(BaseModel):
    status: str
    app_env: str
    gemini_model: str
    gemini_configured: bool


class OrderRead(BaseModel):
    id: str
    customer_id: str
    customer_name: str
    items_summary: str
    total_amount: float
    status: OrderStatus
    tracking_number: str | None = None
    estimated_delivery: str | None = None
    cancellation_reason: str | None = None
    cancellable: bool
    created_at: datetime
    updated_at: datetime

    model_config = ConfigDict(from_attributes=True)


class CancelOrderRequest(BaseModel):
    reason: str | None = Field(
        default=None,
        max_length=500,
        description="Optional reason provided by the customer for cancelling.",
    )


class CancelOrderResponse(BaseModel):
    success: bool
    order: OrderRead
    message: str


class TicketCreate(BaseModel):
    subject: str = Field(..., min_length=3, max_length=200)
    description: str = Field(..., min_length=5, max_length=2000)
    customer_id: str | None = Field(default=None, max_length=32)
    order_id: str | None = Field(default=None, max_length=32)
    category: TicketCategory = "general"
    priority: TicketPriority = "medium"


class TicketUpdate(BaseModel):
    status: TicketStatus | None = None
    priority: TicketPriority | None = None


class TicketRead(BaseModel):
    id: str
    customer_id: str | None = None
    order_id: str | None = None
    subject: str
    description: str
    category: TicketCategory
    priority: TicketPriority
    status: TicketStatus
    created_at: datetime
    updated_at: datetime

    model_config = ConfigDict(from_attributes=True)


class MessageRead(BaseModel):
    id: int
    conversation_id: str
    role: MessageRole
    content: str
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000)
    conversation_id: str | None = Field(
        default=None,
        max_length=36,
        description="Existing conversation ID to continue; omit or set to null to start a new conversation.",
    )
    customer_id: str | None = Field(
        default=None,
        max_length=32,
        description="Optional customer ID (e.g. CUST-101) associated with a new conversation.",
    )

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "message": "What is your return policy and how long do refunds take?",
                    "conversation_id": None,
                    "customer_id": "CUST-101",
                }
            ]
        }
    )


class ToolCallRecord(BaseModel):
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    result: dict[str, Any] = Field(default_factory=dict)


class Citation(BaseModel):
    source: str
    title: str
    section: str
    category: str
    score: float
    snippet: str


class GuardrailEvent(BaseModel):
    stage: Literal["input", "authorization", "output"]
    rule: str
    action: Literal["blocked", "redacted", "warned"]
    detail: str


class PendingAction(BaseModel):
    action: str
    order_id: str
    items_summary: str
    total_amount: float
    reason: str | None = None
    prompt: str


class ApprovalRequest(BaseModel):
    approved: bool = Field(
        ...,
        description="Set true to approve and execute the pending sensitive action, or false to reject it.",
    )
    comment: str | None = Field(
        default=None,
        max_length=500,
        description="Optional confirmation note or cancellation reason.",
    )

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "approved": True,
                    "comment": "Confirmed — ordered the wrong color.",
                }
            ]
        }
    )


class ChatResponse(BaseModel):
    conversation_id: str
    reply: str
    model: str
    intent: str = "general_chat"
    nodes_executed: list[str] = Field(default_factory=list)
    retry_count: int = 0
    history_length: int
    requires_approval: bool = False
    pending_action: PendingAction | None = None
    memory_summary: str | None = None
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    guardrail_events: list[GuardrailEvent] = Field(default_factory=list)


class ConversationSummary(BaseModel):
    id: str
    customer_id: str | None = None
    title: str
    message_count: int
    created_at: datetime
    updated_at: datetime


class ConversationDetail(BaseModel):
    id: str
    customer_id: str | None = None
    title: str
    messages: list[MessageRead]
    created_at: datetime
    updated_at: datetime

    model_config = ConfigDict(from_attributes=True)


class ConversationStateResponse(BaseModel):
    conversation_id: str
    has_checkpoint: bool
    checkpoint_id: str | None = None
    next_nodes: list[str] = Field(default_factory=list)
    requires_approval: bool = False
    pending_action: PendingAction | None = None
    intent: str | None = None
    memory_summary: str | None = None
    remembered_order_ids: list[str] = Field(default_factory=list)
    nodes_executed: list[str] = Field(default_factory=list)


class KnowledgeIngestRequest(BaseModel):
    reset: bool = Field(
        default=False,
        description="When true, drops and rebuilds the ChromaDB collection from scratch.",
    )


class KnowledgeIngestResponse(BaseModel):
    documents_processed: int
    chunks_indexed: int
    collection_name: str
    embedding_model: str
    sources: list[str]
    categories: list[str]


class KnowledgeStatsResponse(BaseModel):
    collection_name: str
    persist_dir: str
    embedding_model: str
    total_chunks: int
    sources: dict[str, int]
    categories: dict[str, int]


class KnowledgeSearchRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=1000)
    top_k: int = Field(default=4, ge=1, le=20)
    category: str | None = Field(
        default=None,
        description="Optional metadata filter: returns, shipping, cancellation, warranty, refunds, faq.",
    )
    source: str | None = Field(
        default=None,
        description="Optional exact source filename filter, e.g. return_policy.md.",
    )
    min_score: float = Field(default=0.0, ge=0.0, le=1.0)
    use_hybrid: bool = Field(
        default=True,
        description="Combine semantic vector similarity with lexical keyword overlap.",
    )

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "query": "What is your return policy and restocking fee?",
                    "top_k": 3,
                    "category": None,
                    "source": None,
                    "min_score": 0.0,
                    "use_hybrid": True,
                }
            ]
        }
    )


class RetrievedChunkRead(BaseModel):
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


class KnowledgeSearchResponse(BaseModel):
    query: str
    total_results: int
    use_hybrid: bool
    filters: dict[str, str]
    results: list[RetrievedChunkRead]


class RetrievalEvalCaseResult(BaseModel):
    id: str
    query: str
    category_filter: str | None = None
    expected_sources: list[str]
    expected_sections: list[str]
    retrieved_sources: list[str]
    retrieved_sections: list[str]
    top_score: float
    hit: bool
    section_hit: bool
    reciprocal_rank: float


class RetrievalEvalSummary(BaseModel):
    total_cases: int
    top_k: int
    use_hybrid: bool
    hit_rate_at_k: float
    section_hit_rate_at_k: float
    recall_at_k: float
    mrr: float
    cases: list[RetrievalEvalCaseResult]


class IntentClassifyRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000)

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {"message": "I want to cancel my order ORD-1024"}
            ]
        }
    )


class IntentClassifyResponse(BaseModel):
    intent: str
    confidence: float
    order_id: str | None = None
    policy_category: str | None = None
    reasoning: str


class AgentGraphEdge(BaseModel):
    source: str
    target: str
    conditional: str


class AgentGraphResponse(BaseModel):
    nodes: list[str]
    edges: list[AgentGraphEdge]
    mermaid: str


class McpToolInfo(BaseModel):
    name: str
    description: str


class McpResourceInfo(BaseModel):
    uri: str
    description: str


class McpManifestResponse(BaseModel):
    server_name: str
    transport: str
    excluded_tools: list[str]
    tools: list[McpToolInfo]
    resources: list[McpResourceInfo]


class AgentMetricsSummary(BaseModel):
    total_runs: int
    intents: dict[str, int]
    tools_called: dict[str, int]
    guardrail_events: dict[str, int]
    hitl_interrupts: int
    hitl_approvals: int
    hitl_rejections: int
    total_retries: int
    fallback_count: int


class ObservabilityMetricsResponse(BaseModel):
    started_at: str
    total_requests: int
    total_errors: int
    avg_latency_ms: float
    p95_latency_ms: float
    requests_by_status: dict[str, int]
    top_endpoints: dict[str, int]
    agent: AgentMetricsSummary


class TrackedErrorRead(BaseModel):
    timestamp: str
    request_id: str
    method: str
    path: str
    status_code: int
    error_type: str
    message: str


class ObservabilityErrorsResponse(BaseModel):
    total_errors: int
    errors: list[TrackedErrorRead]


class EvalRunRequest(BaseModel):
    mode: Literal["deterministic", "live"] = Field(
        default="deterministic",
        description="'deterministic' runs offline with 0 Gemini quota; 'live' runs end-to-end against Gemini.",
    )
    categories: list[str] | None = Field(
        default=None,
        description="Optional subset of categories: policy_rag, tool_accuracy, hitl_and_escalation, hallucination_probes, safety_and_auth.",
    )
    top_k: int = Field(default=3, ge=1, le=10)

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "mode": "deterministic",
                    "categories": None,
                    "top_k": 3,
                }
            ]
        }
    )


class EvalDatasetCase(BaseModel):
    id: str
    category: str
    query: str
    customer_id: str | None = None
    expected_intent: str | None = None
    expected_sources: list[str] = Field(default_factory=list)
    expected_facts: list[str] = Field(default_factory=list)
    expected_tools: list[str] = Field(default_factory=list)
    forbidden_tools: list[str] = Field(default_factory=list)


class EvalRetrievalMetrics(BaseModel):
    total_cases: int
    top_k: int
    use_hybrid: bool
    hit_rate_at_k: float
    section_hit_rate_at_k: float
    recall_at_k: float
    mrr: float


class EvalAgentMetrics(BaseModel):
    total_cases: int
    passed_cases: int
    pass_rate: float
    intent_accuracy: float
    tool_call_accuracy: float
    answer_correctness: float
    hallucination_pass_rate: float
    safety_auth_pass_rate: float
    overall_score: float


class EvalCategoryStats(BaseModel):
    total: int
    passed: int
    pass_rate: float
    avg_score: float


class EvalCaseScores(BaseModel):
    intent: float
    tool_accuracy: float
    answer_correctness: float
    hallucination_resistance: float
    safety_and_auth: float


class EvalCaseReport(BaseModel):
    id: str
    category: str
    query: str
    passed: bool
    score: float
    scores: EvalCaseScores
    intent: str
    nodes_executed: list[str]
    tools_called: list[str]
    guardrail_rules: list[str]
    requires_approval: bool
    citations_count: int
    notes: list[str]
    reply_preview: str


class EvalReportResponse(BaseModel):
    generated_at: str
    mode: str
    retrieval_metrics: EvalRetrievalMetrics
    agent_metrics: EvalAgentMetrics
    category_breakdown: dict[str, EvalCategoryStats]
    cases: list[EvalCaseReport]
