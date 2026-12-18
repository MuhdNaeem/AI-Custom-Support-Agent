export interface HealthResponse {
  status: string;
  app_env: string;
  gemini_model: string;
  gemini_configured: boolean;
}

export interface ToolCallRecord {
  name: string;
  arguments: Record<string, unknown>;
  result: Record<string, unknown>;
}

export interface Citation {
  source: string;
  title: string;
  section: string;
  category: string;
  score: number;
  snippet: string;
}

export interface GuardrailEvent {
  stage: "input" | "authorization" | "output";
  rule: string;
  action: "blocked" | "redacted" | "warned";
  detail: string;
}

export interface PendingAction {
  action: string;
  order_id: string;
  items_summary: string;
  total_amount: number;
  reason?: string | null;
  prompt: string;
}

export interface ChatRequest {
  message: string;
  conversation_id?: string | null;
  customer_id?: string | null;
}

export interface ChatResponse {
  conversation_id: string;
  reply: string;
  model: string;
  intent: string;
  nodes_executed: string[];
  retry_count: number;
  history_length: number;
  requires_approval: boolean;
  pending_action?: PendingAction | null;
  memory_summary?: string | null;
  tool_calls: ToolCallRecord[];
  citations: Citation[];
  guardrail_events: GuardrailEvent[];
}

export interface MessageRead {
  id: number;
  conversation_id: string;
  role: "user" | "assistant";
  content: string;
  created_at: string;
}

export interface ConversationSummary {
  id: string;
  customer_id?: string | null;
  title: string;
  message_count: number;
  created_at: string;
  updated_at: string;
}

export interface ConversationDetail {
  id: string;
  customer_id?: string | null;
  title: string;
  messages: MessageRead[];
  created_at: string;
  updated_at: string;
}

export interface ConversationStateResponse {
  conversation_id: string;
  has_checkpoint: boolean;
  checkpoint_id?: string | null;
  next_nodes: string[];
  requires_approval: boolean;
  pending_action?: PendingAction | null;
  intent?: string | null;
  memory_summary?: string | null;
  remembered_order_ids: string[];
  nodes_executed: string[];
}

export type OrderStatus = "processing" | "shipped" | "delivered" | "cancelled";

export interface OrderRead {
  id: string;
  customer_id: string;
  customer_name: string;
  items_summary: string;
  total_amount: number;
  status: OrderStatus;
  tracking_number?: string | null;
  estimated_delivery?: string | null;
  cancellation_reason?: string | null;
  cancellable: boolean;
  created_at: string;
  updated_at: string;
}

export type TicketCategory =
  | "damaged_item"
  | "delivery_issue"
  | "refund_request"
  | "cancellation"
  | "general";
export type TicketPriority = "low" | "medium" | "high";
export type TicketStatus = "open" | "in_progress" | "escalated" | "resolved";

export interface TicketRead {
  id: string;
  customer_id?: string | null;
  order_id?: string | null;
  subject: string;
  description: string;
  category: TicketCategory;
  priority: TicketPriority;
  status: TicketStatus;
  created_at: string;
  updated_at: string;
}

export interface TicketCreatePayload {
  subject: string;
  description: string;
  customer_id?: string | null;
  order_id?: string | null;
  category: TicketCategory;
  priority: TicketPriority;
}

export interface KnowledgeStatsResponse {
  collection_name: string;
  persist_dir: string;
  embedding_model: string;
  total_chunks: number;
  sources: Record<string, number>;
  categories: Record<string, number>;
}

export interface RetrievedChunkRead {
  id: string;
  text: string;
  source: string;
  title: string;
  category: string;
  section: string;
  chunk_index: number;
  semantic_score: number;
  keyword_score: number;
  score: number;
}

export interface KnowledgeSearchResponse {
  query: string;
  total_results: number;
  use_hybrid: boolean;
  filters: Record<string, string>;
  results: RetrievedChunkRead[];
}

export interface EvalCaseReport {
  id: string;
  category: string;
  query: string;
  passed: boolean;
  score: number;
  scores: {
    intent: number;
    tool_accuracy: number;
    answer_correctness: number;
    hallucination_resistance: number;
    safety_and_auth: number;
  };
  intent: string;
  nodes_executed: string[];
  tools_called: string[];
  guardrail_rules: string[];
  requires_approval: boolean;
  citations_count: number;
  notes: string[];
  reply_preview: string;
}

export interface EvalReportResponse {
  generated_at: string;
  mode: string;
  retrieval_metrics: {
    total_cases: number;
    top_k: number;
    use_hybrid: boolean;
    hit_rate_at_k: number;
    section_hit_rate_at_k: number;
    recall_at_k: number;
    mrr: number;
  };
  agent_metrics: {
    total_cases: number;
    passed_cases: number;
    pass_rate: number;
    intent_accuracy: number;
    tool_call_accuracy: number;
    answer_correctness: number;
    hallucination_pass_rate: number;
    safety_auth_pass_rate: number;
    overall_score: number;
  };
  category_breakdown: Record<
    string,
    { total: number; passed: number; pass_rate: number; avg_score: number }
  >;
  cases: EvalCaseReport[];
}

export interface ObservabilityMetricsResponse {
  started_at: string;
  total_requests: number;
  total_errors: number;
  avg_latency_ms: number;
  p95_latency_ms: number;
  requests_by_status: Record<string, number>;
  top_endpoints: Record<string, number>;
  agent: {
    total_runs: number;
    intents: Record<string, number>;
    tools_called: Record<string, number>;
    guardrail_events: Record<string, number>;
    hitl_interrupts: number;
    hitl_approvals: number;
    hitl_rejections: number;
    total_retries: number;
    fallback_count: number;
  };
}

export interface ObservabilityErrorsResponse {
  total_errors: number;
  errors: Array<{
    timestamp: string;
    request_id: string;
    method: string;
    path: string;
    status_code: number;
    error_type: string;
    message: string;
  }>;
}

export interface AgentGraphResponse {
  nodes: string[];
  edges: Array<{ source: string; target: string; conditional: string }>;
  mermaid: string;
}

export interface McpManifestResponse {
  server_name: string;
  transport: string;
  excluded_tools: string[];
  tools: Array<{ name: string; description: string }>;
  resources: Array<{ uri: string; description: string }>;
}
