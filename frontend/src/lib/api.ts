import type {
  AgentGraphResponse,
  ChatRequest,
  ChatResponse,
  ConversationDetail,
  ConversationStateResponse,
  ConversationSummary,
  EvalReportResponse,
  HealthResponse,
  KnowledgeSearchResponse,
  KnowledgeStatsResponse,
  McpManifestResponse,
  ObservabilityErrorsResponse,
  ObservabilityMetricsResponse,
  OrderRead,
  TicketCreatePayload,
  TicketPriority,
  TicketRead,
  TicketStatus,
} from "../types/api";

export class ApiError extends Error {
  status: number;
  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

async function request<T>(url: string, options?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    ...options,
    headers: {
      "Content-Type": "application/json",
      ...(options?.headers ?? {}),
    },
  });

  if (res.status === 204) {
    return undefined as T;
  }

  const text = await res.text();
  let data: unknown = null;
  try {
    data = text ? JSON.parse(text) : null;
  } catch {
    data = { detail: text };
  }

  if (!res.ok) {
    const detail =
      typeof data === "object" && data !== null && "detail" in data
        ? String((data as { detail: unknown }).detail)
        : `HTTP ${res.status}`;
    throw new ApiError(res.status, detail);
  }

  return data as T;
}

export const api = {
  getHealth: () => request<HealthResponse>("/health"),

  // Chat & Conversations
  sendChat: (payload: ChatRequest) =>
    request<ChatResponse>("/api/chat", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  approvePendingAction: (
    conversationId: string,
    approved: boolean,
    comment?: string
  ) =>
    request<ChatResponse>(`/api/chat/${encodeURIComponent(conversationId)}/approve`, {
      method: "POST",
      body: JSON.stringify({ approved, comment: comment || null }),
    }),

  listConversations: (customerId?: string | null) => {
    const qs = customerId ? `?customer_id=${encodeURIComponent(customerId)}` : "";
    return request<ConversationSummary[]>(`/api/conversations${qs}`);
  },

  getConversation: (conversationId: string) =>
    request<ConversationDetail>(`/api/conversations/${encodeURIComponent(conversationId)}`),

  getConversationState: (conversationId: string) =>
    request<ConversationStateResponse>(
      `/api/conversations/${encodeURIComponent(conversationId)}/state`
    ),

  deleteConversation: (conversationId: string) =>
    request<void>(`/api/conversations/${encodeURIComponent(conversationId)}`, {
      method: "DELETE",
    }),

  // Orders & Tickets
  listOrders: (params?: { customer_id?: string; status?: string }) => {
    const search = new URLSearchParams();
    if (params?.customer_id) search.set("customer_id", params.customer_id);
    if (params?.status) search.set("status", params.status);
    const qs = search.toString() ? `?${search.toString()}` : "";
    return request<OrderRead[]>(`/api/orders${qs}`);
  },

  listTickets: (params?: { status?: string; order_id?: string }) => {
    const search = new URLSearchParams();
    if (params?.status) search.set("status", params.status);
    if (params?.order_id) search.set("order_id", params.order_id);
    const qs = search.toString() ? `?${search.toString()}` : "";
    return request<TicketRead[]>(`/api/tickets${qs}`);
  },

  listEscalatedTickets: () => request<TicketRead[]>("/api/tickets/escalated"),

  createTicket: (payload: TicketCreatePayload) =>
    request<TicketRead>("/api/tickets", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  updateTicket: (
    ticketId: string,
    payload: { status?: TicketStatus; priority?: TicketPriority }
  ) =>
    request<TicketRead>(`/api/tickets/${encodeURIComponent(ticketId)}`, {
      method: "PATCH",
      body: JSON.stringify(payload),
    }),

  // Knowledge Base
  getKnowledgeStats: () => request<KnowledgeStatsResponse>("/api/knowledge/stats"),

  ingestKnowledge: (reset = false) =>
    request<{ documents_processed: number; chunks_indexed: number }>(
      "/api/knowledge/ingest",
      { method: "POST", body: JSON.stringify({ reset }) }
    ),

  searchKnowledge: (payload: {
    query: string;
    top_k: number;
    category?: string | null;
    use_hybrid: boolean;
  }) =>
    request<KnowledgeSearchResponse>("/api/knowledge/search", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  // Evaluation & Observability
  getLatestEval: () => request<EvalReportResponse>("/api/eval/latest"),

  runEval: (payload: {
    mode: "deterministic" | "live";
    categories?: string[] | null;
    top_k?: number;
  }) =>
    request<EvalReportResponse>("/api/eval/run", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  getMetrics: () => request<ObservabilityMetricsResponse>("/api/observability/metrics"),

  getErrors: (limit = 20) =>
    request<ObservabilityErrorsResponse>(`/api/observability/errors?limit=${limit}`),

  getAgentGraph: () => request<AgentGraphResponse>("/api/agent/graph"),

  getMcpManifest: () => request<McpManifestResponse>("/api/mcp/manifest"),
};
