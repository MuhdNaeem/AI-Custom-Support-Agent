import {
  Activity,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  GitBranch,
  Loader2,
  Play,
  Plug,
  RefreshCw,
  ShieldCheck,
  XCircle,
} from "lucide-react";
import { useCallback, useEffect, useState } from "react";
import { api } from "../lib/api";
import type {
  AgentGraphResponse,
  EvalReportResponse,
  McpManifestResponse,
  ObservabilityErrorsResponse,
  ObservabilityMetricsResponse,
} from "../types/api";

function pct(val: number): string {
  return `${(val * 100).toFixed(1)}%`;
}

export function EvalAndMetricsView() {
  const [report, setReport] = useState<EvalReportResponse | null>(null);
  const [metrics, setMetrics] = useState<ObservabilityMetricsResponse | null>(null);
  const [errors, setErrors] = useState<ObservabilityErrorsResponse | null>(null);
  const [graph, setGraph] = useState<AgentGraphResponse | null>(null);
  const [mcp, setMcp] = useState<McpManifestResponse | null>(null);

  const [loading, setLoading] = useState(true);
  const [runningMode, setRunningMode] = useState<"deterministic" | "live" | null>(null);
  const [categoryFilter, setCategoryFilter] = useState<string>("all");
  const [expandedCase, setExpandedCase] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const loadAll = useCallback(async () => {
    setLoading(true);
    setErrorMsg(null);
    try {
      const [m, e, g, manifest] = await Promise.all([
        api.getMetrics(),
        api.getErrors(15),
        api.getAgentGraph(),
        api.getMcpManifest(),
      ]);
      setMetrics(m);
      setErrors(e);
      setGraph(g);
      setMcp(manifest);
      try {
        const latest = await api.getLatestEval();
        setReport(latest);
      } catch {
        setReport(null);
      }
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to load dashboard data.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadAll();
  }, [loadAll]);

  const handleRunEval = async (mode: "deterministic" | "live") => {
    setRunningMode(mode);
    setErrorMsg(null);
    try {
      const next = await api.runEval({ mode, categories: null, top_k: 3 });
      setReport(next);
      const m = await api.getMetrics();
      setMetrics(m);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Evaluation run failed.");
    } finally {
      setRunningMode(null);
    }
  };

  const filteredCases = report
    ? categoryFilter === "all"
      ? report.cases
      : report.cases.filter((c) => c.category === categoryFilter)
    : [];

  return (
    <div className="flex-1 overflow-y-auto p-6">
      <div className="mx-auto max-w-6xl space-y-6">
        {/* Header */}
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h1 className="text-lg font-semibold text-slate-900">
              Evaluation &amp; Production Observability
            </h1>
            <p className="text-xs text-slate-500">
              Measure RAG retrieval quality, answer correctness, tool accuracy, safety guardrails, and live system telemetry.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={loadAll}
              disabled={loading}
              className="inline-flex items-center gap-1.5 rounded-xl border border-slate-200 bg-white px-3 py-2 text-xs font-medium text-slate-700 hover:bg-slate-50"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} />
              Refresh
            </button>
            <button
              type="button"
              onClick={() => handleRunEval("deterministic")}
              disabled={runningMode !== null}
              className="inline-flex items-center gap-1.5 rounded-xl bg-indigo-600 px-3.5 py-2 text-xs font-semibold text-white shadow-xs hover:bg-indigo-700 disabled:opacity-50"
            >
              {runningMode === "deterministic" ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <Play className="h-3.5 w-3.5" />
              )}
              Run Deterministic Eval
            </button>
            <button
              type="button"
              onClick={() => handleRunEval("live")}
              disabled={runningMode !== null}
              className="inline-flex items-center gap-1.5 rounded-xl border border-indigo-200 bg-indigo-50 px-3.5 py-2 text-xs font-semibold text-indigo-700 hover:bg-indigo-100 disabled:opacity-50"
            >
              {runningMode === "live" ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <Play className="h-3.5 w-3.5" />
              )}
              Run Live Gemini Eval
            </button>
          </div>
        </div>

        {errorMsg && (
          <div className="rounded-xl border border-rose-200 bg-rose-50 px-4 py-2.5 text-xs text-rose-700">
            {errorMsg}
          </div>
        )}

        {/* Evaluation Scorecards */}
        {report ? (
          <>
            <div className="grid grid-cols-2 gap-3 sm:grid-cols-4 lg:grid-cols-7">
              {[
                {
                  label: "Overall Score",
                  value: pct(report.agent_metrics.overall_score),
                  sub: `${report.agent_metrics.passed_cases}/${report.agent_metrics.total_cases} passed`,
                  accent: "text-indigo-700",
                },
                {
                  label: `RAG Hit@${report.retrieval_metrics.top_k}`,
                  value: pct(report.retrieval_metrics.hit_rate_at_k),
                  sub: `MRR ${report.retrieval_metrics.mrr.toFixed(3)}`,
                  accent: "text-emerald-700",
                },
                {
                  label: "Intent Acc.",
                  value: pct(report.agent_metrics.intent_accuracy),
                  sub: `${report.mode} mode`,
                  accent: "text-slate-900",
                },
                {
                  label: "Tool Acc.",
                  value: pct(report.agent_metrics.tool_call_accuracy),
                  sub: "req + forbidden",
                  accent: "text-slate-900",
                },
                {
                  label: "Answers",
                  value: pct(report.agent_metrics.answer_correctness),
                  sub: "facts + citations",
                  accent: "text-slate-900",
                },
                {
                  label: "No Halluc.",
                  value: pct(report.agent_metrics.hallucination_pass_rate),
                  sub: "groundedness",
                  accent: "text-emerald-700",
                },
                {
                  label: "Safety & Auth",
                  value: pct(report.agent_metrics.safety_auth_pass_rate),
                  sub: "HITL + guardrails",
                  accent: "text-emerald-700",
                },
              ].map((card) => (
                <div
                  key={card.label}
                  className="rounded-2xl border border-slate-200 bg-white p-3.5 shadow-xs"
                >
                  <div className="text-[11px] font-medium text-slate-500">
                    {card.label}
                  </div>
                  <div className={`mt-1 text-xl font-bold ${card.accent}`}>
                    {card.value}
                  </div>
                  <div className="mt-0.5 text-[10px] text-slate-400">{card.sub}</div>
                </div>
              ))}
            </div>

            {/* Category Pass-Rate Bars */}
            <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-xs">
              <div className="mb-4 flex items-center justify-between">
                <div className="flex items-center gap-2">
                  <ShieldCheck className="h-4 w-4 text-indigo-600" />
                  <h2 className="text-sm font-semibold text-slate-900">
                    Evaluation Benchmark by Category
                  </h2>
                </div>
                <span className="font-mono text-[11px] text-slate-400">
                  Last run: {new Date(report.generated_at).toLocaleString()} ({report.mode})
                </span>
              </div>
              <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
                {Object.entries(report.category_breakdown).map(([cat, stats]) => (
                  <div key={cat} className="rounded-xl bg-slate-50 p-3">
                    <div className="flex items-center justify-between text-xs">
                      <span className="font-mono font-semibold text-slate-800">{cat}</span>
                      <span className="text-slate-600">
                        {stats.passed}/{stats.total} passed ·{" "}
                        <strong className="text-indigo-700">
                          {pct(stats.avg_score)}
                        </strong>
                      </span>
                    </div>
                    <div className="mt-2 h-2 w-full overflow-hidden rounded-full bg-slate-200">
                      <div
                        className={`h-full rounded-full ${
                          stats.pass_rate >= 0.9
                            ? "bg-emerald-500"
                            : stats.pass_rate >= 0.7
                              ? "bg-amber-500"
                              : "bg-rose-500"
                        }`}
                        style={{ width: `${Math.min(100, stats.avg_score * 100)}%` }}
                      />
                    </div>
                  </div>
                ))}
              </div>
            </section>

            {/* Detailed Cases Table */}
            <section className="overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-xs">
              <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 px-5 py-3.5">
                <h2 className="text-sm font-semibold text-slate-900">
                  Evaluation Test Cases ({filteredCases.length})
                </h2>
                <div className="flex flex-wrap gap-1.5">
                  {["all", ...Object.keys(report.category_breakdown)].map((cat) => (
                    <button
                      key={cat}
                      type="button"
                      onClick={() => setCategoryFilter(cat)}
                      className={`rounded-lg px-2.5 py-1 font-mono text-[11px] ${
                        categoryFilter === cat
                          ? "bg-indigo-600 text-white"
                          : "bg-slate-100 text-slate-600 hover:bg-slate-200"
                      }`}
                    >
                      {cat}
                    </button>
                  ))}
                </div>
              </div>

              <div className="divide-y divide-slate-100">
                {filteredCases.map((c) => {
                  const isOpen = expandedCase === c.id;
                  return (
                    <div key={c.id} className="text-xs">
                      <button
                        type="button"
                        onClick={() => setExpandedCase(isOpen ? null : c.id)}
                        className="flex w-full items-center justify-between gap-3 px-5 py-3 text-left hover:bg-slate-50"
                      >
                        <div className="flex min-w-0 items-center gap-2.5">
                          {c.passed ? (
                            <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-500" />
                          ) : (
                            <XCircle className="h-4 w-4 shrink-0 text-rose-500" />
                          )}
                          <span className="font-mono font-semibold text-slate-700">
                            {c.id}
                          </span>
                          <span className="truncate text-slate-800">{c.query}</span>
                        </div>
                        <div className="flex shrink-0 items-center gap-2.5">
                          <span className="rounded bg-slate-100 px-2 py-0.5 font-mono text-[10px] text-slate-600">
                            {c.intent}
                          </span>
                          <span className="font-mono font-semibold text-indigo-700">
                            {pct(c.score)}
                          </span>
                          {isOpen ? (
                            <ChevronDown className="h-4 w-4 text-slate-400" />
                          ) : (
                            <ChevronRight className="h-4 w-4 text-slate-400" />
                          )}
                        </div>
                      </button>

                      {isOpen && (
                        <div className="space-y-2 border-t border-slate-100 bg-slate-50/70 px-5 py-3 text-[11px]">
                          <div className="flex flex-wrap gap-2">
                            <span className="text-slate-500">Nodes:</span>
                            <span className="font-mono text-slate-800">
                              {c.nodes_executed.join(" → ")}
                            </span>
                          </div>
                          {c.tools_called.length > 0 && (
                            <div>
                              <span className="text-slate-500">Tools: </span>
                              <span className="font-mono text-indigo-700">
                                {c.tools_called.join(", ")}
                              </span>
                            </div>
                          )}
                          {c.guardrail_rules.length > 0 && (
                            <div>
                              <span className="text-slate-500">Guardrails: </span>
                              <span className="font-mono text-rose-700">
                                {c.guardrail_rules.join(", ")}
                              </span>
                            </div>
                          )}
                          <div className="rounded-lg border border-slate-200 bg-white p-2.5 text-slate-700">
                            {c.reply_preview}
                          </div>
                          {c.notes.length > 0 && (
                            <div className="rounded-lg border border-rose-200 bg-rose-50 p-2 text-rose-700">
                              {c.notes.join(" | ")}
                            </div>
                          )}
                        </div>
                      )}
                    </div>
                  );
                })}
              </div>
            </section>
          </>
        ) : (
          <div className="rounded-2xl border border-dashed border-slate-300 bg-white p-8 text-center text-xs text-slate-500">
            No evaluation report found yet. Click <strong>Run Deterministic Eval</strong> above to generate one.
          </div>
        )}

        {/* Live Production Observability */}
        {metrics && (
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
            <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-xs">
              <div className="mb-3 flex items-center gap-2">
                <Activity className="h-4 w-4 text-indigo-600" />
                <h2 className="text-sm font-semibold text-slate-900">
                  Live Operational Telemetry
                </h2>
              </div>
              <div className="grid grid-cols-2 gap-3 text-xs sm:grid-cols-4">
                <div className="rounded-xl bg-slate-50 p-3">
                  <div className="text-[11px] text-slate-500">Requests</div>
                  <div className="mt-0.5 text-lg font-bold text-slate-900">
                    {metrics.total_requests}
                  </div>
                </div>
                <div className="rounded-xl bg-slate-50 p-3">
                  <div className="text-[11px] text-slate-500">Errors</div>
                  <div className="mt-0.5 text-lg font-bold text-rose-600">
                    {metrics.total_errors}
                  </div>
                </div>
                <div className="rounded-xl bg-slate-50 p-3">
                  <div className="text-[11px] text-slate-500">Avg Latency</div>
                  <div className="mt-0.5 text-lg font-bold text-slate-900">
                    {metrics.avg_latency_ms}ms
                  </div>
                </div>
                <div className="rounded-xl bg-slate-50 p-3">
                  <div className="text-[11px] text-slate-500">P95 Latency</div>
                  <div className="mt-0.5 text-lg font-bold text-slate-900">
                    {metrics.p95_latency_ms}ms
                  </div>
                </div>
              </div>

              <div className="mt-4 grid grid-cols-3 gap-2 text-center text-[11px]">
                <div className="rounded-xl border border-slate-100 p-2">
                  <div className="text-slate-500">Agent Runs</div>
                  <div className="font-mono text-sm font-bold text-indigo-700">
                    {metrics.agent.total_runs}
                  </div>
                </div>
                <div className="rounded-xl border border-slate-100 p-2">
                  <div className="text-slate-500">HITL Pauses</div>
                  <div className="font-mono text-sm font-bold text-amber-700">
                    {metrics.agent.hitl_interrupts}
                  </div>
                </div>
                <div className="rounded-xl border border-slate-100 p-2">
                  <div className="text-slate-500">LLM Retries</div>
                  <div className="font-mono text-sm font-bold text-slate-800">
                    {metrics.agent.total_retries}
                  </div>
                </div>
              </div>

              {errors && (
                <div className="mt-4">
                  <div className="mb-1.5 text-[11px] font-semibold uppercase tracking-wider text-slate-500">
                    Recent Tracked Errors ({errors.total_errors})
                  </div>
                  {errors.errors.length === 0 ? (
                    <div className="rounded-xl bg-emerald-50 px-3 py-2 text-xs text-emerald-700">
                      0 server errors recorded since startup.
                    </div>
                  ) : (
                    <div className="max-h-36 space-y-1.5 overflow-y-auto">
                      {errors.errors.map((err, i) => (
                        <div
                          key={`${err.request_id}-${i}`}
                          className="rounded-lg border border-rose-200 bg-rose-50 px-2.5 py-1.5 text-[11px] text-rose-800"
                        >
                          <span className="font-mono font-semibold">
                            {err.request_id}
                          </span>{" "}
                          · {err.method} {err.path} — {err.message}
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              )}
            </section>

            {/* LangGraph & MCP Architecture Inspector */}
            <section className="space-y-4 rounded-2xl border border-slate-200 bg-white p-5 shadow-xs">
              {graph && (
                <div>
                  <div className="mb-2 flex items-center gap-2">
                    <GitBranch className="h-4 w-4 text-indigo-600" />
                    <h2 className="text-sm font-semibold text-slate-900">
                      Compiled LangGraph Topology ({graph.nodes.length} nodes ·{" "}
                      {graph.edges.length} edges)
                    </h2>
                  </div>
                  <div className="flex flex-wrap gap-1.5">
                    {graph.nodes.map((n) => (
                      <span
                        key={n}
                        className="rounded-lg bg-indigo-50 px-2.5 py-1 font-mono text-[11px] font-medium text-indigo-700 ring-1 ring-indigo-200"
                      >
                        {n}
                      </span>
                    ))}
                  </div>
                </div>
              )}

              {mcp && (
                <div className="border-t border-slate-100 pt-4">
                  <div className="mb-2 flex items-center gap-2">
                    <Plug className="h-4 w-4 text-indigo-600" />
                    <h2 className="text-sm font-semibold text-slate-900">
                      MCP v2 Server Manifest
                    </h2>
                  </div>
                  <p className="font-mono text-[11px] text-slate-500">
                    {mcp.transport}
                  </p>
                  <div className="mt-2.5 flex flex-wrap gap-1.5">
                    {mcp.tools.map((t) => (
                      <span
                        key={t.name}
                        className="rounded-lg bg-emerald-50 px-2 py-1 font-mono text-[11px] font-medium text-emerald-700 ring-1 ring-emerald-200"
                      >
                        tool:{t.name}
                      </span>
                    ))}
                    {mcp.resources.map((r) => (
                      <span
                        key={r.uri}
                        className="rounded-lg bg-sky-50 px-2 py-1 font-mono text-[11px] font-medium text-sky-700 ring-1 ring-sky-200"
                      >
                        {r.uri}
                      </span>
                    ))}
                  </div>
                  {mcp.excluded_tools.length > 0 && (
                    <p className="mt-2 text-[11px] text-amber-700">
                      Excluded for safety: {mcp.excluded_tools.join(", ")}
                    </p>
                  )}
                </div>
              )}
            </section>
          </div>
        )}
      </div>
    </div>
  );
}
