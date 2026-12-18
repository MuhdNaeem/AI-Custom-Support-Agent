import {
  ArrowRight,
  Brain,
  ChevronDown,
  ChevronRight,
  Cpu,
  Database,
  RefreshCw,
  ShieldAlert,
  Wrench,
} from "lucide-react";
import { useState } from "react";
import type {
  ConversationStateResponse,
  GuardrailEvent,
  ToolCallRecord,
} from "../types/api";

export interface ActiveTraceData {
  intent?: string;
  model?: string;
  nodesExecuted: string[];
  retryCount: number;
  toolCalls: ToolCallRecord[];
  guardrailEvents: GuardrailEvent[];
  memorySummary?: string | null;
  requiresApproval: boolean;
}

interface TraceDrawerProps {
  trace: ActiveTraceData | null;
  threadState: ConversationStateResponse | null;
}

const NODE_STYLE: Record<string, string> = {
  guardrail_check: "bg-sky-50 text-sky-700 ring-sky-200",
  classify_intent: "bg-indigo-50 text-indigo-700 ring-indigo-200",
  retrieve_policy: "bg-violet-50 text-violet-700 ring-violet-200",
  handle_escalation: "bg-amber-50 text-amber-800 ring-amber-200",
  agent_reason: "bg-emerald-50 text-emerald-700 ring-emerald-200",
  execute_tools: "bg-blue-50 text-blue-700 ring-blue-200",
  error_fallback: "bg-rose-50 text-rose-700 ring-rose-200",
};

export function TraceDrawer({ trace, threadState }: TraceDrawerProps) {
  const [expandedTool, setExpandedTool] = useState<number | null>(0);

  const nodes =
    trace?.nodesExecuted.length
      ? trace.nodesExecuted
      : threadState?.nodes_executed ?? [];
  const intent = trace?.intent ?? threadState?.intent ?? null;
  const memorySummary = trace?.memorySummary ?? threadState?.memory_summary ?? null;

  return (
    <aside className="flex w-88 shrink-0 flex-col border-l border-slate-200 bg-white">
      <div className="flex items-center justify-between border-b border-slate-200 px-4 py-3.5">
        <div className="flex items-center gap-2">
          <Cpu className="h-4 w-4 text-indigo-600" />
          <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-700">
            LangGraph Execution Trace
          </h2>
        </div>
        {trace && trace.retryCount > 0 && (
          <span className="inline-flex items-center gap-1 rounded-full bg-amber-50 px-2 py-0.5 text-[11px] font-medium text-amber-700 ring-1 ring-amber-200">
            <RefreshCw className="h-3 w-3" />
            {trace.retryCount} retry
          </span>
        )}
      </div>

      <div className="flex-1 space-y-4 overflow-y-auto p-4">
        {!trace && !threadState?.has_checkpoint ? (
          <div className="rounded-xl border border-dashed border-slate-200 bg-slate-50/70 p-5 text-center">
            <Cpu className="mx-auto h-7 w-7 text-slate-300" />
            <p className="mt-2 text-xs font-medium text-slate-600">
              No execution trace yet
            </p>
            <p className="mt-1 text-[11px] text-slate-400">
              Send a message to inspect intent classification, LangGraph nodes,
              tool executions, guardrails, and SQLite checkpoints live.
            </p>
          </div>
        ) : (
          <>
            {/* Intent & Model Summary */}
            <section className="rounded-xl border border-slate-200 bg-slate-50/70 p-3">
              <div className="flex items-center justify-between">
                <span className="text-[11px] font-medium text-slate-500">
                  Detected Intent
                </span>
                <span className="rounded-full bg-indigo-100 px-2.5 py-0.5 font-mono text-[11px] font-semibold text-indigo-800">
                  {intent || "—"}
                </span>
              </div>
              {trace?.model && (
                <div className="mt-2 flex items-center justify-between text-[11px]">
                  <span className="text-slate-500">Active Model</span>
                  <span className="font-mono text-slate-700">{trace.model}</span>
                </div>
              )}
              {(trace?.requiresApproval || threadState?.requires_approval) && (
                <div className="mt-2 rounded-lg bg-amber-100/80 px-2.5 py-1.5 text-[11px] font-medium text-amber-900">
                  Graph paused on HITL interrupt() — awaiting approval
                </div>
              )}
            </section>

            {/* LangGraph Node Flow */}
            <section>
              <h3 className="mb-2 text-[11px] font-semibold uppercase tracking-wider text-slate-500">
                Nodes Executed ({nodes.length})
              </h3>
              {nodes.length === 0 ? (
                <p className="text-xs text-slate-400">None recorded</p>
              ) : (
                <div className="flex flex-wrap items-center gap-1.5">
                  {nodes.map((node, idx) => (
                    <div key={`${node}-${idx}`} className="flex items-center gap-1.5">
                      <span
                        className={`rounded-lg px-2 py-1 font-mono text-[11px] font-medium ring-1 ${
                          NODE_STYLE[node] ||
                          "bg-slate-100 text-slate-700 ring-slate-200"
                        }`}
                      >
                        {node}
                      </span>
                      {idx < nodes.length - 1 && (
                        <ArrowRight className="h-3 w-3 text-slate-300" />
                      )}
                    </div>
                  ))}
                </div>
              )}
            </section>

            {/* Tool Executions */}
            <section>
              <h3 className="mb-2 flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-slate-500">
                <Wrench className="h-3.5 w-3.5 text-slate-400" />
                Tool Calls ({trace?.toolCalls.length ?? 0})
              </h3>
              {!trace?.toolCalls.length ? (
                <p className="rounded-xl border border-slate-100 bg-slate-50 px-3 py-2 text-xs text-slate-400">
                  No business tools invoked on this turn.
                </p>
              ) : (
                <div className="space-y-2">
                  {trace.toolCalls.map((tc, idx) => {
                    const isOpen = expandedTool === idx;
                    return (
                      <div
                        key={`${tc.name}-${idx}`}
                        className="overflow-hidden rounded-xl border border-slate-200 bg-white"
                      >
                        <button
                          type="button"
                          onClick={() => setExpandedTool(isOpen ? null : idx)}
                          className="flex w-full items-center justify-between bg-slate-50/70 px-3 py-2 text-left text-xs font-medium text-slate-800 hover:bg-slate-100/70"
                        >
                          <span className="font-mono text-[11px] text-indigo-700">
                            {tc.name}
                          </span>
                          {isOpen ? (
                            <ChevronDown className="h-3.5 w-3.5 text-slate-400" />
                          ) : (
                            <ChevronRight className="h-3.5 w-3.5 text-slate-400" />
                          )}
                        </button>
                        {isOpen && (
                          <div className="space-y-2 border-t border-slate-200 p-2.5 text-[11px]">
                            <div>
                              <span className="font-medium text-slate-500">
                                Arguments
                              </span>
                              <pre className="mt-1 max-h-32 overflow-auto rounded-lg bg-slate-900 p-2 font-mono text-[10px] text-slate-100">
                                {JSON.stringify(tc.arguments, null, 2)}
                              </pre>
                            </div>
                            <div>
                              <span className="font-medium text-slate-500">
                                Result
                              </span>
                              <pre className="mt-1 max-h-44 overflow-auto rounded-lg bg-slate-900 p-2 font-mono text-[10px] text-emerald-200">
                                {JSON.stringify(tc.result, null, 2)}
                              </pre>
                            </div>
                          </div>
                        )}
                      </div>
                    );
                  })}
                </div>
              )}
            </section>

            {/* Guardrail Events */}
            {trace && trace.guardrailEvents.length > 0 && (
              <section>
                <h3 className="mb-2 flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-slate-500">
                  <ShieldAlert className="h-3.5 w-3.5 text-rose-500" />
                  Guardrail Events ({trace.guardrailEvents.length})
                </h3>
                <div className="space-y-2">
                  {trace.guardrailEvents.map((ge, idx) => (
                    <div
                      key={`${ge.rule}-${idx}`}
                      className={`rounded-xl border p-2.5 text-xs ${
                        ge.action === "blocked"
                          ? "border-rose-200 bg-rose-50/70 text-rose-900"
                          : "border-amber-200 bg-amber-50/70 text-amber-900"
                      }`}
                    >
                      <div className="flex items-center justify-between font-mono text-[11px] font-semibold">
                        <span>{ge.rule}</span>
                        <span className="uppercase">{ge.action}</span>
                      </div>
                      <p className="mt-1 text-[11px] opacity-90">{ge.detail}</p>
                    </div>
                  ))}
                </div>
              </section>
            )}

            {/* Checkpoint & Conversation Memory */}
            {threadState && threadState.has_checkpoint && (
              <section className="rounded-xl border border-slate-200 bg-slate-50/70 p-3">
                <h3 className="mb-2 flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-slate-500">
                  <Database className="h-3.5 w-3.5 text-slate-400" />
                  SQLite Checkpoint &amp; Memory
                </h3>
                <div className="space-y-1.5 text-[11px]">
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-slate-500">Checkpoint ID</span>
                    <span className="truncate font-mono text-[10px] text-slate-700">
                      {threadState.checkpoint_id?.slice(0, 18) || "—"}
                    </span>
                  </div>
                  {threadState.remembered_order_ids.length > 0 && (
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-slate-500">Recalled Orders</span>
                      <span className="font-mono text-indigo-700">
                        {threadState.remembered_order_ids.join(", ")}
                      </span>
                    </div>
                  )}
                  {memorySummary && (
                    <div className="mt-2 rounded-lg border border-slate-200 bg-white p-2 text-[11px] text-slate-600">
                      <div className="mb-1 flex items-center gap-1 font-medium text-slate-700">
                        <Brain className="h-3 w-3 text-indigo-500" />
                        Rolling Memory Summary
                      </div>
                      <p className="leading-relaxed">{memorySummary}</p>
                    </div>
                  )}
                </div>
              </section>
            )}
          </>
        )}
      </div>
    </aside>
  );
}
