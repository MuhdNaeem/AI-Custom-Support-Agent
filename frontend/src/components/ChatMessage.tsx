import {
  BookOpen,
  Bot,
  ChevronDown,
  ChevronUp,
  ShieldAlert,
  User,
  Wrench,
} from "lucide-react";
import { useState } from "react";
import type { Citation, GuardrailEvent, ToolCallRecord } from "../types/api";

export interface UiChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  createdAt?: string;
  intent?: string;
  nodesExecuted?: string[];
  toolCalls?: ToolCallRecord[];
  citations?: Citation[];
  guardrailEvents?: GuardrailEvent[];
  requiresApproval?: boolean;
}

function renderFormattedInline(text: string) {
  // Lightweight inline Markdown formatting for **bold** and `code`
  const parts = text.split(/(\*\*[^*]+\*\*|`[^`]+`)/g);
  return parts.map((part, idx) => {
    if (part.startsWith("**") && part.endsWith("**")) {
      return (
        <strong key={idx} className="font-semibold text-slate-900">
          {part.slice(2, -2)}
        </strong>
      );
    }
    if (part.startsWith("`") && part.endsWith("`")) {
      return (
        <code
          key={idx}
          className="rounded bg-slate-100 px-1.5 py-0.5 font-mono text-[12px] text-indigo-700"
        >
          {part.slice(1, -1)}
        </code>
      );
    }
    return <span key={idx}>{part}</span>;
  });
}

function FormattedMessageBody({
  content,
  isUser,
}: {
  content: string;
  isUser: boolean;
}) {
  if (isUser) {
    return <p className="whitespace-pre-wrap text-sm leading-relaxed">{content}</p>;
  }

  const lines = content.split("\n");
  return (
    <div className="space-y-1.5 text-sm leading-relaxed text-slate-800">
      {lines.map((line, idx) => {
        const trimmed = line.trim();
        if (!trimmed) return <div key={idx} className="h-1" />;
        if (trimmed.startsWith("- ") || trimmed.startsWith("* ")) {
          return (
            <div key={idx} className="flex gap-2 pl-1">
              <span className="mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full bg-indigo-400" />
              <span>{renderFormattedInline(trimmed.slice(2))}</span>
            </div>
          );
        }
        return <p key={idx}>{renderFormattedInline(trimmed)}</p>;
      })}
    </div>
  );
}

export function ChatMessage({ message }: { message: UiChatMessage }) {
  const isUser = message.role === "user";
  const [expandedCitation, setExpandedCitation] = useState<number | null>(null);

  return (
    <div className={`flex gap-3 ${isUser ? "flex-row-reverse" : "flex-row"}`}>
      <div
        className={`flex h-8 w-8 shrink-0 items-center justify-center rounded-full shadow-xs ${
          isUser
            ? "bg-slate-800 text-white"
            : "bg-indigo-600 text-white"
        }`}
      >
        {isUser ? <User className="h-4 w-4" /> : <Bot className="h-4 w-4" />}
      </div>

      <div
        className={`flex max-w-[82%] flex-col gap-2 ${
          isUser ? "items-end" : "items-start"
        }`}
      >
        <div
          className={`rounded-2xl px-4 py-3 shadow-xs ${
            isUser
              ? "rounded-tr-sm bg-indigo-600 text-white"
              : "rounded-tl-sm border border-slate-200 bg-white text-slate-800"
          }`}
        >
          <FormattedMessageBody content={message.content} isUser={isUser} />
        </div>

        {/* Assistant Metadata Pills: Tools & Guardrails */}
        {!isUser &&
          ((message.toolCalls && message.toolCalls.length > 0) ||
            (message.guardrailEvents && message.guardrailEvents.length > 0)) && (
            <div className="flex flex-wrap items-center gap-1.5">
              {message.toolCalls?.map((tc, i) => (
                <span
                  key={`${tc.name}-${i}`}
                  className="inline-flex items-center gap-1 rounded-full border border-slate-200 bg-white px-2.5 py-0.5 font-mono text-[11px] text-slate-600"
                >
                  <Wrench className="h-3 w-3 text-indigo-500" />
                  {tc.name}
                </span>
              ))}
              {message.guardrailEvents?.map((ge, i) => (
                <span
                  key={`${ge.rule}-${i}`}
                  className={`inline-flex items-center gap-1 rounded-full px-2.5 py-0.5 text-[11px] font-medium ${
                    ge.action === "blocked"
                      ? "bg-rose-50 text-rose-700 ring-1 ring-rose-200"
                      : "bg-amber-50 text-amber-700 ring-1 ring-amber-200"
                  }`}
                >
                  <ShieldAlert className="h-3 w-3" />
                  {ge.stage}: {ge.rule} ({ge.action})
                </span>
              ))}
            </div>
          )}

        {/* Clickable RAG Citations */}
        {!isUser && message.citations && message.citations.length > 0 && (
          <div className="w-full space-y-1.5">
            <div className="flex flex-wrap gap-1.5">
              {message.citations.map((cit, idx) => {
                const isOpen = expandedCitation === idx;
                return (
                  <button
                    key={`${cit.source}-${cit.section}-${idx}`}
                    type="button"
                    onClick={() => setExpandedCitation(isOpen ? null : idx)}
                    className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1 text-left text-[11px] transition-colors ${
                      isOpen
                        ? "border-indigo-300 bg-indigo-50 text-indigo-800"
                        : "border-slate-200 bg-white text-slate-600 hover:border-indigo-200 hover:bg-indigo-50/50"
                    }`}
                  >
                    <BookOpen className="h-3 w-3 shrink-0 text-indigo-500" />
                    <span className="font-medium">{cit.source}</span>
                    {cit.section && (
                      <span className="text-slate-400">· {cit.section}</span>
                    )}
                    <span className="rounded bg-slate-100 px-1 font-mono text-[10px] text-slate-600">
                      {(cit.score * 100).toFixed(0)}%
                    </span>
                    {isOpen ? (
                      <ChevronUp className="h-3 w-3" />
                    ) : (
                      <ChevronDown className="h-3 w-3" />
                    )}
                  </button>
                );
              })}
            </div>

            {expandedCitation !== null && message.citations[expandedCitation] && (
              <div className="rounded-xl border border-indigo-200 bg-indigo-50/60 p-3 text-xs text-slate-700">
                <div className="mb-1 flex items-center justify-between font-medium text-indigo-900">
                  <span>
                    {message.citations[expandedCitation].title ||
                      message.citations[expandedCitation].source}{" "}
                    — {message.citations[expandedCitation].section}
                  </span>
                  <span className="font-mono text-[11px] text-indigo-600">
                    category: {message.citations[expandedCitation].category}
                  </span>
                </div>
                <p className="leading-relaxed text-slate-700">
                  {message.citations[expandedCitation].snippet}
                </p>
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
