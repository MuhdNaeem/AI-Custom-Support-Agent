import { AlertTriangle, CheckCircle2, Loader2, XCircle } from "lucide-react";
import { useState } from "react";
import type { PendingAction } from "../types/api";

interface HitlApprovalCardProps {
  pendingAction: PendingAction;
  submitting: boolean;
  onDecision: (approved: boolean, comment?: string) => Promise<void>;
}

export function HitlApprovalCard({
  pendingAction,
  submitting,
  onDecision,
}: HitlApprovalCardProps) {
  const [comment, setComment] = useState("");

  return (
    <div className="rounded-2xl border-2 border-amber-300 bg-amber-50/90 p-4 shadow-sm">
      <div className="flex items-start gap-3">
        <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-amber-500 text-white">
          <AlertTriangle className="h-5 w-5" />
        </div>
        <div className="min-w-0 flex-1">
          <div className="flex flex-wrap items-center gap-2">
            <h3 className="text-sm font-semibold text-amber-950">
              Human-in-the-Loop Approval Required
            </h3>
            <span className="rounded-full bg-amber-200/80 px-2 py-0.5 font-mono text-[11px] font-medium text-amber-900">
              {pendingAction.action}
            </span>
          </div>

          <p className="mt-1 text-xs leading-relaxed text-amber-900/90">
            LangGraph paused execution before mutating the database. Confirm or
            reject cancelling this order:
          </p>

          <div className="mt-3 grid grid-cols-1 gap-2 rounded-xl border border-amber-200 bg-white/90 p-3 text-xs sm:grid-cols-3">
            <div>
              <span className="text-[11px] text-slate-500">Order ID</span>
              <div className="font-mono font-semibold text-slate-900">
                {pendingAction.order_id}
              </div>
            </div>
            <div>
              <span className="text-[11px] text-slate-500">Total Amount</span>
              <div className="font-semibold text-slate-900">
                ${pendingAction.total_amount.toFixed(2)}
              </div>
            </div>
            <div className="sm:col-span-1">
              <span className="text-[11px] text-slate-500">Items</span>
              <div className="truncate font-medium text-slate-800" title={pendingAction.items_summary}>
                {pendingAction.items_summary}
              </div>
            </div>
          </div>

          <div className="mt-3 flex flex-col gap-2 sm:flex-row sm:items-center">
            <input
              type="text"
              value={comment}
              onChange={(e) => setComment(e.target.value)}
              disabled={submitting}
              placeholder="Optional note or cancellation reason..."
              className="flex-1 rounded-xl border border-amber-200 bg-white px-3 py-2 text-xs text-slate-800 placeholder:text-slate-400 focus:border-amber-400 focus:outline-none"
            />
            <div className="flex items-center gap-2">
              <button
                type="button"
                disabled={submitting}
                onClick={() => onDecision(true, comment.trim() || undefined)}
                className="inline-flex items-center gap-1.5 rounded-xl bg-emerald-600 px-3.5 py-2 text-xs font-semibold text-white shadow-xs transition-colors hover:bg-emerald-700 disabled:opacity-50"
              >
                {submitting ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                ) : (
                  <CheckCircle2 className="h-3.5 w-3.5" />
                )}
                Approve Cancellation
              </button>
              <button
                type="button"
                disabled={submitting}
                onClick={() => onDecision(false, comment.trim() || undefined)}
                className="inline-flex items-center gap-1.5 rounded-xl border border-rose-300 bg-white px-3.5 py-2 text-xs font-semibold text-rose-700 transition-colors hover:bg-rose-50 disabled:opacity-50"
              >
                <XCircle className="h-3.5 w-3.5" />
                Reject &amp; Keep
              </button>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
