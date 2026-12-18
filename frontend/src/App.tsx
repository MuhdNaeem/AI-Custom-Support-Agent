import { useEffect, useState } from "react";
import { AppShell, type NavTab } from "./components/AppShell";
import { api } from "./lib/api";
import type { HealthResponse } from "./types/api";
import { SupportStudioView } from "./views/SupportStudioView";

function ComingInStep2({ title, description }: { title: string; description: string }) {
  return (
    <div className="flex flex-1 items-center justify-center p-8">
      <div className="max-w-md rounded-2xl border border-dashed border-slate-300 bg-white p-8 text-center shadow-xs">
        <span className="rounded-full bg-indigo-50 px-3 py-1 text-xs font-semibold text-indigo-700">
          Phase 6 · Step 2
        </span>
        <h2 className="mt-3 text-base font-semibold text-slate-900">{title}</h2>
        <p className="mt-1.5 text-xs leading-relaxed text-slate-500">
          {description}
        </p>
      </div>
    </div>
  );
}

export default function App() {
  const [activeTab, setActiveTab] = useState<NavTab>("studio");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    const poll = async () => {
      try {
        const res = await api.getHealth();
        if (active) {
          setHealth(res);
          setHealthError(null);
        }
      } catch (err) {
        if (active) {
          setHealth(null);
          setHealthError(err instanceof Error ? err.message : "Backend unreachable");
        }
      }
    };
    poll();
    const timer = window.setInterval(poll, 15000);
    return () => {
      active = false;
      window.clearInterval(timer);
    };
  }, []);

  return (
    <AppShell
      activeTab={activeTab}
      onSelectTab={setActiveTab}
      health={health}
      healthError={healthError}
    >
      {activeTab === "studio" && <SupportStudioView />}
      {activeTab === "desk" && (
        <ComingInStep2
          title="Support Desk — Orders & Escalations"
          description="Coming in Step 2: live Orders table, Escalated Tickets queue, inline status/priority updates, and Create Ticket modal."
        />
      )}
      {activeTab === "knowledge" && (
        <ComingInStep2
          title="Knowledge Base & Hybrid RAG Playground"
          description="Coming in Step 2: ChromaDB stats, 1-click re-ingestion, and live Hybrid vs. Vector-only similarity search."
        />
      )}
      {activeTab === "eval" && (
        <ComingInStep2
          title="Evaluation & Observability Dashboard"
          description="Coming in Step 2: Phase 5 evaluation KPIs, category pass-rate charts, live HTTP/agent telemetry, and LangGraph / MCP inspector."
        />
      )}
    </AppShell>
  );
}
