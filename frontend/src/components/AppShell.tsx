import {
  Activity,
  BookOpen,
  Bot,
  Headset,
  MessageSquareText,
  Moon,
  Sparkles,
  Sun,
} from "lucide-react";
import type { ReactNode } from "react";
import type { HealthResponse } from "../types/api";

export type NavTab = "studio" | "desk" | "knowledge" | "eval";

interface AppShellProps {
  activeTab: NavTab;
  onSelectTab: (tab: NavTab) => void;
  darkMode: boolean;
  onToggleDarkMode: () => void;
  health: HealthResponse | null;
  healthError: string | null;
  children: ReactNode;
}

const NAV_ITEMS: Array<{
  id: NavTab;
  label: string;
  sublabel: string;
  icon: typeof MessageSquareText;
}> = [
  {
    id: "studio",
    label: "Support Studio",
    sublabel: "Chat, HITL & Trace",
    icon: MessageSquareText,
  },
  {
    id: "desk",
    label: "Support Desk",
    sublabel: "Orders & Escalations",
    icon: Headset,
  },
  {
    id: "knowledge",
    label: "Knowledge Base",
    sublabel: "Hybrid RAG Search",
    icon: BookOpen,
  },
  {
    id: "eval",
    label: "Eval & Metrics",
    sublabel: "Quality & Telemetry",
    icon: Activity,
  },
];

export function AppShell({
  activeTab,
  onSelectTab,
  darkMode,
  onToggleDarkMode,
  health,
  healthError,
  children,
}: AppShellProps) {
  return (
    <div className="flex h-screen w-screen overflow-hidden bg-slate-50 text-slate-900">
      {/* Left Navigation Rail */}
      <aside className="flex w-60 shrink-0 flex-col border-r border-slate-200 bg-white">
        <div className="flex items-center gap-2.5 border-b border-slate-200 px-5 py-4">
          <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-indigo-600 text-white shadow-sm">
            <Bot className="h-5 w-5" />
          </div>
          <div className="min-w-0">
            <h1 className="truncate text-sm font-semibold tracking-tight text-slate-900">
              SupportAI Console
            </h1>
            <p className="truncate text-[11px] text-slate-500">
              LangGraph · RAG · HITL
            </p>
          </div>
        </div>

        <nav className="flex-1 space-y-1 p-3">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const isActive = activeTab === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => onSelectTab(item.id)}
                className={`flex w-full items-center gap-3 rounded-xl px-3 py-2.5 text-left transition-colors ${
                  isActive
                    ? "bg-indigo-50 text-indigo-700 ring-1 ring-indigo-200/80"
                    : "text-slate-600 hover:bg-slate-100 hover:text-slate-900"
                }`}
              >
                <Icon
                  className={`h-4 w-4 shrink-0 ${
                    isActive ? "text-indigo-600" : "text-slate-400"
                  }`}
                />
                <div className="min-w-0">
                  <div className="truncate text-sm font-medium leading-tight">
                    {item.label}
                  </div>
                  <div className="truncate text-[11px] text-slate-500">
                    {item.sublabel}
                  </div>
                </div>
              </button>
            );
          })}
        </nav>

        {/* Theme Toggle + Live Backend Health & Model Status Card */}
        <div className="space-y-2.5 border-t border-slate-200 p-3">
          <button
            type="button"
            onClick={onToggleDarkMode}
            className="flex w-full items-center justify-between rounded-xl border border-slate-200 bg-slate-50 px-3 py-2 text-xs font-medium text-slate-700 transition-colors hover:bg-slate-100"
          >
            <span className="flex items-center gap-2">
              {darkMode ? (
                <Sun className="h-3.5 w-3.5 text-amber-400" />
              ) : (
                <Moon className="h-3.5 w-3.5 text-indigo-500" />
              )}
              {darkMode ? "Light Mode" : "Dark Mode"}
            </span>
            <span className="rounded-md bg-white px-1.5 py-0.5 font-mono text-[10px] text-slate-500 ring-1 ring-slate-200">
              {darkMode ? "DARK" : "LIGHT"}
            </span>
          </button>

          <div className="rounded-xl border border-slate-200 bg-slate-50 p-3">
            <div className="flex items-center justify-between">
              <span className="text-[11px] font-medium uppercase tracking-wider text-slate-500">
                Backend API
              </span>
              <span
                className={`inline-flex items-center gap-1.5 rounded-full px-2 py-0.5 text-[11px] font-medium ${
                  health
                    ? "bg-emerald-50 text-emerald-700 ring-1 ring-emerald-200"
                    : "bg-rose-50 text-rose-700 ring-1 ring-rose-200"
                }`}
              >
                <span
                  className={`h-1.5 w-1.5 rounded-full ${
                    health ? "bg-emerald-500" : "bg-rose-500"
                  }`}
                />
                {health ? "Online" : "Offline"}
              </span>
            </div>

            {health ? (
              <div className="mt-2 space-y-1">
                <div className="flex items-center gap-1.5 text-xs font-medium text-slate-700">
                  <Sparkles className="h-3.5 w-3.5 text-indigo-500" />
                  <span className="truncate font-mono text-[11px]">
                    {health.gemini_model}
                  </span>
                </div>
                <p className="text-[11px] text-slate-500">
                  Env: <span className="font-medium">{health.app_env}</span>
                </p>
              </div>
            ) : (
              <p className="mt-2 text-[11px] text-rose-600">
                {healthError || "Connecting to FastAPI on :8000..."}
              </p>
            )}
          </div>
        </div>
      </aside>

      {/* Main Content Surface */}
      <main className="flex min-w-0 flex-1 flex-col overflow-hidden">
        {children}
      </main>
    </div>
  );
}
