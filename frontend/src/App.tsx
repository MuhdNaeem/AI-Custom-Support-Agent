import { useEffect, useState } from "react";
import { AppShell, type NavTab } from "./components/AppShell";
import { api } from "./lib/api";
import type { HealthResponse } from "./types/api";
import { EvalAndMetricsView } from "./views/EvalAndMetricsView";
import { KnowledgeBaseView } from "./views/KnowledgeBaseView";
import { SupportDeskView } from "./views/SupportDeskView";
import { SupportStudioView } from "./views/SupportStudioView";

export default function App() {
  const [activeTab, setActiveTab] = useState<NavTab>("studio");
  const [darkMode, setDarkMode] = useState<boolean>(() => {
    try {
      return window.localStorage.getItem("supportai-theme") === "dark";
    } catch {
      return false;
    }
  });
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);

  useEffect(() => {
    const root = document.documentElement;
    if (darkMode) {
      root.classList.add("dark");
    } else {
      root.classList.remove("dark");
    }
    try {
      window.localStorage.setItem("supportai-theme", darkMode ? "dark" : "light");
    } catch {
      // ignore storage restrictions
    }
  }, [darkMode]);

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
      darkMode={darkMode}
      onToggleDarkMode={() => setDarkMode((prev) => !prev)}
      health={health}
      healthError={healthError}
    >
      {activeTab === "studio" && <SupportStudioView />}
      {activeTab === "desk" && <SupportDeskView />}
      {activeTab === "knowledge" && <KnowledgeBaseView />}
      {activeTab === "eval" && <EvalAndMetricsView />}
    </AppShell>
  );
}
