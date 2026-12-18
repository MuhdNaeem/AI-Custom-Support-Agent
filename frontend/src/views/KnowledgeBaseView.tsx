import {
  BookOpen,
  Database,
  FileText,
  Loader2,
  RefreshCw,
  Search,
  Sparkles,
} from "lucide-react";
import { useCallback, useEffect, useState } from "react";
import { api } from "../lib/api";
import type {
  KnowledgeSearchResponse,
  KnowledgeStatsResponse,
} from "../types/api";

const SAMPLE_QUERIES = [
  "Is there a 15% restocking fee if accessories are missing?",
  "How many days to report a DOA damaged monitor?",
  "How long do PayPal refunds take?",
  "When do you escalate billing disputes over $500?",
];

export function KnowledgeBaseView() {
  const [stats, setStats] = useState<KnowledgeStatsResponse | null>(null);
  const [query, setQuery] = useState(SAMPLE_QUERIES[0]);
  const [category, setCategory] = useState<string>("");
  const [topK, setTopK] = useState<number>(4);
  const [useHybrid, setUseHybrid] = useState<boolean>(true);
  const [searchResult, setSearchResult] = useState<KnowledgeSearchResponse | null>(null);
  const [searching, setSearching] = useState(false);
  const [ingesting, setIngesting] = useState(false);
  const [notice, setNotice] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const loadStats = useCallback(async () => {
    try {
      const s = await api.getKnowledgeStats();
      setStats(s);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load ChromaDB stats.");
    }
  }, []);

  const runSearch = useCallback(
    async (overrideQuery?: string, overrideCat?: string) => {
      const q = (overrideQuery ?? query).trim();
      const cat = overrideCat !== undefined ? overrideCat : category;
      if (!q) return;
      setSearching(true);
      setError(null);
      try {
        const res = await api.searchKnowledge({
          query: q,
          top_k: topK,
          category: cat || null,
          use_hybrid: useHybrid,
        });
        setSearchResult(res);
      } catch (err) {
        setError(err instanceof Error ? err.message : "Search failed.");
      } finally {
        setSearching(false);
      }
    },
    [query, category, topK, useHybrid]
  );

  useEffect(() => {
    loadStats();
    runSearch(SAMPLE_QUERIES[0], "");
  }, [loadStats]);

  const handleReingest = async () => {
    setIngesting(true);
    setError(null);
    setNotice(null);
    try {
      const res = await api.ingestKnowledge(true);
      setNotice(
        `Re-indexed ${res.documents_processed} policy documents into ${res.chunks_indexed} chunks.`
      );
      await loadStats();
      await runSearch();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Ingestion failed.");
    } finally {
      setIngesting(false);
    }
  };

  return (
    <div className="flex-1 overflow-y-auto p-6">
      <div className="mx-auto max-w-6xl space-y-6">
        {/* Header */}
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h1 className="text-lg font-semibold text-slate-900">
              Knowledge Base &amp; Hybrid RAG Playground
            </h1>
            <p className="text-xs text-slate-500">
              Explore ChromaDB policy chunks, compare Hybrid vs. Vector-only similarity, and filter by metadata category.
            </p>
          </div>
          <button
            type="button"
            onClick={handleReingest}
            disabled={ingesting}
            className="inline-flex items-center gap-1.5 rounded-xl bg-indigo-600 px-3.5 py-2 text-xs font-semibold text-white shadow-xs hover:bg-indigo-700 disabled:opacity-50"
          >
            {ingesting ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : (
              <RefreshCw className="h-3.5 w-3.5" />
            )}
            Re-ingest Policies
          </button>
        </div>

        {notice && (
          <div className="rounded-xl border border-emerald-200 bg-emerald-50 px-4 py-2.5 text-xs text-emerald-800">
            {notice}
          </div>
        )}
        {error && (
          <div className="rounded-xl border border-rose-200 bg-rose-50 px-4 py-2.5 text-xs text-rose-700">
            {error}
          </div>
        )}

        {/* Vector Store Overview */}
        {stats && (
          <div className="grid grid-cols-2 gap-4 sm:grid-cols-4">
            <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-xs">
              <div className="flex items-center gap-1.5 text-xs font-medium text-slate-500">
                <Database className="h-3.5 w-3.5 text-indigo-500" />
                Indexed Chunks
              </div>
              <div className="mt-1 text-2xl font-bold text-slate-900">
                {stats.total_chunks}
              </div>
              <div className="mt-0.5 font-mono text-[10px] text-slate-400">
                {stats.collection_name}
              </div>
            </div>
            <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-xs">
              <div className="flex items-center gap-1.5 text-xs font-medium text-slate-500">
                <FileText className="h-3.5 w-3.5 text-indigo-500" />
                Policy Documents
              </div>
              <div className="mt-1 text-2xl font-bold text-slate-900">
                {Object.keys(stats.sources).length}
              </div>
              <div className="mt-0.5 text-[10px] text-slate-400">
                {Object.keys(stats.categories).length} metadata categories
              </div>
            </div>
            <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-xs sm:col-span-2">
              <div className="flex items-center gap-1.5 text-xs font-medium text-slate-500">
                <Sparkles className="h-3.5 w-3.5 text-indigo-500" />
                Local Embedding Model (Free)
              </div>
              <div className="mt-1 font-mono text-base font-semibold text-slate-900">
                {stats.embedding_model}
              </div>
              <div className="mt-0.5 font-mono text-[10px] text-slate-400">
                Persisted at {stats.persist_dir}
              </div>
            </div>
          </div>
        )}

        {/* Main Playground Layout */}
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
          {/* Left: Categories & Sources */}
          <div className="space-y-4 lg:col-span-4">
            <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-xs">
              <h2 className="mb-3 text-xs font-semibold uppercase tracking-wider text-slate-500">
                Filter by Category
              </h2>
              <div className="flex flex-wrap gap-1.5">
                <button
                  type="button"
                  onClick={() => {
                    setCategory("");
                    runSearch(query, "");
                  }}
                  className={`rounded-lg px-2.5 py-1 text-xs font-medium ${
                    category === ""
                      ? "bg-indigo-600 text-white"
                      : "bg-slate-100 text-slate-700 hover:bg-slate-200"
                  }`}
                >
                  All ({stats?.total_chunks ?? 0})
                </button>
                {stats &&
                  Object.entries(stats.categories).map(([cat, count]) => (
                    <button
                      key={cat}
                      type="button"
                      onClick={() => {
                        setCategory(cat);
                        runSearch(query, cat);
                      }}
                      className={`rounded-lg px-2.5 py-1 text-xs font-medium capitalize ${
                        category === cat
                          ? "bg-indigo-600 text-white"
                          : "bg-slate-100 text-slate-700 hover:bg-slate-200"
                      }`}
                    >
                      {cat} ({count})
                    </button>
                  ))}
              </div>
            </div>

            <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-xs">
              <h2 className="mb-3 text-xs font-semibold uppercase tracking-wider text-slate-500">
                Indexed Policy Files
              </h2>
              <ul className="space-y-2 text-xs">
                {stats &&
                  Object.entries(stats.sources).map(([src, count]) => (
                    <li
                      key={src}
                      className="flex items-center justify-between rounded-lg bg-slate-50 px-2.5 py-1.5"
                    >
                      <span className="flex items-center gap-1.5 truncate font-mono text-[11px] text-slate-700">
                        <BookOpen className="h-3.5 w-3.5 shrink-0 text-indigo-500" />
                        {src}
                      </span>
                      <span className="rounded bg-white px-1.5 py-0.5 text-[10px] font-medium text-slate-500 ring-1 ring-slate-200">
                        {count} chunks
                      </span>
                    </li>
                  ))}
              </ul>
            </div>
          </div>

          {/* Right: Interactive Search & Scored Results */}
          <div className="space-y-4 lg:col-span-8">
            <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-xs">
              <form
                onSubmit={(e) => {
                  e.preventDefault();
                  runSearch();
                }}
                className="space-y-3"
              >
                <div className="flex gap-2">
                  <div className="relative flex-1">
                    <Search className="pointer-events-none absolute top-2.5 left-3 h-4 w-4 text-slate-400" />
                    <input
                      type="text"
                      value={query}
                      onChange={(e) => setQuery(e.target.value)}
                      placeholder="Search company policies..."
                      className="w-full rounded-xl border border-slate-300 bg-slate-50 py-2 pr-3 pl-9 text-sm text-slate-900 focus:border-indigo-500 focus:bg-white focus:outline-none"
                    />
                  </div>
                  <button
                    type="submit"
                    disabled={searching}
                    className="inline-flex items-center gap-1.5 rounded-xl bg-indigo-600 px-4 py-2 text-xs font-semibold text-white hover:bg-indigo-700 disabled:opacity-50"
                  >
                    {searching ? (
                      <Loader2 className="h-3.5 w-3.5 animate-spin" />
                    ) : (
                      <Search className="h-3.5 w-3.5" />
                    )}
                    Search
                  </button>
                </div>

                <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                  <div className="flex flex-wrap items-center gap-3">
                    <label className="inline-flex cursor-pointer items-center gap-2 font-medium text-slate-700">
                      <input
                        type="checkbox"
                        checked={useHybrid}
                        onChange={(e) => setUseHybrid(e.target.checked)}
                        className="h-3.5 w-3.5 rounded accent-indigo-600"
                      />
                      Hybrid Retrieval (0.75 vector + 0.25 keyword)
                    </label>
                    <label className="inline-flex items-center gap-1.5 text-slate-600">
                      Top K:
                      <select
                        value={topK}
                        onChange={(e) => setTopK(Number(e.target.value))}
                        className="rounded-lg border border-slate-200 bg-slate-50 px-2 py-1 text-xs"
                      >
                        {[2, 3, 4, 6].map((k) => (
                          <option key={k} value={k}>
                            {k}
                          </option>
                        ))}
                      </select>
                    </label>
                  </div>
                </div>

                <div className="flex flex-wrap gap-1.5 pt-1">
                  {SAMPLE_QUERIES.map((sample) => (
                    <button
                      key={sample}
                      type="button"
                      onClick={() => {
                        setQuery(sample);
                        runSearch(sample, category);
                      }}
                      className="rounded-full border border-slate-200 bg-slate-50 px-2.5 py-1 text-[11px] text-slate-600 hover:border-indigo-300 hover:text-indigo-700"
                    >
                      {sample}
                    </button>
                  ))}
                </div>
              </form>
            </div>

            {/* Results */}
            <div className="space-y-3">
              {searchResult?.results.map((chunk, idx) => (
                <div
                  key={chunk.id}
                  className="rounded-2xl border border-slate-200 bg-white p-4 shadow-xs"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-center gap-2">
                      <span className="flex h-6 w-6 items-center justify-center rounded-lg bg-indigo-600 font-mono text-[11px] font-bold text-white">
                        #{idx + 1}
                      </span>
                      <div>
                        <span className="font-mono text-xs font-semibold text-slate-900">
                          {chunk.source}
                        </span>
                        <span className="mx-1.5 text-slate-300">/</span>
                        <span className="text-xs font-medium text-indigo-700">
                          {chunk.section}
                        </span>
                      </div>
                    </div>
                    <span className="rounded-full bg-slate-100 px-2.5 py-0.5 font-mono text-[10px] font-semibold uppercase text-slate-600">
                      {chunk.category}
                    </span>
                  </div>

                  <p className="mt-2.5 whitespace-pre-wrap text-xs leading-relaxed text-slate-700">
                    {chunk.text}
                  </p>

                  {/* Score Bars */}
                  <div className="mt-3 grid grid-cols-3 gap-3 border-t border-slate-100 pt-3 text-[11px]">
                    {[
                      { label: "Final Score", value: chunk.score, color: "bg-indigo-600" },
                      {
                        label: "Semantic",
                        value: chunk.semantic_score,
                        color: "bg-sky-500",
                      },
                      {
                        label: "Keyword",
                        value: chunk.keyword_score,
                        color: "bg-emerald-500",
                      },
                    ].map((bar) => (
                      <div key={bar.label}>
                        <div className="flex items-center justify-between text-slate-500">
                          <span>{bar.label}</span>
                          <span className="font-mono font-semibold text-slate-800">
                            {(bar.value * 100).toFixed(1)}%
                          </span>
                        </div>
                        <div className="mt-1 h-1.5 w-full overflow-hidden rounded-full bg-slate-100">
                          <div
                            className={`h-full rounded-full ${bar.color}`}
                            style={{ width: `${Math.min(100, bar.value * 100)}%` }}
                          />
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              ))}
              {searchResult && searchResult.results.length === 0 && (
                <div className="rounded-2xl border border-dashed border-slate-300 bg-white p-8 text-center text-xs text-slate-400">
                  No matching policy chunks found for this query &amp; filter.
                </div>
              )}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
