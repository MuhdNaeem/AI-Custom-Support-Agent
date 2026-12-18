import {
  AlertOctagon,
  CheckCircle2,
  Package,
  Plus,
  RefreshCw,
  Ticket,
  X,
} from "lucide-react";
import { useCallback, useEffect, useState } from "react";
import { api } from "../lib/api";
import type {
  OrderRead,
  TicketCategory,
  TicketPriority,
  TicketRead,
  TicketStatus,
} from "../types/api";

const ORDER_STATUS_BADGE: Record<string, string> = {
  processing: "bg-amber-50 text-amber-800 ring-amber-200",
  shipped: "bg-sky-50 text-sky-700 ring-sky-200",
  delivered: "bg-emerald-50 text-emerald-700 ring-emerald-200",
  cancelled: "bg-slate-100 text-slate-600 ring-slate-200",
};

const TICKET_STATUS_BADGE: Record<TicketStatus, string> = {
  escalated: "bg-rose-50 text-rose-700 ring-rose-200",
  open: "bg-amber-50 text-amber-800 ring-amber-200",
  in_progress: "bg-sky-50 text-sky-700 ring-sky-200",
  resolved: "bg-emerald-50 text-emerald-700 ring-emerald-200",
};

const PRIORITY_BADGE: Record<TicketPriority, string> = {
  high: "bg-rose-100 text-rose-800",
  medium: "bg-amber-100 text-amber-800",
  low: "bg-slate-100 text-slate-700",
};

export function SupportDeskView() {
  const [orders, setOrders] = useState<OrderRead[]>([]);
  const [tickets, setTickets] = useState<TicketRead[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const [ticketStatusFilter, setTicketStatusFilter] = useState<string>("all");
  const [orderStatusFilter, setOrderStatusFilter] = useState<string>("all");
  const [updatingTicketId, setUpdatingTicketId] = useState<string | null>(null);

  // Create Ticket Modal state
  const [showCreateModal, setShowCreateModal] = useState(false);
  const [subject, setSubject] = useState("");
  const [description, setDescription] = useState("");
  const [orderId, setOrderId] = useState("");
  const [category, setCategory] = useState<TicketCategory>("damaged_item");
  const [priority, setPriority] = useState<TicketPriority>("medium");
  const [creating, setCreating] = useState(false);

  const loadData = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const [ordersData, ticketsData] = await Promise.all([
        api.listOrders(),
        api.listTickets(),
      ]);
      setOrders(ordersData);
      setTickets(ticketsData);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load support desk data.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadData();
  }, [loadData]);

  const handleUpdateTicket = async (
    ticketId: string,
    patch: { status?: TicketStatus; priority?: TicketPriority }
  ) => {
    setUpdatingTicketId(ticketId);
    setError(null);
    try {
      const updated = await api.updateTicket(ticketId, patch);
      setTickets((prev) => prev.map((t) => (t.id === ticketId ? updated : t)));
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to update ticket.");
    } finally {
      setUpdatingTicketId(null);
    }
  };

  const handleCreateTicket = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!subject.trim() || !description.trim()) return;
    setCreating(true);
    setError(null);
    try {
      await api.createTicket({
        subject: subject.trim(),
        description: description.trim(),
        order_id: orderId.trim() || null,
        category,
        priority,
      });
      setShowCreateModal(false);
      setSubject("");
      setDescription("");
      setOrderId("");
      await loadData();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to create ticket.");
    } finally {
      setCreating(false);
    }
  };

  const escalatedTickets = tickets.filter((t) => t.status === "escalated");
  const filteredTickets =
    ticketStatusFilter === "all"
      ? tickets
      : tickets.filter((t) => t.status === ticketStatusFilter);
  const filteredOrders =
    orderStatusFilter === "all"
      ? orders
      : orders.filter((o) => o.status === orderStatusFilter);

  return (
    <div className="flex-1 overflow-y-auto p-6">
      <div className="mx-auto max-w-6xl space-y-6">
        {/* Header */}
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h1 className="text-lg font-semibold text-slate-900">
              Support Desk — Orders &amp; Escalations
            </h1>
            <p className="text-xs text-slate-500">
              Monitor live SQLite orders, triage escalated tickets, and update ticket status in real time.
            </p>
          </div>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={loadData}
              disabled={loading}
              className="inline-flex items-center gap-1.5 rounded-xl border border-slate-200 bg-white px-3 py-2 text-xs font-medium text-slate-700 hover:bg-slate-50"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} />
              Refresh
            </button>
            <button
              type="button"
              onClick={() => setShowCreateModal(true)}
              className="inline-flex items-center gap-1.5 rounded-xl bg-indigo-600 px-3.5 py-2 text-xs font-semibold text-white shadow-xs hover:bg-indigo-700"
            >
              <Plus className="h-3.5 w-3.5" />
              New Ticket
            </button>
          </div>
        </div>

        {error && (
          <div className="rounded-xl border border-rose-200 bg-rose-50 px-4 py-2.5 text-xs text-rose-700">
            {error}
          </div>
        )}

        {/* KPI Cards */}
        <div className="grid grid-cols-2 gap-4 sm:grid-cols-4">
          <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-xs">
            <div className="text-xs font-medium text-slate-500">Total Orders</div>
            <div className="mt-1 text-2xl font-bold text-slate-900">{orders.length}</div>
            <div className="mt-1 text-[11px] text-slate-400">
              {orders.filter((o) => o.cancellable).length} cancellable (processing)
            </div>
          </div>
          <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-xs">
            <div className="text-xs font-medium text-slate-500">Total Tickets</div>
            <div className="mt-1 text-2xl font-bold text-slate-900">{tickets.length}</div>
            <div className="mt-1 text-[11px] text-slate-400">
              {tickets.filter((t) => t.status === "open").length} open
            </div>
          </div>
          <div className="rounded-2xl border border-rose-200 bg-rose-50/50 p-4 shadow-xs">
            <div className="text-xs font-medium text-rose-700">Escalated Queue</div>
            <div className="mt-1 text-2xl font-bold text-rose-700">
              {escalatedTickets.length}
            </div>
            <div className="mt-1 text-[11px] text-rose-600">
              Awaiting human specialist
            </div>
          </div>
          <div className="rounded-2xl border border-emerald-200 bg-emerald-50/50 p-4 shadow-xs">
            <div className="text-xs font-medium text-emerald-700">Resolved Tickets</div>
            <div className="mt-1 text-2xl font-bold text-emerald-700">
              {tickets.filter((t) => t.status === "resolved").length}
            </div>
            <div className="mt-1 text-[11px] text-emerald-600">
              Closed by support team
            </div>
          </div>
        </div>

        {/* Escalated Queue Alert Section */}
        {escalatedTickets.length > 0 && (
          <section className="rounded-2xl border border-rose-200 bg-rose-50/70 p-4">
            <div className="mb-3 flex items-center gap-2">
              <AlertOctagon className="h-4 w-4 text-rose-600" />
              <h2 className="text-sm font-semibold text-rose-950">
                Escalated Tickets Requiring Human Attention ({escalatedTickets.length})
              </h2>
            </div>
            <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
              {escalatedTickets.map((t) => (
                <div
                  key={t.id}
                  className="flex flex-col justify-between gap-3 rounded-xl border border-rose-200 bg-white p-3.5 shadow-xs"
                >
                  <div>
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-mono text-xs font-semibold text-rose-700">
                        {t.id}
                      </span>
                      <div className="flex items-center gap-1.5">
                        {t.order_id && (
                          <span className="rounded bg-slate-100 px-1.5 py-0.5 font-mono text-[10px] text-slate-700">
                            {t.order_id}
                          </span>
                        )}
                        <span className="rounded-full bg-rose-100 px-2 py-0.5 text-[10px] font-semibold uppercase text-rose-800">
                          {t.priority}
                        </span>
                      </div>
                    </div>
                    <h3 className="mt-1 text-xs font-semibold text-slate-900">
                      {t.subject}
                    </h3>
                    <p className="mt-1 line-clamp-2 text-[11px] leading-relaxed text-slate-600">
                      {t.description}
                    </p>
                  </div>
                  <div className="flex items-center justify-end gap-2">
                    <button
                      type="button"
                      disabled={updatingTicketId === t.id}
                      onClick={() => handleUpdateTicket(t.id, { status: "in_progress" })}
                      className="rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1 text-[11px] font-medium text-slate-700 hover:bg-slate-100"
                    >
                      Take Ownership
                    </button>
                    <button
                      type="button"
                      disabled={updatingTicketId === t.id}
                      onClick={() => handleUpdateTicket(t.id, { status: "resolved" })}
                      className="inline-flex items-center gap-1 rounded-lg bg-emerald-600 px-2.5 py-1 text-[11px] font-semibold text-white hover:bg-emerald-700"
                    >
                      <CheckCircle2 className="h-3 w-3" />
                      Resolve
                    </button>
                  </div>
                </div>
              ))}
            </div>
          </section>
        )}

        {/* Tickets Table */}
        <section className="overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-xs">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 px-5 py-3.5">
            <div className="flex items-center gap-2">
              <Ticket className="h-4 w-4 text-indigo-600" />
              <h2 className="text-sm font-semibold text-slate-900">
                Support Tickets ({filteredTickets.length})
              </h2>
            </div>
            <div className="flex items-center gap-1.5">
              {(["all", "escalated", "open", "in_progress", "resolved"] as const).map(
                (st) => (
                  <button
                    key={st}
                    type="button"
                    onClick={() => setTicketStatusFilter(st)}
                    className={`rounded-lg px-2.5 py-1 text-[11px] font-medium capitalize transition-colors ${
                      ticketStatusFilter === st
                        ? "bg-indigo-600 text-white"
                        : "bg-slate-100 text-slate-600 hover:bg-slate-200"
                    }`}
                  >
                    {st.replace("_", " ")}
                  </button>
                )
              )}
            </div>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-200 bg-slate-50 text-[11px] uppercase tracking-wider text-slate-500">
                <tr>
                  <th className="px-4 py-3">Ticket</th>
                  <th className="px-4 py-3">Subject &amp; Details</th>
                  <th className="px-4 py-3">Order / Customer</th>
                  <th className="px-4 py-3">Category</th>
                  <th className="px-4 py-3">Priority</th>
                  <th className="px-4 py-3">Status</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {filteredTickets.map((t) => (
                  <tr key={t.id} className="hover:bg-slate-50/70">
                    <td className="whitespace-nowrap px-4 py-3 font-mono font-semibold text-indigo-700">
                      {t.id}
                    </td>
                    <td className="max-w-md px-4 py-3">
                      <div className="font-medium text-slate-900">{t.subject}</div>
                      <div className="mt-0.5 line-clamp-2 text-[11px] text-slate-500">
                        {t.description}
                      </div>
                    </td>
                    <td className="whitespace-nowrap px-4 py-3 font-mono text-[11px] text-slate-600">
                      <div>{t.order_id || "—"}</div>
                      <div className="text-[10px] text-slate-400">
                        {t.customer_id || "Guest"}
                      </div>
                    </td>
                    <td className="whitespace-nowrap px-4 py-3">
                      <span className="rounded-md bg-slate-100 px-2 py-0.5 font-mono text-[10px] text-slate-700">
                        {t.category}
                      </span>
                    </td>
                    <td className="whitespace-nowrap px-4 py-3">
                      <select
                        value={t.priority}
                        disabled={updatingTicketId === t.id}
                        onChange={(e) =>
                          handleUpdateTicket(t.id, {
                            priority: e.target.value as TicketPriority,
                          })
                        }
                        className={`rounded-lg px-2 py-1 text-[11px] font-semibold focus:outline-none ${PRIORITY_BADGE[t.priority]}`}
                      >
                        <option value="low">low</option>
                        <option value="medium">medium</option>
                        <option value="high">high</option>
                      </select>
                    </td>
                    <td className="whitespace-nowrap px-4 py-3">
                      <select
                        value={t.status}
                        disabled={updatingTicketId === t.id}
                        onChange={(e) =>
                          handleUpdateTicket(t.id, {
                            status: e.target.value as TicketStatus,
                          })
                        }
                        className={`rounded-lg px-2 py-1 text-[11px] font-semibold ring-1 focus:outline-none ${TICKET_STATUS_BADGE[t.status]}`}
                      >
                        <option value="open">open</option>
                        <option value="in_progress">in_progress</option>
                        <option value="escalated">escalated</option>
                        <option value="resolved">resolved</option>
                      </select>
                    </td>
                  </tr>
                ))}
                {filteredTickets.length === 0 && (
                  <tr>
                    <td colSpan={6} className="px-4 py-8 text-center text-slate-400">
                      No tickets matching this filter.
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        </section>

        {/* Orders Table */}
        <section className="overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-xs">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 px-5 py-3.5">
            <div className="flex items-center gap-2">
              <Package className="h-4 w-4 text-indigo-600" />
              <h2 className="text-sm font-semibold text-slate-900">
                E-Commerce Orders ({filteredOrders.length})
              </h2>
            </div>
            <div className="flex items-center gap-1.5">
              {(["all", "processing", "shipped", "delivered", "cancelled"] as const).map(
                (st) => (
                  <button
                    key={st}
                    type="button"
                    onClick={() => setOrderStatusFilter(st)}
                    className={`rounded-lg px-2.5 py-1 text-[11px] font-medium capitalize transition-colors ${
                      orderStatusFilter === st
                        ? "bg-indigo-600 text-white"
                        : "bg-slate-100 text-slate-600 hover:bg-slate-200"
                    }`}
                  >
                    {st}
                  </button>
                )
              )}
            </div>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-200 bg-slate-50 text-[11px] uppercase tracking-wider text-slate-500">
                <tr>
                  <th className="px-4 py-3">Order ID</th>
                  <th className="px-4 py-3">Customer</th>
                  <th className="px-4 py-3">Items</th>
                  <th className="px-4 py-3">Total</th>
                  <th className="px-4 py-3">Tracking / ETA</th>
                  <th className="px-4 py-3">Status</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {filteredOrders.map((o) => (
                  <tr key={o.id} className="hover:bg-slate-50/70">
                    <td className="whitespace-nowrap px-4 py-3 font-mono font-semibold text-slate-900">
                      {o.id}
                    </td>
                    <td className="whitespace-nowrap px-4 py-3">
                      <div className="font-medium text-slate-800">{o.customer_name}</div>
                      <div className="font-mono text-[10px] text-slate-400">
                        {o.customer_id}
                      </div>
                    </td>
                    <td className="px-4 py-3 text-slate-700">{o.items_summary}</td>
                    <td className="whitespace-nowrap px-4 py-3 font-semibold text-slate-900">
                      ${o.total_amount.toFixed(2)}
                    </td>
                    <td className="whitespace-nowrap px-4 py-3 font-mono text-[11px] text-slate-600">
                      <div>{o.tracking_number || "Not assigned"}</div>
                      <div className="text-[10px] text-slate-400">
                        {o.estimated_delivery ? `ETA: ${o.estimated_delivery}` : "—"}
                      </div>
                    </td>
                    <td className="whitespace-nowrap px-4 py-3">
                      <span
                        className={`inline-flex rounded-full px-2.5 py-0.5 text-[11px] font-semibold capitalize ring-1 ${
                          ORDER_STATUS_BADGE[o.status] ||
                          "bg-slate-100 text-slate-700 ring-slate-200"
                        }`}
                      >
                        {o.status}
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      </div>

      {/* Create Ticket Modal */}
      {showCreateModal && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/40 p-4 backdrop-blur-[1px]">
          <div className="w-full max-w-lg rounded-2xl border border-slate-200 bg-white p-5 shadow-xl">
            <div className="flex items-center justify-between border-b border-slate-100 pb-3">
              <h3 className="text-sm font-semibold text-slate-900">
                Create Support Ticket
              </h3>
              <button
                type="button"
                onClick={() => setShowCreateModal(false)}
                className="rounded-lg p-1 text-slate-400 hover:bg-slate-100 hover:text-slate-600"
              >
                <X className="h-4 w-4" />
              </button>
            </div>
            <form onSubmit={handleCreateTicket} className="mt-4 space-y-3 text-xs">
              <div>
                <label className="mb-1 block font-medium text-slate-700">Subject</label>
                <input
                  required
                  minLength={3}
                  value={subject}
                  onChange={(e) => setSubject(e.target.value)}
                  placeholder="e.g. Missing USB-C cable in box"
                  className="w-full rounded-xl border border-slate-300 px-3 py-2 text-xs focus:border-indigo-500 focus:outline-none"
                />
              </div>
              <div>
                <label className="mb-1 block font-medium text-slate-700">
                  Description
                </label>
                <textarea
                  required
                  minLength={5}
                  rows={3}
                  value={description}
                  onChange={(e) => setDescription(e.target.value)}
                  placeholder="Describe the customer issue..."
                  className="w-full rounded-xl border border-slate-300 px-3 py-2 text-xs focus:border-indigo-500 focus:outline-none"
                />
              </div>
              <div className="grid grid-cols-3 gap-2.5">
                <div>
                  <label className="mb-1 block font-medium text-slate-700">
                    Order ID (opt)
                  </label>
                  <input
                    value={orderId}
                    onChange={(e) => setOrderId(e.target.value)}
                    placeholder="ORD-1026"
                    className="w-full rounded-xl border border-slate-300 px-3 py-2 font-mono text-xs focus:border-indigo-500 focus:outline-none"
                  />
                </div>
                <div>
                  <label className="mb-1 block font-medium text-slate-700">Category</label>
                  <select
                    value={category}
                    onChange={(e) => setCategory(e.target.value as TicketCategory)}
                    className="w-full rounded-xl border border-slate-300 px-2.5 py-2 text-xs focus:border-indigo-500 focus:outline-none"
                  >
                    <option value="damaged_item">damaged_item</option>
                    <option value="delivery_issue">delivery_issue</option>
                    <option value="refund_request">refund_request</option>
                    <option value="cancellation">cancellation</option>
                    <option value="general">general</option>
                  </select>
                </div>
                <div>
                  <label className="mb-1 block font-medium text-slate-700">Priority</label>
                  <select
                    value={priority}
                    onChange={(e) => setPriority(e.target.value as TicketPriority)}
                    className="w-full rounded-xl border border-slate-300 px-2.5 py-2 text-xs focus:border-indigo-500 focus:outline-none"
                  >
                    <option value="low">low</option>
                    <option value="medium">medium</option>
                    <option value="high">high</option>
                  </select>
                </div>
              </div>
              <div className="flex justify-end gap-2 pt-2">
                <button
                  type="button"
                  onClick={() => setShowCreateModal(false)}
                  className="rounded-xl border border-slate-200 px-3.5 py-2 text-xs font-medium text-slate-600 hover:bg-slate-50"
                >
                  Cancel
                </button>
                <button
                  type="submit"
                  disabled={creating}
                  className="rounded-xl bg-indigo-600 px-4 py-2 text-xs font-semibold text-white hover:bg-indigo-700 disabled:opacity-50"
                >
                  {creating ? "Creating..." : "Create Ticket"}
                </button>
              </div>
            </form>
          </div>
        </div>
      )}
    </div>
  );
}
