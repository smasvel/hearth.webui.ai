// Live developer request feed. Kept separate from the metrics dashboard so each page
// initializes only the polling and rendering it needs.
(() => {
  const feed = document.getElementById("live-feed");
  const count = document.getElementById("live-count");
  const npu = document.getElementById("npu-status");
  const search = document.getElementById("live-search");
  const searchCount = document.getElementById("live-search-count");
  let retryMs = 1000;
  let loaded = false;
  const traceCache = new Map();
  const finalTraces = new Set();
  const loadingTraces = new Set();
  const traceOpenState = new Map();
  const actionState = new Map();
  let latestRows = [];
  let pollTimer = null;

  const csrfToken = () => document.querySelector('meta[name="csrf-token"]')?.content || "";

  const addText = (parent, className, value) => {
    const span = document.createElement("span");
    span.className = className;
    span.textContent = value ?? "";
    parent.appendChild(span);
    return span;
  };

  function getActionState(id) {
    const key = String(id);
    const st = actionState.get(key);
    if (!st) return null;
    if (!st.busy && st.expiresAt && Date.now() > st.expiresAt) {
      actionState.delete(key);
      return null;
    }
    return st;
  }

  async function runRowAction(row, { endpoint, payload, busyLabel, doneLabel }) {
    const key = String(row.id);
    actionState.set(key, { busy: true, label: busyLabel, statusText: busyLabel, isError: false });
    render(latestRows);
    try {
      const response = await fetch(endpoint, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "X-CSRF-Token": csrfToken(),
        },
        body: JSON.stringify({ backend: row.backend, model: row.model, ...(payload || {}) }),
      });
      const data = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(data.error || `HTTP ${response.status}`);
      actionState.set(key, {
        busy: false,
        statusText: data.message || doneLabel,
        isError: false,
        expiresAt: Date.now() + 6000,
      });
    } catch (error) {
      actionState.set(key, {
        busy: false,
        statusText: error.message || "Action failed",
        isError: true,
        expiresAt: Date.now() + 8000,
      });
    }
    render(latestRows);
    schedulePoll(50);
  }

  function render(rows) {
    latestRows = rows;
    const query = search.value.trim().toLocaleLowerCase();
    const filtered = query ? rows.filter(row => {
      const haystack = [row.id, row.source, row.backend, row.model, row.status, row.error_detail,
        traceCache.get(row.id)?.request_content, traceCache.get(row.id)?.response_content].join(" ").toLocaleLowerCase();
      return haystack.includes(query);
    }) : rows;
    searchCount.textContent = query ? `${filtered.length} of ${rows.length} shown (loaded trace text included)` : "";
    const active = rows.filter(row => row.status === "streaming").length;
    count.textContent = `· ${active} active · ${rows.length} shown`;
    const busy = rows.find(row => row.status === "streaming" && row.is_npu);
    npu.innerHTML = busy
      ? `<span class="metric-npu-badge metric-npu-busy">⚡ NPU busy</span>`
      : `<span class="metric-npu-badge metric-npu-idle">NPU idle</span>`;
    feed.replaceChildren();
    if (!filtered.length) {
      const empty = document.createElement("div");
      empty.className = "metric-dev-empty";
      empty.textContent = query ? "No matching log entries." : "Waiting for inference traffic…";
      feed.appendChild(empty);
      return;
    }
    for (const row of filtered) {
      const done = row.status !== "streaming";
      const failed = row.status === "error";
      const cancelled = row.status === "cancelled";
      const line = document.createElement("div");
      line.className = `metric-dev-line dev-${row.status}`;
      const time = new Date((row.finished_at || row.started_at || 0) * 1000)
        .toLocaleTimeString([], {hour12: false, hour: "2-digit", minute: "2-digit", second: "2-digit"});
      addText(line, "dev-time", time);
      addText(line, "dev-level", failed ? "ERROR" : cancelled ? "CANCEL" : done ? "DONE " : "INFO ");
      addText(line, "dev-id", `req#${row.id ?? "—"}`);
      addText(line, "dev-client", row.source || "unknown");
      addText(line, "dev-route", `${row.backend || "unknown"} / ${row.model || "unknown"}`);
      if (row.is_npu) addText(line, "dev-npu", "NPU");
      addText(line, "dev-event", done ? (failed ? "request failed" : cancelled ? "request cancelled" : "generation completed") : row.ttft_s != null ? "streaming" : row.prompt_progress ? "processing prompt" : "waiting for first token");
      const progress = row.prompt_progress;
      const output = !done && row.ttft_s == null && !row.tokens
        ? "awaiting output" : `${row.tokens ?? 0} output tok`;
      const stats = [output, row.tokens_per_sec != null ? `${row.tokens_per_sec} tok/s` : null,
        row.ttft_s != null ? `TTFT ${row.ttft_s}s` : null, `${row.elapsed_s ?? 0}s`,
        row.pct != null ? `${row.pct}% max` : null].filter(Boolean).join(" · ");
      const input = progress ? `${progress.processed} input tokens processed · ${progress.cache} cached · ${progress.total} total input tokens` : "";
      addText(line, "dev-stats", [input, stats].filter(Boolean).join(" · "));

      const rowAction = getActionState(row.id);
      const showKill = !done && row.can_cancel;
      const showFree = row.can_free_model;
      if (showKill || showFree || rowAction) {
        const actions = document.createElement("span");
        actions.className = "dev-actions";
        if (showKill) {
          const stop = document.createElement("button");
          stop.className = "panel-btn danger dev-action-btn";
          stop.type = "button";
          stop.disabled = Boolean(rowAction?.busy);
          stop.textContent = "Kill request";
          stop.addEventListener("click", () => runRowAction(row, {
            endpoint: `/api/metrics/live/${encodeURIComponent(row.id)}/cancel`,
            payload: { free_model: false },
            busyLabel: "Killing…",
            doneLabel: "Request killed.",
          }));
          actions.appendChild(stop);
        }
        if (showKill && showFree) {
          const killFree = document.createElement("button");
          killFree.className = "panel-btn danger dev-action-btn";
          killFree.type = "button";
          killFree.disabled = Boolean(rowAction?.busy);
          killFree.textContent = "Kill & Free model";
          killFree.addEventListener("click", () => runRowAction(row, {
            endpoint: `/api/metrics/live/${encodeURIComponent(row.id)}/cancel`,
            payload: { free_model: true },
            busyLabel: "Killing & freeing…",
            doneLabel: "Request killed & model freed.",
          }));
          actions.appendChild(killFree);
        } else if (done && showFree) {
          const freeBtn = document.createElement("button");
          freeBtn.className = "panel-btn dev-action-btn";
          freeBtn.type = "button";
          freeBtn.disabled = Boolean(rowAction?.busy);
          freeBtn.textContent = "Free model";
          freeBtn.addEventListener("click", () => runRowAction(row, {
            endpoint: `/api/metrics/live/${encodeURIComponent(row.id)}/free-model`,
            payload: {},
            busyLabel: "Freeing…",
            doneLabel: "Model freed.",
          }));
          actions.appendChild(freeBtn);
        }
        if (rowAction?.statusText) {
          addText(actions, rowAction.isError ? "dev-action-status is-error" : "dev-action-status", rowAction.statusText);
        }
        line.appendChild(actions);
      }

      if (row.error_detail) addText(line, "dev-error-detail", row.error_detail);
      if (row.id != null) {
        const details = document.createElement("details");
        details.className = "dev-trace";
        details.open = traceOpenState.get(String(row.id)) === true;
        const summary = document.createElement("summary");
        summary.textContent = "View request and response";
        const panel = document.createElement("div");
        panel.className = "dev-trace-panel";
        details.append(summary, panel);
        const drawTrace = (trace) => {
          panel.replaceChildren();
          for (const [heading, value] of [["REQUEST", trace.request_content], ["RESPONSE", trace.response_content]]) {
            if (!value) continue;
            addText(panel, "dev-trace-heading", heading + (heading === "RESPONSE" && trace.response_truncated ? " · first 4,000 characters" : ""));
            const pre = document.createElement("pre");
            pre.textContent = value;
            panel.appendChild(pre);
          }
          if (!panel.childElementCount) addText(panel, "hint", "No request or response text was captured.");
        };
        if (traceCache.has(row.id)) drawTrace(traceCache.get(row.id));
        else addText(panel, "hint", "Open to load the request and response text.");
        details.addEventListener("toggle", async () => {
          traceOpenState.set(String(row.id), details.open);
          if (!details.isConnected || !details.open || finalTraces.has(row.id) || loadingTraces.has(row.id)) return;
          loadingTraces.add(row.id);
          if (!traceCache.has(row.id)) panel.textContent = "Loading request trace…";
          try {
            const response = await fetch(`/api/metrics/live/${encodeURIComponent(row.id)}/trace`);
            const data = await response.json();
            if (!response.ok) throw new Error(data.error || `HTTP ${response.status}`);
            traceCache.set(row.id, data);
            if (done) finalTraces.add(row.id);
            drawTrace(data);
          } catch (error) {
            panel.replaceChildren();
            addText(panel, "dev-error-detail", `Could not load trace: ${error.message}`);
          } finally {
            loadingTraces.delete(row.id);
          }
        });
        line.appendChild(details);
      }
      feed.appendChild(line);
    }
  }

  search.addEventListener("input", () => render(latestRows));

  function schedulePoll(delay) {
    if (pollTimer !== null) clearTimeout(pollTimer);
    pollTimer = setTimeout(poll, delay);
  }

  async function poll() {
    pollTimer = null;
    try {
      const response = await fetch("/api/metrics/live");
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || `HTTP ${response.status}`);
      render(data.rows || []);
      loaded = true;
      retryMs = 1000;
      document.getElementById("live-refresh-error")?.remove();
    } catch (error) {
      retryMs = Math.min(retryMs * 2, 30000);
      let notice = document.getElementById("live-refresh-error");
      if (!notice) {
        notice = document.createElement("p");
        notice.id = "live-refresh-error";
        notice.className = "hint";
        feed.before(notice);
      }
      notice.textContent = `Refresh failed: ${error.message}. ${loaded ? "Showing the last loaded logs. " : ""}Retrying in ${retryMs / 1000}s.`;
    }
    schedulePoll(retryMs);
  }

  document.getElementById("live-reset").addEventListener("click", async () => {
    if (!confirm("Warning 1 of 2: This permanently deletes your completed Live Logs, including captured request and response text. Continue?")) return;
    if (!confirm("Warning 2 of 2: Clear completed history and saved traces now? In-flight requests will remain visible and their completed entries will be recorded after they finish.")) return;
    const button = document.getElementById("live-reset");
    const status = document.getElementById("live-reset-status");
    button.disabled = true;
    try {
      const response = await fetch("/api/metrics/live/reset", {
        method: "POST",
        headers: {"X-CSRF-Token": document.querySelector('meta[name="csrf-token"]').content},
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || `HTTP ${response.status}`);
      traceCache.clear();
      traceOpenState.clear();
      status.textContent = "Your completed Live Logs and saved traces were cleared.";
    } catch (error) {
      status.textContent = `Could not reset Live logs: ${error.message}`;
    } finally {
      button.disabled = false;
    }
  });

  poll();
})();
