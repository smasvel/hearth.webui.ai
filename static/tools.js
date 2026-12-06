// Hearth Tools page — currently hosts the Hearth-NPU (GGUF -> XDNA2 Q4NX) Converter.
(() => {
  const el = (id) => document.getElementById(id);
  const toastEl = el("toast");
  const refreshBtn = el("tools-refresh");
  const formEl = el("npu-convert-form");
  const sourceEl = el("npu-convert-source");
  const nameEl = el("npu-convert-name");
  const dirEl = el("npu-convert-dir");
  const overwriteEl = el("npu-convert-overwrite");
  const convertBtn = el("npu-convert-btn");
  const cancelBtn = el("npu-convert-cancel");
  const hintEl = el("npu-convert-hint");
  const statusEl = el("npu-convert-status");
  const progressEl = el("npu-convert-progress");
  const tableBodyEl = el("npu-candidates-body");

  let candidates = [];
  let pollTimer = null;
  let toastTimer = null;
  let isConverting = false;

  function toast(msg, isErr = false) {
    if (!toastEl) return;
    toastEl.textContent = msg;
    toastEl.style.display = "block";
    toastEl.style.borderColor = isErr ? "var(--danger)" : "var(--border)";
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => { toastEl.style.display = "none"; }, 4500);
  }

  function updateHint() {
    const selected = candidates.find((c) => c.path === sourceEl?.value);
    const outDir = dirEl?.value || "";
    const outName = (nameEl?.value || "").trim();
    if (!selected) {
      if (hintEl) {
        hintEl.textContent = candidates.length
          ? "Choose a downloaded GGUF model to inspect its Hearth-NPU compatibility and destination path."
          : "No downloaded GGUF models were found in ~/.lmstudio/models or ~/.cache/huggingface/hub.";
      }
      if (convertBtn) convertBtn.disabled = true;
      return;
    }
    const targetPath = outDir && outName ? `${outDir}/${outName}` : outDir;
    const shardText = selected.part_count > 1 ? ` · ${selected.part_count} shards` : "";
    const convertedTag = selected.already_converted ? " · already converted (check Overwrite to replace)" : "";
    if (hintEl) {
      hintEl.textContent =
        `${selected.support_note} (${selected.architecture} · ${selected.size_gb} GB${shardText}${convertedTag})` +
        (targetPath ? ` → ${targetPath}` : "");
    }
    if (convertBtn) convertBtn.disabled = isConverting || !selected.supported;
  }

  function selectCandidate(path) {
    if (!sourceEl) return;
    sourceEl.value = path;
    const selected = candidates.find((c) => c.path === path);
    if (selected && nameEl) nameEl.value = selected.suggested_output_name || "";
    updateHint();
    formEl?.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }

  function renderTable() {
    if (!tableBodyEl) return;
    tableBodyEl.replaceChildren();
    if (!candidates.length) {
      const tr = document.createElement("tr");
      const td = document.createElement("td");
      td.colSpan = 6;
      td.className = "hint";
      td.textContent = "No downloaded GGUF models found on this host.";
      tr.appendChild(td);
      tableBodyEl.appendChild(tr);
      return;
    }
    for (const c of candidates) {
      const tr = document.createElement("tr");

      const nameTd = document.createElement("td");
      nameTd.textContent = c.name;
      nameTd.title = c.path;
      tr.appendChild(nameTd);

      const archTd = document.createElement("td");
      archTd.textContent = c.architecture + (c.supported && c.target_architecture !== c.architecture ? ` (${c.target_architecture})` : "");
      tr.appendChild(archTd);

      const sizeTd = document.createElement("td");
      sizeTd.textContent = `${c.size_gb} GB` + (c.part_count > 1 ? ` · ${c.part_count} shards` : "");
      tr.appendChild(sizeTd);

      const ctxTd = document.createElement("td");
      ctxTd.textContent = Number.isSafeInteger(c.max_context_length) && c.max_context_length > 0
        ? `${c.max_context_length.toLocaleString()} tokens`
        : "—";
      tr.appendChild(ctxTd);

      const statusTd = document.createElement("td");
      const badge = document.createElement("span");
      if (!c.supported) {
        badge.className = "badge not-loaded";
        badge.textContent = "unsupported";
        badge.title = c.support_note;
      } else if (c.already_converted) {
        badge.className = "badge loaded";
        badge.textContent = "converted";
        badge.title = c.support_note;
      } else {
        badge.className = "badge ready";
        badge.textContent = "ready to convert";
        badge.title = c.support_note;
      }
      statusTd.appendChild(badge);
      tr.appendChild(statusTd);

      const actionTd = document.createElement("td");
      if (c.supported) {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "panel-btn secondary";
        btn.textContent = "Select";
        btn.disabled = isConverting;
        btn.addEventListener("click", () => selectCandidate(c.path));
        actionTd.appendChild(btn);
      } else {
        const note = document.createElement("span");
        note.className = "hint";
        note.textContent = c.support_note;
        actionTd.appendChild(note);
      }
      tr.appendChild(actionTd);
      tableBodyEl.appendChild(tr);
    }
  }

  async function loadCandidates() {
    try {
      const res = await fetch("/api/hearth-npu/gguf-candidates");
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "failed to scan GGUF models");
      candidates = data.candidates || [];
      const prevSource = sourceEl.value;
      sourceEl.replaceChildren();
      if (!candidates.length) {
        sourceEl.appendChild(new Option("No downloaded GGUF models found", ""));
      } else {
        sourceEl.appendChild(new Option("Select a downloaded GGUF model…", ""));
        for (const c of candidates) {
          const suffix = [
            c.architecture,
            `${c.size_gb} GB`,
            c.part_count > 1 ? `${c.part_count} shards` : "",
            c.already_converted ? "converted" : "",
            !c.supported ? "unsupported" : "",
          ].filter(Boolean).join(" · ");
          const opt = new Option(`${c.name} (${suffix})`, c.path);
          opt.title = c.path;
          sourceEl.appendChild(opt);
        }
        if (prevSource && candidates.some((c) => c.path === prevSource)) {
          sourceEl.value = prevSource;
        }
      }
      if (dirEl && Array.isArray(data.output_dirs)) {
        const prevDir = dirEl.value;
        dirEl.replaceChildren();
        for (const dir of data.output_dirs) {
          dirEl.appendChild(new Option(dir, dir));
        }
        if (prevDir && data.output_dirs.includes(prevDir)) dirEl.value = prevDir;
        else if (data.default_output_dir) dirEl.value = data.default_output_dir;
      }
      renderTable();
      updateHint();
    } catch (err) {
      if (statusEl) statusEl.textContent = `Could not scan GGUF models: ${err.message}`;
    }
  }

  function applyStatus(st) {
    if (!st) return;
    isConverting = st.status === "running";
    if (cancelBtn) cancelBtn.hidden = !isConverting;
    if (progressEl) {
      progressEl.classList.toggle("hidden", st.status === "idle");
      const pct = Math.max(0, Math.min(100, Number(st.percent) || 0));
      progressEl.firstElementChild.style.width = `${pct}%`;
    }
    if (statusEl) {
      if (st.status === "running") {
        statusEl.textContent = `${st.detail || "Converting…"} (${Math.round(Number(st.percent) || 0)}%)`;
      } else if (st.status === "completed") {
        statusEl.textContent = st.detail || `Converted ${st.output_name} to ${st.output_dir}.`;
      } else if (st.status === "error" || st.status === "cancelled") {
        statusEl.textContent = st.error || st.detail || `Conversion ${st.status}.`;
      }
    }
    updateHint();
    renderTable();
  }

  async function pollStatus() {
    clearTimeout(pollTimer);
    try {
      const res = await fetch("/api/hearth-npu/convert/status");
      const st = await res.json();
      if (!res.ok) return;
      const wasConverting = isConverting;
      applyStatus(st);
      if (st.status === "running") {
        pollTimer = setTimeout(pollStatus, 1500);
      } else if (wasConverting && st.status === "completed") {
        toast(`Converted ${st.output_name}. Open the Models page to load it.`);
        loadCandidates();
      }
    } catch { /* ignore transient poll errors */ }
  }

  sourceEl?.addEventListener("change", () => {
    const selected = candidates.find((c) => c.path === sourceEl.value);
    if (selected && nameEl) nameEl.value = selected.suggested_output_name || "";
    updateHint();
  });
  nameEl?.addEventListener("input", updateHint);
  dirEl?.addEventListener("change", updateHint);
  refreshBtn?.addEventListener("click", () => { loadCandidates(); pollStatus(); });
  cancelBtn?.addEventListener("click", async () => {
    try {
      await fetch("/api/hearth-npu/convert/cancel", { method: "POST" });
      pollStatus();
    } catch { /* handled on next poll */ }
  });
  formEl?.addEventListener("submit", async (event) => {
    event.preventDefault();
    const sourcePath = sourceEl?.value;
    const outputName = (nameEl?.value || "").trim();
    const outputDir = dirEl?.value || "";
    if (!sourcePath || !outputName) return;
    if (convertBtn) convertBtn.disabled = true;
    try {
      const res = await fetch("/api/hearth-npu/convert", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          source_path: sourcePath,
          output_name: outputName,
          output_dir: outputDir,
          overwrite: !!overwriteEl?.checked,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
      applyStatus(data);
      pollTimer = setTimeout(pollStatus, 1000);
    } catch (err) {
      if (statusEl) statusEl.textContent = `Conversion failed to start: ${err.message}`;
      toast(`Could not start conversion: ${err.message}`, true);
      updateHint();
    }
  });

  loadCandidates();
  pollStatus();
})();
