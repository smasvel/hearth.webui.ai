// Full-page model manager. Self-contained: lists models from /api/models grouped by
// backend, with Load / Unload / Delete, a summary strip, search filter, and load options.
(() => {
  const el = (id) => document.getElementById(id);
  const groupsEl = el("model-groups");
  const localToolsEl = el("local-model-tools");
  const toolbarEl = el("model-toolbar");
  const viewTabs = [...document.querySelectorAll(".model-view-tab")];
  const summaryEl = el("model-summary");
  const searchEl = el("model-search");
  const warningsOnlyEl = el("model-warnings-only");
  const maxContextBtn = el("model-max-context-btn");
  const toastEl = el("toast");
  const localUploadForm = el("local-model-upload-form");
  const localUploadInput = el("local-model-file");
  const localUploadButton = el("local-model-upload-btn");
  const localUploadStatus = el("local-model-upload-status");
  const localUploadProgress = el("local-model-upload-progress");

  function formatBytes(n) {
    if (n == null) return "";
    if (n < 1024 * 1024) return `${(n / 1024).toFixed(0)} KB`;
    if (n < 1024 * 1024 * 1024) return `${(n / 1024 / 1024).toFixed(0)} MB`;
    return `${(n / 1024 / 1024 / 1024).toFixed(2)} GB`;
  }

  function copyableField(text, label, title) {
    const wrap = document.createElement("span");
    wrap.className = "model-copyable-field";
    const span = document.createElement("span");
    span.className = "model-copyable-text";
    span.textContent = text;
    if (title) span.title = title;
    const copyBtn = document.createElement("button");
    copyBtn.type = "button";
    copyBtn.className = "model-copy-btn";
    copyBtn.textContent = "copy";
    copyBtn.setAttribute("aria-label", `Copy ${label}`);
    copyBtn.title = `Copy ${label}`;
    copyBtn.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(text);
        copyBtn.textContent = "copied";
        setTimeout(() => { copyBtn.textContent = "copy"; }, 1200);
      } catch {
        copyBtn.textContent = "failed";
        setTimeout(() => { copyBtn.textContent = "copy"; }, 1200);
      }
    });
    wrap.append(span, copyBtn);
    return wrap;
  }

  if (localUploadForm) {
    localUploadForm.addEventListener("submit", (event) => {
      event.preventDefault();
      const file = localUploadInput.files[0];
      if (!file) return;
      localUploadButton.disabled = true;
      localUploadStatus.textContent = `Uploading ${file.name}…`;
      localUploadProgress.classList.remove("hidden");
      localUploadProgress.firstElementChild.style.width = "0%";
      const form = new FormData();
      form.append("model_file", file);
      const xhr = new XMLHttpRequest();
      xhr.open("POST", "/api/models/upload-local");
      xhr.setRequestHeader("X-CSRF-Token", document.querySelector('meta[name="csrf-token"]')?.content || "");
      xhr.upload.addEventListener("progress", (progress) => {
        if (!progress.lengthComputable) return;
        const percent = Math.round(progress.loaded / progress.total * 100);
        localUploadProgress.firstElementChild.style.width = `${percent}%`;
        localUploadStatus.textContent = `Uploading ${file.name}… ${percent}%`;
      });
      xhr.addEventListener("load", () => {
        let data = {};
        try { data = JSON.parse(xhr.responseText); } catch { /* handled as an HTTP error */ }
        if (xhr.status < 200 || xhr.status >= 300) {
          localUploadStatus.textContent = data.error || `Upload failed (HTTP ${xhr.status}).`;
        } else {
          localUploadProgress.firstElementChild.style.width = "100%";
          localUploadStatus.textContent = `${data.model_id} uploaded and registered (${formatBytes(data.size_bytes)}). Refresh the model list to load it.`;
          localUploadInput.value = "";
          fetchModels();
        }
        localUploadButton.disabled = false;
      });
      xhr.addEventListener("error", () => {
        localUploadStatus.textContent = "Upload failed because the connection was interrupted.";
        localUploadButton.disabled = false;
      });
      xhr.addEventListener("abort", () => {
        localUploadStatus.textContent = "Upload was cancelled.";
        localUploadButton.disabled = false;
      });
      xhr.send(form);
    });
  }

  const GROUPS = [
    { key: "lmstudio", label: "LM Studio" },
    { key: "lemonade", label: "Ryzen AI (NPU)" },
    { key: "hearth_npu", label: "Hearth-NPU (XDNA2)" },
    { key: "llamacpp", label: "llama.cpp" },
    { key: "fastflowlm", label: "FastFlowLM (NPU)" },
    { key: "vllm", label: "vLLM" },

    { key: "opencode", label: "opencode.ai (remote)" },
    { key: "kobold", label: "KoboldCPP" },
    { key: "q38rocm", label: "q38rocm (Qwen 3.8 27B)" },
    { key: "wan22", label: "Video generation" },
  ];
  const LABEL = Object.fromEntries(GROUPS.map((g) => [g.key, g.label]));
  const isHearthMlx = (m) => m && (m.native_mlx === true || (m.backend === "llamacpp" && (m.owned_by === "hearth-mlx" || m.publisher === "Hearth-MLX")));
  const backendLabelFor = (m) => isHearthMlx(m) ? "Hearth-MLX" : (LABEL[m?.backend] || m?.backend);
  const NON_CHAT = ["embeddings", "transcription", "tts", "image", "video"];

  let models = [];
  let activeView = "local";
  let fetchingModels = false;
  let busy = false;
  let isEditingContext = false;
  let busyModelId = null;   // which card is mid-load/unload/delete, so it can show that visibly
  let busyLabel = "";       // "Loading" / "Unloading" / "Deleting", shown on the card + toast

  function esc(s) {
    const d = document.createElement("div");
    d.textContent = s ?? "";
    return d.innerHTML;
  }
  function fmtSize(gb) {
    if (typeof gb !== "number" || gb <= 0) return null;
    return gb < 1 ? `${Math.round(gb * 1000)} MB` : `${gb.toFixed(1)} GB`;
  }
  function fmtCompactTokens(n) {
    if (!Number.isSafeInteger(n) || n <= 0) return "";
    if (n % 1048576 === 0) return `${n / 1048576}M`;
    if (n % 1024 === 0) return `${n / 1024}K`;
    return n.toLocaleString();
  }
  function formatLoadedPillContext(m) {
    const loadedCtx = Number(m.loaded_context_length);
    const maxCtx = Number(m.max_context_length);
    const hasLoaded = Number.isSafeInteger(loadedCtx) && loadedCtx > 0;
    const hasMax = Number.isSafeInteger(maxCtx) && maxCtx > 0;
    if (hasLoaded && hasMax) return ` · ctx ${fmtCompactTokens(loadedCtx)} / ${fmtCompactTokens(maxCtx)} max`;
    if (hasLoaded) return ` · ctx ${fmtCompactTokens(loadedCtx)}`;
    if (hasMax) return ` · max ${fmtCompactTokens(maxCtx)}`;
    return "";
  }
  let toastTimer;
  function toast(msg, isErr, persist) {
    toastEl.textContent = msg;
    toastEl.style.display = "block";
    toastEl.style.borderColor = isErr ? "var(--danger)" : "var(--border)";
    clearTimeout(toastTimer);
    // persist=true skips the auto-hide — used for long-running ops (a cold vLLM/KoboldCPP/
    // FastFlowLM service start can take 60-90+s) so the message doesn't vanish after 4s and
    // leave the page looking idle/hung for the rest of the wait. Real user report: a working
    // 91s vLLM cold-start looked exactly like a failure because of this — the toast disappeared
    // almost immediately and nothing else in the UI changed until the request finally resolved.
    if (!persist) toastTimer = setTimeout(() => { toastEl.style.display = "none"; }, 4000);
  }

  async function fetchModels() {
    if (fetchingModels) return;
    fetchingModels = true;
    try {
      const res = await fetch("/api/models");
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "failed to list models");
      models = data.models || [];
      render();
    } catch (err) {
      groupsEl.innerHTML = `<p class="hint">Could not load models: ${esc(err.message)}</p>`;
    } finally {
      fetchingModels = false;
    }
  }

  function render() {
    renderSummary();
    renderGroups();
  }

  function renderSummary() {
    const loaded = models.filter((m) => m.backend !== "opencode" && m.state === "loaded");
    const onDisk = models.filter((m) => m.backend !== "opencode" && (m.backend !== "wan22" || m.assets_ready));
    const chip = (val, label) =>
      `<div class="model-sum-chip"><div class="model-sum-val">${val}</div><div class="model-sum-label">${esc(label)}</div></div>`;
    let loadedHtml = "";
    if (loaded.length) {
      loadedHtml = `<div class="model-loaded-now"><span class="hint">Loaded now:</span> ` +
        loaded.map((m) => {
          const base = isHearthMlx(m)
            ? `${m.short_name || m.id} - Hearth-MLX`
            : (m.display_label || `${m.short_name || m.id} - ${backendLabelFor(m)}`);
          const loadedCtx = Number(m.loaded_context_length);
          const maxCtx = Number(m.max_context_length);
          const detailParts = [m.id];
          if (Number.isSafeInteger(loadedCtx) && loadedCtx > 0) detailParts.push(`Loaded context: ${loadedCtx.toLocaleString()} tokens`);
          if (Number.isSafeInteger(maxCtx) && maxCtx > 0) detailParts.push(`Max tokens: ${maxCtx.toLocaleString()}`);
          return `<span class="model-loaded-pill" title="${esc(detailParts.join(" · "))}">${esc(base + formatLoadedPillContext(m))}</span>`;
        }).join(" ") +
        `</div>`;
    }
    summaryEl.innerHTML =
      `<div class="model-sum-chips">` +
      chip(onDisk.length, "on disk") +
      chip(loaded.length, "loaded") +
      chip(fmtSize(onDisk.reduce((s, m) => s + (m.size_gb || 0), 0)) || "—", "total size") +
      chip(models.filter(m => m.resource_warning || m.load_status?.state === "error").length, "with warnings") +
      `</div>` + loadedHtml;
  }

  function card(m) {
    const loaded = m.state === "loaded";
    const isWanVideoModel = m.backend === "wan22";
    const managedAutomatically = false;
    const externallyManaged = m.externally_managed === true;
    const isBusy = m.id === busyModelId || m.download_state === "downloading";
    const size = fmtSize(m.size_gb);
    const partsLabel = m.part_count && m.part_count > 1 ? `${m.part_count} file parts` : "";
    const backendLabel = m.backend !== "opencode" ? backendLabelFor(m) : "";
    const publisherLabel = m.publisher && m.publisher !== backendLabel ? m.publisher : "";
    const metaParts = [backendLabel, publisherLabel, m.quantization, m.type, partsLabel, size].filter(Boolean);
    const meta = metaParts.map(esc).join(" · ");
    const c = document.createElement("div");
    c.className = "model-card2" + (loaded ? " loaded" : "") + (isBusy ? " busy" : "");
    c.dataset.name = (m.id || "").toLowerCase();
    const unavailable = m.loadable === false;
    const downloadIncomplete = m.download_incomplete === true;
    const wanBadge = isWanVideoModel
      ? m.download_state === "downloading"
        ? `<span class="badge loading">downloading model…</span>`
        : !m.runtime_available
          ? `<span class="badge not-loaded">runtime unavailable</span>`
          : m.assets_ready
            ? `<span class="badge ready">ready · loads per request</span>`
            : m.download_state === "error"
              ? `<span class="badge not-loaded">download failed</span>`
              : `<span class="badge not-loaded">model files missing</span>`
      : null;
    const unavailableLabel = m.unavailable_badge || (m.backend === "lmstudio" ? "on disk · LM Studio offline" : "converted · kernels pending");
    const loadedBadgeText = backendLabel ? `loaded · ${backendLabel}` : "loaded";
    const badge = isBusy && !isWanVideoModel
      ? `<span class="badge loading">${esc(busyLabel)}…</span>`
      : wanBadge || `<span class="badge ${loaded ? "loaded" : "not-loaded"}">${managedAutomatically ? (loaded ? "loaded · ready" : "service unavailable") : (loaded ? esc(loadedBadgeText) : (downloadIncomplete ? "download incomplete" : (unavailable ? esc(unavailableLabel) : "not loaded")))}</span>`;
    const cardTitle = m.backend === "llamacpp" && m.short_name ? m.short_name : m.id;
    c.innerHTML =
      `<div class="model-card2-main">
        <div class="model-card2-name" title="${esc(m.id)}">${esc(cardTitle)}</div>
        <div class="model-card2-meta">${meta || "&nbsp;"}</div>
      </div>
      ${badge}
      <div class="model-card2-actions"></div>`;
    const metaEl = c.querySelector(".model-card2-meta");
    const maxTokens = Number(m.max_context_length);
    const contextTokens = Number(m.context_window_tokens);
    const loadedContext = Number(m.loaded_context_length);
    if (loaded && Number.isSafeInteger(loadedContext) && loadedContext > 0) {
      const loadedContextLabel = document.createElement("div");
      loadedContextLabel.className = "model-loaded-context-row";
      const maxPart = Number.isSafeInteger(maxTokens) && maxTokens > 0
        ? ` / ${maxTokens.toLocaleString()} max`
        : "";
      loadedContextLabel.textContent = `Loaded context: ${loadedContext.toLocaleString()} tokens${maxPart}`;
      loadedContextLabel.title = "Context window currently active in the loaded model runtime.";
      c.querySelector(".model-card2-main").appendChild(loadedContextLabel);
    }
    if (Number.isSafeInteger(maxTokens) && maxTokens > 0) {
      const contextLabel = document.createElement("span");
      contextLabel.className = "model-context-label";
      contextLabel.textContent = `Max context: ${new Intl.NumberFormat(undefined).format(maxTokens)} tokens`;
      contextLabel.title = "Maximum context window supported by this model.";
      metaEl.appendChild(contextLabel);
      metaEl.append(document.createTextNode(" · "));
    } else if (Number.isSafeInteger(contextTokens) && contextTokens > 0) {
      const contextLabel = document.createElement("span");
      contextLabel.className = "model-context-label";
      const isModelMax = m.context_window_source === "model_max";
      const labelPrefix = isModelMax ? "Max context" : "Context";
      contextLabel.textContent = `${labelPrefix}: ${new Intl.NumberFormat(undefined).format(contextTokens)} tokens`;
      const sourceText = {
        model_max: "Maximum context reported by the model backend.",
        loaded_runtime: "Current loaded runtime context; the model may support a larger window.",
        configured: "Context length configured for this model or runtime.",
        backend_default: "Hearth's default context for this backend; the model's actual maximum is not reported.",
      }[m.context_window_source] || "Context length reported by the backend.";
      contextLabel.title = sourceText;
      metaEl.appendChild(contextLabel);
      metaEl.append(document.createTextNode(" · "));
    }
    // Editable served context for backends that take ctx-size at load time. The saved
    // value is reused on every later Load, so an unloaded model keeps the chosen window.
    let cardCtxInput = null;
    const contextEditable = m.context_editable === true || ["lemonade", "lmstudio", "vllm", "kobold", "hearth_npu"].includes(m.backend);
    if (contextEditable && m.type && !NON_CHAT.includes(m.type) && m.type !== "embedding") {
      const activeContext = Number(m.configured_context_length || m.loaded_context_length || m.context_window_tokens);
      const maxContext = Number(m.max_context_length || m.context_window_tokens);
      if (Number.isSafeInteger(activeContext) && activeContext > 0) {
        const ctxField = document.createElement("span");
        ctxField.className = "model-copyable-field";
        const fieldLabel = document.createElement("span");
        fieldLabel.className = "model-field-label";
        fieldLabel.textContent = "model loading ctx-size:";
        const ctxInput = document.createElement("input");
        ctxInput.type = "number";
        ctxInput.className = "model-context-input";
        ctxInput.min = 512;
        if (Number.isSafeInteger(maxContext) && maxContext > 0) ctxInput.max = String(maxContext);
        ctxInput.value = String(activeContext);
        ctxInput.disabled = isBusy;
        ctxInput.title = Number.isSafeInteger(maxContext) && maxContext > 0
          ? `Served context window in tokens (model maximum ${maxContext.toLocaleString()}). Saving reloads a loaded model.`
          : "Served context window in tokens. Saving reloads a loaded model.";
        if (Number.isSafeInteger(loadedContext) && loadedContext > 0 && loadedContext !== activeContext) {
          ctxInput.title += ` Currently loaded at ${loadedContext.toLocaleString()} tokens; the saved value applies on the next Load.`;
        }
        ctxInput.setAttribute("aria-label", `Context size in tokens for ${m.id}`);
        ctxInput.addEventListener("focus", () => { isEditingContext = true; });
        ctxInput.addEventListener("blur", () => { isEditingContext = false; });
        ctxInput.addEventListener("change", () => { isEditingContext = false; updateContextLength(m, ctxInput); });
        cardCtxInput = ctxInput;
        ctxField.append(fieldLabel, ctxInput);
        metaEl.appendChild(ctxField);
      }
    }
    metaEl.appendChild(copyableField(m.id, "model name", `Copy model id: ${m.id}`));
    const actions = c.querySelector(".model-card2-actions");
    if (m.resource_warning) {
      // The warning sits inside the same actions row as the Load button — above it,
      // spanning the row — so the text is read before the click instead of being
      // collapsed below the card where it was easy to miss. Evidence stays collapsed.
      const warning = m.resource_warning;
      const box = document.createElement("div");
      box.className = "model-load-warning";
      const label = document.createElement("div");
      label.className = "model-load-warning-label";
      label.textContent = `⚠ ${warning.label}`;
      const message = document.createElement("div");
      message.textContent = warning.summary;
      box.append(label, message);
      const note = document.createElement("details"); note.className = "model-resource-warning";
      const summary = document.createElement("summary"); summary.textContent = `Evidence & review (${(warning.evidence || []).length})`;
      const scope = document.createElement("p"); scope.className = "hint";
      scope.textContent = `${warning.scope} Reviewed ${warning.reviewed_at}.`;
      const evidence = document.createElement("ul");
      for (const item of warning.evidence || []) {
        const entry = document.createElement("li");
        const source = document.createElement("strong");
        source.textContent = `${new Date(item.observed_at).toLocaleString()} · ${item.source}`;
        const excerpt = document.createElement("p"); excerpt.textContent = item.excerpt;
        entry.append(source, excerpt); evidence.appendChild(entry);
      }
      note.append(summary, scope, evidence); box.appendChild(note);
      actions.appendChild(box);
    }
    if (m.load_status?.state === "error") {
      const box = document.createElement("div");
      box.className = "model-load-warning model-load-error";
      const label = document.createElement("div");
      label.className = "model-load-warning-label";
      label.textContent = "⚠ Latest load failed";
      const message = document.createElement("div");
      message.textContent = m.load_status.error || "The model could not be loaded.";
      const copyBtn = document.createElement("button");
      copyBtn.className = "panel-btn";
      copyBtn.type = "button";
      copyBtn.textContent = "Copy error";
      copyBtn.style.marginTop = "4px";
      copyBtn.addEventListener("click", () => {
        navigator.clipboard.writeText(m.load_status.error || "The model could not be loaded.").then(() => {
          copyBtn.textContent = "Copied!";
          setTimeout(() => { copyBtn.textContent = "Copy error"; }, 1500);
        }).catch(() => {
          copyBtn.textContent = "Copy failed";
        });
      });
      box.append(label, message, copyBtn);
      actions.appendChild(box);
    }
    // Disabled (not just hidden) while this specific card has an operation in flight, so a
    // slow cold-start (vLLM/KoboldCPP/FastFlowLM can take 60-90+s) can't be double-clicked
    // into a second, conflicting request — the card visibly shows why the buttons are inert
    // instead of just silently no-op'ing like the old `busy` guard alone did.
    if (isWanVideoModel) {
      const note = document.createElement("span");
      note.className = "hint";
      if (!m.runtime_available) {
        note.textContent = "The sd.cpp runtime in the Lemonade container is unavailable.";
      } else if (m.download_state === "downloading") {
        note.textContent = "Downloading the model, VAE, and text encoder into Lemonade's shared cache…";
      } else if (m.assets_ready) {
        note.textContent = "Ready. sd.cpp loads the weights for each video generation, then releases them.";
      } else {
        note.textContent = m.load_error || `About ${m.expected_size_gb} GB is downloaded on first use.`;
      }
      actions.appendChild(note);
      if (m.runtime_available && !m.assets_ready && m.download_state !== "downloading") {
        actions.appendChild(btn("Download model", "primary", () => prepareWan22Model(m), isBusy));
      }
    } else if (externallyManaged) {
      const note = document.createElement("span");
      note.className = "hint";
      note.textContent = m.management_hint || "";
      actions.appendChild(note);
    } else if (managedAutomatically) {
      const note = document.createElement("span");
      note.className = "hint";
      note.textContent = "Auto-loaded when a video is requested";
      actions.appendChild(note);
    } else if (loaded) {
      let runtimeSelect = null;
      if (Array.isArray(m.gguf_runtimes) && m.gguf_runtimes.length > 1) {
        runtimeSelect = document.createElement("select");
        runtimeSelect.className = "model-mini-btn model-runtime-select";
        runtimeSelect.disabled = isBusy || window.hearthModelTests?.isRunning();
        runtimeSelect.setAttribute("aria-label", `Runtime for ${cardTitle}`);
        runtimeSelect.title = "Choose which GGUF backend runtime to load this model with.";
        for (const rt of m.gguf_runtimes) {
          const opt = document.createElement("option");
          opt.value = rt;
          opt.textContent = rt === "hearth-mlx" ? "Hearth-MLX" : rt;
          if (rt === m.gguf_runtime) opt.selected = true;
          runtimeSelect.appendChild(opt);
        }
        actions.appendChild(runtimeSelect);
        actions.appendChild(btn("Reload", "", () => loadModel(m.id, cardCtxInput, runtimeSelect.value), isBusy));
      }
      actions.appendChild(btn("Unload", "", () => unloadModel(m.id), isBusy));
    } else if (downloadIncomplete) {
      const note = document.createElement("span");
      note.className = "hint";
      note.textContent = m.load_error || "Finish downloading this model before loading it.";
      note.title = note.textContent;
      actions.appendChild(note);
      actions.appendChild(btn("Open Downloads", "", () => window.location.assign("/downloads"), isBusy));
    } else if (unavailable) {
      const note = document.createElement("span");
      note.className = "hint";
      note.textContent = m.load_error || "Runtime support is not ready.";
      note.title = note.textContent;
      actions.appendChild(note);
      // Keep the safety gate, but do not render a dead control. A disabled button
      // emits no click event and gave admins no feedback at all. The server also
      // performs this preflight before unloading anything; this client-side response
      // simply makes the blocker immediate and visible.
      actions.appendChild(btn("Load", "primary", () => {
        toast(`Cannot load ${m.id}: ${m.load_error || "runtime support is not ready"}`, true, true);
      }, false));
    } else {
      let runtimeSelect = null;
      if (Array.isArray(m.gguf_runtimes) && m.gguf_runtimes.length > 1) {
        runtimeSelect = document.createElement("select");
        runtimeSelect.className = "model-mini-btn model-runtime-select";
        runtimeSelect.disabled = isBusy || window.hearthModelTests?.isRunning();
        runtimeSelect.setAttribute("aria-label", `Runtime for ${cardTitle}`);
        runtimeSelect.title = "Choose which GGUF backend runtime to load this model with.";
        for (const rt of m.gguf_runtimes) {
          const opt = document.createElement("option");
          opt.value = rt;
          opt.textContent = rt === "hearth-mlx" ? "Hearth-MLX" : rt;
          if (rt === m.gguf_runtime) opt.selected = true;
          runtimeSelect.appendChild(opt);
        }
        actions.appendChild(runtimeSelect);
      }
      actions.appendChild(btn("Load", "primary", () => loadModel(m.id, cardCtxInput, runtimeSelect?.value), isBusy));
    }
    if (!managedAutomatically && !externallyManaged && m.type !== "embeddings" && m.deletable !== false) {
      const needsUnload = loaded && m.backend === "llamacpp";
      const remove = btn("Delete", "danger", () => deleteModel(m.id), isBusy || needsUnload);
      if (needsUnload) remove.title = "Unload the model before deleting it.";
      actions.appendChild(remove);
    }
    if (["lemonade", "lmstudio", "q38rocm", "llamacpp", "hearth_npu"].includes(m.backend) && !NON_CHAT.includes(m.type) && m.type !== "embedding") {
      const thinkingLabel = document.createElement("label");
      thinkingLabel.className = "model-thinking-toggle";
      const thinkingInput = document.createElement("input");
      thinkingInput.type = "checkbox";
      thinkingInput.checked = m.enable_thinking !== false;
      thinkingInput.disabled = isBusy || window.hearthModelTests?.isRunning();
      thinkingInput.setAttribute("aria-label", `Enable thinking for ${m.id}`);
      thinkingInput.addEventListener("change", () => setModelThinking(m, thinkingInput));
      thinkingLabel.append(thinkingInput, document.createTextNode(" Enable thinking"));
      actions.appendChild(thinkingLabel);
    }
    if (!managedAutomatically && !unavailable && m.testable !== false && !NON_CHAT.includes(m.type) && m.type !== "embedding") {
      actions.appendChild(btn("Test Model", "", () => {
        window.location.assign(`/model-tests?backend=${encodeURIComponent(m.backend)}&model=${encodeURIComponent(m.id)}&action=test-model`);
      }, isBusy));
      actions.appendChild(btn("Reset repair", "", () => {
        window.location.assign(`/model-tests?backend=${encodeURIComponent(m.backend)}&model=${encodeURIComponent(m.id)}&action=reset`);
      }, isBusy));
    }
    return c;
  }

  async function prepareWan22Model(model) {
    if (busy) return;
    const stopTicker = startBusyOp(model.id, "Preparing", "Starting Wan 2.2 model download…");
    try {
      const res = await fetch("/api/models/wan22/prepare", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: "{}",
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "could not start the model download");
      toast("Wan 2.2 files are downloading. This card will show when the model is ready.");
    } catch (err) {
      toast(`Could not prepare Wan 2.2: ${err.message}`, true);
    } finally {
      endBusyOp(stopTicker);
      fetchModels();
    }
  }
  async function setModelThinking(model, input) {
    input.disabled = true;
    try {
      const res = await fetch("/api/models/thinking", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ backend: model.backend, model: model.id, enabled: input.checked }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "could not update model thinking");
      model.enable_thinking = data.enable_thinking;
      toast(`${data.enable_thinking ? "Enabled" : "Disabled"} thinking for ${model.id}`);
    } catch (err) {
      input.checked = model.enable_thinking !== false;
      toast(`Could not update thinking for ${model.id}: ${err.message}`, true);
    } finally {
      input.disabled = false;
    }
  }

  async function updateContextLength(model, input) {
    const value = parseInt(input.value, 10);
    const max = Number(model.max_context_length);
    if (!Number.isSafeInteger(value) || value < 512) {
      input.value = String(model.configured_context_length || model.loaded_context_length || model.context_window_tokens);
      toast("Context size must be at least 512 tokens.", true);
      return;
    }
    if (Number.isSafeInteger(max) && max > 0 && value > max) {
      input.value = String(model.configured_context_length || model.loaded_context_length || model.context_window_tokens);
      toast(`${model.id} supports at most ${max.toLocaleString()} context tokens.`, true);
      return;
    }
    input.disabled = true;
    try {
      const res = await fetch("/api/models/context", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ backend: model.backend, model: model.id, context_length: value }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "could not update context length");
      model.configured_context_length = data.context_length;
      if (data.reloaded) model.loaded_context_length = data.context_length;
      if (!(Number.isSafeInteger(Number(model.max_context_length)) && Number(model.max_context_length) > 0)) {
        model.context_window_tokens = data.context_length;
        model.context_window_source = "configured";
      }
      toast(`${data.reloaded ? "Reloaded" : "Saved"} ${model.id} at ${value.toLocaleString()} context tokens`);
      if (data.reloaded) fetchModels();
      else render();
    } catch (err) {
      input.value = String(model.configured_context_length || model.loaded_context_length || model.context_window_tokens);
      toast(`Could not update context size for ${model.id}: ${err.message}`, true);
    } finally {
      input.disabled = false;
    }
  }

  function btn(label, cls, onClick, disabled) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "model-mini-btn" + (cls ? " " + cls : "");
    b.textContent = label;
    if (disabled || window.hearthModelTests?.isRunning()) b.disabled = true;
    b.addEventListener("click", onClick);
    return b;
  }

  function renderGroups() {
    const q = (searchEl.value || "").trim().toLowerCase();
    groupsEl.innerHTML = "";
    const ordered = [...GROUPS, ...[...new Set(models.map((m) => m.backend))]
      .filter((k) => !LABEL[k]).map((k) => ({ key: k, label: k || "Other" }))];
    const activeModels = models.filter((m) => activeView === "online"
      ? m.backend === "opencode" : m.backend !== "opencode");
    const matching = activeModels.filter((m) =>
      (!q || (m.id || "").toLowerCase().includes(q)) &&
      (!warningsOnlyEl?.checked || m.resource_warning || m.load_status?.state === "error"));
    const isLoadedLocal = (m) => activeView === "local" && m.state === "loaded";
    // Keep Loaded models at the top for quick access, while also keeping every backend
    // panel populated with its models so single-model backends (such as Hearth-NPU or
    // FastFlowLM) never disappear from the page when their model is loaded.
    const sections = [
      { label: "Loaded models", list: matching.filter(isLoadedLocal) },
    ];
    const byLabel = new Map();
    const sectionOrder = ["Hearth-MLX", ...ordered.map((g) => g.label)];
    for (const m of matching) {
      const label = isHearthMlx(m) ? "Hearth-MLX" : (LABEL[m.backend] || m.backend || "Other");
      if (!byLabel.has(label)) byLabel.set(label, { label, list: [] });
      byLabel.get(label).list.push(m);
    }
    const seenLabels = new Set();
    for (const label of sectionOrder) {
      if (seenLabels.has(label) || !byLabel.has(label)) continue;
      seenLabels.add(label);
      sections.push(byLabel.get(label));
    }
    for (const [label, entry] of byLabel.entries()) {
      if (!seenLabels.has(label)) sections.push(entry);
    }
    for (const { label, list } of sections) {
      if (!list.length) continue;
      const section = document.createElement("div");
      section.className = "console-card span-all model-group";
      section.innerHTML = `<h3>${esc(label)} <span class="hint">· ${list.length}</span></h3>`;
      const grid = document.createElement("div");
      grid.className = "model-card2-grid";
      list.forEach((m) => grid.appendChild(card(m)));
      section.appendChild(grid);
      groupsEl.appendChild(section);
    }
    if (!matching.length) {
      groupsEl.innerHTML = warningsOnlyEl?.checked
        ? `<p class="hint">No models with recorded resource warnings match this filter.</p>` : q
        ? `<p class="hint">No models match “${esc(q)}”.</p>`
        : (activeView === "online"
          ? `<p class="hint">No online models are available. Configure the hosted provider in Settings.</p>`
          : `<p class="hint">No local models match this view. Get one from the <a href="/downloads">Downloads page</a>.</p>`);
    }
  }

  warningsOnlyEl?.addEventListener("change", renderGroups);
  viewTabs.forEach((tab) => tab.addEventListener("click", () => {
    activeView = tab.dataset.modelView;
    viewTabs.forEach((item) => {
      const selected = item === tab;
      item.classList.toggle("active", selected);
      item.setAttribute("aria-selected", String(selected));
    });
    localToolsEl.hidden = activeView !== "local";
    toolbarEl.hidden = activeView === "online";
    document.querySelector(".model-resource-hint").hidden = activeView === "online";
    renderGroups();
  }));

  maxContextBtn?.addEventListener("click", async () => {
    if (!confirm("Save every chat model's maximum reported context as its configured ctx-size? Loaded models apply it on their next Load.")) return;
    maxContextBtn.disabled = true;
    try {
      const res = await fetch("/api/models/context/max", { method: "POST" });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "could not update model contexts");
      const count = (data.updated || []).length;
      const skipped = (data.skipped || []).length;
      toast(`Saved max context for ${count} model${count === 1 ? "" : "s"}` + (skipped ? `; ${skipped} had no reported maximum.` : "."));
      fetchModels();
    } catch (err) {
      toast(`Could not set max contexts: ${err.message}`, true);
    } finally {
      maxContextBtn.disabled = false;
    }
  });

  // Cold-starting an on-demand backend's service (vLLM/KoboldCPP/FastFlowLM) can take 60-90+s
  // (confirmed live: a working vLLM cold-start took 91s). Real user report: this looked exactly
  // like a failed load, because the old code showed one static toast that auto-hid after 4s and
  // never touched the card again until the whole request finished — nothing on the page visibly
  // changed for the rest of the wait, so a perfectly successful load looked hung/broken. Now the
  // toast persists and ticks up every second, and the specific card shows a "Loading…" badge with
  // its buttons disabled, for the entire duration of the operation.
  function startBusyOp(id, label, baseMsg) {
    busy = true;
    busyModelId = id;
    busyLabel = label;
    renderGroups();
    const t0 = Date.now();
    toast(`${baseMsg} (0s elapsed)`, false, true);
    const timer = setInterval(() => {
      toast(`${baseMsg} (${Math.round((Date.now() - t0) / 1000)}s elapsed)`, false, true);
    }, 1000);
    return () => clearInterval(timer);
  }
  function endBusyOp(stopTicker) {
    stopTicker();
    busy = false;
    busyModelId = null;
    busyLabel = "";
  }

  // vLLM/KoboldCPP/FastFlowLM only run while a model is loaded — no model of theirs currently
  // "loaded" means the service itself is stopped, so loading one starts it from cold (confirmed
  // live: vLLM took 91s). LM Studio/Lemonade are always-on processes, so there's no service to
  // start for them — only the on-demand three ever need this extra warning.
  const ON_DEMAND_BACKENDS = new Set(["vllm", "kobold", "q38rocm", "fastflowlm"]);

  async function loadModel(modelKey, cardCtxInput = null, runtime = null) {
    if (busy || window.hearthModelTests?.isRunning()) return;
    const targetModel = models.find((m) => m.id === modelKey);
    const target = targetModel?.backend;
    const optCtxRaw = el("opt-context")?.value;
    const cardCtxRaw = cardCtxInput?.value;
    let chosenContext;
    if (optCtxRaw) {
      chosenContext = Number(optCtxRaw);
    } else if (cardCtxRaw) {
      const parsed = parseInt(cardCtxRaw, 10);
      if (Number.isSafeInteger(parsed) && parsed >= 512) chosenContext = parsed;
    }
    const supportTypes = new Set(["embeddings", "embedding", "transcription", "tts"]);
    const other = models.filter(
      (m) => m.state === "loaded" && m.id !== modelKey
        && m.externally_managed !== true
        && !supportTypes.has(m.type)
    );
    const serviceIsDown = ON_DEMAND_BACKENDS.has(target) && !models.some((m) => m.backend === target && m.state === "loaded");

    const runtimeLabel = runtime
      ? (runtime === "hearth-mlx" ? "Hearth-MLX" : runtime)
      : (targetModel ? backendLabelFor(targetModel) : "");
    const displayName = targetModel?.backend === "llamacpp" && targetModel?.short_name
      ? targetModel.short_name
      : modelKey;
    const viaSuffix = runtimeLabel ? ` via ${runtimeLabel}` : "";

    const lines = [`Load ${displayName}${viaSuffix}?`];
    if (other.length) {
      lines.push(`The currently loaded chat model will be unloaded: ${other.map((m) => m.id).join(", ")}.`);
    }
    if (target === "lemonade") {
      lines.push("Voice input, voice output, and embedding/RAG support models will be kept loaded.");
    }
    if (serviceIsDown) {
      lines.push(`${runtimeLabel || LABEL[target] || target}'s service is currently stopped, so this will start it from cold — that can take up to ~1-2 minutes.`);
    }
    const needsConfirmation = other.length > 0 || target === "lemonade" || serviceIsDown;
    if (needsConfirmation && !confirm(lines.join("\n\n"))) return;

    const stopTicker = startBusyOp(modelKey, "Loading", `Loading ${displayName}${viaSuffix}… (cold starts can take up to ~1-2 min)`);
    try {
      const res = await fetch("/api/models/load", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          model: modelKey,
          runtime: runtime || undefined,
          identifier: el("opt-identifier")?.value.trim() || undefined,
          context_length: chosenContext,
          ttl: el("opt-ttl")?.value ? Number(el("opt-ttl").value) : undefined,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "load failed");
      toast(data.unloaded?.length ? `Loaded ${displayName}${viaSuffix} (unloaded ${data.unloaded.join(", ")})` : `Loaded ${displayName}${viaSuffix}`);
    } catch (err) {
      toast(`Failed to load ${displayName}${viaSuffix}: ${err.message}`, true);
    }
    endBusyOp(stopTicker);
    fetchModels();
  }

  async function unloadModel(id) {
    if (busy || window.hearthModelTests?.isRunning()) return;
    const target = models.find((m) => m.id === id)?.backend;
    // For the on-demand backends, "unload" isn't just freeing RAM — vllm_client/kobold_client/
    // fastflowlm_client's unload_model() all stop the whole systemd service (confirmed by
    // reading each one directly), since that's the only way vLLM/KoboldCPP work and how
    // FastFlowLM releases the NPU. So unloading here means the *next* Load on this backend is a
    // full cold start again (~1-2 min), not instant — worth surfacing before it happens, same
    // reasoning as the cold-start warning added to loadModel() above.
    const lines = [`Unload ${id}?`];
    if (ON_DEMAND_BACKENDS.has(target)) {
      lines.push(`This stops ${LABEL[target] || target}'s service entirely (it only runs while a model is loaded) — loading a model here again will be a cold start, which can take up to ~1-2 minutes.`);
    }
    if (!confirm(lines.join("\n\n"))) return;

    const stopTicker = startBusyOp(id, "Unloading", `Unloading ${id}…`);
    const controller = new AbortController();
    const requestTimeout = setTimeout(() => controller.abort(), 75000);
    try {
      const res = await fetch("/api/models/unload", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ identifier: id }), signal: controller.signal,
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "unload failed");
      toast(`Unloaded ${id}`);
    } catch (err) {
      const detail = err.name === "AbortError"
        ? "request timed out; the backend may still be finishing an active request"
        : err.message;
      toast(`Failed to unload ${id}: ${detail}`, true);
    } finally {
      clearTimeout(requestTimeout);
    }
    endBusyOp(stopTicker);
    fetchModels();
  }

  async function deleteModel(id) {
    if (busy || window.hearthModelTests?.isRunning()) return;
    const m = models.find((mm) => mm.id === id);
    const parts = m?.part_count > 1 ? ` and all ${m.part_count} file parts` : "";
    const lines = [`Permanently delete "${id}"${parts} from disk? This cannot be undone.`];
    if (m?.state === "loaded" && ON_DEMAND_BACKENDS.has(m.backend)) {
      lines.push(`It's currently loaded, so this also stops ${LABEL[m.backend] || m.backend}'s service first.`);
    }
    if (!confirm(lines.join("\n\n"))) return;
    const stopTicker = startBusyOp(id, "Deleting", `Deleting ${id}…`);
    try {
      const res = await fetch("/api/models/delete", {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ identifier: id }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "delete failed");
      toast(`Deleted ${id}`);
    } catch (err) { toast(`Failed to delete ${id}: ${err.message}`, true); }
    endBusyOp(stopTicker);
    fetchModels();
  }

  el("refresh").addEventListener("click", fetchModels);
  searchEl.addEventListener("input", renderGroups);
  fetchModels();
  setInterval(() => {
    if (document.visibilityState === "visible" && !isEditingContext && !busy) fetchModels();
  }, 5000);
})();
