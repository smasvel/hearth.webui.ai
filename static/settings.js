(() => {
  const BACKEND_LABELS = { lmstudio: "LM Studio", lemonade: "Lemonade", llamacpp: "llama.cpp", vllm: "vLLM", opencode: "opencode.ai", kobold: "KoboldCPP", q38rocm: "q38rocm", fastflowlm: "FastFlowLM", hearth_npu: "Hearth-NPU" };
  const BACKEND_ORDER = ["hearth_npu", "fastflowlm", "q38rocm", "llamacpp", "lemonade", "lmstudio", "kobold", "vllm", "opencode"];

  const settingsForm = document.getElementById("settings-form");
  const settingsSaveBar = document.querySelector(".settings-save-bar");
  const settingsDirtyStatusEl = document.getElementById("settings-dirty-status");
  const settingsTabs = [...document.querySelectorAll("[data-settings-tab]")];
  const settingsPanels = [...document.querySelectorAll("[data-settings-panel]")];
  const backendTabs = [...document.querySelectorAll("[data-backend-tab]")];
  const backendPanels = [...document.querySelectorAll("[data-backend-panel]")];

  let activeSection = "backends";
  let activeBackend = "lmstudio";
  let isDirty = false;

  function setDirty(dirty, message) {
    isDirty = dirty;
    if (settingsSaveBar) settingsSaveBar.classList.toggle("is-dirty", dirty);
    if (settingsDirtyStatusEl) {
      settingsDirtyStatusEl.textContent = message || (dirty
        ? "You have unsaved changes."
        : "Overrides take effect immediately after saving.");
    }
  }

  function updateHash() {
    const nextHash = activeSection === "backends"
      ? `#backends/${activeBackend}`
      : `#${activeSection}`;
    if (window.location.hash !== nextHash) {
      history.replaceState(null, "", nextHash);
    }
  }

  function selectSection(sectionId, { updateUrl = true } = {}) {
    if (!settingsPanels.some((p) => p.dataset.settingsPanel === sectionId)) {
      sectionId = "backends";
    }
    activeSection = sectionId;
    for (const tab of settingsTabs) {
      const selected = tab.dataset.settingsTab === sectionId;
      tab.classList.toggle("active", selected);
      tab.setAttribute("aria-selected", String(selected));
      tab.tabIndex = selected ? 0 : -1;
    }
    for (const panel of settingsPanels) {
      panel.hidden = panel.dataset.settingsPanel !== sectionId;
    }
    if (updateUrl) updateHash();
  }

  function selectBackend(backendId, { updateUrl = true } = {}) {
    if (!backendPanels.some((p) => p.dataset.backendPanel === backendId)) {
      backendId = "lmstudio";
    }
    activeBackend = backendId;
    for (const tab of backendTabs) {
      const selected = tab.dataset.backendTab === backendId;
      tab.classList.toggle("active", selected);
      tab.setAttribute("aria-selected", String(selected));
      tab.tabIndex = selected ? 0 : -1;
    }
    for (const panel of backendPanels) {
      panel.hidden = panel.dataset.backendPanel !== backendId;
    }
    if (updateUrl) updateHash();
  }

  function applyHashRoute() {
    const raw = (window.location.hash || "").replace(/^#/, "").trim();
    if (!raw) {
      selectSection(activeSection, { updateUrl: false });
      selectBackend(activeBackend, { updateUrl: false });
      return;
    }
    const [sectionPart, backendPart] = raw.split("/");
    if (settingsPanels.some((p) => p.dataset.settingsPanel === sectionPart)) {
      selectSection(sectionPart, { updateUrl: false });
      if (sectionPart === "backends" && backendPart && backendPanels.some((p) => p.dataset.backendPanel === backendPart)) {
        selectBackend(backendPart, { updateUrl: false });
      }
      return;
    }
    // Allow direct #lmstudio / #kobold / #opencode hashes too.
    if (backendPanels.some((p) => p.dataset.backendPanel === sectionPart)) {
      selectSection("backends", { updateUrl: false });
      selectBackend(sectionPart, { updateUrl: false });
    }
  }

  function bindTabKeyboard(tabs, onSelect, orientation) {
    const prevKey = orientation === "vertical" ? "ArrowUp" : "ArrowLeft";
    const nextKey = orientation === "vertical" ? "ArrowDown" : "ArrowRight";
    tabs.forEach((tab, index) => {
      tab.addEventListener("keydown", (event) => {
        let nextIndex = null;
        if (event.key === nextKey) nextIndex = (index + 1) % tabs.length;
        else if (event.key === prevKey) nextIndex = (index - 1 + tabs.length) % tabs.length;
        else if (event.key === "Home") nextIndex = 0;
        else if (event.key === "End") nextIndex = tabs.length - 1;
        if (nextIndex === null) return;
        event.preventDefault();
        const target = tabs[nextIndex];
        onSelect(target);
        target.focus();
      });
    });
  }

  settingsTabs.forEach((tab) => {
    tab.addEventListener("click", () => selectSection(tab.dataset.settingsTab));
  });
  backendTabs.forEach((tab) => {
    tab.addEventListener("click", () => selectBackend(tab.dataset.backendTab));
  });
  bindTabKeyboard(settingsTabs, (tab) => selectSection(tab.dataset.settingsTab), "horizontal");
  bindTabKeyboard(backendTabs, (tab) => selectBackend(tab.dataset.backendTab), "vertical");
  window.addEventListener("hashchange", applyHashRoute);
  applyHashRoute();

  function revealElementPanel(el) {
    const section = el.closest("[data-settings-panel]");
    if (section) selectSection(section.dataset.settingsPanel);
    const backendPanel = el.closest("[data-backend-panel]");
    if (backendPanel) selectBackend(backendPanel.dataset.backendPanel);
  }

  if (settingsForm) {
    const onFormFieldEdit = (event) => {
      const target = event.target;
      if (!target || !target.matches("input, select, textarea")) return;
      if (target.classList.contains("restart-backend-cb") || target.id === "restart-preserve-mandatory") return;
      if (target.classList.contains("model-picker-search")) return;
      setDirty(true);
    };
    settingsForm.addEventListener("input", onFormFieldEdit);
    settingsForm.addEventListener("change", onFormFieldEdit);
  }

  const restartBackendsBtn = document.getElementById("restart-backends");
  const restartQ38rocmBtn = document.getElementById("restart-q38rocm");
  const restartLlamacppBtn = document.getElementById("restart-llamacpp");
  const restartHearthNpuBtn = document.getElementById("restart-hearth-npu");
  const restartHearthBtn = document.getElementById("restart-hearth");
  const restartResults = document.getElementById("restart-results");
  const restartStatusEl = document.getElementById("restart-status");
  const restartHistoryEl = document.getElementById("restart-history");
  const restartJobHistoryEl = document.getElementById("restart-job-history");
  const preserveMandatoryEl = document.getElementById("restart-preserve-mandatory");

  function setRestartButtonsDisabled(disabled) {
    if (restartBackendsBtn) restartBackendsBtn.disabled = disabled;
    if (restartHearthBtn) restartHearthBtn.disabled = disabled;
    if (restartQ38rocmBtn) restartQ38rocmBtn.disabled = disabled;
    if (restartLlamacppBtn) restartLlamacppBtn.disabled = disabled;
    if (restartHearthNpuBtn) restartHearthNpuBtn.disabled = disabled;
  }

  async function loadRestartHistory() {
    try {
      const res = await fetch("/api/admin/service-status");
      const data = await res.json();
      if (restartHistoryEl && data.services) {
        restartHistoryEl.innerHTML = "<strong>Service status:</strong><br/>" + data.services.map(s =>
          `${escapeHtml(s.service)}: ${escapeHtml(s.status)}${s.detail ? " — " + escapeHtml(s.detail) : ""} (updated ${new Date(s.updated_at * 1000).toLocaleTimeString()})`
        ).join("<br/>");
      }
      if (restartJobHistoryEl && Array.isArray(data.restart_jobs)) {
        if (data.restart_jobs.length === 0) {
          restartJobHistoryEl.innerHTML = "";
        } else {
          restartJobHistoryEl.innerHTML = "<strong>Recent restarts:</strong><br/>" + data.restart_jobs.slice(0, 6).map(j => {
            const when = j.started_at ? new Date(j.started_at * 1000).toLocaleTimeString() : "";
            const detail = j.error ? `${j.detail || "error"} (${j.error})` : (j.detail || "");
            return `${escapeHtml(j.scope)}: ${escapeHtml(j.status)} (${j.progress}/${j.total})${detail ? " — " + escapeHtml(detail) : ""}${when ? " (" + escapeHtml(when) + ")" : ""}`;
          }).join("<br/>");
        }
      }
      // Update dedicated Lemonade status display
      const lemonadeStatusEl = document.getElementById("lemonade-sudo-status");
      if (lemonadeStatusEl && data.services) {
        const lemon = data.services.find(s => s.service.startsWith("Lemonade") && s.service !== "Lemonade");
        if (lemon) {
          const statusClass = lemon.status === "active" ? "is-started" : lemon.status === "inactive" ? "is-inactive" : "";
          lemonadeStatusEl.innerHTML = `Lemonade service: <span class="service-control-status ${statusClass}">${escapeHtml(lemon.service)} — ${escapeHtml(lemon.status)}</span>${lemon.detail ? " — " + escapeHtml(lemon.detail) : ""}`;
        }
      }
    } catch (e) { /* ignore */ }
  }
  // Render per-backend start/stop controls
  async function renderBackendControls() {
    const container = document.getElementById("backend-controls");
    if (!container) return;
    try {
      const res = await fetch("/api/admin/service-status");
      const data = await res.json();
      const services = data.services || [];
      container.innerHTML = services.map(s => {
        const name = escapeHtml(s.service);
        const status = escapeHtml(s.status);
        const isControllable = s.service !== "hearth";
        const isRunning = ["started", "active", "ok"].includes(s.status);
        const isBusy = ["restarting", "starting", "stopping"].includes(s.status);
        const canStart = isControllable && !isRunning && !isBusy;
        const canStop = isControllable && isRunning && !isBusy;
        const statusClass = isRunning
          ? "is-started"
          : s.status === "error"
            ? "is-error"
            : ["inactive", "stopped"].includes(s.status)
              ? "is-inactive"
              : "";
        return `<div class="service-control-row">
          <span class="service-control-name">${name}</span>
          <span class="service-control-status ${statusClass}">${status}</span>
          ${canStart ? `<button class="panel-btn backend-start-btn" data-backend="${name}" type="button">Start</button>` : ''}
          ${canStop ? `<button class="panel-btn settings-btn-secondary backend-stop-btn" data-backend="${name}" type="button">Stop</button>` : ''}
        </div>`;
      }).join("");
      container.querySelectorAll(".backend-start-btn").forEach(btn => {
        btn.addEventListener("click", async () => {
          btn.disabled = true;
          try {
            const r = await fetch("/api/admin/start-backend", { method: "POST", headers: { "Content-Type": "application/json", "X-CSRF-Token": document.querySelector('meta[name="csrf-token"]').content }, body: JSON.stringify({ backend: btn.dataset.backend }) });
            const d = await r.json();
            restartResults.textContent = d.message || (d.ok ? "Started" : "Failed");
          } catch (e) { restartResults.textContent = `Error: ${e.message}`; }
          renderBackendControls();
          loadRestartHistory();
        });
      });
      container.querySelectorAll(".backend-stop-btn").forEach(btn => {
        btn.addEventListener("click", async () => {
          btn.disabled = true;
          try {
            const r = await fetch("/api/admin/stop-backend", { method: "POST", headers: { "Content-Type": "application/json", "X-CSRF-Token": document.querySelector('meta[name="csrf-token"]').content }, body: JSON.stringify({ backend: btn.dataset.backend }) });
            const d = await r.json();
            restartResults.textContent = d.message || (d.ok ? "Stopped" : "Failed");
          } catch (e) { restartResults.textContent = `Error: ${e.message}`; }
          renderBackendControls();
          loadRestartHistory();
        });
      });
    } catch (e) { container.textContent = `Could not load service status: ${e.message}`; }
  }
  renderBackendControls();

  loadRestartHistory();

  // Auto-refresh service status periodically for live labels
  setInterval(() => {
    loadRestartHistory();
    renderBackendControls();
  }, 5000);

  async function pollRestartJob(jobId) {
    const interval = setInterval(async () => {
      try {
        const res = await fetch(`/api/admin/restart-status/${jobId}`);
        const data = await res.json();
        if (restartStatusEl) {
          restartStatusEl.textContent = `${data.status}: ${data.progress}/${data.total} — ${data.detail || ""}`;
        }
        // Refresh service labels live during restart
        loadRestartHistory();
        renderBackendControls();
        if (data.status === "done" || data.status === "error") {
          clearInterval(interval);
          setRestartButtonsDisabled(false);
        }
      } catch (e) {
        clearInterval(interval);
        setRestartButtonsDisabled(false);
      }
    }, 1000);
  }

  async function adminAction(url, label) {
    if (!window.confirm(`${label}? This may interrupt active requests.`)) return;
    restartResults.textContent = `${label}…`;
    setRestartButtonsDisabled(true);
    try {
      let body = {};
      if (url === "/api/admin/restart-backends") {
        const checked = [...document.querySelectorAll(".restart-backend-cb:checked")].map(cb => cb.value);
        body = { backends: checked, preserve_mandatory: preserveMandatoryEl ? preserveMandatoryEl.checked : true };
      }
      const response = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json", "X-CSRF-Token": document.querySelector('meta[name="csrf-token"]').content }, body: JSON.stringify(body) });
      const data = await response.json();
      if (url.endsWith("restart-hearth")) {
        restartResults.textContent = data.message || "Hearth is restarting.";
        if (data.job_id) pollRestartJob(data.job_id);
        else setRestartButtonsDisabled(false);
      } else {
        restartResults.innerHTML = Object.entries(data).filter(([k]) => k !== "_job_id").map(([name, result]) => `<div>${escapeHtml(name)}: ${result.ok ? escapeHtml(result.message || "Restart requested") : escapeHtml(result.message)}</div>`).join("");
        if (data._job_id) pollRestartJob(data._job_id);
        else setRestartButtonsDisabled(false);
        loadRestartHistory();
        renderBackendControls();
      }
    } catch (error) {
      restartResults.textContent = `Could not complete ${label}: ${error.message}`;
      setRestartButtonsDisabled(false);
    }
  }
  restartBackendsBtn?.addEventListener("click", () => adminAction("/api/admin/restart-backends", "Restart selected backends"));
  restartQ38rocmBtn?.addEventListener("click", () => adminAction("/api/admin/restart-q38rocm", "Restart q38rocm"));
  restartLlamacppBtn?.addEventListener("click", () => adminAction("/api/admin/restart-llamacpp", "Restart llama.cpp"));
  restartHearthNpuBtn?.addEventListener("click", () => adminAction("/api/admin/restart-hearth-npu", "Restart Hearth-NPU"));
  restartHearthBtn?.addEventListener("click", () => adminAction("/api/admin/restart-hearth", "Restart Hearth"));
  const settingsLmstudioUrlEl = document.getElementById("settings-lmstudio-url");
  const settingsLmstudioKeyEl = document.getElementById("settings-lmstudio-key");
  const settingsLmstudioLoadParallelEl = document.getElementById("settings-lmstudio-load-parallel");
  const settingsLemonadeUrlEl = document.getElementById("settings-lemonade-url");
  const settingsLemonadeKeyEl = document.getElementById("settings-lemonade-key");
  const settingsVllmUrlEl = document.getElementById("settings-vllm-url");
  const settingsVllmKeyEl = document.getElementById("settings-vllm-key");
  const settingsOpencodeUrlEl = document.getElementById("settings-opencode-url");
  const settingsOpencodePlanEl = document.getElementById("settings-opencode-plan");
  const settingsOpencodeKeyEl = document.getElementById("settings-opencode-key");
  const settingsOpencodeStatusEl = document.getElementById("settings-opencode-status");
  const settingsOpencodeClientPlanEl = document.getElementById("settings-opencode-client-plan");
  const settingsOpencodeClientKeyEl = document.getElementById("settings-opencode-client-key");
  const settingsOpencodeClientStatusEl = document.getElementById("settings-opencode-client-status");
  const settingsOpencodeClientTestBtn = document.getElementById("settings-opencode-client-test");
  const settingsOpencodeClientClearBtn = document.getElementById("settings-opencode-client-clear");
  const settingsOpencodeClientResultEl = document.getElementById("settings-opencode-client-result");
  const settingsOpenOpencodeBackendBtn = document.getElementById("settings-open-opencode-backend");
  const settingsHfTokenEl = document.getElementById("settings-hf-token");
  const settingsHfStatusEl = document.getElementById("settings-hf-status");
  const settingsTestHfBtn = document.getElementById("settings-test-hf");
  const hfClearTokenBtn = document.getElementById("hf-clear-token");
  const settingsTestHfResultEl = document.getElementById("settings-test-hf-result");
  const settingsKoboldUrlEl = document.getElementById("settings-kobold-url");
  const settingsKoboldKeyEl = document.getElementById("settings-kobold-key");
  const settingsKoboldDraftModelEl = document.getElementById("settings-kobold-draft-model");
  const settingsKoboldDraftAmountEl = document.getElementById("settings-kobold-draft-amount");


  const settingsQ38rocmUrlEl = document.getElementById("settings-q38rocm-url");
  const settingsQ38rocmKeyEl = document.getElementById("settings-q38rocm-key");
  const settingsLlamacppUrlEl = document.getElementById("settings-llamacpp-url");
  const settingsLlamacppBinaryEl = document.getElementById("settings-llamacpp-binary");
  const settingsLlamacppContextEl = document.getElementById("settings-llamacpp-context");
  const settingsLlamacppDirsEl = document.getElementById("settings-llamacpp-dirs");
  const settingsTestLlamacppBtn = document.getElementById("settings-test-llamacpp");
  const settingsTestLlamacppResultEl = document.getElementById("settings-test-llamacpp-result");
  const settingsFastflowlmUrlEl = document.getElementById("settings-fastflowlm-url");
  const settingsFastflowlmKeyEl = document.getElementById("settings-fastflowlm-key");
  const settingsHearthNpuUrlEl = document.getElementById("settings-hearth-npu-url");
  const settingsHearthNpuKeyEl = document.getElementById("settings-hearth-npu-key");
  const settingsDefaultModelEl = document.getElementById("settings-default-model");
  const settingsWebSearchEnabledEl = document.getElementById("settings-web-search-enabled");
  const settingsWebSearchModeEl = document.getElementById("settings-web-search-mode");
  const settingsWebSearchMaxResultsEl = document.getElementById("settings-web-search-max-results");
  const settingsWebSearchMaxPagesEl = document.getElementById("settings-web-search-max-pages");
  const settingsWebSearchDirectUrlsEl = document.getElementById("settings-web-search-direct-urls");
  const settingsWebSearchBrowserEnabledEl = document.getElementById("settings-web-search-browser-enabled");
  const settingsCaddyInfoEl = document.getElementById("settings-caddy-info");
  const settingsSaveBtn = document.getElementById("settings-save-btn");
  const settingsTestLmstudioBtn = document.getElementById("settings-test-lmstudio");
  const settingsTestLmstudioResultEl = document.getElementById("settings-test-lmstudio-result");
  const settingsTestLemonadeBtn = document.getElementById("settings-test-lemonade");
  const settingsTestLemonadeResultEl = document.getElementById("settings-test-lemonade-result");
  const settingsTestVllmBtn = document.getElementById("settings-test-vllm");
  const settingsTestVllmResultEl = document.getElementById("settings-test-vllm-result");
  const settingsTestOpencodeBtn = document.getElementById("settings-test-opencode");
  const opencodePlanDefaults = {
    payg: "https://opencode.ai/inference/openai",
    go: "https://opencode.ai/inference/go/openai",
  };
  function opencodeOverrideToSend() {
    // A prefilled plan-derived default is not an override — sending it back would
    // pin that single product endpoint forever (observed: a Go subscriber's plan
    // select was silently neutralized by the auto-filled URL). Only a genuinely
    // custom (advanced) base URL is sent.
    const value = settingsOpencodeUrlEl.value.trim();
    const known = Object.values(opencodePlanDefaults);
    return value && !known.includes(value) ? value : "";
  }
  const settingsTestOpencodeResultEl = document.getElementById("settings-test-opencode-result");
  const opencodeClearKeyBtn = document.getElementById("opencode-clear-key");
  const settingsTestKoboldBtn = document.getElementById("settings-test-kobold");
  const settingsTestKoboldResultEl = document.getElementById("settings-test-kobold-result");
  const settingsTestQ38rocmBtn = document.getElementById("settings-test-q38rocm");
  const settingsTestQ38rocmResultEl = document.getElementById("settings-test-q38rocm-result");
  const settingsTestFastflowlmBtn = document.getElementById("settings-test-fastflowlm");
  const settingsTestFastflowlmResultEl = document.getElementById("settings-test-fastflowlm-result");
  const settingsTestHearthNpuBtn = document.getElementById("settings-test-hearth-npu");
  const settingsTestHearthNpuResultEl = document.getElementById("settings-test-hearth-npu-result");
  const settingsTestCaddyLmstudioBtn = document.getElementById("settings-test-caddy-lmstudio");
  const settingsTestCaddyLemonadeBtn = document.getElementById("settings-test-caddy-lemonade");
  const settingsTestCaddyVllmBtn = document.getElementById("settings-test-caddy-vllm");
  const settingsTestCaddyKoboldBtn = document.getElementById("settings-test-caddy-kobold");
  const settingsTestCaddyFastflowlmBtn = document.getElementById("settings-test-caddy-fastflowlm");
  const settingsTestCaddyHearthNpuBtn = document.getElementById("settings-test-caddy-hearth-npu");
  const settingsTestCaddyResultEl = document.getElementById("settings-test-caddy-result");
  const settingsLemonadeThinkingEl = document.getElementById("settings-lemonade-thinking");
  const settingsTailscaleDetectedEl = document.getElementById("settings-tailscale-detected");
  const settingsTailscaleEnabledEl = document.getElementById("settings-tailscale-enabled");
  const gatewayMode = document.getElementById("gateway-mode");
  const gatewayIpv4 = document.getElementById("gateway-ipv4");
  const gatewayIpv6 = document.getElementById("gateway-ipv6");
  const gatewayAdd = document.getElementById("gateway-add");
  let savedPolicy;
  function gatewayChanges() {
    if (!savedPolicy) return {};
    const ips = [...gatewayIpv4.value.split(/[\s,;]+/), ...gatewayIpv6.value.split(/[\s,;]+/)].filter(Boolean);
    const policy = { mode: gatewayMode.value, ips };
    if (policy.mode === savedPolicy.mode && ips.join() === savedPolicy.ips.join()) return {};
    return { gateway_ip_policy: policy };
  }
  gatewayAdd.addEventListener("click", () => {
    const ip = gatewayAdd.dataset.ip;
    const field = ip.includes(":") ? gatewayIpv6 : gatewayIpv4;
    const ips = new Set(field.value.split(/[\s,]+/).filter(Boolean));
    ips.add(ip);
    field.value = [...ips].join("\n");
    field.dispatchEvent(new Event("input", { bubbles: true }));
  });

  const settingsTailscaleIpOverrideEl = document.getElementById("settings-tailscale-ip-override");
  const settingsTestTailscaleResultEl = document.getElementById("settings-test-tailscale-result");
  const settingsChatDefaultMaxTokensEl = document.getElementById("settings-chat-default-max-tokens");
  const settingsChatMaxMaxTokensEl = document.getElementById("settings-chat-max-max-tokens");
  const settingsChatMaxMessagesEl = document.getElementById("settings-chat-max-messages");
  const settingsChatMaxMessageCharsEl = document.getElementById("settings-chat-max-message-chars");
  const settingsChatMaxToolRoundsEl = document.getElementById("settings-chat-max-tool-rounds");
  const settingsOpencodeCompactionKeepTokensEl = document.getElementById("settings-opencode-compaction-keep-tokens");
  const settingsOpencodeCompactionBufferEl = document.getElementById("settings-opencode-compaction-buffer");
  const settingsOpencodeCompactionAutoEl = document.getElementById("settings-opencode-compaction-auto");
  const settingsOpencodeAdvertiseLoadedContextEl = document.getElementById("settings-opencode-advertise-loaded-context");
  const settingsOpencodeContextFallbackEl = document.getElementById("settings-opencode-context-fallback");

  // An empty field means "clear the override, fall back to the built-in default" — send null
  // rather than Number("") === 0, which the server would reject as out of range.
  const numOrNull = (el) => (el.value.trim() === "" ? null : Number(el.value));

  let models = [];
  let savedDefaultModel = ""; // "backend/model_id", from Settings' lan_default_model ("" = auto)

  function escapeHtml(str) {
    return String(str).replace(/[&<>"']/g, (c) => ({
      "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
    }[c]));
  }

  function addSystemMessage(text, isError) {
    // No chat pane on this page — surface feedback the same lightweight toast way the
    // Users page does.
    const el = document.createElement("div");
    el.className = `users-toast ${isError ? "test-result-fail" : "test-result-ok"}`;
    el.textContent = text;
    document.body.appendChild(el);
    setTimeout(() => el.remove(), 4000);
  }

  // Populates the "Default LAN model" dropdown from the live model list. Re-applies
  // savedDefaultModel after rebuilding the options so a model-list refresh doesn't reset
  // the admin's saved choice back to "Auto".
  function renderDefaultModelSelect() {
    const chatModels = models.filter((m) =>
      m.loadable !== false && m.lan_compatible !== false
      && !["embeddings", "transcription", "tts"].includes(m.type));
    settingsDefaultModelEl.innerHTML = '<option value="">Auto (recommended)</option>';
    const backends = [...BACKEND_ORDER, ...chatModels.map((m) => m.backend)]
      .filter((backend, index, all) => backend && all.indexOf(backend) === index);
    for (const backend of backends) {
      const backendModels = chatModels.filter((m) => m.backend === backend);
      if (backendModels.length === 0) continue;
      const group = document.createElement("optgroup");
      group.label = BACKEND_LABELS[backend] || backend;
      for (const m of backendModels) {
        const opt = document.createElement("option");
        opt.value = `${m.backend}/${m.id}`;
        const baseLabel = m.display_label || `${m.short_name || m.id} - ${BACKEND_LABELS[m.backend] || m.backend}`;
        opt.textContent = `${baseLabel}${m.state === "loaded" ? " (loaded)" : ""}`;
        opt.title = `${baseLabel} (${m.id})`;
        group.appendChild(opt);
      }
      settingsDefaultModelEl.appendChild(group);
    }
    // Keep the saved choice selected even if it's not in the current list (e.g. a backend
    // that's temporarily unreachable) - falls back to "Auto" display only if truly absent
    // from the dropdown's own options, matching a native <select>'s own behavior.
    settingsDefaultModelEl.value = savedDefaultModel;
  }

  async function fetchModelsForDefault() {
    try {
      const res = await fetch("/api/models");
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "failed to list models");
      models = data.models || [];
      renderDefaultModelSelect();
    } catch {
      // Non-fatal for this page - the dropdown just stays at whatever it already had
      // (or "Auto" only, on first load), same fail-soft contract as the rest of this app.
    }
  }

  function applySettings(data) {
    settingsLmstudioUrlEl.value = data.lmstudio_base_url || "";
    settingsLmstudioKeyEl.value = data.lmstudio_api_key || "";
    settingsLmstudioLoadParallelEl.value = data.lmstudio_load_parallel || "";
    settingsLemonadeUrlEl.value = data.lemonade_base_url || "";
    settingsLemonadeKeyEl.value = data.lemonade_api_key || "";
    settingsVllmUrlEl.value = data.vllm_base_url || "";
    settingsVllmKeyEl.value = data.vllm_api_key || "";
    settingsOpencodePlanEl.value = data.opencode_api_plan === "payg" ? "payg" : "go";
    settingsOpencodeUrlEl.value = data.opencode_api_base_url || opencodePlanDefaults[settingsOpencodePlanEl.value];
    settingsOpencodeKeyEl.value = data.opencode_api_key || "";
    if (settingsOpencodeClientPlanEl) settingsOpencodeClientPlanEl.value = settingsOpencodePlanEl.value;
    if (settingsOpencodeClientKeyEl) settingsOpencodeClientKeyEl.value = settingsOpencodeKeyEl.value;
    updateOpencodeStatus(Boolean((data.opencode_api_key || "").trim()), settingsOpencodePlanEl.value);
    updateHfStatus(data);
    settingsKoboldUrlEl.value = data.kobold_base_url || "";
    settingsKoboldKeyEl.value = data.kobold_api_key || "";
    settingsKoboldDraftModelEl.value = data.kobold_draft_model || "";
    settingsKoboldDraftAmountEl.value = data.kobold_draft_amount || "";


    settingsQ38rocmUrlEl.value = data.q38rocm_base_url || "";
    settingsQ38rocmKeyEl.value = data.q38rocm_api_key || "";
    settingsLlamacppUrlEl.value = data.llamacpp_base_url || "";
    settingsLlamacppBinaryEl.value = data.llamacpp_binary || "";
    settingsLlamacppContextEl.value = data.llamacpp_context || "";
    settingsLlamacppDirsEl.value = data.llamacpp_model_dirs || "";
    settingsFastflowlmUrlEl.value = data.fastflowlm_base_url || "";
    settingsFastflowlmKeyEl.value = data.fastflowlm_api_key || "";
    if (settingsHearthNpuUrlEl) settingsHearthNpuUrlEl.value = data.hearth_npu_base_url || "";
    if (settingsHearthNpuKeyEl) settingsHearthNpuKeyEl.value = data.hearth_npu_api_key || "";
    savedDefaultModel = data.lan_default_model || "";
    renderDefaultModelSelect();
    settingsWebSearchEnabledEl.checked = data.web_search_enabled !== false;
    settingsWebSearchModeEl.value = data.web_search_mode || "automatic";
    settingsWebSearchMaxResultsEl.value = data.web_search_max_results ?? 6;
    settingsWebSearchMaxPagesEl.value = data.web_search_max_pages ?? 100;
    settingsWebSearchDirectUrlsEl.checked = data.web_search_direct_urls !== false;
    settingsWebSearchBrowserEnabledEl.checked = data.web_search_browser_enabled !== false;
    updateWebSearchControls();

    settingsChatDefaultMaxTokensEl.value = data.chat_default_max_tokens ?? 32768;
    settingsChatMaxMaxTokensEl.value = data.chat_max_max_tokens ?? 32768;
    settingsChatMaxMessagesEl.value = data.chat_max_messages ?? 500;
    settingsChatMaxMessageCharsEl.value = data.chat_max_message_chars ?? 2000000;
    settingsChatMaxToolRoundsEl.value = data.chat_max_tool_rounds ?? 100;
    settingsOpencodeCompactionKeepTokensEl.value = data.opencode_compaction_keep_tokens ?? "";
    settingsOpencodeCompactionBufferEl.value = data.opencode_compaction_buffer ?? "";
    settingsOpencodeCompactionAutoEl.checked = data.opencode_compaction_auto === true;
    settingsOpencodeAdvertiseLoadedContextEl.checked = data.opencode_advertise_loaded_context ?? true;
    settingsOpencodeContextFallbackEl.value = data.opencode_context_fallback ?? "";

    settingsLemonadeThinkingEl.checked = data.lemonade_enable_thinking !== false;

    settingsTailscaleEnabledEl.checked = data.tailscale_enabled !== false;
    savedPolicy = data.gateway_ip_policy;
    if (savedPolicy) {
      gatewayMode.disabled = gatewayIpv4.disabled = gatewayIpv6.disabled = false;
      gatewayMode.value = savedPolicy.mode;
      gatewayIpv4.value = savedPolicy.ips.filter(ip => ip.includes(".")).join("\n");
      gatewayIpv6.value = savedPolicy.ips.filter(ip => ip.includes(":")).join("\n");
      gatewayAdd.disabled = !data.gateway_client_ip;
      gatewayAdd.dataset.ip = data.gateway_client_ip || "";
      gatewayAdd.textContent = data.gateway_client_ip ? "Add my IP (" + data.gateway_client_ip + ")" : "Client IP unavailable";
    }
    settingsTailscaleIpOverrideEl.value = data.tailscale_ip_override || "";
    settingsTailscaleDetectedEl.textContent = data.tailscale_detected_ip
      ? `Auto-detected Tailscale IP: ${data.tailscale_detected_ip}`
      : "No Tailscale IP auto-detected on this machine (tailscale not installed, logged out, or unreachable) — set a manual override below if you know it.";

    if (!data.caddy) {
      settingsCaddyInfoEl.textContent = "Caddyfile not found or not readable — Caddy may not be set up on this machine.";
    } else {
      const lines = [];
      if (data.caddy.bearer_token) lines.push(`Bearer token: ${data.caddy.bearer_token}`);
      if (data.caddy.ports?.lmstudio) lines.push(`LM Studio loopback port: ${data.caddy.ports.lmstudio}`);
      if (data.caddy.ports?.lemonade) lines.push(`Ryzen AI loopback port: ${data.caddy.ports.lemonade}`);
      if (data.caddy.ports?.vllm) lines.push(`vLLM loopback port: ${data.caddy.ports.vllm}`);
      if (data.caddy.ports?.kobold) lines.push(`KoboldCPP loopback port: ${data.caddy.ports.kobold}`);
      if (data.caddy.ports?.fastflowlm) lines.push(`FastFlowLM loopback port: ${data.caddy.ports.fastflowlm}`);
      if (data.caddy.ports?.llamacpp) lines.push(`llama.cpp loopback port: ${data.caddy.ports.llamacpp}`);
      if (data.caddy.ports?.hearth_npu) lines.push(`Hearth-NPU loopback port: ${data.caddy.ports.hearth_npu}`);
      settingsCaddyInfoEl.innerHTML = lines.length
        ? lines.map((l) => escapeHtml(l)).join("<br>")
        : "Caddyfile found, but no recognized LM Studio/Lemonade proxy blocks in it.";
    }
  }

  function updateWebSearchControls() {
    const enabled = settingsWebSearchEnabledEl.checked;
    settingsWebSearchModeEl.disabled = !enabled;
    settingsWebSearchMaxResultsEl.disabled = !enabled;
    settingsWebSearchBrowserEnabledEl.disabled = !enabled;
    const browserEnabled = enabled && settingsWebSearchBrowserEnabledEl.checked;
    settingsWebSearchMaxPagesEl.disabled = !browserEnabled;
    settingsWebSearchDirectUrlsEl.disabled = !browserEnabled;
  }

  settingsWebSearchEnabledEl.addEventListener("change", updateWebSearchControls);
  settingsWebSearchBrowserEnabledEl.addEventListener("change", updateWebSearchControls);

  async function fetchSettings() {
    try {
      const res = await fetch("/api/settings");
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "failed to load settings");
      applySettings(data);
      setDirty(false);
    } catch (err) {
      addSystemMessage(`Failed to load settings: ${err.message}`, true);
    }
  }

  settingsForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    // Validate inputs across all tabs; if an invalid field is inside a hidden
    // section or backend panel, switch to it so reportValidity() can highlight it.
    const fields = [...settingsForm.querySelectorAll("input, select, textarea")];
    const invalidField = fields.find((el) => !el.disabled && typeof el.checkValidity === "function" && !el.checkValidity());
    if (invalidField) {
      revealElementPanel(invalidField);
      invalidField.focus();
      invalidField.reportValidity();
      return;
    }
    settingsSaveBtn.disabled = true;
    try {
      const res = await fetch("/api/settings", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          lmstudio_base_url: settingsLmstudioUrlEl.value.trim(),
          lmstudio_api_key: settingsLmstudioKeyEl.value.trim(),
          lmstudio_load_parallel: settingsLmstudioLoadParallelEl.value.trim(),
          lemonade_base_url: settingsLemonadeUrlEl.value.trim(),
          lemonade_api_key: settingsLemonadeKeyEl.value.trim(),
          vllm_base_url: settingsVllmUrlEl.value.trim(),
          vllm_api_key: settingsVllmKeyEl.value.trim(),
          opencode_api_plan: settingsOpencodePlanEl.value,
          opencode_api_base_url: opencodeOverrideToSend(),
          // only send a non-empty key; sending the empty field must not erase
          // a stored credential (explicit removal uses opencode_api_clear)
          ...(settingsOpencodeKeyEl.value.trim() ? {opencode_api_key: settingsOpencodeKeyEl.value.trim()} : {}),
          ...(settingsHfTokenEl && settingsHfTokenEl.value.trim() ? {huggingface_token: settingsHfTokenEl.value.trim()} : {}),
          kobold_base_url: settingsKoboldUrlEl.value.trim(),
          kobold_api_key: settingsKoboldKeyEl.value.trim(),
          kobold_draft_model: settingsKoboldDraftModelEl.value.trim(),
          kobold_draft_amount: settingsKoboldDraftAmountEl.value.trim(),

          q38rocm_base_url: settingsQ38rocmUrlEl.value.trim(),
          q38rocm_api_key: settingsQ38rocmKeyEl.value.trim(),
          llamacpp_base_url: settingsLlamacppUrlEl.value.trim(),
          llamacpp_binary: settingsLlamacppBinaryEl.value.trim(),
          llamacpp_context: settingsLlamacppContextEl.value.trim(),
          llamacpp_model_dirs: settingsLlamacppDirsEl.value.trim(),
          fastflowlm_base_url: settingsFastflowlmUrlEl.value.trim(),
          fastflowlm_api_key: settingsFastflowlmKeyEl.value.trim(),
          hearth_npu_base_url: settingsHearthNpuUrlEl ? settingsHearthNpuUrlEl.value.trim() : "",
          hearth_npu_api_key: settingsHearthNpuKeyEl ? settingsHearthNpuKeyEl.value.trim() : "",
          lan_default_model: settingsDefaultModelEl.value,
          chat_default_max_tokens: numOrNull(settingsChatDefaultMaxTokensEl),
          chat_max_max_tokens: numOrNull(settingsChatMaxMaxTokensEl),
          chat_max_messages: numOrNull(settingsChatMaxMessagesEl),
          chat_max_message_chars: numOrNull(settingsChatMaxMessageCharsEl),
          chat_max_tool_rounds: numOrNull(settingsChatMaxToolRoundsEl),
          opencode_compaction_keep_tokens: numOrNull(settingsOpencodeCompactionKeepTokensEl),
          opencode_compaction_buffer: numOrNull(settingsOpencodeCompactionBufferEl),
          opencode_compaction_auto: settingsOpencodeCompactionAutoEl.checked,
          opencode_advertise_loaded_context: settingsOpencodeAdvertiseLoadedContextEl.checked,
          opencode_context_fallback: numOrNull(settingsOpencodeContextFallbackEl),
          lemonade_enable_thinking: settingsLemonadeThinkingEl.checked,
          web_search_enabled: settingsWebSearchEnabledEl.checked,
          web_search_mode: settingsWebSearchModeEl.value,
          web_search_max_results: Number(settingsWebSearchMaxResultsEl.value),
          web_search_max_pages: Number(settingsWebSearchMaxPagesEl.value),
          web_search_direct_urls: settingsWebSearchDirectUrlsEl.checked,
          web_search_browser_enabled: settingsWebSearchBrowserEnabledEl.checked,
          tailscale_enabled: settingsTailscaleEnabledEl.checked,
          ...gatewayChanges(),
          tailscale_ip_override: settingsTailscaleIpOverrideEl.value.trim(),
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "failed to save settings");
      applySettings(data);
      setDirty(false, "All changes saved.");
      addSystemMessage("Settings saved.");
      await fetchModelsForDefault();
    } catch (err) {
      addSystemMessage(`Failed to save settings: ${err.message}`, true);
    } finally {
      settingsSaveBtn.disabled = false;
    }
  });

  async function runTest(btn, resultEl, target, extra) {
    btn.disabled = true;
    resultEl.textContent = "Testing…";
    resultEl.className = "hint settings-test-result";
    try {
      const res = await fetch("/api/settings/test", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ target, ...extra }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "test failed");
      resultEl.textContent = data.message;
      resultEl.className = `hint settings-test-result ${data.ok ? "test-result-ok" : "test-result-fail"}`;
    } catch (err) {
      resultEl.textContent = err.message;
      resultEl.className = "hint settings-test-result test-result-fail";
    } finally {
      btn.disabled = false;
    }
  }

  settingsTestLmstudioBtn.addEventListener("click", () =>
    runTest(settingsTestLmstudioBtn, settingsTestLmstudioResultEl, "lmstudio", {
      base_url: settingsLmstudioUrlEl.value.trim(),
      api_key: settingsLmstudioKeyEl.value.trim(),
    })
  );
  settingsTestLemonadeBtn.addEventListener("click", () =>
    runTest(settingsTestLemonadeBtn, settingsTestLemonadeResultEl, "lemonade", {
      base_url: settingsLemonadeUrlEl.value.trim(),
      api_key: settingsLemonadeKeyEl.value.trim(),
    })
  );

  settingsTestLlamacppBtn.addEventListener("click", () =>
    runTest(settingsTestLlamacppBtn, settingsTestLlamacppResultEl, "llamacpp", {
      base_url: settingsLlamacppUrlEl.value.trim(),
    })
  );
  settingsTestQ38rocmBtn.addEventListener("click", () =>
    runTest(settingsTestQ38rocmBtn, settingsTestQ38rocmResultEl, "q38rocm", {
      base_url: settingsQ38rocmUrlEl.value.trim(),
      api_key: settingsQ38rocmKeyEl.value.trim(),
    })
  );
  settingsTestVllmBtn.addEventListener("click", () =>
    runTest(settingsTestVllmBtn, settingsTestVllmResultEl, "vllm", {
      base_url: settingsVllmUrlEl.value.trim(),
      api_key: settingsVllmKeyEl.value.trim(),
    })
  );
  function updateOpencodeStatus(configured, plan) {
    const planLabel = plan === "payg" ? "Pay-as-you-go" : "OpenCode Go";
    const text = configured
      ? `API key stored (${planLabel}). Encrypted in PostgreSQL.`
      : "No opencode.ai API key stored — enter a key and click Test & save key to enable hosted models.";
    const cls = configured ? "hint settings-test-result test-result-ok" : "hint";
    for (const el of [settingsOpencodeStatusEl, settingsOpencodeClientStatusEl]) {
      if (!el) continue;
      el.textContent = text;
      el.className = cls;
    }
  }

  function syncOpencodePlanFrom(sourceEl, targetEl) {
    if (!sourceEl) return;
    sourceEl.addEventListener("change", () => {
      if (targetEl && targetEl.value !== sourceEl.value) targetEl.value = sourceEl.value;
      const curUrl = settingsOpencodeUrlEl.value.trim();
      if (!curUrl || Object.values(opencodePlanDefaults).includes(curUrl)) {
        settingsOpencodeUrlEl.value = opencodePlanDefaults[sourceEl.value] || opencodePlanDefaults.go;
      }
    });
  }
  syncOpencodePlanFrom(settingsOpencodePlanEl, settingsOpencodeClientPlanEl);
  syncOpencodePlanFrom(settingsOpencodeClientPlanEl, settingsOpencodePlanEl);

  function syncOpencodeKeyFrom(sourceEl, targetEl) {
    if (!sourceEl || !targetEl) return;
    sourceEl.addEventListener("input", () => {
      if (targetEl.value !== sourceEl.value) targetEl.value = sourceEl.value;
    });
  }
  syncOpencodeKeyFrom(settingsOpencodeKeyEl, settingsOpencodeClientKeyEl);
  syncOpencodeKeyFrom(settingsOpencodeClientKeyEl, settingsOpencodeKeyEl);

  settingsOpenOpencodeBackendBtn?.addEventListener("click", () => {
    selectSection("backends");
    selectBackend("opencode");
    settingsOpencodeUrlEl?.focus();
  });

  async function testAndSaveOpencode(btn, resultEl) {
    // opencode.ai is configured by the key alone, so testing is configuring:
    // persist what the admin typed (the backend stores it encrypted) and then
    // verify against the live model list. Without this, a successful test left
    // the key unsaved and every picker silently stayed Console-empty.
    btn.disabled = true;
    resultEl.textContent = "Saving plan and key…";
    resultEl.className = "hint settings-test-result";
    const plan = settingsOpencodePlanEl.value;
    const apiKey = settingsOpencodeKeyEl.value.trim();
    try {
      const res = await fetch("/api/settings", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          opencode_api_base_url: settingsOpencodeUrlEl.value.trim(),
          opencode_api_plan: plan,
          opencode_api_key: apiKey,
        }),
      });
      if (!res.ok) {
        const fail = await res.json().catch(() => ({}));
        throw new Error(fail.error || `Saving failed (${res.status})`);
      }
      if (apiKey) updateOpencodeStatus(true, plan);
    } catch (err) {
      resultEl.textContent = err.message;
      resultEl.className = "hint settings-test-result test-result-fail";
      btn.disabled = false;
      return;
    }
    try {
      await runTest(btn, resultEl, "opencode", {
        base_url: opencodeOverrideToSend(),
        plan,
        api_key: apiKey,
      });
    } finally {
      btn.disabled = false;
    }
  }

  settingsTestOpencodeBtn.addEventListener("click", () =>
    testAndSaveOpencode(settingsTestOpencodeBtn, settingsTestOpencodeResultEl)
  );
  settingsOpencodeClientTestBtn?.addEventListener("click", () =>
    testAndSaveOpencode(settingsOpencodeClientTestBtn, settingsOpencodeClientResultEl)
  );
  function updateHfStatus(data) {
    if (!settingsHfStatusEl) return;
    if (data && data.huggingface_token_configured) {
      const who = data.huggingface_username ? ` as @${data.huggingface_username}` : "";
      const hint = data.huggingface_token_hint ? ` (${data.huggingface_token_hint})` : "";
      settingsHfStatusEl.textContent = `Stored token active${who}${hint}. Encrypted in PostgreSQL.`;
      settingsHfStatusEl.className = "hint settings-test-result test-result-ok";
    } else {
      settingsHfStatusEl.textContent = "No Hugging Face token stored — public models only (gated/private repos require a token).";
      settingsHfStatusEl.className = "hint";
    }
    if (settingsHfTokenEl) settingsHfTokenEl.value = "";
  }

  settingsTestHfBtn?.addEventListener("click", async () => {
    const token = (settingsHfTokenEl?.value || "").trim();
    settingsTestHfBtn.disabled = true;
    settingsTestHfResultEl.textContent = token ? "Saving and verifying Hugging Face token…" : "Verifying stored Hugging Face token…";
    settingsTestHfResultEl.className = "hint settings-test-result";
    try {
      const res = await fetch("/api/settings/test", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ target: "huggingface", token }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
      settingsTestHfResultEl.textContent = data.message || (data.ok ? "Verified." : "Verification failed.");
      settingsTestHfResultEl.className = `hint settings-test-result ${data.ok ? "test-result-ok" : "test-result-fail"}`;
      updateHfStatus({
        huggingface_token_configured: data.configured,
        huggingface_token_hint: data.token_hint,
        huggingface_username: data.username,
      });
    } catch (err) {
      settingsTestHfResultEl.textContent = `Error: ${err.message}`;
      settingsTestHfResultEl.className = "hint settings-test-result test-result-fail";
    } finally {
      settingsTestHfBtn.disabled = false;
    }
  });

  hfClearTokenBtn?.addEventListener("click", async () => {
    hfClearTokenBtn.disabled = true;
    try {
      const res = await fetch("/api/settings", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ huggingface_token_clear: true }),
      });
      if (!res.ok) {
        const fail = await res.json().catch(() => ({}));
        throw new Error(fail.error || `Removal failed (${res.status})`);
      }
      const data = await res.json();
      updateHfStatus(data);
      settingsTestHfResultEl.textContent = "Stored Hugging Face token removed from the database.";
      settingsTestHfResultEl.className = "hint settings-test-result";
    } catch (err) {
      settingsTestHfResultEl.textContent = err.message;
      settingsTestHfResultEl.className = "hint settings-test-result test-result-fail";
    } finally {
      hfClearTokenBtn.disabled = false;
    }
  });

  async function clearOpencodeKey(btn, resultEl) {
    btn.disabled = true;
    try {
      const res = await fetch("/api/settings", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ opencode_api_clear: true }),
      });
      if (!res.ok) {
        const fail = await res.json().catch(() => ({}));
        throw new Error(fail.error || `Removal failed (${res.status})`);
      }
      settingsOpencodeKeyEl.value = "";
      if (settingsOpencodeClientKeyEl) settingsOpencodeClientKeyEl.value = "";
      updateOpencodeStatus(false, settingsOpencodePlanEl.value);
      resultEl.textContent = "Stored opencode.ai key removed; opencode.ai models disappear immediately.";
      resultEl.className = "hint settings-test-result";
    } catch (err) {
      resultEl.textContent = err.message;
      resultEl.className = "hint settings-test-result test-result-fail";
    } finally {
      btn.disabled = false;
    }
  }

  opencodeClearKeyBtn.addEventListener("click", () =>
    clearOpencodeKey(opencodeClearKeyBtn, settingsTestOpencodeResultEl)
  );
  settingsOpencodeClientClearBtn?.addEventListener("click", () =>
    clearOpencodeKey(settingsOpencodeClientClearBtn, settingsOpencodeClientResultEl)
  );
  settingsTestKoboldBtn.addEventListener("click", () =>
    runTest(settingsTestKoboldBtn, settingsTestKoboldResultEl, "kobold", {
      base_url: settingsKoboldUrlEl.value.trim(),
      api_key: settingsKoboldKeyEl.value.trim(),
    })
  );
  settingsTestFastflowlmBtn.addEventListener("click", () =>
    runTest(settingsTestFastflowlmBtn, settingsTestFastflowlmResultEl, "fastflowlm", {
      base_url: settingsFastflowlmUrlEl.value.trim(),
      api_key: settingsFastflowlmKeyEl.value.trim(),
    })
  );
  settingsTestHearthNpuBtn?.addEventListener("click", () =>
    runTest(settingsTestHearthNpuBtn, settingsTestHearthNpuResultEl, "hearth_npu", {
      base_url: settingsHearthNpuUrlEl ? settingsHearthNpuUrlEl.value.trim() : "",
      api_key: settingsHearthNpuKeyEl ? settingsHearthNpuKeyEl.value.trim() : "",
    })
  );
  settingsTestCaddyHearthNpuBtn?.addEventListener("click", () =>
    runTest(settingsTestCaddyHearthNpuBtn, settingsTestCaddyResultEl, "caddy_hearth_npu", {})
  );
  settingsTestCaddyVllmBtn.addEventListener("click", () =>
    runTest(settingsTestCaddyVllmBtn, settingsTestCaddyResultEl, "caddy_vllm", {})
  );
  settingsTestCaddyKoboldBtn.addEventListener("click", () =>
    runTest(settingsTestCaddyKoboldBtn, settingsTestCaddyResultEl, "caddy_kobold", {})
  );
  settingsTestCaddyFastflowlmBtn.addEventListener("click", () =>
    runTest(settingsTestCaddyFastflowlmBtn, settingsTestCaddyResultEl, "caddy_fastflowlm", {})
  );
  settingsTestCaddyLmstudioBtn.addEventListener("click", () =>
    runTest(settingsTestCaddyLmstudioBtn, settingsTestCaddyResultEl, "caddy_lmstudio", {})
  );
  settingsTestCaddyLemonadeBtn.addEventListener("click", () =>
    runTest(settingsTestCaddyLemonadeBtn, settingsTestCaddyResultEl, "caddy_lemonade", {})
  );
  for (const name of ["common", "tailscale"]) {
    const button = document.getElementById("settings-test-" + name);
    button.addEventListener("click", () => runTest(button, settingsTestTailscaleResultEl, name + "_gateway", {}));
  }

  fetchSettings();
  fetchModelsForDefault();
})();
