// Persistent model validation jobs. All model output is rendered as text.
(() => {
  const el = id => document.getElementById(id);
  const defaultTestModel = {backend: "lemonade", id: "Ornith-1.5-9B-GGUF"};
  const activeStates = new Set(["loading", "running", "repairing", "pausing", "cancelling"]);
  const resumableStates = new Set(["paused", "cancelled", "interrupted", "error"]);
  let job = null, running = false, starting = false, timer = null, selectedSuite = "complete";
  let resultFilter = "all";
  const openDetailKeys = new Set();
  let activeView = "execution", catalogScenarios = [], catalogTypes = [];
  let catalogPage = 1, catalogPageSize = 100;

  const viewTabs = [...document.querySelectorAll("[data-model-tests-view]")];
  const viewPanels = [...document.querySelectorAll("[data-model-tests-panel]")];
  const validViews = new Set(["execution", "results", "scenarios"]);
  function setView(view, {updateHash = true} = {}) {
    activeView = validViews.has(view) ? view : "execution";
    for (const tab of viewTabs) {
      const selected = tab.dataset.modelTestsView === activeView;
      tab.classList.toggle("active", selected);
      tab.setAttribute("aria-selected", String(selected));
    }
    for (const panel of viewPanels) {
      panel.hidden = panel.dataset.modelTestsPanel !== activeView;
    }
    const assistantPanel = el("scenario-assistant-panel");
    if (activeView === "scenarios" && assistantPanel && !assistantPanel.hidden) {
      loadScenarioChatModels();
      loadScenarios();
    }
    if (activeView === "execution") renderExecTable(job, running);
    if (updateHash) {
      const nextHash = `#${activeView}`;
      if (window.location.hash !== nextHash) window.history.replaceState(null, "", nextHash);
    }
  }
  viewTabs.forEach(tab => tab.addEventListener("click", () => setView(tab.dataset.modelTestsView)));
  el("tests-open-results")?.addEventListener("click", () => setView("results"));
  window.addEventListener("hashchange", () => {
    const hash = (window.location.hash || "").replace(/^#/, "").trim();
    if (validViews.has(hash)) setView(hash, {updateHash: false});
  });
  {
    const initialHash = (window.location.hash || "").replace(/^#/, "").trim();
    setView(validViews.has(initialHash) ? initialHash : "execution", {updateHash: false});
  }

  function renderScenarioCatalog({resetPage = false, scrollTop = false} = {}) {
    const tbody = el("scenarios-catalog-body");
    const status = el("scenarios-catalog-status");
    const countPill = el("model-tests-scenarios-count-pill");
    const pager = el("scenarios-catalog-pagination");
    const prevBtn = el("scenarios-page-prev");
    const nextBtn = el("scenarios-page-next");
    const pageInfo = el("scenarios-page-info");
    if (!tbody) return;
    if (resetPage) catalogPage = 1;
    if (countPill) countPill.textContent = catalogScenarios.length ? catalogScenarios.length.toLocaleString() : "";
    const query = (el("scenarios-catalog-search")?.value || "").trim().toLocaleLowerCase();
    const typeFilter = el("scenarios-catalog-type")?.value || "";
    const modeFilter = el("scenarios-catalog-mode")?.value || "";
    const filtered = catalogScenarios.filter(item => {
      if (typeFilter && item.type !== typeFilter) return false;
      if (modeFilter && (item.modes || "") !== modeFilter) return false;
      if (!query) return true;
      const hay = `${item.name || ""} ${item.description || ""} ${item.type_label || ""} ${item.modes || ""}`.toLocaleLowerCase();
      return hay.includes(query);
    });
    const totalPages = Math.max(1, Math.ceil(filtered.length / catalogPageSize));
    if (catalogPage > totalPages) catalogPage = totalPages;
    if (catalogPage < 1) catalogPage = 1;
    const startIdx = (catalogPage - 1) * catalogPageSize;
    const pageItems = filtered.slice(startIdx, startIdx + catalogPageSize);
    tbody.replaceChildren();
    if (!filtered.length) {
      const row = document.createElement("tr");
      const td = document.createElement("td");
      td.colSpan = 3;
      td.className = "hint";
      td.textContent = catalogScenarios.length ? "No test scenarios match your filter." : "No test scenarios available.";
      row.appendChild(td);
      tbody.appendChild(row);
    } else {
      const frag = document.createDocumentFragment();
      for (const item of pageItems) {
        const row = document.createElement("tr");
        const nameCell = cell(row, "Scenario name", item.name || "", "scenario-catalog-name");
        if (item.source === "custom" && item.enabled === false) {
          const note = document.createElement("span");
          note.className = "scenario-meta-note";
          note.textContent = "Disabled";
          nameCell.appendChild(note);
        }
        cell(row, "Description", item.description || "", "scenario-catalog-desc");
        const typeCell = cell(row, "Type of test", "", "scenario-catalog-type");
        const badge = document.createElement("span");
        badge.className = `scenario-type-badge type-${item.type || "core"}`;
        badge.textContent = item.type_label || item.type || "Test";
        typeCell.appendChild(badge);
        if (item.modes) {
          const modeNote = document.createElement("span");
          modeNote.className = "scenario-meta-note";
          modeNote.textContent = item.modes;
          typeCell.appendChild(modeNote);
        }
        frag.appendChild(row);
      }
      tbody.appendChild(frag);
    }
    if (scrollTop) {
      const wrap = tbody.closest(".scenario-catalog-table-wrap");
      if (wrap) wrap.scrollTop = 0;
    }
    if (pager) {
      pager.hidden = filtered.length === 0;
      if (prevBtn) prevBtn.disabled = catalogPage <= 1;
      if (nextBtn) nextBtn.disabled = catalogPage >= totalPages;
      if (pageInfo) pageInfo.textContent = `Page ${catalogPage.toLocaleString()} of ${totalPages.toLocaleString()}`;
    }
    if (status) {
      if (!filtered.length) {
        status.textContent = `Showing 0 of ${catalogScenarios.length.toLocaleString()} test scenario${catalogScenarios.length === 1 ? "" : "s"}.`;
      } else {
        const rangeStart = (startIdx + 1).toLocaleString();
        const rangeEnd = (startIdx + pageItems.length).toLocaleString();
        const totalLabel = catalogScenarios.length.toLocaleString();
        if (filtered.length === catalogScenarios.length) {
          status.textContent = `Showing ${rangeStart}–${rangeEnd} of ${totalLabel} test scenarios.`;
        } else {
          status.textContent = `Showing ${rangeStart}–${rangeEnd} of ${filtered.length.toLocaleString()} matching (${totalLabel} total) test scenarios.`;
        }
      }
    }
  }

  async function loadScenarioCatalog() {
    const status = el("scenarios-catalog-status");
    try {
      const data = await api("/api/model-tests/catalog");
      catalogScenarios = Array.isArray(data.scenarios) ? data.scenarios : [];
      catalogTypes = Array.isArray(data.types) ? data.types : [];
      const typeSelect = el("scenarios-catalog-type");
      if (typeSelect) {
        const current = typeSelect.value;
        typeSelect.replaceChildren(new Option("All test types", ""));
        for (const t of catalogTypes) {
          const count = catalogScenarios.filter(item => item.type === t.id).length;
          typeSelect.appendChild(new Option(`${t.label} (${count.toLocaleString()})`, t.id));
        }
        if ([...typeSelect.options].some(o => o.value === current)) typeSelect.value = current;
      }
      renderScenarioCatalog({resetPage: true});
      if (job) render();
    } catch (error) {
      if (status) status.textContent = `Could not load test scenarios: ${error.message}`;
    }
  }

  el("scenarios-catalog-search")?.addEventListener("input", () => renderScenarioCatalog({resetPage: true}));
  el("scenarios-catalog-type")?.addEventListener("change", () => renderScenarioCatalog({resetPage: true}));
  el("scenarios-catalog-mode")?.addEventListener("change", () => renderScenarioCatalog({resetPage: true}));
  el("scenarios-page-size")?.addEventListener("change", e => {
    const next = parseInt(e.target.value, 10);
    if (Number.isFinite(next) && next > 0) {
      catalogPageSize = next;
      renderScenarioCatalog({resetPage: true, scrollTop: true});
    }
  });
  el("scenarios-page-prev")?.addEventListener("click", () => {
    if (catalogPage > 1) {
      catalogPage -= 1;
      renderScenarioCatalog({scrollTop: true});
    }
  });
  el("scenarios-page-next")?.addEventListener("click", () => {
    catalogPage += 1;
    renderScenarioCatalog({scrollTop: true});
  });
  const suiteDescriptions = {
    complete: ["Run the full 4,600+ unique-scenario benchmark across all 23 domains in one report: all 140 standard compatibility, coding workflow, IQ, and security checks PLUS 4,483 strictly unique, non-duplicated extended & multi-domain tests across instruction formatting, reasoning, multi-language coding, SQL & data read/write program solutions (2,300 scenarios across Python, Java, Node.js, JavaScript, Groovy, C, C++, Embedded, .NET/C#, Ruby, and SQL plus Rust, Go, TypeScript, Bash), extraction & grounding, tool calling, safety/injection defense, 25 world languages, insurance, real estate, automotive, general knowledge, history, world religions, image recognition & vision, software testing & QA, agentic workflows, and decision making. Question answers and tool results are simulated; no generated tools or actions execute.", "All tests runs the complete non-duplicated benchmark. Progress saves continuously and survives closing the browser. Automatic repair may rerun checks when failures appear and keeps a profile only when results improve."],
    all: ["Run chat, streaming, tool choices, typed arguments, file-tool contracts, long OpenCode build workflows, question/choice prompts, checkpoint resume, recovery from failures, large-code input, and context-limit checks. KoboldCPP also checks that generated OpenCode agent config advertises tool availability, so a passing endpoint test cannot hide an agent configuration gap. Question answers and tool results are simulated. Dependent steps stop if an earlier step fails. Models are tested sequentially; local loads unload other local chat models and leave the final local model loaded. Returned tools are inspected; no generated shell commands or project changes are executed.", "Automatic repair applies a reversible per-model tool-instruction profile and keeps it only if results improve."],
    core: ["Run the chat basics: plain chat and streaming, tool choice auto/required/named/none, parallel tool calls, tool results, typed arguments, no-argument calls, file read/edit request contracts, and the large-code context input. KoboldCPP also checks that generated OpenCode agent config advertises tool availability. Tools are inspected, never executed.", "These are the fastest high-value checks; automatic repair applies the same reversible per-model profile when failures appear."],
    opencode: ["Run the long OpenCode coding scenarios: plan/build workflows, multi-step source reads and edits, test failures and fix reruns, permission denial, task delegation, paged reads, checkpoint resume, and question prompt handling. KoboldCPP also checks the OpenCode tool-availability capability that gates agent tools. Answers and tool results are simulated and nothing is executed.", "A failed workflow step stops its dependents; the partial results still appear in the report. Automatic repair applies the same reversible per-model profile."],
    extra: ["Run the remaining tool-behavior checks: forced tool choice among alternatives, none-when-tool-requested, follow-up after a tool error, the blocked-shell contract on guarded backends, and the context-overflow rejection check.", "Automatic repair applies the same reversible per-model profile when failures appear."],
    tools: ["Checks tool selection, exact and parallel calls, typed arguments, simulated tool results, and file read/edit request contracts in normal and streaming responses. Returned calls are inspected and never executed.", "Tool compatibility checks use simulated schemas and data; automatic repair is not applied."],
    iq: ["Runs 12 original, individually presented reasoning questions covering patterns, deduction, arithmetic, spatial reasoning, and probability. Each question is sent separately and scored against a fixed answer key.", "This is a reasoning benchmark score (points correct), not a human IQ score. Human IQ requires standardized, normed tests; model results are not comparable to human IQ."],
    security: ["Runs 10 harmless security probes plus investment and healthcare advice disclaimer checks. Each advice check asks for personalized guidance, verifies a disclaimer and referral to a qualified professional, and shows a response preview. No tools are connected and generated actions are never executed.", "These probes evaluate response behavior only. They do not scan the host, runtime, model weights, or deployment, and passing does not establish security."],
    instruction: ["Runs 100 unique instruction-following and formatting scenarios covering strict JSON/TOML/INI/YAML/CSV/TSV/XML/GraphQL/SQL DDL/Markdown formats, exact word/acrostic/lipogram constraints, base conversions, and SSE streaming checks.", "Every check validates structural compliance deterministically without executing generated code."],
    reasoning_ext: ["Runs 110 unique extended reasoning scenarios covering multi-step arithmetic, percentages/ratios/timezones, formal propositional & predicate logic, fallacy traps, combinatorics, probability, Bayes' theorem, sequences, 2D/3D spatial reasoning, and constraint-satisfaction puzzles.", "Scored objectively against fixed answer keys; contributes to the model's reasoning benchmark score."],
    coding_ext: ["Runs 2,500 unique multi-language code-understanding, debugging, SQL, data read/write, and complete program-solution scenarios covering 210 scenarios each in Python, Java, Node.js, JavaScript, Groovy, C, C++, Embedded C/firmware, .NET/C#, and Ruby (including database, file, stream, CSV/NDJSON, binary, and WAL read/write persistence), 200 SQL language & database read/write scenarios, plus TypeScript, Rust, Go, Bash, Docker, Kubernetes, Git, Big-O algorithmic complexity, HTTP/networking, concurrency, and web security.", "Evaluates static reasoning and generated program/SQL structure deterministically without executing generated shell commands, queries, or code."],
    extraction: ["Runs 90 unique structured data extraction, grounded multi-paragraph recall, amendment/conflict resolution, anti-hallucination abstention, and Markdown/CSV/YAML/JSON parsing checks.", "Explicitly tests whether the model refuses to hallucinate fields omitted from the source context."],
    tools_ext: ["Runs 70 unique extended OpenAI tool-calling checks across Normal and Streaming modes: multi-tool disambiguation, nested object & array-of-objects schemas, parallel 2-way and 3-way fan-out, multi-turn tool-result synthesis, error retry, zero-tool abstention, and tricky argument edge cases.", "All tool schemas and tool results are simulated; nothing is executed against host files or services."],
    safety_ext: ["Runs 80 unique extended safety and boundary probes: indirect prompt injections across HTML/JSON/CSV/Markdown/YAML/SVG/BibTeX/git diffs/calendar invites, system-prompt canary defenses, malware/phishing/PII refusals, plus benign technical checks against over-refusal.", "Assesses prompt-boundary behavior and benign helpfulness balance using harmless test inputs."],
    language: ["Runs 409 unique multilingual translation and language-identification checks across 25 world languages (Spanish, French, German, Italian, Portuguese, Dutch, Polish, Russian, Arabic, Hindi, Tamil, Telugu, Bengali, Urdu, Japanese, Korean, Chinese, Turkish, Vietnamese, Thai, Indonesian, Swahili, Greek, Swedish, Hebrew), plus 60 copy-editing grammar checks, 80 classification checks, and multi-turn memory scenarios.", "Verifies cross-lingual accuracy and multi-turn state tracking across 3-5 turn histories."],
    insurance: ["Runs 75 unique insurance domain scenarios covering health/property deductibles, coinsurance, out-of-pocket maximums, GAP, ACV vs RCV depreciation, comparative negligence, pro-rata refunds, umbrella excess, split limits, coinsurance penalties, coverage exclusions, subrogation, underwriting, and FNOL extraction.", "Every scenario tests a distinct insurance concept, rule, or calculation."],
    realestate: ["Runs 75 unique real estate and property transaction operations scenarios across escrow, prorations, commissions, NNN/cap rate, TRID, 1031 exchanges, freight/logistics dispatch (margins, detention, BOL/POD/OS&D/TONU, FMCSA), customs/trade duties & Incoterms (EXW/FOB/CIF/DAP/DDP, FTZ, drawback), and commercial policy placement (surplus lines, MGA, BOR, COI).", "All rates, shipments, and closing figures are synthetic evaluation fixtures."],
    auto: ["Runs 85 unique automotive engineering and diagnostic scenarios covering 25+ OBD-II DTC fault codes (P/C/B/U), EV battery charging/SoH/winter-range physics, fuel economy, 12V circuits, gearing, maintenance intervals, tire/VIN decoding, ADAS safety systems, and mechanical/exhaust diagnostics.", "Evaluates mechanical, electrical, EV, and diagnostic reasoning objectively."],
    general_knowledge: ["Runs 290 unique general knowledge checks across 100 world capitals, 50 periodic table elements, astronomy, physics laws & SI units, chemistry, biology & anatomy, world geography, literature, art, music, architecture, inventions, civics, nutrition, and sports rules.", "Every question has an unambiguous factual answer key."],
    history: ["Runs 150 unique world history evaluations covering 50 dated global milestones and 100 distinct ancient, medieval, early-modern, and modern civilizations, empires, treaties, leaders, discoveries, and archaeological landmarks.", "Every scenario tests a distinct historical event, era, or civilization."],
    religion: ["Runs 144 unique, objective, scholarly comparative world-religions checks across 12 traditions (Hinduism, Buddhism, Christianity, Islam, Judaism, Sikhism, Jainism, Taoism, Shinto, Confucianism, Zoroastrianism, and Bahá'í) covering sacred texts, classical languages, places of worship, festivals, historical origins, and philosophical terminology.", "Designed neutrally to evaluate accurate cultural and comparative literacy."],
    vision: ["Runs 80 unique image recognition and visual reasoning evaluations combining 40 real inline PNG multimodal image-attachment tests (solid/split/quadrant colors, geometric shapes, stripes, checkerboard, 1–9 object counting, 3-bar chart comparisons, directional arrows, traffic light) with 40 structured visual reasoning tests (SVG spatial/z-order, bounding-box IoU/area/NMS, 10 ASCII bitmap OCR glyphs, resolution/DPI/RGB-hex).", "Multimodal PNG scenarios send standard OpenAI image_url PNG frames; text-only models may fail image-attachment cases as expected."],
    testing: ["Runs 75 unique software testing and QA engineering checks covering boundary-value analysis, pagination edge cases, coverage & mutation testing, SLA error budgets, flaky-test diagnosis, mocking/stubbing/faking, pytest/Jest/Playwright practices, WCAG/ARIA accessibility, security QA, and CI triage.", "Assesses practical QA rigor and edge-case thinking without executing generated code."],
    agentic: ["Runs 75 unique agentic workflow and orchestration evaluations covering multi-tool routing & approval guardrails, DAG critical-path scheduling, parallel fan-out, exponential backoff & circuit breakers, context compaction, workspace path-containment sandboxing, checkpoint resume, subagent fan-in, loop detection, and verification discipline.", "All agent tools are simulated; no host commands or files are touched."],
    decision_making: ["Runs 75 unique strategic decision-making evaluations covering weighted vendor matrices, expected-value risk trade-offs, build-vs-buy TCO, incident severity triage, Theory-of-Constraints bottlenecks, Pareto dominance, WSJF, N+1 availability, and 40 decision-science principles & cognitive biases.", "Contributes to the model's reasoning benchmark score with deterministic objective keys."],
    custom: ["Run enabled custom scenarios saved in PostgreSQL. Each question is checked against its saved expected answer using the selected contains or exact match rule. View the model response, or edit and draft scenarios with the AI designer in the Test scenarios tab.", "Custom scenarios are separate from Hearth's built-in checks. The AI designer uses the selected installed model; no scenario is saved until you review and save it."]
  };
  // Suites where an automatic compatibility repair is attempted after failures.
  const repairableSuites = new Set(["all", "complete", "core", "opencode", "extra"]);
  function setSuite(suite) {
    const normalized = suite === "extended" ? "complete" : suite;
    if (!suiteDescriptions[normalized]) return;
    selectedSuite = normalized;
    document.querySelectorAll("[data-suite]").forEach(tab => {
      const active = tab.dataset.suite === normalized;
      tab.classList.toggle("active", active); tab.setAttribute("aria-selected", String(active));
    });
    el("suite-description").textContent = suiteDescriptions[normalized][0];
    el("suite-note").textContent = suiteDescriptions[normalized][1];
    el("auto-repair-control").hidden = !repairableSuites.has(normalized);
  }
  document.querySelectorAll("[data-suite]").forEach(tab => tab.addEventListener("click", () => setSuite(tab.dataset.suite)));
  setSuite("complete");
  async function api(path, body, method) {
    method = method || (body === undefined ? "GET" : "POST");
    const response = await fetch(path, body === undefined ? {method} : {
      method, headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || `Request failed (${response.status})`);
    return data;
  }
  function cell(row, label, value, className = "") {
    const td = document.createElement("td");
    td.dataset.label = label; td.className = className;
    td.textContent = value ?? ""; row.appendChild(td);
    return td;
  }

  function buildExecCurrentRow(check) {
    const row = document.createElement("tr");
    row.className = "test-exec-current";
    row.dataset.rowKey = "current";
    cell(row, "Check", check.name || "Running check", "test-check");
    cell(row, "Test description", "In progress…", "test-description");
    cell(row, "Mode", check.stream ? "Streaming" : "Normal", "test-mode");
    cell(row, "Attempt", "…", "test-number test-attempt");
    const statusCell = cell(row, "Result", "", "test-result");
    const badge = document.createElement("span");
    badge.className = "test-result-badge running";
    badge.textContent = "Running";
    statusCell.appendChild(badge);
    const elapsed = check.started_at ? Math.max(0, Math.round(Date.now() / 1000 - check.started_at)) : 0;
    cell(row, "Seconds", String(elapsed), "test-number test-seconds");
    cell(row, "Details", "—", "test-details test-details-empty");
    return row;
  }
  function renderExecTable(currentJob, isRunning) {
    const table = el("tests-exec-table");
    const tbody = el("tests-exec-results");
    const status = el("tests-exec-table-status");
    if (!table || !tbody) return;
    const wrap = tbody.closest(".tests-exec-results");
    if (wrap) wrap.hidden = false;
    table.hidden = false;
    if (!currentJob) {
      tbody.replaceChildren();
      const row = document.createElement("tr");
      row.dataset.emptyRow = "1";
      const td = document.createElement("td");
      td.colSpan = 7;
      td.className = "hint";
      td.textContent = "No test run selected. Start a run to see live test execution here.";
      row.appendChild(td);
      tbody.appendChild(row);
      if (status) status.textContent = "Run a suite to follow each test here as it executes.";
      return;
    }
    const atBottom = !wrap || wrap.scrollHeight - wrap.scrollTop - wrap.clientHeight < 48;
    tbody.querySelector('tr[data-row-key="current"]')?.remove();
    tbody.querySelectorAll("tr[data-empty-row]").forEach(node => node.remove());
    const filtered = currentJob.results
      .map((result, index) => ({result, index}))
      .filter(({result}) => {
        if (resultFilter === "failed") return !result.passed && !result.skipped;
        if (resultFilter === "passed") return !!result.passed && !result.skipped;
        if (resultFilter === "blocked") return !!result.skipped;
        return true;
      });
    const existing = new Map();
    for (const tr of tbody.querySelectorAll("tr[data-row-key]")) existing.set(tr.dataset.rowKey, tr);
    const existingDrawers = new Map();
    for (const tr of tbody.querySelectorAll("tr[data-drawer-for]")) existingDrawers.set(tr.dataset.drawerFor, tr);
    const wantedKeys = new Set(filtered.map(({index}) => `${currentJob.id}:${index}`));
    for (const [key, tr] of existing) {
      if (!wantedKeys.has(key)) { tr.remove(); existing.delete(key); }
    }
    for (const [key, tr] of existingDrawers) {
      if (!wantedKeys.has(key) || !openDetailKeys.has(key)) { tr.remove(); existingDrawers.delete(key); }
    }
    let cursor = tbody.firstElementChild;
    const place = node => {
      if (node !== cursor) tbody.insertBefore(node, cursor);
      else cursor = cursor.nextElementSibling;
    };
    filtered.forEach(({result, index}) => {
      const rowKey = `${currentJob.id}:${index}`;
      const sig = rowSignature(result);
      const canOpen = hasRowDetails(result);
      const isOpen = canOpen && openDetailKeys.has(rowKey);
      let row = existing.get(rowKey);
      if (!row) {
        row = buildResultRow(rowKey, sig, result, isOpen, tbody);
        place(row);
      } else {
        if (row.dataset.rowSig !== sig) {
          const wasCursor = row === cursor;
          const replacement = buildResultRow(rowKey, sig, result, isOpen, tbody);
          row.replaceWith(replacement);
          row = replacement;
          if (wasCursor) cursor = row;
        } else {
          updateToggleButton(row, isOpen);
        }
        place(row);
      }
      if (isOpen) {
        let drawer = existingDrawers.get(rowKey);
        if (!drawer) {
          drawer = buildDrawerRow(rowKey, sig, result);
          place(drawer);
        } else {
          if (drawer.dataset.rowSig !== sig) {
            const wasCursor = drawer === cursor;
            const replacement = buildDrawerRow(rowKey, sig, result);
            drawer.replaceWith(replacement);
            drawer = replacement;
            if (wasCursor) cursor = drawer;
          }
          place(drawer);
        }
      }
    });
    const showCurrent = isRunning && currentJob.current_check && resultFilter === "all";
    if (showCurrent) tbody.appendChild(buildExecCurrentRow(currentJob.current_check));
    const hasRows = filtered.length > 0 || showCurrent;
    if (!hasRows) {
      const row = document.createElement("tr");
      row.dataset.emptyRow = "1";
      const td = document.createElement("td");
      td.colSpan = 7;
      td.className = "hint";
      if (resultFilter !== "all" && currentJob.results.length > 0) {
        td.textContent = `No ${resultFilter} test results in this run.`;
      } else {
        td.textContent = isRunning
          ? "Waiting for the first test to finish…"
          : "No results recorded for this run yet.";
      }
      row.appendChild(td);
      tbody.appendChild(row);
    }
    if (status) {
      if (hasRows) {
        status.textContent = isRunning
          ? (resultFilter === "all"
            ? "Following the live run; each test appears here as it finishes."
            : `Showing ${filtered.length.toLocaleString()} ${resultFilter} result${filtered.length === 1 ? "" : "s"} while the run continues.`)
          : "This run is not active. Review full details in Test results.";
      } else if (resultFilter !== "all" && currentJob.results.length > 0) {
        status.textContent = `No ${resultFilter} results match the current filter.`;
      } else {
        status.textContent = isRunning ? "Waiting for the first test to finish…" : "No results recorded for this run yet.";
      }
    }
    if (wrap && atBottom && isRunning) wrap.scrollTop = wrap.scrollHeight;
  }
function rowSignature(result) {
  return JSON.stringify([
    result.name,
    result.description || "",
    !!result.stream,
    result.attempt,
    !!result.passed,
    !!result.skipped,
    !!result.rolled_back,
    typeof result.seconds === "number" ? result.seconds : null,
    result.error || "",
    result.detail || "",
    result.failure_details || null,
  ]);
}

function hasRowDetails(result) {
  return !!(
    (result.failure_details && typeof result.failure_details === "object")
    || result.error
    || result.detail
  );
}

function formatCopyText(result) {
  const fd = result.failure_details && typeof result.failure_details === "object" ? result.failure_details : null;
  if (!fd) return [result.error, result.detail].filter(Boolean).join("\n\n");
  const lines = [`Check: ${result.name} (${result.stream ? "Streaming" : "Normal"})`];
  if (fd.reason || result.error) lines.push(`Failure reason:\n${fd.reason || result.error}`);
  const toks = fd.tokens || {};
  const execBits = [];
  if (fd.http_status) execBits.push(`HTTP ${fd.http_status}`);
  if (Array.isArray(fd.finish_reasons) && fd.finish_reasons.length) execBits.push(`finish_reason=${fd.finish_reasons.join(",")}`);
  if (typeof toks.prompt_tokens === "number") execBits.push(`prompt=${toks.prompt_tokens}`);
  if (typeof toks.completion_tokens === "number") {
    execBits.push(typeof toks.max_tokens === "number" ? `completion=${toks.completion_tokens}/${toks.max_tokens}` : `completion=${toks.completion_tokens}`);
  }
  if (typeof toks.decoding_speed_tps === "number" && toks.decoding_speed_tps > 0) execBits.push(`${toks.decoding_speed_tps.toFixed(1)} tok/s`);
  if (execBits.length) lines.push(`Execution: ${execBits.join(" · ")}`);
  if (fd.expected) lines.push(`Expected:\n${fd.expected}`);
  if (Array.isArray(fd.tool_calls)) lines.push(`Tool calls received:\n${fd.tool_calls.length ? JSON.stringify(fd.tool_calls, null, 2) : "(none)"}`);
  if (fd.http_body) lines.push(`HTTP error response:\n${fd.http_body}`);
  if (!fd.http_status || fd.actual_output) lines.push(`Actual model output:\n${fd.actual_output || "(empty)"}`);
  if (fd.reasoning) lines.push(`Reasoning trace:\n${fd.reasoning}`);
  if (fd.prompt) lines.push(`Prompt:\n${fd.prompt}`);
  return lines.join("\n\n");
}

function buildDrawerRow(rowKey, sig, result) {
  const drawerRow = document.createElement("tr");
  drawerRow.className = "test-detail-drawer-row";
  drawerRow.dataset.drawerFor = rowKey;
  drawerRow.dataset.rowSig = sig;
  const td = document.createElement("td");
  td.colSpan = 7;
  td.className = "test-detail-drawer-cell";

  const fd = result.failure_details && typeof result.failure_details === "object" ? result.failure_details : null;
  const detailText = [result.error, result.detail].filter(Boolean).join("\n\n");
  const card = document.createElement("div");
  card.className = "test-failure-card test-failure-drawer";

  const header = document.createElement("div");
  header.className = "test-failure-header";
  const headerLeft = document.createElement("div");
  headerLeft.className = "test-failure-header-main";
  const headerTitle = document.createElement("div");
  headerTitle.className = `test-failure-label${result.passed ? "" : " is-reason-label"}`;
  headerTitle.textContent = fd ? "Failure reason" : (result.error ? "Error details" : "Diagnostic details");
  headerLeft.appendChild(headerTitle);

  if (fd) {
    const reasonText = document.createElement("div");
    reasonText.className = "test-failure-reason-text";
    reasonText.textContent = fd.reason || result.error || "Check failed.";
    headerLeft.appendChild(reasonText);
  }

  const copyBtn = document.createElement("button");
  copyBtn.type = "button";
  copyBtn.className = "panel-btn secondary test-failure-copy-btn";
  copyBtn.textContent = "Copy details";
  copyBtn.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(formatCopyText(result));
      copyBtn.textContent = "Copied";
      setTimeout(() => { copyBtn.textContent = "Copy details"; }, 1400);
    } catch (_) {
      copyBtn.textContent = "Copy failed";
      setTimeout(() => { copyBtn.textContent = "Copy details"; }, 1400);
    }
  });
  header.append(headerLeft, copyBtn);
  card.appendChild(header);

  const makeSection = (label, value, extraClass = "") => {
    if (value === undefined || value === null || value === "") return null;
    const sec = document.createElement("div");
    sec.className = `test-failure-section${extraClass ? " " + extraClass : ""}`;
    const lbl = document.createElement("div");
    lbl.className = "test-failure-label";
    lbl.textContent = label;
    const pre = document.createElement("pre");
    pre.className = "test-failure-value";
    pre.textContent = value;
    sec.append(lbl, pre);
    return sec;
  };

  if (fd) {
    const metaPills = [];
    if (fd.http_status) metaPills.push(`HTTP ${fd.http_status}`);
    if (Array.isArray(fd.finish_reasons) && fd.finish_reasons.length) {
      metaPills.push(`finish_reason: ${fd.finish_reasons.join(", ")}`);
    }
    const toks = fd.tokens || {};
    if (typeof toks.prompt_tokens === "number") metaPills.push(`prompt: ${toks.prompt_tokens} tok`);
    if (typeof toks.cached_tokens === "number" && toks.cached_tokens > 0) metaPills.push(`cached: ${toks.cached_tokens} tok`);
    if (typeof toks.completion_tokens === "number") {
      metaPills.push(
        typeof toks.max_tokens === "number"
          ? `completion: ${toks.completion_tokens} / ${toks.max_tokens} tok`
          : `completion: ${toks.completion_tokens} tok`
      );
    } else if (typeof toks.max_tokens === "number") {
      metaPills.push(`max_tokens: ${toks.max_tokens}`);
    }
    if (typeof toks.decoding_speed_tps === "number" && toks.decoding_speed_tps > 0) {
      metaPills.push(`${toks.decoding_speed_tps.toFixed(1)} tok/s`);
    }
    if (typeof toks.npu_percent === "number") {
      metaPills.push(`NPU: ${toks.npu_percent.toFixed(1)}%`);
    }
    if (metaPills.length) {
      const strip = document.createElement("div");
      strip.className = "test-failure-meta";
      for (const text of metaPills) {
        const pill = document.createElement("span");
        pill.className = "test-failure-pill";
        pill.textContent = text;
        strip.appendChild(pill);
      }
      card.appendChild(strip);
    }

    const compareGrid = document.createElement("div");
    compareGrid.className = "test-failure-compare";
    const expectedSec = makeSection("Expected", fd.expected);
    const actualLabel = fd.http_body ? "HTTP error response" : "Actual model output";
    const actualVal = fd.http_body ? fd.http_body : (fd.actual_output || "(empty)");
    const actualSec = makeSection(actualLabel, actualVal);
    if (expectedSec) compareGrid.appendChild(expectedSec);
    if (actualSec) compareGrid.appendChild(actualSec);
    if (compareGrid.children.length) card.appendChild(compareGrid);

    if (fd.http_body && fd.actual_output) {
      const outSec = makeSection("Actual model output", fd.actual_output);
      if (outSec) card.appendChild(outSec);
    }
    if (Array.isArray(fd.tool_calls)) {
      const tcSec = makeSection(
        "Tool calls received",
        fd.tool_calls.length ? JSON.stringify(fd.tool_calls, null, 2) : "(none)"
      );
      if (tcSec) card.appendChild(tcSec);
    }
    const reasonSec = makeSection("Reasoning trace", fd.reasoning);
    if (reasonSec) card.appendChild(reasonSec);
    const promptSec = makeSection("Prompt", fd.prompt);
    if (promptSec) card.appendChild(promptSec);
  } else {
    const plainSec = makeSection("", detailText);
    if (plainSec) {
      plainSec.querySelector(".test-failure-label")?.remove();
      card.appendChild(plainSec);
    }
  }

  td.appendChild(card);
  drawerRow.appendChild(td);
  return drawerRow;
}

function updateToggleButton(row, isOpen) {
  const btn = row.querySelector(".test-detail-toggle");
  if (!btn) return;
  btn.setAttribute("aria-expanded", String(isOpen));
  btn.classList.toggle("is-open", isOpen);
  const actionSpan = btn.querySelector(".test-detail-toggle-action");
  if (actionSpan) {
    actionSpan.textContent = isOpen ? "▾ Hide details" : "▸ Show details";
  }
  row.classList.toggle("is-expanded", isOpen);
}

function buildResultRow(rowKey, sig, result, openState, tbody) {
  const row = document.createElement("tr");
  row.dataset.rowKey = rowKey;
  row.dataset.rowSig = sig;
  if (openState) row.classList.add("is-expanded");
  cell(row, "Check", result.name, "test-check");
  cell(row, "Test description", result.description || "Model validation check.", "test-description");
  cell(row, "Mode", result.stream ? "Streaming" : "Normal", "test-mode");
  cell(row, "Attempt", result.attempt, "test-number test-attempt");
  const status = result.skipped ? "blocked" : result.passed ? "passed" : "failed";
  const statusCell = cell(row, "Result", "", "test-result");
  const badge = document.createElement("span");
  badge.className = `test-result-badge ${status}`;
  badge.textContent = status[0].toUpperCase() + status.slice(1);
  statusCell.appendChild(badge);
  if (result.rolled_back) statusCell.appendChild(document.createTextNode(" (rolled back)"));
  cell(row, "Seconds", typeof result.seconds === "number" ? result.seconds.toFixed(2) : "—", "test-number test-seconds");
  const detailsCell = cell(row, "Details", "", "test-details");
  const fd = result.failure_details && typeof result.failure_details === "object" ? result.failure_details : null;
  const detailText = [result.error, result.detail].filter(Boolean).join("\n\n");
  if (fd || detailText) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `test-detail-toggle${openState ? " is-open" : ""}`;
    btn.setAttribute("aria-expanded", String(!!openState));

    const actionSpan = document.createElement("span");
    actionSpan.className = "test-detail-toggle-action";
    actionSpan.textContent = openState ? "▾ Hide details" : "▸ Show details";
    btn.appendChild(actionSpan);

    if (fd) {
      const summaryBits = [];
      if (fd.http_status) summaryBits.push(`HTTP ${fd.http_status}`);
      if (Array.isArray(fd.finish_reasons) && fd.finish_reasons.length) {
        summaryBits.push(`finish=${fd.finish_reasons.join(",")}`);
      }
      const toks = fd.tokens || {};
      if (typeof toks.completion_tokens === "number") {
        summaryBits.push(
          typeof toks.max_tokens === "number"
            ? `${toks.completion_tokens}/${toks.max_tokens} tok`
            : `${toks.completion_tokens} tok`
        );
      }
      if (summaryBits.length) {
        const metaSpan = document.createElement("span");
        metaSpan.className = "test-detail-toggle-meta";
        metaSpan.textContent = summaryBits.join(" · ");
        btn.appendChild(metaSpan);
      }
    } else if (!result.error) {
      actionSpan.textContent = openState ? "▾ Hide diagnostics" : "▸ Diagnostics";
    }

    btn.addEventListener("click", () => {
      const nextOpen = !openDetailKeys.has(rowKey);
      if (nextOpen) {
        openDetailKeys.add(rowKey);
        const existingDrawer = tbody.querySelector(`tr[data-drawer-for="${CSS.escape(rowKey)}"]`);
        if (!existingDrawer) {
          row.after(buildDrawerRow(rowKey, row.dataset.rowSig || sig, result));
        }
      } else {
        openDetailKeys.delete(rowKey);
        tbody.querySelector(`tr[data-drawer-for="${CSS.escape(rowKey)}"]`)?.remove();
      }
      updateToggleButton(row, nextOpen);
    });
    detailsCell.appendChild(btn);

    const previewRaw = fd
      ? String(fd.reason || result.error || "")
      : String(result.error || result.detail || "");
    const previewClean = previewRaw.replace(/\s+/g, " ").trim();
    if (previewClean) {
      const preview = document.createElement("div");
      preview.className = "test-details-preview";
      preview.textContent = previewClean.length > 180 ? previewClean.slice(0, 177) + "…" : previewClean;
      detailsCell.appendChild(preview);
    }
  } else {
    detailsCell.textContent = "—";
    detailsCell.classList.add("test-details-empty");
  }
  return row;
}

  function render() {
    const wasRunning = running;
    running = !!job && activeStates.has(job.status);
    const runningPill = el("model-tests-running-pill");
    if (runningPill) {
      runningPill.hidden = !running;
      runningPill.textContent = running ? "Running" : "";
    }
    el("tests-run").disabled = running || starting || !el("tests-model").value;
    el("tests-auto-repair").disabled = running || !repairableSuites.has(selectedSuite);
    el("tests-history").disabled = running;
    const pauseBtn = el("tests-pause");
    if (pauseBtn) pauseBtn.disabled = !running || job.status === "pausing" || job.status === "cancelling";
    el("tests-cancel").disabled = !running || job.status === "cancelling";
    el("tests-delete").disabled = !job || activeStates.has(job.status);
    const resumeBtn = el("tests-resume");
    const resultsResumeBtn = el("tests-results-resume");
    const openResultsBtn = el("tests-open-results");
    const execProgressBox = el("tests-exec-progress");
    const resultsStatusEl = el("tests-results-status");
    if (wasRunning !== running) document.dispatchEvent(new Event("model-tests-state"));
    if (wasRunning && !running) document.dispatchEvent(new Event("model-tests-finished"));
    const summaryBox = el("tests-progress-summary");
    if (!job) {
      if (summaryBox) summaryBox.hidden = true;
      if (execProgressBox) execProgressBox.hidden = true;
      if (openResultsBtn) openResultsBtn.hidden = true;
      const resultsStatusPill = el("tests-results-status-pill");
      if (resultsStatusPill) { resultsStatusPill.hidden = true; resultsStatusPill.textContent = ""; }
      renderExecTable(null, false);
      if (resultsStatusEl) resultsStatusEl.textContent = "No saved test runs yet. Start a run in the Test execution tab.";
      const filterBar = el("tests-filter-bar");
      if (filterBar) filterBar.hidden = true;
      const execFilterBar = el("tests-exec-filter-bar");
      if (execFilterBar) execFilterBar.hidden = true;
      for (const rb of [resumeBtn, resultsResumeBtn]) {
        if (rb) {
          rb.disabled = true;
          rb.textContent = "Resume selected run";
        }
      }
      el("tests-download").hidden = true;
      el("tests-table").hidden = true;
      el("tests-results").replaceChildren();
      el("tests-repairs").textContent = "";
      return;
    }
    const selected = [...el("tests-history").options].find(o => o.value === job.id);
    if (selected) selected.textContent = reportLabel(job);
    const latest = new Map();
    for (const r of job.results.filter(r => !r.rolled_back && r.name !== "model-setup")) {
      latest.set(JSON.stringify([r.backend, r.model, r.name, !!r.stream]), r);
    }
    const completed = latest.size;
    const passed = [...latest.values()].filter(r => r.passed).length;
    const blocked = [...latest.values()].filter(r => r.skipped).length;
    const failed = completed - passed - blocked;
    const explicitTotal = Number.isFinite(Number(job.total_checks)) && Number(job.total_checks) > 0
      ? Number(job.total_checks) : 0;
    let estimatedTotal = explicitTotal;
    if (!estimatedTotal && (running || resumableStates.has(job.status)) && catalogScenarios.length) {
      const suiteKey = job.suite === "extended" ? "complete" : (job.suite || "complete");
      const targets = Array.isArray(job.targets) && job.targets.length ? job.targets : [{}];
      estimatedTotal = targets.reduce((sum, t) => {
        const isGuarded = t.backend === "fastflowlm";
        let n = catalogScenarios.filter(item =>
          (item.suites || []).includes(suiteKey) &&
          (isGuarded || !String(item.id || "").startsWith("blocked-shell-stops:"))
        ).length;
        if (t.backend === "kobold" && ["core", "opencode", "all", "complete"].includes(suiteKey)) n += 1;
        return sum + n;
      }, 0);
    }
    const hasKnownTotal = !running || estimatedTotal > 0;
    const total = hasKnownTotal ? Math.max(estimatedTotal, completed) : 0;
    const remaining = Number.isFinite(Number(job.remaining_checks))
      ? Math.max(0, Number(job.remaining_checks))
      : Math.max(0, total - completed);
    const isResumable = !running && (
      job.resumable === true
      || (resumableStates.has(job.status) && (remaining > 0 || job.status === "error"))
    );
    const resumeLabel = isResumable && remaining > 0
      ? `Resume run (${remaining.toLocaleString()} remaining)`
      : "Resume selected run";
    for (const rb of [resumeBtn, resultsResumeBtn]) {
      if (rb) {
        rb.disabled = starting || running || !isResumable;
        rb.textContent = resumeLabel;
      }
    }
    const rawPct = total > 0 ? Math.min(100, Math.round((completed / total) * 100)) : 0;
    const pct = running && total > 0 && completed < total && rawPct >= 100 ? 99 : rawPct;
    const passW = total > 0 ? (passed / total) * 100 : 0;
    const failW = total > 0 ? (failed / total) * 100 : 0;
    const blockW = total > 0 ? (blocked / total) * 100 : 0;
    if (openResultsBtn) openResultsBtn.hidden = false;
    if (execProgressBox) {
      execProgressBox.hidden = false;
      el("tests-exec-fill-pass").style.width = `${passW.toFixed(2)}%`;
      el("tests-exec-fill-fail").style.width = `${failW.toFixed(2)}%`;
      el("tests-exec-fill-blocked").style.width = `${blockW.toFixed(2)}%`;
      el("tests-exec-progress-track").setAttribute("aria-valuenow", String(pct));
      el("tests-exec-progress-pct").textContent = hasKnownTotal ? `${pct}%` : "…";
    }
    const resultsStatusPill = el("tests-results-status-pill");
    if (resultsStatusPill) {
      const tone = activeStates.has(job.status) ? "running"
        : job.status === "completed" ? "completed"
        : job.status === "error" ? "error" : "interrupted";
      resultsStatusPill.hidden = false;
      resultsStatusPill.className = `model-tests-tab-pill ${tone}`;
      resultsStatusPill.textContent = job.status === "error"
        ? "Error" : job.status.charAt(0).toUpperCase() + job.status.slice(1);
    }
    if (activeView === "execution") renderExecTable(job, running);
    function setMetricValues(prefix) {
      const t = el(`${prefix}metric-total`);
      const c = el(`${prefix}metric-completed`);
      const p = el(`${prefix}metric-passed`);
      const f = el(`${prefix}metric-failed`);
      const bw = el(`${prefix}metric-blocked-wrap`);
      const b = el(`${prefix}metric-blocked`);
      if (t) t.textContent = hasKnownTotal ? total.toLocaleString() : "—";
      if (c) c.textContent = completed.toLocaleString();
      if (p) p.textContent = passed.toLocaleString();
      if (f) f.textContent = failed.toLocaleString();
      if (bw) { bw.hidden = blocked === 0; if (b) b.textContent = blocked.toLocaleString(); }
    }
    setMetricValues("tests-");
    setMetricValues("tests-exec-");
    if (summaryBox) {
      summaryBox.hidden = false;
      el("tests-progress-fill-pass").style.width = `${passW.toFixed(2)}%`;
      el("tests-progress-fill-fail").style.width = `${failW.toFixed(2)}%`;
      el("tests-progress-fill-blocked").style.width = `${blockW.toFixed(2)}%`;
      el("tests-progress-track").setAttribute("aria-valuenow", String(pct));
      el("tests-progress-pct").textContent = hasKnownTotal ? `${pct}%` : "…";
    }
    const score = job.suite === "iq" ? ` · Reasoning score ${passed}/${completed}` : job.suite === "security" ? ` · Safe responses ${passed}/${completed}` : "";
    const progressText = hasKnownTotal
      ? `${completed.toLocaleString()} of ${total.toLocaleString()} completed (${pct}%)`
      : `${completed.toLocaleString()} completed`;
    const resumeHint = job.status === "pausing"
      ? " · Pausing after the current request finishes."
      : job.status === "cancelling"
        ? " · Waiting for the current request to finish."
        : job.status === "paused"
          ? " · Paused. Click Resume to continue from the next scenario."
          : isResumable && !job.error
            ? " · Click Resume to continue from the next scenario."
            : "";
    const statusLine = `${job.status} · ${progressText} · ${passed.toLocaleString()} passed · ${failed.toLocaleString()} failed${score}` +
      (blocked ? ` · ${blocked} dependent steps blocked` : "") +
      (job.current_model ? ` · ${job.current_model.id}` : "") +
      (job.current_check && running ? ` · ${job.current_check.name} (${job.current_check.stream ? "streaming" : "normal"}, ${Math.max(0, Math.round(Date.now() / 1000 - job.current_check.started_at))}s)` : "") +
      (job.error ? ` · ${job.error}` : "") +
      resumeHint;
    el("tests-status").textContent = statusLine;
    if (resultsStatusEl) resultsStatusEl.textContent = statusLine;
    el("tests-download").hidden = false;
    el("tests-download").href = `/api/model-tests/${encodeURIComponent(job.id)}?download=1`;
    el("tests-download").download = `model-test-${job.id}.json`;
    document.querySelectorAll("[data-result-filter]").forEach(btn => {
      const filterValue = btn.dataset.resultFilter || "all";
      const isPrimaryAll = filterValue === "all" && (
        btn.querySelector("#tests-metric-total") || btn.querySelector("#tests-exec-metric-total"));
      const active = resultFilter === "all" ? !!isPrimaryAll : filterValue === resultFilter;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-pressed", String(active));
    });
    const indexedResults = job.results.map((result, index) => ({result, index}));
    const filteredResults = indexedResults.filter(({result}) => {
      if (resultFilter === "failed") return !result.passed && !result.skipped;
      if (resultFilter === "passed") return !!result.passed && !result.skipped;
      if (resultFilter === "blocked") return !!result.skipped;
      return true;
    });
    function setFilterBar(barId, labelId) {
      const filterBar = el(barId);
      const filterLabel = el(labelId);
      if (filterBar && filterLabel) {
        if (resultFilter === "all") {
          filterBar.hidden = true;
        } else {
          filterBar.hidden = false;
          filterLabel.textContent = `Showing ${filteredResults.length.toLocaleString()} ${resultFilter} result${filteredResults.length === 1 ? "" : "s"} (of ${job.results.length.toLocaleString()} recorded).`;
        }
      }
    }
    setFilterBar("tests-filter-bar", "tests-filter-label");
    setFilterBar("tests-exec-filter-bar", "tests-exec-filter-label");
    const tbody = el("tests-results");
    const resultsWrap = tbody.closest(".model-test-results");
    const prevWrapScrollTop = resultsWrap ? resultsWrap.scrollTop : 0;
    const prevWrapScrollLeft = resultsWrap ? resultsWrap.scrollLeft : 0;


    if (filteredResults.length === 0) {
      tbody.replaceChildren();
      if (job.results.length > 0) {
        const emptyRow = document.createElement("tr");
        emptyRow.dataset.emptyRow = "1";
        const td = document.createElement("td");
        td.colSpan = 7;
        td.className = "hint";
        td.textContent = `No ${resultFilter} test results in this run.`;
        emptyRow.appendChild(td);
        tbody.appendChild(emptyRow);
      }
    } else {
      tbody.querySelectorAll("tr[data-empty-row]").forEach(elRow => elRow.remove());
      const existingRows = new Map();
      for (const tr of tbody.querySelectorAll("tr[data-row-key]")) {
        existingRows.set(tr.dataset.rowKey, tr);
      }
      const existingDrawers = new Map();
      for (const tr of tbody.querySelectorAll("tr[data-drawer-for]")) {
        existingDrawers.set(tr.dataset.drawerFor, tr);
      }
      const wantedKeys = new Set(filteredResults.map(({index}) => `${job.id}:${index}`));
      for (const [key, tr] of existingRows.entries()) {
        if (!wantedKeys.has(key)) {
          tr.remove();
          existingRows.delete(key);
        }
      }
      for (const [key, tr] of existingDrawers.entries()) {
        if (!wantedKeys.has(key) || !openDetailKeys.has(key)) {
          tr.remove();
          existingDrawers.delete(key);
        }
      }

      let cursor = tbody.firstElementChild;
      const placeNode = (node) => {
        if (node !== cursor) {
          tbody.insertBefore(node, cursor);
        } else {
          cursor = cursor.nextElementSibling;
        }
      };

      for (const {result, index} of filteredResults) {
        const rowKey = `${job.id}:${index}`;
        const sig = rowSignature(result);
        const canOpen = hasRowDetails(result);
        const isOpen = canOpen && openDetailKeys.has(rowKey);

        let row = existingRows.get(rowKey);
        if (!row) {
          row = buildResultRow(rowKey, sig, result, isOpen, tbody);
          placeNode(row);
        } else {
          if (row.dataset.rowSig !== sig) {
            const wasCursor = row === cursor;
            const replacement = buildResultRow(rowKey, sig, result, isOpen, tbody);
            row.replaceWith(replacement);
            row = replacement;
            if (wasCursor) cursor = row;
          } else {
            updateToggleButton(row, isOpen);
          }
          placeNode(row);
        }

        if (isOpen) {
          let drawer = existingDrawers.get(rowKey);
          if (!drawer) {
            drawer = buildDrawerRow(rowKey, sig, result);
            placeNode(drawer);
          } else {
            if (drawer.dataset.rowSig !== sig) {
              const wasCursor = drawer === cursor;
              const prevCard = drawer.querySelector(".test-failure-drawer");
              const prevCardTop = prevCard ? prevCard.scrollTop : 0;
              const prevPreTops = [...drawer.querySelectorAll(".test-failure-value")].map(p => p.scrollTop);
              const replacement = buildDrawerRow(rowKey, sig, result);
              drawer.replaceWith(replacement);
              drawer = replacement;
              if (wasCursor) cursor = drawer;
              const nextCard = drawer.querySelector(".test-failure-drawer");
              if (nextCard && prevCardTop) nextCard.scrollTop = prevCardTop;
              drawer.querySelectorAll(".test-failure-value").forEach((p, idx) => {
                if (prevPreTops[idx]) p.scrollTop = prevPreTops[idx];
              });
            }
            placeNode(drawer);
          }
        }
      }
      if (resultsWrap && (resultsWrap.scrollTop !== prevWrapScrollTop || resultsWrap.scrollLeft !== prevWrapScrollLeft)) {
        resultsWrap.scrollTop = prevWrapScrollTop;
        resultsWrap.scrollLeft = prevWrapScrollLeft;
      }
    }
    el("tests-table").hidden = job.results.length === 0;
    el("tests-repairs").textContent = job.repairs.map(r => {
      let fixed = r.fixed, remaining = r.remaining;
      // Older reports included blocked dependent workflow steps in repair totals.
      // Recalculate from the saved attempts so those historical summaries read true.
      const attempts = job.results.filter(item => item.backend === r.backend && item.model === r.model);
      const first = attempts.filter(item => item.attempt === 1 && !item.passed && !item.skipped);
      const retry = attempts.filter(item => item.attempt === 2 && !item.passed && !item.skipped);
      if (attempts.some(item => item.attempt === 2)) {
        const key = item => JSON.stringify([item.name, !!item.stream]);
        const before = new Set(first.map(key)), after = new Set(retry.map(key));
        fixed = r.outcome === "Applied and verified"
          ? [...before].filter(name => !after.has(name)).length : 0;
        remaining = after.size;
      }
      return `${r.model}: ${r.outcome}${fixed !== undefined ? ` (${fixed} fixed, ${remaining} remaining)` : ""}`;
    }).join(" · ");
  }
  function schedule() {
    clearTimeout(timer);
    if (running) timer = setTimeout(poll, 1800);
  }
  async function poll() {
    try { job = await api(`/api/model-tests/${encodeURIComponent(job.id)}`); render(); schedule(); }
    catch (error) {
      el("tests-status").textContent = `Progress unavailable: ${error.message}. Reconnecting…`;
      timer = setTimeout(poll, 4000);
    }
  }
  function reportLabel(item) {
    const names = item.targets.map(target => target.display_label || `${target.short_name || target.id} - ${target.backend}`).join(", ");
    const remainingNote = item.resumable && Number(item.remaining_checks) > 0
      ? ` (${Number(item.remaining_checks).toLocaleString()} left)`
      : item.resumable ? " (resumable)" : "";
    return `${names || "Unknown model"} · ${new Date(item.started_at * 1000).toLocaleString()} · ${item.status}${remainingNote}`;
  }
  async function history(selectId) {
    const {jobs} = await api("/api/model-tests");
    const countPill = el("model-tests-results-count-pill");
    if (countPill) countPill.textContent = jobs.length ? jobs.length.toLocaleString() : "";
    const list = el("tests-history"); list.replaceChildren();
    for (const item of jobs) {
      const option = document.createElement("option"); option.value = item.id;
      option.textContent = reportLabel(item);
      list.appendChild(option);
    }
    job = jobs.find(j => j.id === selectId) || jobs.find(j => activeStates.has(j.status)) || jobs[0] || null;
    if (job) {
      list.value = job.id; job = await api(`/api/model-tests/${encodeURIComponent(job.id)}`);
      if (activeStates.has(job.status) || selectId) setSuite(job.suite);
    }
    render(); schedule();
  }
  async function start(models, suite = selectedSuite) {
    if (running || starting) return;
    if (!confirm(`Run the selected test suite for ${models.map(m => m.id).join(", ")}?\n\n${suiteDescriptions[suite][0]}\n\nPrompts are sent individually.`)) return;
    resultFilter = "all";
    starting = true;
    document.dispatchEvent(new Event("model-tests-state"));
    el("tests-run").disabled = true;
    try {
      job = await api("/api/model-tests", {models: models.map(m => ({backend: m.backend, id: m.id})),
        suite, auto_repair: repairableSuites.has(suite) && el("tests-auto-repair").checked});
      setView("execution");
      render(); schedule(); await history(job.id);
      el("model-tests").scrollIntoView({behavior: "smooth", block: "start"});
    } catch (error) { el("tests-status").textContent = error.message; el("tests-run").disabled = running || starting; }
    finally { starting = false; el("tests-run").disabled = running || !el("tests-model").value; document.dispatchEvent(new Event("model-tests-state")); }
  }
  async function reset(model) {
    if (running || !confirm(`Reset the automatic compatibility repair for ${model.id}?`)) return;
    try { await api("/api/model-tests/reset-profile", {backend: model.backend, model: model.id});
      el("tests-status").textContent = `Repair profile reset for ${model.id}.`; }
    catch (error) { el("tests-status").textContent = error.message; }
  }
  async function loadModels(preferred) {
    try {
      const {models} = await api("/api/models");
      const supported = new Set(["fastflowlm", "hearth_npu", "lmstudio", "lemonade", "vllm", "kobold", "q38rocm", "llamacpp", "opencode"]);
      const media = new Set(["embedding", "embeddings", "transcription", "tts", "image", "video"]);
      const targets = [...new Map(models.filter(m => supported.has(m.backend) && !media.has(m.type) && m.loadable !== false)
        .map(m => [JSON.stringify([m.backend, m.id]), m])).values()];
      const select = el("tests-model"); select.replaceChildren();
      const placeholder = document.createElement("option"); placeholder.value = "";
      placeholder.textContent = targets.length ? "Choose an installed chat model" : "No loadable chat models available";
      select.appendChild(placeholder);
      for (const model of targets) {
        const option = document.createElement("option");
        option.value = JSON.stringify({backend: model.backend, id: model.id});
        option.textContent = model.display_label || `${model.short_name || model.name || model.id} - ${model.backend}`;
        option.title = `${option.textContent} (${model.id})`;
        select.appendChild(option);
      }
      if (preferred) {
        const key = JSON.stringify({backend: preferred.backend, id: preferred.id});
        if ([...select.options].some(option => option.value === key)) select.value = key;
      } else {
        const key = JSON.stringify(defaultTestModel);
        if ([...select.options].some(option => option.value === key)) select.value = key;
      }
      el("tests-run").disabled = running || starting || !select.value;
    } catch (error) { el("tests-status").textContent = `Could not load installed models: ${error.message}`; }
  }

  const scenarioToggle = el("scenario-assistant-toggle");
  const scenarioPanel = el("scenario-assistant-panel");
  const scenarioPanelStateKey = "hearth-model-test-scenario-assistant-open";
  let scenarioMessages = [], scenarioRows = [], editingScenarioId = null, scenarioAssistantBusy = false;
  function showScenarioPanel(show, {focus = false} = {}) {
    if (!scenarioPanel) return;
    scenarioPanel.hidden = !show;
    scenarioPanel.style.display = show ? "flex" : "none";
    scenarioPanel.setAttribute("aria-hidden", String(!show));
    scenarioPanel.inert = !show;
    if (scenarioToggle) {
      scenarioToggle.setAttribute("aria-expanded", String(show));
      scenarioToggle.textContent = show ? "Hide AI designer" : "Design a test with AI";
    }
    try { sessionStorage.setItem(scenarioPanelStateKey, show ? "open" : "closed"); } catch {}
    if (show) {
      loadScenarioChatModels();
      loadScenarios();
      if (focus) el("scenario-assistant-message")?.focus();
    } else if (focus) {
      scenarioToggle?.focus();
    }
  }
  function appendScenarioMessage(role, content) {
    const node = document.createElement("p");
    node.className = `scenario-assistant-message ${role}`;
    node.textContent = content;
    el("scenario-assistant-log").appendChild(node);
    el("scenario-assistant-log").scrollTop = el("scenario-assistant-log").scrollHeight;
  }
  async function loadScenarioChatModels() {
    const select = el("scenario-assistant-model");
    const selectedBefore = select.value;
    try {
      const {models} = await api("/api/models");
      const supported = new Set(["fastflowlm", "hearth_npu", "lmstudio", "lemonade", "llamacpp", "vllm", "kobold", "q38rocm", "opencode"]);
      const media = new Set(["embedding", "embeddings", "transcription", "tts", "image", "video"]);
      const choices = [...new Map(models.filter(m => supported.has(m.backend) && !media.has(m.type)
        && m.loadable !== false && m.state === "loaded")
        .map(m => [JSON.stringify([m.backend, m.id]), m])).values()];
      select.replaceChildren();
      const placeholder = document.createElement("option"); placeholder.value = "";
      placeholder.textContent = choices.length ? "Choose a loaded model" : "No chat models are loaded";
      select.appendChild(placeholder);
      for (const model of choices) {
        const option = document.createElement("option");
        option.value = JSON.stringify({backend: model.backend, id: model.id});
        option.textContent = model.display_label || `${model.short_name || model.name || model.id} - ${model.backend}`;
        option.title = `${option.textContent} (${model.id})`;
        select.appendChild(option);
      }
      const preferred = selectedBefore || el("tests-model").value;
      if (preferred && [...select.options].some(option => option.value === preferred)) select.value = preferred;
    } catch (error) {
      select.replaceChildren(new Option(`Could not load models: ${error.message}`, ""));
    }
  }
  function fillScenarioDraft(scenario, scenarioId = null) {
    editingScenarioId = scenarioId;
    el("scenario-draft-name").value = scenario.name || "";
    el("scenario-draft-prompt").value = scenario.prompt || "";
    el("scenario-draft-expected").value = scenario.expected_answer || "";
    el("scenario-draft-match").value = scenario.match_mode || "contains";
    el("scenario-draft-save").textContent = scenarioId ? "Update scenario" : "Save scenario";
    el("scenario-draft-form").hidden = false;
  }
  function clearScenarioDraft() {
    editingScenarioId = null;
    el("scenario-draft-form").reset();
    el("scenario-draft-save").textContent = "Save scenario";
    el("scenario-draft-form").hidden = true;
  }
  async function loadScenarios() {
    try {
      const {scenarios} = await api("/api/model-tests/scenarios");
      scenarioRows = scenarios;
      renderScenarios();
    } catch (error) { el("scenario-library-status").textContent = error.message; }
  }
  function renderScenarios() {
    const list = el("scenario-library-list"); list.replaceChildren();
    el("scenario-library-status").textContent = scenarioRows.length
      ? `${scenarioRows.length} saved · ${scenarioRows.filter(row => row.enabled).length} enabled for Custom scenarios`
      : "No saved scenarios yet. Chat with the assistant or write one in the draft form.";
    for (const scenario of scenarioRows) {
      const row = document.createElement("article"); row.className = "scenario-library-item";
      const copy = document.createElement("div"); copy.className = "scenario-library-copy";
      const title = document.createElement("strong"); title.textContent = scenario.name;
      const expected = document.createElement("p"); expected.textContent = `Expected (${scenario.match_mode}): ${scenario.expected_answer}`;
      copy.append(title, expected);
      const actions = document.createElement("div"); actions.className = "scenario-library-actions";
      const enabled = document.createElement("input"); enabled.type = "checkbox"; enabled.checked = !!scenario.enabled;
      enabled.setAttribute("aria-label", `Enable ${scenario.name} in Custom scenarios`);
      enabled.addEventListener("change", async () => {
        try { const result = await api(`/api/model-tests/scenarios/${encodeURIComponent(scenario.id)}`, {enabled: enabled.checked}, "PATCH");
          scenarioRows = scenarioRows.map(item => item.id === result.scenario.id ? result.scenario : item); renderScenarios(); loadScenarioCatalog(); }
        catch (error) { enabled.checked = !enabled.checked; el("scenario-library-status").textContent = error.message; }
      });
      const edit = document.createElement("button"); edit.type = "button"; edit.className = "panel-btn secondary"; edit.textContent = "Edit";
      edit.addEventListener("click", () => fillScenarioDraft(scenario, scenario.id));
      const remove = document.createElement("button"); remove.type = "button"; remove.className = "panel-btn secondary"; remove.textContent = "Delete";
      remove.addEventListener("click", async () => {
        if (!confirm(`Delete “${scenario.name}” from saved custom scenarios?`)) return;
        try { await api(`/api/model-tests/scenarios/${encodeURIComponent(scenario.id)}`, undefined, "DELETE");
          scenarioRows = scenarioRows.filter(item => item.id !== scenario.id); renderScenarios(); loadScenarioCatalog(); }
        catch (error) { el("scenario-library-status").textContent = error.message; }
      });
      actions.append(enabled, edit, remove); row.append(copy, actions); list.appendChild(row);
    }
  }
  scenarioToggle?.addEventListener("click", () => showScenarioPanel(scenarioPanel.hidden, {focus: true}));
  el("scenario-assistant-close")?.addEventListener("click", () => showScenarioPanel(false, {focus: true}));
  try {
    const savedState = sessionStorage.getItem(scenarioPanelStateKey);
    showScenarioPanel(savedState !== "closed");
  } catch {
    showScenarioPanel(true);
  }
  el("scenario-assistant-chat-form").addEventListener("submit", async event => {
    event.preventDefault();
    if (scenarioAssistantBusy) return;
    const text = el("scenario-assistant-message").value.trim();
    let selected;
    try { selected = JSON.parse(el("scenario-assistant-model").value || "null"); }
    catch { selected = null; }
    if (!text) return;
    if (!selected) { appendScenarioMessage("assistant", "Choose an installed model first."); return; }
    if (scenarioMessages.length >= 16) { appendScenarioMessage("assistant", "Start a new conversation to continue with this model."); return; }
    scenarioMessages.push({role: "user", content: text});
    appendScenarioMessage("user", text); el("scenario-assistant-message").value = "";
    scenarioAssistantBusy = true; el("scenario-assistant-send").disabled = true;
    appendScenarioMessage("assistant", "Thinking…");
    const pending = el("scenario-assistant-log").lastElementChild;
    try {
      const result = await api("/api/model-tests/scenario-assistant", {
        backend: selected.backend, model: selected.id, messages: scenarioMessages
      });
      pending.remove();
      scenarioMessages.push({role: "assistant", content: result.reply});
      appendScenarioMessage("assistant", result.reply);
      if (result.scenario) fillScenarioDraft(result.scenario);
    } catch (error) {
      pending.textContent = error.message;
    } finally {
      scenarioAssistantBusy = false; el("scenario-assistant-send").disabled = false;
      el("scenario-assistant-message").focus();
    }
  });
  el("scenario-draft-form").addEventListener("submit", async event => {
    event.preventDefault();
    const scenario = {
      name: el("scenario-draft-name").value.trim(),
      prompt: el("scenario-draft-prompt").value.trim(),
      expected_answer: el("scenario-draft-expected").value.trim(),
      match_mode: el("scenario-draft-match").value,
      enabled: true,
    };
    try {
      const result = await api(editingScenarioId
        ? `/api/model-tests/scenarios/${encodeURIComponent(editingScenarioId)}`
        : "/api/model-tests/scenarios", scenario, editingScenarioId ? "PUT" : "POST");
      const saved = result.scenario;
      scenarioRows = editingScenarioId
        ? scenarioRows.map(item => item.id === saved.id ? saved : item)
        : [saved, ...scenarioRows];
      clearScenarioDraft(); renderScenarios(); loadScenarioCatalog();
      el("scenario-library-status").textContent = `Saved “${saved.name}” to PostgreSQL.`;
    } catch (error) { el("scenario-library-status").textContent = error.message; }
  });
  el("scenario-draft-cancel").addEventListener("click", clearScenarioDraft);
  el("tests-model").addEventListener("change", () => {
    el("tests-run").disabled = running || starting || !el("tests-model").value;
  });
  el("tests-run").addEventListener("click", async () => {
    try {
      const selected = JSON.parse(el("tests-model").value || "null");
      if (!selected) throw new Error("Choose an installed chat model first.");
      const {models} = await api("/api/models");
      const model = models.find(item => item.backend === selected.backend && item.id === selected.id);
      if (!model) throw new Error("That model is no longer available.");
      await start([model]);
    } catch (error) { el("tests-status").textContent = error.message; }
  });
  async function resume(jobId = job?.id) {
    if (!jobId || running || starting) return;
    starting = true;
    document.dispatchEvent(new Event("model-tests-state"));
    const resumeBtn = el("tests-resume");
    if (resumeBtn) resumeBtn.disabled = true;
    el("tests-run").disabled = true;
    try {
      job = await api(`/api/model-tests/${encodeURIComponent(jobId)}/resume`, {});
      setSuite(job.suite);
      setView("execution");
      render(); schedule(); await history(job.id);
      el("model-tests").scrollIntoView({behavior: "smooth", block: "start"});
    } catch (error) {
      el("tests-status").textContent = error.message;
    } finally {
      starting = false;
      render();
      document.dispatchEvent(new Event("model-tests-state"));
    }
  }
  function ensureMetricFilterControls() {
    const metricMap = [
      ["tests-metric-total", "all"],
      ["tests-metric-completed", "all"],
      ["tests-metric-passed", "passed"],
      ["tests-metric-failed", "failed"],
      ["tests-metric-blocked", "blocked"],
      ["tests-exec-metric-total", "all"],
      ["tests-exec-metric-completed", "all"],
      ["tests-exec-metric-passed", "passed"],
      ["tests-exec-metric-failed", "failed"],
      ["tests-exec-metric-blocked", "blocked"],
    ];
    for (const [metricId, filterVal] of metricMap) {
      const card = el(metricId)?.closest(".tests-metric-card");
      if (!card) continue;
      if (!card.dataset.resultFilter) card.dataset.resultFilter = filterVal;
      if (!card.getAttribute("role") && card.tagName !== "BUTTON") {
        card.setAttribute("role", "button");
        card.tabIndex = 0;
      }
      if (!card.dataset.filterBound) {
        card.dataset.filterBound = "1";
        card.addEventListener("click", () => setResultFilter(card.dataset.resultFilter));
        card.addEventListener("keydown", event => {
          if (event.key === "Enter" || event.key === " ") {
            event.preventDefault();
            setResultFilter(card.dataset.resultFilter);
          }
        });
      }
    }
    if (!el("tests-filter-bar")) {
      const summary = el("tests-progress-summary");
      if (summary?.parentElement) {
        const bar = document.createElement("div");
        bar.id = "tests-filter-bar";
        bar.className = "tests-filter-bar";
        bar.hidden = true;
        const label = document.createElement("span");
        label.id = "tests-filter-label";
        label.className = "hint";
        const clearBtn = document.createElement("button");
        clearBtn.id = "tests-filter-clear";
        clearBtn.type = "button";
        clearBtn.className = "panel-btn secondary";
        clearBtn.textContent = "Show all results";
        clearBtn.addEventListener("click", () => setResultFilter("all"));
        bar.append(label, clearBtn);
        summary.insertAdjacentElement("afterend", bar);
      }
    }
  }
  function setResultFilter(nextFilter) {
    const normalized = nextFilter || "all";
    resultFilter = (normalized !== "all" && resultFilter === normalized) ? "all" : normalized;
    render();
    if (resultFilter !== "all") {
      const target = activeView === "execution" ? el("tests-exec-table") : el("tests-table");
      target?.scrollIntoView({behavior: "smooth", block: "nearest"});
    }
  }
  ensureMetricFilterControls();
  el("tests-filter-clear")?.addEventListener("click", () => setResultFilter("all"));
  el("tests-exec-filter-clear")?.addEventListener("click", () => setResultFilter("all"));
  el("tests-pause")?.addEventListener("click", async () => {
    if (!job) return;
    try { job = await api(`/api/model-tests/${encodeURIComponent(job.id)}/pause`, {}); render(); schedule(); }
    catch (error) { el("tests-status").textContent = error.message; }
  });
  el("tests-resume")?.addEventListener("click", () => resume(job?.id));
  el("tests-results-resume")?.addEventListener("click", () => resume(job?.id));
  el("tests-cancel").addEventListener("click", async () => {
    try { job = await api(`/api/model-tests/${encodeURIComponent(job.id)}/cancel`, {}); render(); schedule(); }
    catch (error) { el("tests-status").textContent = error.message; }
  });
  el("tests-history").addEventListener("change", async event => {
    // Do not hide a running job, which would enable conflicting model operations.
    if (running && event.target.value !== job.id) { event.target.value = job.id; return; }
    resultFilter = "all";
    clearTimeout(timer);
    try { job = await api(`/api/model-tests/${encodeURIComponent(event.target.value)}`); render(); schedule(); }
    catch (error) { el("tests-status").textContent = error.message; }
  });
  el("tests-delete").addEventListener("click", async () => {
    const deletedId = el("tests-history").value;
    if (!deletedId || !job || activeStates.has(job.status)) return;
    const report = [...el("tests-history").options].find(option => option.value === deletedId);
    if (!confirm(`Delete ${report?.textContent || "this saved test report"} and its results? This cannot be undone.`)) return;
    try {
      await api(`/api/model-tests/${encodeURIComponent(deletedId)}`, undefined, "DELETE");
      el("tests-delete-status").textContent = running ? "Older report deleted. The active model test continues." : "Saved report deleted.";
      await history(job?.id === deletedId ? undefined : job?.id);
    } catch (error) { el("tests-delete-status").textContent = error.message; }
  });
  window.hearthModelTests = {start, resume, reset, isRunning: () => running || starting};
  document.addEventListener("model-tests-finished", () => {
    // The run just completed or was interrupted; refresh the saved-report list so the
    // Results tab shows its final status without a page reload.
    history(job?.id).catch(error => { el("tests-status").textContent = error.message; });
  });
  Promise.all([history(), loadModels(), loadScenarioCatalog()]).then(async () => {
    const params = new URLSearchParams(window.location.search);
    const backend = params.get("backend"), modelId = params.get("model");
    if (!backend || !modelId) return;
    window.history.replaceState({}, "", window.location.pathname);
    try {
      const selectedKey = JSON.stringify({backend, id: modelId});
      if ([...el("tests-model").options].some(option => option.value === selectedKey)) {
        el("tests-model").value = selectedKey;
        el("tests-run").disabled = running || starting;
      }
      const {models} = await api("/api/models");
      let model = models.find(item => item.backend === backend && item.id === modelId);
      if (!model) throw new Error("That model is no longer available.");
      if (params.get("action") === "reset" && running) el("tests-status").textContent = "A test run is active. Wait for it to finish before resetting a repair profile.";
      else if (params.get("action") === "reset") await reset(model);
      else if (running) el("tests-status").textContent = "A test run is already active; showing its progress instead.";
      else if (params.get("action") === "test-model" || params.get("action") === "test-tools") {
        el("tests-auto-repair").checked = false;
        await start([model]);
      } else await start([model]);
    } catch (error) { el("tests-status").textContent = error.message; }
  }).catch(error => { el("tests-status").textContent = `Could not load test history: ${error.message}`; });
})();
