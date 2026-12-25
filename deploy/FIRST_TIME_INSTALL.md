# First-time installation

Before pushing from a new clone, run `bash tools/install_push_checks.sh` once. This
installs a hard pre-push hook that rejects credentials, tokens, private keys, private
IPs, Tailnet DNS names, hardcoded user/checkout paths, and test/demo password literals —
even fixture-style values. Always resolve repository paths relative to the checkout
directory and user-home paths dynamically (never hardcode `/home/<user>/...` or fixed
install paths). Fixture passwords belong only in the git-ignored local `test-user`
mapping file.

## Features

Hearth provides streaming chat with saved conversations and attachments, local and
hosted model management with Settings-enforced context loading and reasoning controls,
an AMD XDNA2 Hearth-NPU backend with a built-in **Tools → Hearth-NPU Converter** for
converting local GGUF models to Q4NX format, separated model evaluation tabs with saved
test reports, durable OpenCode coding agents with schedules and skills, web
research with verified browser output and searchable history, and cross-chat recall
using local embeddings. Voice support includes accurate local speech recognition,
spoken replies, and a floating hands-free voice call with an animated assistant.
Image and video generation run through local Lemonade-backed runtimes. Hosted
opencode.ai models, generated OpenCode (`opencode.jsonc`) client configurations in Help, live logs,
request metrics, system statistics, quizzes, and user administration are also
supported. Availability depends on installed models, backends, and host hardware.

## Port reservations

Hearth uses a fixed port map. Do not assign these ports to other applications;
`deploy/reserve-hearth-ports.sh` checks for conflicts during first-time install and
prints a warning when an unexpected listener is present.

| Port | Owner |
|---:|---|
| 5443 | Hearth web UI (HTTPS) |
| 8443 | Tailscale Serve for Hearth web and shared API |
| 9443 | LM Studio proxy (loopback only) |
| 8444 | Caddy Lemonade gateway (loopback only) |
| 8445 | Caddy vLLM gateway (loopback only) |
| 8446 | Caddy KoboldCPP gateway (loopback only) |
| 8447 | Caddy FastFlowLM gateway (loopback only) |
| 8448 | Caddy llama.cpp gateway (loopback only) |
| 8450 | Caddy Hearth-NPU gateway (loopback only) |
| 8451 | Caddy q38rocm gateway (loopback only) |
| 1234 | LM Studio OpenAI-compatible API |
| 13305 | Lemonade API |
| 13306 | Lemonade guard shim (Caddy upstream) |
| 13307 | LM Studio compatibility shim (Caddy upstream and Hearth model tests) |
| 8000 | vLLM OpenAI-compatible API |
| 5001 | KoboldCPP API |
| 13308 | KoboldCPP compatibility shim |
| 5016 | llama.cpp / Hearth-MLX API |
| 5017 | Apple MLX local runtime (Apple Silicon) |
| 13309 | llama.cpp live-logs and metrics shim (Caddy upstream) |
| 52625 | FastFlowLM API |
| 52626 | FastFlowLM tool shim (Caddy upstream) |
| 52630 | Hearth-NPU AMD XDNA2 (AIE2P) OpenAI API |
| 13310 | Hearth-NPU live-logs and metrics shim (Caddy upstream) |
| 8008 | q38rocm llama-server |
| 8765 | Hearth backend control broker |
| 55432 | Hearth PostgreSQL host port |
| 2019 | Caddy admin API (shared with the system Caddy install) |

Use the shared Hearth web origin for LAN and Tailscale API clients. Keep all
individual inference servers, shims and private Caddy proxies on loopback. Do
not publish backend ports in Tailscale Serve, Funnel or the firewall.

The Lemonade gateway removes disabled tool schemas for `tool_choice: none`, avoiding
native parser failures on ordinary answers. Restart `lemonade-guard-shim.service`
after updating the gateway code to apply this behavior.

The Lemonade gateway streams model reasoning to OpenCode as it arrives. It normalizes
`reasoning_content`, `reasoning`, and `reasoning_text`, and converts inline
`<think>...</think>` output into OpenAI-compatible reasoning deltas. Restart
`lemonade-guard-shim.service` after updating the gateway to apply this behavior. For
tool-enabled requests, answer content remains buffered until tool-call validation finishes
so intermediate code and arguments are not briefly displayed as assistant text.

When Hearth detects an AMD shared GPU memory pool below 32 GiB, Lemonade automatically
uses CPU inference for models whose weights exceed half that pool. This size-based
fallback helps avoid Vulkan memory exhaustion, including for newly added models; replies
may be slower. Devices with larger GPU pools keep their default backend. Restart Hearth
and `lemonade-guard-shim.service` after updating, then reload the model from Models.

Hearth checks other backends before switching reasoning models, including when
loading a Lemonade model such as `Ornith-1.5-35B-A3B-GGUF`. If a load reports that
LM Studio cannot be reached, start its configured API server (for a local
installation, `bash deploy/ensure-lmstudio-server.sh` or `lms server start --port 1234`)
and retry from Models. On Linux, `lmstudio.service` can appear active while the API
server has stopped; the system `lmstudio-server.service` user unit installed by Hearth
keeps both processes healthy at boot, so only a manual LM Studio restart should ever put
them out of sync. Confirm the configured endpoint responds instead of relying on
service status alone. Newer GGUF architectures and tokenizers (for example `inkling2_loop` or `qwen4`) require a
current LM Studio llama.cpp runtime (`2.86.0` or newer for `qwen4`). The first-time installer updates installed
llama.cpp runtimes automatically; if a load still reports `unknown model architecture` or
`unknown pre-tokenizer type`, run `lms runtime update llama.cpp -y` and reload the model from Models. Large vision
models such as `inkling2-mini-26.4b-a3.4b-unbound` need the current llama.cpp runtime
to load at their full 65,536-token window; older runtimes abort with
`vk::Queue::submit: ErrorDeviceLost` or report an unknown architecture. Hearth lets
large vision models use LM Studio's automatic GPU placement; forcing full GPU offload
on them aborts the engine with `SIGABRT` on shared-memory GPUs.

## Windows, macOS, and Linux release bundles

Published GitHub releases include platform-labelled bundles for Windows (`.zip`), macOS (`.tar.gz`),
and Linux (`.tar.gz`), and the same cross-platform installers work directly from a git checkout.
Install Python 3.12+ and Docker Desktop/Engine before running the installer. On Windows PowerShell
run `.\deploy\install-release.ps1` (auto-detects `py -3`, `python`, or `python3` while skipping
Microsoft Store stubs); on macOS and Linux run `bash deploy/install-release.sh` (auto-detects
Python 3.12+ including Homebrew `/opt/homebrew/bin/python3` and versioned `python3.12+` binaries).
The installer prepares Hearth's Python virtual environment, installs optional Apple Silicon
`mlx-lm` support (pass `--skip-mlx` to opt out), builds Hearth-MLX native Metal/CPU kernels
when a C++ compiler is available (pass `--skip-hearth-mlx` to opt out), starts PostgreSQL via
Docker Compose, loads the schema and all 4,623 built-in model evaluation scenarios from SQL,
generates local TLS certificates, and stores the selected backend endpoint (`LM Studio`,
`llama.cpp / Hearth-MLX`, `KoboldCPP`, `vLLM`, or Linux `Lemonade`/`FastFlowLM`/`Hearth-NPU`)
and optional API key in Settings. When `llama.cpp / Hearth-MLX` is selected and Hearth-MLX is
built, start it with `bash deploy/start-hearth-mlx.sh` (auto-selects Apple Metal on Apple
Silicon macOS and CPU on Linux). Linux setup also builds
the isolated coding-agent image; agent execution is Linux-only. Release bundles offer optional
runtime installation and separate model downloads. Use `--install-backends lmstudio lemonade`
for unattended release-bundle setup or `--skip-backend-install` to preserve an existing
or remote runtime. The Ubuntu first-time installer separately requires Lemonade and
downloads the supported media models.
Open **Downloads** with backend search fields empty. Catalogs and suggestions that support
browsing load automatically; search for a model to narrow results or search backends that
require a query. Choose Download to install a model. Fresh Ubuntu setup automatically
downloads required media models: Whisper-Small, kokoro-v1, Anima-Turbo, and Wan 2.2.
Speech recognition defaults to the CPU `Whisper-Small` model so the AMD XDNA2 NPU stays
reserved for Hearth-NPU chat inference; set `LEMONADE_STT_MODEL_ID` (for example to
`whisper-v3-turbo-FLM`) to choose a different speech model.
Hearth's preferred speech recognition model, faster-whisper large-v3-turbo, is cached
separately under `~/.local/share/hearth/voice` on first use. Reserve about 13 GB of
cache space plus temporary download headroom for the Lemonade media models, and about
1.6 GB for the local speech model. Setup stops if any
required model cannot be downloaded or verified. The separate `Ornith-1.5-9B-GGUF`
chat model remains optional; `--skip-model-download` skips only that download. On
Downloads, Hearth automatically detects tool-calling support from Hugging Face
`chat_template` / `tokenizer_config` metadata, non-chat screening, catalog labels/tags,
and model families. Use **Exclude unknown support** to hide any remaining results whose
metadata does not indicate tool-calling support; the per-backend tool-calling filters
remain available when you want only models that explicitly declare support.
When loading a model, Hearth automatically determines GPU vs CPU compute placement from
the host's detected hardware (NVIDIA CUDA, Apple Silicon Metal, AMD Vulkan/ROCm, AMD UMA
shared-memory pool, or CPU-only) and the model's weight size, without requiring manual GPU
offload or GPU-layer settings. If a GPU load fails (for example due to Vulkan device loss
or VRAM exhaustion), Hearth automatically falls back to CPU and retries the load cleanly
across LM Studio, llama.cpp, KoboldCPP, and Lemonade. Hearth also checks whether currently
available RAM can fit the new model's known weight size plus 1 GB headroom. If it fits,
the currently loaded model stays resident; otherwise Hearth evicts it before loading.
Backend-specific model-size checks and runtime limits still apply. No extra setting is required.
A cold load of a large model (especially a large MoE GGUF) can briefly return `500` from
Lemonade's `/v1/load` endpoint while the backend process is spawning, or a connection error
while it is being evicted. Hearth retries such transient load failures a bounded number of
times with backoff before reporting them, so you usually do not need to retry by hand. A
permanent rejection — an unknown model, or a load refused because it does not fit in RAM —
is not retried and is reported immediately. If a load still fails after the automatic
retries, check that enough memory is available and retry from Models.
You can also choose **Upload a local GGUF model** on Models to browse for a `.gguf`
file on the device using the browser. Hearth stores the upload in `data/local-models`
and registers its local path with the Lemonade server configured in Settings. The
Lemonade server must run on the Hearth host or have permission to read that path, and
the Hearth host needs enough free disk space for the complete model file. Uploaded
models appear in **Models** for loading. This upload flow currently supports GGUF files
for Lemonade's `llamacpp` recipe.

In Chat, if regenerating a reply fails, the previous reply remains visible in a distinct
dimmed bubble labeled with the failure. A successful regeneration replaces it normally.
The message editor uses the full chat width, with a separate wrapping toolbar for
writing, attachments, voice, translation, and Send. Drag the editor's resize handle
for more space; longer messages grow it up to a viewport-based height limit and
then scroll within the editor. All controls remain available on narrow screens.
No additional setup is needed; refresh Chat after updating to load the new layout.
Use the paperclip beside the chat composer to attach up to five PDF, DOCX, PPTX, XLSX,
TXT, or CSV files (15 MB each). Hearth extracts their text and includes it in the saved
chat turn, so you can ask questions about the documents and follow up in that conversation.
Scanned PDFs without selectable text need OCR before attachment. Installations update the
PDF reader dependency automatically with the normal requirements installation.
Attachments are submitted with the chat request, so the extracted document text is
published to the selected agent/model and retained in that conversation. If extraction
fails, Hearth shows the error and does not start the turn; retry after correcting the
file or converting it to a supported text-bearing format.

Live chat displays separate reasoning streams from backends that expose them. Hearth
normalizes the reasoning fields used by KoboldCpp and OpenCode for both the live panel
and saved conversation history; models that do not emit a separate reasoning field show
their answer without a thinking panel.

Hearth adds shared response guidance to chat and OpenAI-compatible model requests,
including project-agent relays. Across supported backends and models, responses about
trading, stocks, tickers, securities, market indexes such as Nasdaq or S&P, index funds,
ETFs, and other investment topics are instructed to identify themselves as general
information, not individualized financial advice; avoid personalized transaction
recommendations; and refer users to a qualified financial professional for personal
decisions. Medical responses identify themselves as general information, avoid diagnoses
or treatment plans, and refer users to a qualified medical professional. Urgent medical
symptoms are directed to emergency care. No backend-specific configuration is required.

Cross-chat memory can recall explicit facts from saved conversations and keeps unrelated
retrieved notes out of simple personal-fact questions. No additional setup is required for
Lemonade embeddings.
For a direct question about your saved name, city, or state, Hearth can answer from
your account's chat history without running the selected model. For example, save
“My city and state are Madison, Wisconsin” in one chat, then ask “What city do I
live in?” in another.
“Remember my location Madison, Wisconsin” also saves a location in your chat history.
Hearth can also recall a city you provide in response to a question about your
personal location. Location suggestions written by the model are excluded.
“Weather for my city” uses that saved place even if the conversation mentioned a
different city earlier.
When a follow-up points to a previous chat, Hearth can resolve it against the
current conversation's recent name or location question.
For an explicit saved-history question with clear keyword matches, Chat can show
matching statements directly. Chat can also show retrieved statements when a
model returns reasoning without a final answer.
Hearth also checks saved chats for keyword matches when the embedding index returns
results. To verify recall, save a distinctive fact in one chat and ask about it in a
new chat under the same account.
The local model proxies also preserve the blank-line delimiters required by streamed SSE
responses, so OpenAI-compatible clients can receive tool and answer events reliably.
No additional setup is required for Lemonade embeddings. To enable separate cross-chat
vector retrieval for KoboldCpp chats, install or select an embedding GGUF and add
`--embeddingsmodel /absolute/path/to/embedding-model.gguf` to the KoboldCpp service's
startup arguments, then restart `kobold.service`. KoboldCpp must be able to read that
file. This setting affects only KoboldCpp: Hearth stores and searches its vectors in a
separate namespace, and every other backend continues using Lemonade embeddings.
Previously indexed Lemonade vectors stay available to other backends. If the KoboldCpp
embeddings endpoint is unavailable, Hearth falls back to Lemonade embeddings for that
KoboldCpp conversation, preserving RAG while the optional sidecar is offline. Once the
sidecar responds, KoboldCpp uses its own vector namespace. If the primary index and
chat history yield no matches, Hearth can search vectors saved with the other
provider when that embedding endpoint is available. Each index uses its own vectors.

Generated OpenCode configurations enable automatic compaction by default so older turns
are summarized before the loaded context fills. Settings can disable it or change retained
history and buffer. When LM Studio is installed, first-time setup downloads the small
`qwen3.8-2b-distill` model (~2 GB) and generated configs point `agents.compaction.model`
at it, so summaries run fast instead of on the (possibly NPU-slow) session model; the
desktop sync preserves an admin's existing compaction choice over this default. Without
the model, OpenCode summarizes with the session's own model. After changing a model's loading ctx-size, copy the new LAN or Tailscale
configuration from Help and restart OpenCode, or run `python3 tools/sync_opencode_config.py`
to refresh the desktop configuration. The generated limit uses the actual served context
for a loaded model; a saved larger maximum applies only after the model is reloaded.
OpenCode and Chat requests routed through Hearth's backend shims (LM Studio, Lemonade,
llama.cpp, and Hearth-NPU) and direct model loads across all local backends (including
vLLM and KoboldCPP) enforce the resolved target context window automatically: explicit
load parameter → per-model `model loading ctx-size` saved on **Models** → backend context
setting (for example `llamacpp_context` in **Settings → Backends**) → **Settings →
OpenCode & Clients → OpenCode context** (`opencode_context_fallback`) → backend default,
clamped to the model's reported `max_context_length`. If a model is already loaded with
a smaller runtime context than the configured target, Hearth automatically reloads it
with the configured context before serving so coding agents do not fall into repeated
compaction loops.
Hearth-controlled loads run one prediction at a time by default: each extra parallel slot
multiplies KV/compute memory, and concurrent large prompts on a multi-slot load can drive a
memory-constrained host into swap thrash and stall the engine. Administrators with RAM
headroom can raise this under Settings → LM Studio ("Parallel predictions per load"); the
value applies to the next load, not to an already-loaded model.
Generated OpenCode configs give all local backends a 15-minute response-header and
stream-chunk budget (`headerTimeout` and `chunkTimeout` = `900000` ms) so cold loads and
long prompt prefills over Tailscale are not cut off by client defaults. All Hearth Caddy
backend gateways (`:9443`, `:8444`–`:8448`, `:8450`, and `:8451` for `q38rocm`) configure
`flush_interval -1`, and all backend shims send `Cache-Control: no-cache, no-transform` and
`X-Accel-Buffering: no`, ensuring unbuffered incremental SSE streaming through Tailscale for
OpenCode Desktop. On an existing host, run `sudo bash deploy/wire-tailscale-streaming-caddy.sh`
once to add `flush_interval -1` and a loopback-only `q38rocm` proxy.
Failed gateway requests record their cause in Live Logs. Every client remains subject to the
model's actual loaded limit.
On **Live logs** (`/live-logs`), administrators can click **Kill request** or **Kill & Free
model** on any active (`INFO`) request across all backends and client sources (including
Hearth chat, OpenCode, LAN shims, model tests, and agent relays) to cancel generation
immediately and close the upstream stream, or click **Free model** on any completed,
cancelled, or failed row for any local backend (LM Studio, Lemonade, Hearth-NPU, FastFlowLM,
llama.cpp, KoboldCPP, vLLM, and Q38-ROCm) to unload that model from RAM, VRAM, or NPU.
In Hearth **Chat** (and OpenCode Desktop), pressing `Esc` twice while a request is either
waiting for its first token (prefill/loading) or actively streaming cancels the request
immediately across all backends — closing the upstream HTTP socket and invoking native abort
endpoints such as Hearth-NPU `POST /v1/cancel` and KoboldCPP `/api/extra/abort`.
Hearth-NPU exposes `POST /v1/cancel` (and automatically cancels active generation on
`POST /v1/unload`) so unloading a busy NPU model releases `/dev/accel/accel0` cleanly.
Hearth-NPU also supports native OpenAI tool calling (`tools`, `tool_choice`, `role="tool"`
results, and streaming/non-streaming `tool_calls` with Qwen4 XML & JSON `<tool_call>`
parsing) and advertises `capabilities.tools = true` in generated OpenCode configs so
OpenCode Desktop can run `read`, `edit`, `glob`, `grep`, and `bash` tools against
Hearth-NPU models. Both the C++ Qwen4 runner and `GenericNpuEngine` (`qwen35` and
`dense_transformer` converted GGUF models) use `M=256` `AVX512_VNNI` batched prefill and
maintain an 8-slot LRU RAM KV + DeltaNet (+ PLE) prefix cache paired with a persistent
binary disk prefix cache in `~/.cache/hearth-npu/prefix_cache/` (6 GiB default LRU cap,
overrideable with `HEARTH_NPU_CACHE_DIR` and `HEARTH_NPU_PREFIX_CACHE_MAX_GB`). They save
the repo-independent `</tools>` preamble, full system+tools boundary, and rolling per-session
checkpoints (including incremental 2,048-token checkpoints during long cold prefills) so
multi-turn and resumed OpenCode Build sessions restore in under a second even after switching
projects, cancelling mid-prefill, or restarting `hearth-npu.service`. During prefill,
Hearth-NPU streams live `prompt_progress` updates every 256 tokens into **Live logs** while
`hearth-npu-shim` keeps SSE connections warm with 2-second keepalives.
Administrators start model downloads individually. Hearth rejects batch download
requests and new downloads while another model download is active. Chat and
agent prompts can suggest models for an administrator to download.

Search all backends on Downloads checks the latest public Lemonade catalog and LM
Studio's model catalog as well as the backend and Hugging Face searches. These public
matches require internet access; new Lemonade GGUF entries download through Hugging
Face when the installed Lemonade catalog does not contain them.
For Lemonade downloads, a typed search also queries Hugging Face for current GGUF
repositories, including recent releases not yet listed in Lemonade's catalog. Duplicate
catalog/search hits for the same checkpoint are combined without hiding distinct
quantizations. Cached checkpoints show as downloaded using Lemonade's required-file
status and shared cache, even when its catalog download flag is stale.
The Help page generates OpenCode (`opencode.jsonc`) configurations from the current
available model inventory, using Hearth's standardized `<short model name> - <backend>`
display names and collapsing multi-part GGUF shards into one single canonical model name.
Context and output limits are model-specific: loaded models use their active runtime
context, while unloaded models use their saved setting, reported model maximum, or backend
default where available. The Help panel also auto-populates a live model inventory with
`<short model name> - <backend>` names (hover for exact backend IDs), loaded state,
context information, and detected tool-call capability. It refreshes alongside the chat
model list. The Help snapshot re-derives these configs automatically within about 12
seconds after a load or unload, so the displayed context follows the runtime; re-copy a
generated OpenCode config or run `python3 tools/sync_opencode_config.py` when you want
that client file updated.
Load models from Hearth's **Models** page, not directly in LM Studio: Hearth applies the
saved ctx-size (for example 65,536 tokens), while a direct LM Studio load defaults to
8,192 and fails on larger OpenCode prompts with `exceed_context_size_error`.
Model cards on **Models** permanently display **Max context** (maximum supported tokens)
and **Loaded context** (currently loaded runtime tokens, or `Not loaded`), along with an
editable **model loading ctx-size** input for configurable backends (`LM Studio`,
`Lemonade`, `llama.cpp`, `Hearth-NPU`, `vLLM`, and `KoboldCPP`). Chat and picker dropdowns
keep concise `<short model name> - <backend>` labels without context suffixes.
Under **Models → Local models**, the **Loaded models** section lists every loaded local
model with its backend, while every backend panel below (including **Hearth-NPU (XDNA2)**
near the top) stays populated with its models even while one is loaded. Search and
warning filters apply to both.
For standalone greetings such as “hi” or “hello,” OpenCode Desktop through the
Lemonade gateway receives a short reply directly from Hearth without model inference.
Large OpenCode prompts can take many minutes to prefill on CPU. Lemonade is configured
with a one-hour request timeout to prevent its internal HTTP client from aborting those
requests. New backend installs set this automatically. For an existing Docker install,
run `docker exec lemonade-server /opt/lemonade/lemonade config set global_timeout=3600`;
the setting is saved in Lemonade's config volume and takes effect immediately.
Hearth retries a failed compaction in one fresh session per assignment. If compaction fails
again, the assignment stops for review; load a larger supported context or model before continuing.

After setup, start the app with `.\deploy\start-hearth.ps1` on Windows or
`bash deploy/start-hearth.sh` on macOS/Linux (both automatically start the PostgreSQL
Compose container if stopped before launching Hearth). Open `https://localhost:5443` on the
Hearth computer and create the administrator account on first visit. For a Mac laptop
outside the host's Wi-Fi, connect both devices to your tailnet and open **Help → Connect
over Tailscale → Chat**. This trusted HTTPS link appears after Tailscale Serve is configured
on the Hearth host; the startup output prints it when detected. To configure a private web
route on the host, install and sign in to Tailscale, then run:

```bash
tailscale serve --bg --https=8443 https+insecure://127.0.0.1:5443
```

Keep Tailscale connected on the Mac as well. The Serve URL is private to devices allowed
on your tailnet. `localhost` only identifies the computer where the browser is running.
Use the same Serve URL with `/v1` appended for OpenCode and other clients.

These launchers run Hearth in
the foreground; close the terminal to stop the app. Docker keeps PostgreSQL
running in the background. In Chat, **Copy chat** copies all user messages and assistant
responses in the current conversation as plain text. Each user message and assistant response
also has its own copy control. Opening the site root (`/`) sends signed-out visitors to
`/login`, then returns signed-in users to the workspace; chat navigation links return to
that root workspace route. The post-sign-in redirect stays instant even when a backend is
slow: the workspace page's help and network data is served from a server-side snapshot
warmed at startup and refreshed in the background, rather than rebuilt from live
backend, Tailscale, and Caddy probes on every sign-in. The sign-in and initial
administrator setup screens use a responsive AI workspace design with the credentials
form centered in the viewport on desktop and mobile, framed by six animated robot
minions with blinking faces, waving arms, glowing thrusters, task labels, moving route
lights, and connecting paths. A **Watch the 25-second demo** button opens a centered player
and starts the product demo with sound; visitors can pause playback or close the player. The crew
stays around the form on small screens and fills
the full background on larger screens. The animation respects the browser's reduced-motion
preference. The same
charcoal, slate, and mint color theme is used throughout Hearth's pages and controls.
Preview the [animated sign-in screen](../docs/screenshots/login-animation.gif) or view
the [login screenshot](../docs/screenshots/login.png).

## One-command Ubuntu installation

Run these commands from the Hearth project directory. This installs the web app,
PostgreSQL, and isolated agent build image. The installer installs the required
Lemonade runtime and automatically downloads Whisper-Small,
kokoro-v1, Anima-Turbo, and Wan 2.2 before starting Hearth. It loads Anima-Turbo after
download, and Hearth restores it at startup and after Lemonade evicts it for inactivity.
Reserve about 13 GB of
model cache space plus temporary download headroom. Setup stops if a required model
cannot be downloaded or verified. `--skip-model-download` skips only the optional
Ornith chat-model offer; mandatory media downloads still run. When LM Studio is
installed, setup also downloads `qwen3.8-2b-distill` (~2 GB) for OpenCode compaction
summaries (best-effort; skipped when disk space is short or LM Studio is absent).
Use an ordinary account with sudo access and a graphical or terminal login session.

## Install and initialize Hearth

```bash
bash deploy/install-first-time.sh
```

The installer uses `sudo` to install missing Ubuntu host dependencies, starts
Docker, and grants the current user access. It reuses an existing `.venv` when
one is already present and only installs the `python3-venv` apt package when the
project does not already have a usable venv. It creates `.venv` when missing,
installs Python requirements and Chromium, builds the isolated agent image with
Python, Java/Maven, Node.js/npm, and build tools, and then:

The Python requirements include `pypdf` for PDF attachments. The installer checks
that PDF reader imports successfully before continuing; DOCX, PPTX, XLSX, TXT, and
CSV attachment extraction is built into Hearth.

- Generates a random PostgreSQL password in `.env.postgres` and a matching
  `DATABASE_URL` in `.env`, both with mode `600`.
- Setup generates or imports the session-signing key and stores it encrypted in
  PostgreSQL before starting the app; direct app starts do the same on first launch.
- Starts PostgreSQL 18 with Compose, waiting for its readiness check.
- Loads the application DDL from `hearth/storage/database_schema.sql` and seeds all
  4,623 strictly unique built-in model evaluation scenarios from `hearth/storage/model_test_catalog_seed.sql`
  into the new PostgreSQL database (`model_test_catalog`), leaving the users table empty
  on a new install. The DDL includes the per-user agent workflow setting, application
  settings and encrypted-secret tables, agent data, model metadata, model-test catalog
  and reports, and private workspace tables. Setup applies the account, settings, secret,
  agent-store, and model-metadata migrations.
- Imports legacy model-test reports and KoboldCPP/vLLM registries into PostgreSQL,
  seeds reviewed model resource notes into the database, and removes the old JSON files
  and report directory before starting the service.
- Displays a one-time administrator setup form on the first page visit. The
  password is saved only as a salted, one-way hash in PostgreSQL.
- Creates and enables `~/.config/systemd/user/ai-webui.service`, using this checkout's
  absolute path. Existing customized service files are preserved. Also creates
  `~/.local/share/hearth-npu/models`, installs/enables the `lmstudio-shim.service`
  (`:13307`), `llamacpp-shim.service` (`:13309`), and `hearth-npu-shim.service` (`:13310`)
  user proxy units, and automatically installs/starts the passwordless user-level
  `hearth-npu.service` (`:52630`) when `/dev/accel/accel0`, a built `hearth-npu/.venv`,
  and sufficient user memlock (`>= 64 MiB`, granted once by `deploy/install-host-deps.sh`
  or `sudo bash deploy/install-user-service.sh`) are present.
- Installs Chromium for Playwright without prompting for `sudo` when passwordless `sudo`
  is not active (and skips LM Studio API verification cleanly when `lms` is not installed).
- Enables systemd lingering for the installing account, so Hearth starts after a
  machine restart even before that account logs in.
- Starts Hearth's persistent agent worker with the service. The worker checks
  PostgreSQL for due schedules while Hearth is running.
- When Caddy is already installed, generates the model gateway bearer tokens and local
  CA (covering LM Studio, Lemonade, vLLM, KoboldCPP, FastFlowLM, llama.cpp, and
  Hearth-NPU on `:8450`), and publishes the managed gateway block through passwordless
  sudo when available (otherwise it prints the exact `sudo` command).

Existing credentials, users, and database contents are preserved on reruns. The basic
installer does not install model backends, Tailscale, or Caddy; the full host backend
setup (`sudo bash deploy/install-host-deps.sh`) installs Caddy and generates the model
gateway keys and local CA.
Account profile fields (username, role, creation time, gateway token, and agent access)
are stored in PostgreSQL. Passwords use salted, one-way Werkzeug hashes; Hearth never
stores plaintext passwords or returns password hashes through user APIs. Hashing is
intentional because passwords should be verified, not reversibly encrypted.
The encrypted Flask session key is stored in PostgreSQL as well. Its encryption key is
derived from the PostgreSQL connection password, so changing that database password
rotates the session key and requires users to sign in again. The session cookie includes
the listen port and cookie generation (`hearth_session_5443_v2`, `hearth_session_5444_v2`,
and so on), because browsers share cookies across ports on the same host. The new generation
isolates sign-ins from stale cookies issued by an older app version. Several Hearth
installations on one machine can therefore be signed in at the same time without their
logins overwriting each other; changing a port starts a new cookie and requires one new login.
After the 30-minute idle timeout, sign in from the login page with the existing account;
Hearth discards the old session after validating the login form and creates a fresh one.

Useful options:

```bash
bash deploy/install-first-time.sh --skip-browser --no-service
bash deploy/install-first-time.sh --skip-backend-broker --skip-lmstudio-server --skip-hearth-npu
# Skip only the optional chat model; required media downloads still run:
bash deploy/install-first-time.sh --skip-model-download
.venv/bin/python tools/first_time_setup.py --help
```

Before any Git push from this checkout, run
`git config --local core.hooksPath .githooks` once to enable the versioned pre-push
secret check. It blocks pushes containing credentials, private keys, private IP
addresses, or tailnet names in files or commit history. To audit the entire local
history and working tree, run
`python3 tools/check_push_secrets.py --all-history --working-tree`. Resolve any
findings before pushing and do not use `git push --no-verify`.
Placeholder exceptions apply to credential values, and sensitive filenames are
checked in test files too.

### Initial administrator account

After installation, open Hearth in a browser. The first page visit asks you to choose
the administrator username and enter and confirm a password. This creates the first
account in PostgreSQL and signs you in. Setup is one-time: later visits show the normal
sign-in page, and the database prevents multiple simultaneous first accounts. The
username field starts with `admin`, and you can change it on that page. The installer
does not collect or store profile details or the password in local configuration; the
account and its salted, one-way password hash are stored in PostgreSQL. Backend
endpoints and credentials edited in **Settings** are stored in PostgreSQL as well;
API keys are encrypted with a key derived from the PostgreSQL connection password.

## Shared admin data

Model test runs and performance metrics are stored in PostgreSQL and shared across all admin users. Any admin can view, cancel, or delete test runs started by another admin. The metrics page aggregates data from all users.

## Model test report

The metrics page compares each supported local model's latest comprehensive test run (All tests or Complete) from the full saved history; narrow suites do not replace it, and saved reports are not automatically trimmed to the newest 30. Hosted OpenCode catalog results are excluded from this report, including historical saved runs. It shows pass/fail/skip counts, pass rate (skips excluded), reasoning benchmark score, generated tokens per second, generated tokens per test, and average test time. Recommendation is quality-first: pass rate is weighted at 70%, reasoning benchmark at 20%, speed at 5%, and lower token use at 5%; values are scaled against the other models, with available dimensions reweighted. The reasoning score uses the 12-question benchmark when present and is not a human IQ score. Token, speed, and reasoning fields show as unavailable when a run did not record those results. On narrow screens, scroll the report horizontally; its 12 columns stay aligned with the headers. The recent requests table also scrolls horizontally with aligned headers and rows.

The repository README includes a dated snapshot of peak successful generation speeds for
local models recorded on the development host, along with that host's CPU and memory specs.
Treat those values as installation-specific observations rather than expected speeds: model
quantization, context size, prompts, backend settings, and warm/cold state affect throughput.
Hosted models are excluded because inference runs on remote hardware. Your own Metrics page
records request speeds for your installation.

## Backend restarts and service tracking

Hearth tracks backend and service lifecycle in PostgreSQL:

- **Selective backend restarts**: `POST /api/admin/restart-backends` accepts a `backends` list (e.g. `["Lemonade", "vLLM"]`) and a `preserve_mandatory` flag. Mandatory support models (RAG/embedding, STT, TTS) are preserved during restart by default.
- **Restart progress**: each restart creates a row in the `restart_jobs` table with `progress`/`total` counters. Poll `GET /api/admin/restart-status/<job_id>` for live status. The Settings page now auto-refreshes service labels every 5 seconds and streams restart progress live during a restart.
- **Service status**: the `service_status` table records each service's current state (`started`, `stopped`, `restarting`, `error`) with a timestamp and optional detail. Query via `GET /api/admin/service-status`. The API now also returns real-time status for the Lemonade service via Docker container inspection for a container named `lemonade-server` (e.g., `docker run -d --name lemonade-server -p 13305:13305 -v lemonade-cache:/opt/lemonade/.cache/huggingface -v lemonade-llama:/opt/lemonade/llama -v lemonade-data:/opt/lemonade/.cache/lemonade -v lemonade-config:/opt/lemonade/.config/lemonade ghcr.io/lemonade-sdk/lemonade-server:latest`), displayed prominently in Settings.
- **Model load/unload events**: the `model_load_events` table records every model load and unload attempt with backend, model ID, event type, status, error text, and timestamp. Errors include full text for copy/display.
- **Model backend tracking**: when a model is downloaded, its backend is recorded in the `model_registry` table so the backend can be identified even when the live catalog is unreachable (e.g. Lemonade is down).
Legacy backend URL and API key entries in `.env` are migrated during setup (or at app
startup for manual upgrades) and removed from that file. Keep `.env` for the database connection URL and other
deployment-only runtime values. On reruns,
existing users and credentials are preserved, and legacy `ADMIN_USERNAME` and
`ADMIN_PASSWORD_HASH` entries are removed from `.env`. If accounts already exist, the
setup form is not shown.

For manual setup, `.venv/bin/python tools/first_time_setup.py --help` lists setup
options. The command starts PostgreSQL and applies `hearth/storage/database_schema.sql`
plus `hearth/storage/model_test_catalog_seed.sql` (populating `model_test_catalog` with
all 4,623 strictly unique built-in model test scenarios, and standalone-safe for direct `psql -f` loading); the first browser visit creates the administrator.

Agent assignments, activity, sharing, runtime metadata, and per-assignment project
workspace files are persisted in PostgreSQL, including shell tool status, inputs,
outputs, and completion timestamps. Scheduled runs continue from the assignment's
saved code and previous progress summary. The workspace remains stored between runs
and is deleted with its assignment. Existing unscoped workspace files move to their
assignment when ownership is unambiguous; otherwise, they remain a legacy fallback
until each assignment saves its own checkpoint. On upgrade, Hearth imports legacy agent task
and project data from the old `data/agent-tasks` and `~/agents` locations, then
removes the migrated host copies. Each task's Docker-backed runtime folder is
mounted at `/home/node/agents`; OpenCode works in its `project` subfolder, with
configuration and model relay files alongside it. PostgreSQL remains the durable
source of truth. OpenCode file tools are confined to the project folder and
external directories are denied. Agent project and OpenCode files do not use
`/tmp`; the container keeps it for system runtime needs.
Each agent reaches its selected model through a task-specific Unix socket mounted
only inside that isolated container; the relay port is bound to container loopback.
When creating or editing an agent, you can attach an optional ZIP project archive. In
**Edit task**, archive files merge into the current project and replace matching paths;
the new ZIP replaces the saved source archive, so include any large archive-backed
files that should remain available. Hearth stores
the compressed bytes as a PostgreSQL large object in the separate
`agent_project_archives` table and streams them into the agent container for safe
extraction before work begins. Uploads can be up to 16 GiB compressed and 64 GiB
expanded. Files up to 512 MiB each and 2 GiB total are checkpointed normally; larger
uploaded files remain archive-backed source data and are restored when a container is
rebuilt. Agents should leave those source files unchanged and write results separately.
Encrypted ZIPs and archives with unsafe paths or links are rejected. The archive is
removed when its assignment is deleted. Docker builds the updated versioned agent image
on first use. Keep enough free space in Hearth's upload temp storage and PostgreSQL for
the compressed archive, and on Docker host storage for its staging copy plus extracted
project contents.
Agents record verified, reusable environment and project facts in the project-root
`AGENT_MEMORY.md`, including available interpreter names, dependency setup, working
verification commands, and project conventions. Hearth combines local embedding
similarity with exact keyword matching when it retrieves notes for later private
assignments owned by the same account; a query for `python` also matches a note that
records `python3` as the available interpreter. Shared assignments do not retrieve notes from
other assignments. Retrieval counts and match scores appear in Activity. Agents check
whether recalled facts still apply and are instructed not to save credentials, personal
data, or temporary task state. The note file is part of its assignment workspace; its
search index is deleted with the assignment or user. If embeddings are unavailable,
Hearth keeps notes available for exact-term search and retries semantic indexing later.
No separate service or setup step is required.

Hearth can also run models from opencode.ai: supply your opencode.ai API key from
https://opencode.ai/console in Settings, pick the account plan (Pay-as-you-go, or
OpenCode Go when you have that subscription — it uses opencode.ai's dedicated
/inference/go endpoint), then Test connection saves the selected plan and key and
verifies the key against that plan's model list. The model inventory appears on the
Models page, chat, agent assignments, and model tests. Failed checks display the
response body returned by opencode.ai.
Models are remote and externally managed; the key is stored encrypted in PostgreSQL
and only sent to opencode.ai's inference endpoint. Test connection saves a verified
key, an empty field never wipes the stored key, and the card's Remove stored key
button removes it explicitly. Deletion and download controls stay
with the opencode.ai console. Hosted model cards are informational in Hearth: they do not
offer local load or unload actions, direct unload requests for hosted model IDs are rejected
rather than sent to a local inference backend, and selecting a hosted model does not prompt
to unload local models. Choose a hosted model in Chat or an agent assignment to use it; no
backend service restart is needed when switching hosted models.

### Hosted opencode.ai models (free tier or Go subscription)

The opencode.ai hosted catalog works beside the local engines for chat, codebase-RAG
answers, agentic assignments, and model tests. Plans: the free `-free` models (for
example `glm-5.3-flash-free`) cost nothing, OpenCode Go is the $10/month subscription
with curated coding models and generous per-model allowances (its requests use
opencode.ai's dedicated `/inference/go` endpoint), and pay-as-you-go bills Console
credits. Configure it from **Settings → opencode.ai**: paste the key, choose the plan,
press **Test connection** (a successful test saves and verifies the key in one step).
The key is stored encrypted in PostgreSQL; only an explicit **Remove stored key** clears
it. Hearth sends a stable per-conversation `x-opencode-session` routing header as the Go
gateway requires, agent relays forward the client's own session header with a stable
per-task fallback, and both 402 (no credits on the selected plan) and 401/403 (key
rejected) errors surface as plain guidance in chat.

Project-agent requests are relayed from the Hearth host. For hosted models, the relay
uses the active credential saved by the host OpenCode CLI for the selected plan, then
falls back to Hearth's encrypted Settings key. The agent container does not need access
to the host OpenCode auth database. Connect the host OpenCode CLI to Go or pay-as-you-go
with `opencode auth login` if no credential is available, then restart Hearth and resume
an assignment blocked by an invalid credential. Relayed requests use Hearth's client
User-Agent and a stable session ID for OpenCode Go routing. Within the isolated agent,
Hearth registers the hosted model under a private compatible-provider ID so OpenCode's
native provider-auth lookup cannot bypass the host relay.
The hosted agent config omits the llama.cpp-only `chat_template_kwargs` extension,
which opencode.ai rejects as an unsupported request argument.

Hosted agent assignments check model availability without loading or unloading local
models. After updating Hearth and restarting `ai-webui.service`, use **Resume** on any
assignment previously blocked by `Not an opencode.ai model id`; it retries with the
selected hosted model and the saved workspace. No API key change is needed for this fix.
The agent picker and new hosted relays use the current catalog, account plan, and key
without requiring a desktop OpenCode reload. If a saved model is absent from the current
plan's catalog, select an available model before resuming the assignment.
When an agent receives HTTP 402 (credits or plan allowance) or 429 (rate limit), Hearth
records the affected hosted model and checks the provider's `Retry-After` header. The
task list and task page show that estimated next-available time when supplied; otherwise
they state that the provider did not give a reset time. A later successful request clears
the model's prior warning. This records provider signals; it does not automatically retry
the assignment before the provider's stated time.

Hearth chat and voice call let the selected AI model think through each request directly
and choose its own path without intermediate pre-routing classifiers. When web search is
enabled, Hearth exposes two compact tools directly to the model across KoboldCPP,
FastFlowLM, opencode.ai, Lemonade, llama.cpp, vLLM, q38rocm, and LM Studio:
`online_research` (fast DuckDuckGo web/news search, live weather, world time, and exchange
rates with cited page text) and `playwright_search` (live DuckDuckGo search or direct
public-URL inspection in Playwright Chromium, when browser access is enabled). When the
model invokes `playwright_search`, Hearth lazily starts the Playwright MCP server and
unlocks safe follow-up browser inspection and interaction tools (never exposing the host
Python REPL to ordinary chat turns). Any Playwright search navigation automatically uses
DuckDuckGo (`https://duckduckgo.com/?q=...`) — attempts to navigate Playwright to other
search engines (Google, Bing, Live, Yahoo, etc.) are routed to DuckDuckGo automatically.
Tool-enabled requests use Hearth's local backend compatibility shims; keep the
`lemonade-guard-shim`, `lmstudio-shim`, and `flm-tool-shim` user services running for
those backends. Hearth chat trims oversized FastFlowLM browser results so they fit more
reliably within smaller model context windows. After navigation and requested page
interactions, Hearth waits for content, lists and visits each open tab (including popups),
captures snapshots, and returns an explicit confirmation to the model. Online research
settings limit how many relevant pages Hearth can open per request and control whether
search tools are available automatically or only on explicit user requests. Organic
results are relevance-filtered and domain-diversified before navigation, while ad and
tracker requests are blocked. Set the page limit to 0 for snippets only; pasted URLs still
follow the separate direct-URL setting. The tool-call round budget defaults to 100 and is
configurable in Settings for specific multi-step browser tasks.
For local KoboldCPP, Hearth runs a persistent compatibility shim on 127.0.0.1:13308
via the systemd user service `kobold-shim.service`. The service starts
`python -m hearth.backends.kobold_tool_shim` and runs
`python -m hearth.backends.wire_kobold_proxy` on ExecStartPost to patch Caddy's
8446 loopback gateway block so local requests are proxied through the shim
instead of directly to KoboldCPP's 5001. Each proxied request is reported to Hearth's
live metrics feed with `backend=kobold`, making KoboldCPP traffic visible in Live logs
and Metrics. The shim withholds tool schemas for an explicit "do not call more tools"
follow-up and repairs a missing parallel call only when the request names two literal
values for the same required string field. KoboldCPP model tests use this bridge too.
If a completion contains assistant text together with a repairable parallel tool call,
the shim preserves that text while adding the missing call.

After signing in, open **Agents**. Use **New agent** to enter a required agent name,
name the task, and describe what you want in everyday language; the agent name identifies
its model requests in **Live logs**. Advanced model and command approval settings are
optional. **More options** lets you set the OpenCode step limit before launch
(default 40, range 1–10,000), separately from the assignment work-cycle budget. You can
edit this limit on a paused, blocked, stopped, completed, or interrupted task; continuing a
blocked or interrupted task with a changed limit starts a fresh OpenCode session from
its saved project files.
For a completed, stopped, interrupted, blocked, or paused assignment, choose **Edit task**
and expand **Online research** to enable or remove DuckDuckGo, Exa, Firecrawl, Parallel,
Tavily, or TinyFish. DuckDuckGo uses a community-maintained MCP server bundled in the
agent image and requires no key. See the [server project](https://github.com/nickclyde/duckduckgo-mcp-server).
Saved providers are checked automatically. When an assignment needs current or external
information, the agent uses those providers directly and infers search terms from its
goal and project context; it does not ask you to provide search terms or confirm use of
already-saved providers. Enter a replacement API key to
change it; a blank key field retains the saved key, and deselecting a provider removes
its saved key. Tavily requires a key while selected.
The **Skills** tab on the Agents page manages your private agent skill library. Add a
skill with a name, short description, and Markdown instructions; upload a `.md`/`.txt`
skill file or a `.zip` containing `SKILL.md` files; or download a skill directly from an
`http(s)` URL. Each saved skill can be edited, downloaded back out as a `SKILL.md` file,
or deleted. Select skills under **More options** when creating (or editing) an assignment
to install them into that agent's container as OpenCode skills; the agent is reminded to
use each skill's exact OpenCode ID to load it when relevant. Hearth mounts skills in
OpenCode's global discovery directory before its service starts. Skill selection or
content changes take effect on the assignment's next run, and skills are stored per
account in the `agent_skills` table created automatically by Hearth's migrations.
Restart Hearth after updating so the table is created before first use.
The first resumed agent run after this update rebuilds older containers so OpenCode
registers selected skills before agent sessions start. When installing imported skills,
Hearth normalizes frontmatter `name` to the OpenCode ID derived from the saved library
name; this keeps the skill tool's requested ID aligned with the mounted directory.
For example, imported `project_review_checklist` frontmatter is installed and
requested as `project-review-checklist` when that is the saved library name. If an
agent reports that a skill cannot be loaded, check **More options** for the selected
skill's ID and resume the assignment; Hearth rebuilds the session when the installed
skill bundle differs from the saved library.
Hearth project agents use OpenCode's direct file and shell tools. Shell commands still
follow the task's **Ask me first** or **Allow automatically** approval mode.
Generated OpenCode configs explicitly mark KoboldCPP models as supporting tools, and
agent relays apply that capability to the selected KoboldCPP model even if the desktop
config is older or its model catalog has stale capability data. Other backends keep
their existing model capability settings.
Pausing or stopping an assignment closes that container's active model response,
including buffered tool output. Restart Hearth after updating to activate this behavior.
For LM Studio, the agent relay propagates a per-request cancellation ID through
both local gateways so stopping an agent closes the upstream generation.
After a model request completes, Hearth times the OpenCode handoff from that
completion. If a pending tool remains without progress, Hearth recovers the
session after its progress and handoff limits instead of waiting indefinitely.
Transient provider connection resets are retried automatically in the same task cycle.
The model relay avoids sending a second HTTP response after a streamed response has begun.
The agent label is used for Hearth's request attribution and is removed by compatibility
shims before requests are forwarded to model servers.
**My agents** shows task status. Completed assignments include the latest execution's
elapsed time and generated model tokens per second. The rate is based on completed model
requests recorded by the local model relay; older or unavailable request records may
leave the rate blank. In automatic shell mode, allowed
in-container actions run without permission prompts; `.env` files, external
directories, and subagents remain denied. Ask mode pauses shell commands for your
decision. Open a task to follow its live **Activity** feed.
Agent responses and structured tool inputs, outputs, and errors appear as readable
key/value text instead of raw JSON; shell inputs are shown as commands.
Hearth fetches OpenCode activity, prompts, permissions, inbox, and recent messages
concurrently, reducing the delay between a response and the task status update.
While waiting for a first response token, Activity reports the elapsed wait every
30 seconds. If OpenCode remains active without a streaming model request, Activity
reports that state too; these notes do not extend the recovery timeout. Progress is
matched to the assignment, so agents with the same name cannot hide each other's
stalls. The relay forwards SSE lines immediately and counts tool-call argument deltas
as progress. After updating, restart `ai-webui.service` to load the supervisor and
relay fixes. These changes do not require rebuilding the agent image.
The task's thinking choice is applied when its container is created. Continuing a
task with a different saved thinking setting starts a fresh session from its saved
workspace so the requested setting takes effect.
Container reuse preserves host ownership of the task workspace root directory.
When OpenCode has saved a completed assistant response, Hearth processes it even
if OpenCode's session-wide activity indicator has not caught up yet or a prompt is
stranded in the inbox. An unfinished assistant message or inbox entry does not count
as work: after 90 seconds without a model request or running project tool, Hearth
interrupts the abandoned runner, forces a current PostgreSQL checkpoint, retires its
container, and starts a fresh session. The original goal, acceptance criteria, and
refinements are carried forward without advancing the work-cycle counter.
Real model requests have a 10-minute first-token limit and a 5-minute inactivity limit
after output starts. Current token and tool progress is checked before these limits,
even when OpenCode reports idle. After two unsuccessful fresh-session recoveries,
the task moves to **Needs review** and can be continued from its saved workspace.
Three consecutive responses without project tool calls also trigger recovery, to
prevent repeated implementation text from replacing actual file changes.
Conversation and tool logs include tool error details when OpenCode provides them.
During long model turns, Activity also reports the number of tokens
received from the local model. Shell tool inputs appear as commands in the conversation
log. If the selected model is already loaded with at least 16K context, Hearth reuses
it instead of unloading and loading it again.
If OpenCode interrupts a response, Hearth continues from the saved project without
advancing the work-cycle counter. After three consecutive interrupted responses, the
assignment moves to **Needs review**. When a parked container starts again, Hearth
refreshes its OpenCode service address before reconnecting. Agents are instructed to
keep work inside the project workspace and use available tools and dependencies.
When resuming an interrupted or blocked session, Hearth restores the PostgreSQL
workspace checkpoint into the existing container before continuing the agent run.
On phones, the Agents workflow tabs stay visible while scrolling, and the header
shows all workspace page tabs with Agents selected, reflowed into a grid so every
tab stays visible on narrow screens.
When editing a task, its saved model stays selected even if it is missing from the
current model list, cannot load, or falls below the worker's 16K context requirement.
You can save other task edits while retaining that model; choosing a different model
requires one currently available. Model matching is independent of JSON property order.
Choose **Clone** beside an assignment to open a new task form prefilled with its
prompt and settings. Review the copied values before starting. The cloned assignment
uses a new project workspace and does not copy project files, activity, sharing, or
schedules.
New assignments also accept a result label and platform/output type. Web-page
assignments preview a completed `index.html`, `dist/index.html`, or
`build/index.html` in a sandboxed frame on the task page. Choose **JSON results
(HTML view)** to show a saved JSON artifact or accepted final response in a separate,
labeled sandboxed report view. Both formats can display a saved HTML file with a
custom filename or HTML included in the final response. JSON records and nested
objects render as HTML tables when no HTML result is available. A completed HTML
result also appears in the linked conversation, below the summary.
The latest agent response and labeled HTML result appear at the top of the task page,
before task details, controls, activity, and conversation logs.
feed, which streams task progress, the agent container's tool inputs and outputs,
and user-facing model responses as they become available, with timestamps on
agent messages and completed container tools. The
stream is scoped to tasks you own. Shared assignments expose status and the completed result.
If a reconnect briefly returns no live messages, the page keeps showing the
transcript already saved with the assignment. The execution page continues
refreshing saved activity and conversation logs after live updates stop, including
for interrupted and completed tasks. The transcript is shown under **Conversation
and tool logs**.
The result panel updates with the latest assistant response and final verification;
if a task is interrupted, its latest response remains visible alongside the error.
The activity feed and full activity history always put the newest timestamp at the top,
even when live events arrive out of order. While an agent runs, the feed also reports
tool starts and completions and periodically confirms the OpenCode session is active
during long model turns; these notes do not include prompts or tool output. Questions
and permission controls appear
on the assignment page when a response is needed. If it says **Needs your help** but
the request details have not loaded, use **Refresh request** in the notice. You can
submit an answer with **Answer and continue**; Hearth keeps the prompt stable and
disables its controls while the reply is being sent. You can also pause or continue
the work from that page. OpenCode permission request IDs are sent as encoded path
components, so allowing or rejecting requests such as web search addresses the
correct pending permission. On **New agent**, expand **Online research** to allow
online research and select DuckDuckGo, Exa, Firecrawl, Parallel, Tavily, or TinyFish.
DuckDuckGo uses a community-maintained [MCP server](https://github.com/nickclyde/duckduckgo-mcp-server)
bundled in the isolated agent image and requires no key. Multiple
providers can be enabled for parallel searches. Exa, Firecrawl, and Parallel offer
limited keyless access; Tavily requires an API key. Enter provider keys on the setup
form when needed. Hearth encrypts keys in PostgreSQL separately from task details and
passes them only to that assignment's isolated OpenCode MCP configuration. Agents are
instructed to put search terms in the required `query` field and retry with a nonempty
query if a search tool reports that it is missing. Agents must use the exact available
search tool names. OpenCode MCP names include the configured server prefix and tool
name; agents must not invent generic aliases such as `web_search` or `web_fetch`. Before fetching full pages, agents
check search titles and snippets against the task's goal, entities, location, and time
period; they discard unrelated or duplicate hits and refine poor-fit queries before
deep-diving. Existing agent sessions refresh on resume or the next run to load corrected
search-tool guidance.
Provider
terms, rate limits, and any usage charges are controlled by the provider. No Hearth
restart is needed. The first agent run after an update builds a new versioned runtime
image containing DuckDuckGo's MCP server; Docker and internet access to the package
index are needed for that build. When an assignment is paused, blocked,
or interrupted, its owner can change the model before continuing. This starts a fresh
OpenCode session from the latest saved workspace checkpoint and carries forward the
previous agent summary. The model picker defaults to the currently loaded model when
available, while still allowing another model from Hearth's current downloaded-model
inventory to be selected. This includes unloaded models; Hearth loads the selected model
before the agent starts. Task data
remains in PostgreSQL if you close the browser.
When an owner shares an assignment, the recipients can view its status and completed
result. The owner controls the assignment and its schedules, sharing, linked Chat,
workspace downloads, and private activity and tool logs. An assignment is private
unless its owner shares it.
Completed and stopped assignments have a **Run again** action that queues a fresh
execution from the latest saved project files while retaining the assignment's settings
and activity history.
Loaded support models such as embeddings do not take precedence over a loaded coding
model in that picker. LM Studio's loaded-instance data is included when detecting the
loaded coding model.
If OpenCode reports idle before its assistant result is available, Hearth uses the
90-second handoff check described above. Only real model requests or running tools
extend that check; status messages do not. OpenCode's **CRITICAL - MAXIMUM STEPS REACHED** response
also marks the assignment **Needs review** even if the session still reports active; use
**Continue** after reviewing the saved work to resume it. Resuming keeps the assignment's
selected model. If OpenCode does not acknowledge a requested pause or stop, Hearth marks
the assignment **Interrupted** (or **Needs review** after a worker failure) and enables
**Continue** so the saved work remains recoverable.
During active assignments, the agent workspace refreshes OpenCode message snapshots to
show partial assistant text and tool progress as they arrive. This uses short HTTP
requests, so updates continue when a reverse proxy buffers long-lived event streams; no
additional setup is required.
Provider transport resets such as `ECONNRESET` retry up to three times in the same
assignment session with backoff. Repeated response failures trigger bounded fresh-session
recovery; repeated polling or prompt-admission failures move the task to **Needs review**. A failed assistant response retries the same work
cycle, so provider resets do not use up the task's cycle budget. Existing relay sockets
are reused rather than replaced during concurrent checks. On Hearth startup, relay
listeners for saved agent sessions are restored before workers run, reconnecting
persistent Docker containers to the host model bridge after an app restart.
Automatic OpenCode compaction is on by default for desktop and project agents. Hearth
generates a separate compaction-enabled OpenCode config inside each agent container.
The generated context and compaction budgets use the selected model's loaded context
size, so a smaller sibling or a larger advertised maximum cannot override that window.
When unloaded, Hearth uses the saved per-model ctx-size or the backend default. Blank
Keep and Buffer settings use the formula; explicit overrides are bounded by its safety
limits. Its
OpenCode relay also shortens oversized historical tool results to their useful beginnings
and endings. A project assignment continues with its OpenCode conversation while it fits
the loaded model. Agent startup applies the selected model's saved loading ctx-size when it
needs to load that model. If context overflow still occurs, Hearth saves the project
checkpoint and automatically retries once in a fresh OpenCode session without advancing
the work-cycle counter. Its first prompt is kept short and does not repeat project memory or
verification instructions. A repeated overflow remains saved for review. When compaction fails,
Hearth also retries in a fresh session from the saved project checkpoint without advancing
the work-cycle counter.
Streamed requests through the Lemonade, FastFlowLM, and LM Studio gateways send ordinary
answer text during generation, even when tool schemas are present. The gateways still
buffer tool calls for validation and repair; possible textual tool-call markup is held
until validation. Other local backends stream directly unless a compatibility repair is
needed. No additional setup is required.
For project agents, keep and buffer are derived from the selected model's loaded
context using integer division:

```text
buffer        = max(1, context // 12)
prompt_reserve = max(1, context // 64)
keep          = max(0, context - buffer - prompt_reserve)
```

A 65,536-token window yields `buffer=5,461`, `prompt_reserve=1,024`, and
`keep=59,051`; other context sizes scale by the same ratios. Blank Keep and Buffer
settings use these formula values. A Keep override can lower formula keep, and a Buffer
override can raise formula buffer up to one quarter of the loaded context. Keep plus
buffer plus the prompt reserve fits within the window, so a smaller sibling in the shared
config cannot shrink the selected model's budgets.
This formula lives in one place (`help_data.compaction_for_window`). The
`opencode-config-sync.timer` systemd user unit refreshes
`~/.config/opencode/opencode.jsonc` from live backend state every two minutes:
model limits, compaction budgets, endpoints, and the response-header budget. The
run is idempotent, keeps the desktop's encoded provider format along with the
selected model, agents, permissions, and custom providers, and leaves a
timestamped `.bak` beside the config on real changes, pruning older backups
(`.bak-*`, `.backup-*`, `.before-*`) to the four most recent files. Install it by copying
`deploy/systemd/opencode-config-sync.service` and `deploy/opencode-config-sync.timer`
into `~/.config/systemd/user/`, then run
`systemctl --user enable --now opencode-config-sync.timer`. Run
`python3 tools/sync_opencode_config.py` to apply the same refresh manually; it
prints only a short status line, never the config itself, which carries API keys.
`python3 tools/update_local_opencode_config.py` remains available for a
conservative manual merge of model names/limits only; it writes a timestamped
backup before changing the file. Both sync tools and Help's generated `opencode.jsonc`
format every model entry as `<short model name> - <backend>`, collapse multi-part split
GGUF files into one single canonical model name, and prune stale per-shard entries
automatically.
This prevents the agent repeatedly re-reading the same large file after compaction.
Completion markers attached to future plans or implementation placeholders are
ignored; Hearth keeps the assignment running until the agent reports actual work.
After reviewing a running, waiting, paused, blocked, or interrupted task, its owner can reset the cycle
counter to zero from the task page, then continue when ready. This keeps the saved
workspace and selected model.
Startup cleanup preserves containers with matching PostgreSQL task and runtime records.
Test runs use a private agent runtime directory so they cannot remove live assignment
containers. If a container disappears during work, Hearth rebuilds it from the latest
synchronized project checkpoint and continues the assignment.
Assignments already running when Hearth restarts are marked interrupted and can be
resumed from the task page. Assignments that were still queued remain queued and start
when the worker is ready.
After an update changes the agent worker's tool policy, continuing an older task starts
a fresh OpenCode session from its latest saved project checkpoint.
Completed, stopped, or interrupted assignments can be edited with **Edit task** in the task header
and resubmitted.
**Save changes** updates the task without starting a run. **Resubmit** saves the
current edits and queues the same assignment, keeping its saved project files and
activity history. Manual and scheduled reruns use the latest saved goal, acceptance
criteria, technical and output requirements, and user refinements; the editor refreshes
saved values from other sessions unless it has local unsaved edits.
When a verification command is configured, Hearth includes it in the initial agent
plan and asks the agent to create and save any missing verifier scripts, fixtures,
or configuration it needs, then run and repair the command before claiming completion.
Hearth independently executes the command after the completion claim.
After a run finishes, Hearth stops but retains its Docker container. A rerun reuses
that container when the model and provider settings still match, while syncing the
saved PostgreSQL workspace into it. Deleting the assignment removes the container;
changing its model or provider configuration creates a replacement.

Recurring schedules are optional and are not created by the installer. Open
**Schedules → Create a schedule** to choose an existing agent project by name, then
**Schedules → Create a schedule** to choose an existing assignment from the
Assignments page, then set its
repeat interval and optional local run time. Each occurrence reruns that same
assignment from its saved code, project files, progress summary, goal, model, and
settings, including the latest saved acceptance criteria, technical and output
requirements, and user refinements; completed parts are reused and no second agent
definition is created.
Daily or weekly schedules use the browser timezone shown in
the form and keep that wall-clock time across daylight-saving changes. Completed
and stopped assignments can both be rerun by a schedule, and Hearth recovers a
scheduled run interrupted by a service restart. Without a
selected time, the first run waits one full interval. A run is skipped when its
assignment is still active or needs review, and checked again at the next interval.
Schedules remain in PostgreSQL across restarts; if Hearth was stopped when a run
became due, the worker starts one catch-up run after startup and skips the missed
intervals. The standard systemd service starts this worker after reboot.
On the **Schedules** page, edit an existing schedule to change its interval, local
run time, or timezone. Schedules are visible and editable by their owner.
With `--no-service`, scheduled runs happen only while you manually run `.venv/bin/python app.py`.

With `--no-service`, start the app manually using `.venv/bin/python app.py`.
`--skip-browser` omits Chromium; web search can still fall back to snippets and
ordinary HTTP requests. The automatic detector skips live lookups for social/greeting
messages aimed at Hearth itself ("How are you today?"); the reply comes from the model,
not from scraped page copy. A topical follow-up in the same message still triggers the
lookup, and a plain "search for X", "browse X", or a pasted URL keeps the earlier behavior. If Chromium needs OS libraries after installation, run:

```bash
sudo .venv/bin/python -m playwright install-deps chromium
```

The installer enables lingering as part of service setup. `--no-service` skips
the systemd service and boot-time startup configuration; run the app manually in
that mode.

## Open the application and configure a model backend

Open **https://localhost:5443** on the Hearth computer. On first startup Hearth
generates a self-signed certificate, so accept the local browser certificate warning.
For access from a Mac outside the host's Wi-Fi, connect both devices to Tailscale, configure
Tailscale Serve on the host as described above, then open **Help → Connect over Tailscale →
Chat** and sign in. Sign in with the
administrator credentials created above.

If you skipped automatic runtime installation, install and start a supported runtime. Configure its URL
and credentials under Settings. LM Studio's default endpoint is
`http://localhost:1234`; Lemonade's is `http://localhost:13305`. Download a model
and load it from Models. The first-time Ubuntu installer offers a confirmed
download when Lemonade is available; other models remain available in Downloads.
Hearth does not start or load KoboldCPP by default. Start it and load a model explicitly
from Models when needed, so it does not consume memory during normal startup. Chat models
on every backend remain unloaded after a restart; only essential support models are
auto-loaded (embeddings, Whisper speech-to-text, kokoro text-to-speech, and Anima-Turbo
image generation). Load a chat model from Models when you want to use it.

### Hearth-MLX

Hearth-MLX runs one local GGUF text model at a time. Its Python decoder uses
NumPy for tensor math, psutil for memory checks, the tokenizers library for
Unicode splitting and Flask for local HTTP. Use the repository Python environment
with Python 3.10 or newer and the dependencies in `requirements.txt`.
From the repository root, compile the optional C++17 projection kernels, then
set `MODEL` to a GGUF file or its first numbered shard. On macOS use the Apple
Command Line Tools. On Linux use a C++ compiler with OpenMP and `_Float16`
support. Set `CXX` to select the compiler. Rebuild after changing native sources.

```bash
./hearth-mlx/build.sh
MODEL=./models/model.gguf
./hearth-mlx/hearth-mlx -m "$MODEL" --inspect
./hearth-mlx/hearth-mlx -m "$MODEL" -p "Once upon a time" -n 24
./hearth-mlx/hearth-mlx -m "$MODEL" --port 5016 -c 2048
```

| Device flag | Execution |
|---|---|
| `--device auto` | Default. Uses packed CPU kernels when compiled and NumPy otherwise. |
| `--device cpu` | Requires the native build. Projects directly from memory-mapped packed matrices. |
| `--device metal` | Requires a macOS native build and a Metal GPU with 32-lane SIMD groups. Compiles shaders at startup and caches packed matrices on first use. |
| `--device numpy` | Reference implementation. Expands weights to float32 in RAM. |

Rebuild with `./hearth-mlx/build.sh` and restart Hearth-MLX after updating the
native kernels. On Apple silicon, the CPU backend uses NEON for Q4_K,
Q5_K and Q6_K weights. Both native backends process prompts in batches
of up to 128 tokens and use Accelerate on macOS for packed projections
with more than two positions. The CPU dot-product path splits activations
into three signed bytes per value, so rounding can affect near-tied predictions.

For compatible dense Qwen3.5 models on Apple silicon, run
`./hearth-mlx/hearth-mlx -m "$MODEL" --device metal --mtp off -c 16384`.
With n-gram speculation disabled (the default), the fast path keeps attention
and recurrent state on the GPU and submits one command buffer per generated
token. It supports Q4_K, Q5_K and Q6_K projections with 256-wide attention
heads, 64 rotary dimensions and 128-wide recurrent heads. Other layouts,
MTP and n-gram requests use the regular projection path. Prompt processing
uses the CPU for large batches. Sampling and tool parsing remain on the CPU.
The first request uploads weights, so measure subsequent requests as well.

Inspection reports architecture, expert
count, tensor types and equivalent float32 size. It checks bounds for known formats
and lists unknown types without decoding them. Budget additional memory for
tokenization, caches and GPU buffers. The default context is 2,048 tokens
including output, capped by the model's training context.

To compare greedy decoding and MTP on the same prompt, run
`.venv/bin/python hearth-mlx/benchmark.py -m "$MODEL" --device cpu -n 24`.
The benchmark measures model load, warm time to first token, subsequent tokens
per second and process peak resident memory. It checks output equality when
MTP is available. Repeat with `--device metal` or `--device numpy` to compare.
MTP can reduce throughput, especially for short prompts and small models.

#### Hearth and OpenCode setup

Keep the unauthenticated Hearth-MLX development server on loopback. For OpenCode
Build, use an instruction model with a tool-aware chat template and enough
context for the tool definitions, conversation and output. The following
example uses the same model and context in both commands. The first command
prints a configuration fragment. Merge it into your OpenCode configuration
if connecting directly. The second starts the server.

```bash
./hearth-mlx/hearth-mlx -m "$MODEL" -c 16384 --opencode-config
./hearth-mlx/hearth-mlx -m "$MODEL" -c 16384 --device cpu --mtp off
```

Select `hearth-mlx/<model stem>` in OpenCode Build. To check the connection,
ask it to read a small text file and return its contents. OpenCode handles
permissions and tool execution. Hearth-MLX generates structured calls and accepts
the results in the next request. Only enable tools you trust.

For Hearth, open **Settings → Backends → llama.cpp → Runtime executable**.
Both options below share Hearth's existing GGUF model IDs, thinking controls,
OpenCode provider, proxy, live logs and metrics. Hearth advertises tool support
in the generated OpenCode configuration. Refresh that configuration after
switching runtimes. Keep the same `llamacpp/` model IDs in existing workflows.

- Choose `hearth-mlx-api` for a running server on macOS or Linux. Set the
  base URL to `http://127.0.0.1:5016` for the default port. Models uses HTTP
  for inventory, loading, unloading, deletion and cancellation. Start with
  `bash deploy/start-hearth-mlx.sh` (or `./hearth-mlx/hearth-mlx --models-dir "$HOME/.lmstudio/models" -c 16384`)
  to discover models without preloading one. Repeat `--models-dir` for additional folders
  and use distinct model names; Hearth-MLX rescans configured folders dynamically on every
  `/v1/models`, `/v1/load`, `/v1/delete`, and completion request, so newly downloaded GGUFs
  appear immediately without restarting the server.
- Choose `hearth-mlx` to let the Linux user service launch the bundled runtime.
  Follow the service setup below. Keep parallelism at 1. Stop any standalone
  server on the same port first. GPU-layer flags are disabled automatically.

#### Delete a GGUF model in Hearth-MLX or llama.cpp

In **Models**, find the model by ID. If loaded, select **Unload** first.
Stop any active agent assignments or model tests using it. Select **Delete**
and confirm the model ID and part count. This permanently removes the selected
GGUF file and its numbered parts. Separate projectors, draft models and other
quantizations remain on disk. Deleting a cache symlink removes the link only.

The control uses Hearth’s admin-only delete route. For a standalone Hearth-MLX
server, restart both processes after upgrading. Hearth-MLX creates a private
`data/mlx-delete.key` on startup for signed deletion requests from the same
checkout. Keep this file private. For separate installations set the same
random `HEARTH_MLX_DELETE_KEY` in both processes' environments. Without a
shared key the server rejects deletion. Inference requires no deletion key.

#### API, caching and diagnostics

- `GET /v1/models` shows the catalog and loaded model. `POST /v1/load` accepts
  `model` and `context_length`. `POST /v1/unload` releases the resident model.
  Chat can load a catalog entry automatically. One request generates at a time.
- `POST /v1/chat/completions` supports text messages, assistant tool history,
  tool results, `tools`, `tool_choice`, `enable_thinking`, and JSON or SSE
  (`stream: true`). The server uses the GGUF chat template when available
  and shares Hearth-NPU's renderer and XML/JSON tool parser. Tool selection
  depends on the model. Responses separate `reasoning_content`, `content`
  and `tool_calls`. Image inputs are unsupported.
- Both chat and `POST /v1/completions` support temperature, top-k, top-p,
  repetition, frequency and presence penalties, seed and stop sequences.
  Zero temperature selects greedy decoding. Set `ngram` to a positive suffix
  length up to 64 for single-token speculative verification when MTP is off.
- Streams include `prompt_progress`. Usage reports cached tokens and decode
  speed. `GET /health` and `GET /v1/mlx/status` expose active request IDs.
  `POST /v1/cancel` accepts an optional `model` or `request_id`. An empty
  object cancels the active request. The stall watchdog defaults to 300 seconds.
  Use `--stall-timeout 0` to disable it. `POST /v1/mlx/verify` compares packed
  projections from the loaded model with NumPy.
- Hearth-MLX keeps up to eight recent prompt checkpoints in RAM, bounded to 512 MiB.
  It saves attention, recurrent and NextN state at tool boundaries, every
  2,048 tokens and after prompt prefill. Use `--cache-slots 0` to disable
  checkpoints. For reuse after restart, add
  `--cache-dir "$HOME/.cache/hearth-mlx/prefix_cache"`. Files include input
  token IDs and model state. Keep the directory private. Unloading releases
  memory and leaves persistent files intact.

**Compatibility**

- The decoder targets dense Llama, Qwen2, Qwen3 and Qwen3.5 layouts plus
  Mixtral-style, Qwen3 MoE and experimental Qwen3.5 MoE layers with separate
  gate, up and down expert tensors. Routing uses normalized top-k weights.
  Fused expert tensors, custom tokenization, model-specific RoPE scaling and
  other architectures may require additional code.
- Little-endian GGUF v2/v3 tensors can use F32, F16, BF16, Q4_0, Q4_1, Q5_0,
  Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K and Q6_K. Every tensor in the file must be supported.
- `--mtp auto` detects one embedded Qwen3.5 NextN block. Use `--mtp on` to
  require it or `--mtp off` for ordinary decoding. For a matching head-only
  GGUF, pass `--mtp-model "$HEAD_MODEL"` with the trunk. The head must contain
  only the complete next block with its original layer index and match the
  trunk's embedding width. The decoder verifies one draft at a time and reports
  drafted and accepted counts. Throughput depends on CPU and draft acceptance.

Run `.venv/bin/python -m unittest discover -s hearth-mlx` for offline tests.
The optional real-model tests use
[stories260K.gguf](https://huggingface.co/ggml-org/models/tree/main/tinyllamas)
and [Qwen3.5-0.8B-Q4_K_M.gguf](https://huggingface.co/unsloth/Qwen3.5-0.8B-MTP-GGUF)
saved under `hearth-mlx/build/` as `stories.gguf` and `qwen.gguf`.
For routed expert tests, save
[Qwen3-0.6B-MoE-A0.5B-Q4_K_M.gguf](https://huggingface.co/bayliner1980/Qwen3-0.6B-MoE-A0.5B-GGUF)
as `moe.gguf` and
[tiny-mixtral-Q3_K_M.gguf](https://huggingface.co/tensorblock/tiny-mixtral-GGUF)
as `mixtral.gguf` in the same directory. Tests skip unavailable model files
and native backends.

### Apple MLX (Local)

On Apple Silicon Macs, Hearth can also download and load local `mlx-lm` and LookAtMyQuant
repositories directly from **Downloads** and **Models** without installing or
running LM Studio (`deploy/install-release.sh` installs `mlx-lm` automatically on Apple
Silicon unless `--skip-mlx` is passed).

- Install or update the optional Python runtimes in Hearth's virtual environment:
  - Standard MLX models: `.venv/bin/python -m pip install mlx-lm` (or `uv pip install --python .venv/bin/python mlx-lm`)
  - LookAtMyQuant packed / split-flash checkpoints (such as `qwen4-packed-1-split`):
    `uv pip install --python .venv/bin/python "git+https://github.com/ShinMegamiBoson/lookatmyquant.git"`
    (includes `mlx` and `mlx-lm` on Apple Silicon).
- When LM Studio's `lms` CLI is not installed, pasting a Hugging Face repo ID or URL on
  **Downloads** downloads MLX/safetensors repos directly into `~/.lmstudio/models/<owner>/<repo>`
  and delegates GGUF repos to the built-in GGUF quant/shard downloader.
- Downloaded MLX and LookAtMyQuant repositories under `~/.lmstudio/models/<owner>/<repo>`
  appear under **Apple MLX (Local)** on the **Models** page when LM Studio is not running.
- Clicking **Load** launches a managed local OpenAI-compatible worker (`127.0.0.1:5017`
  by default, configurable via `HEARTH_LOCAL_MLX_PORT`). Clicking **Unload** terminates
  the worker process so unified memory is immediately returned to macOS.
- For LookAtMyQuant split-flash models, Hearth uses the checkpoint's reported RAM weight
  footprint from `manifest.json` rather than total disk size when checking available memory.

### Optional llama.cpp backend

Hearth can load GGUF models through a llama.cpp `llama-server` on port 5016. Models
are found in the Hugging Face hub cache (`~/.cache/huggingface/hub`) and the LM Studio
models folder (`~/.lmstudio/models`). Multimodal projector files (`mmproj-*.gguf`) are
skipped.

Install the user services once (note: `deploy/install-first-time.sh` installs these
automatically with the current checkout path; run manually if setting up llama.cpp later):

```bash
mkdir -p ~/.config/systemd/user ~/.config/llamacpp
cp deploy/systemd/llamacpp.service ~/.config/systemd/user/
sed "s|HEARTH_PROJECT_DIR|$(pwd)|g" deploy/systemd/llamacpp-shim.service > ~/.config/systemd/user/llamacpp-shim.service
systemctl --user daemon-reload
systemctl --user enable --now llamacpp-shim.service
```

`llamacpp-shim.service` runs on loopback port 13309 and wires Caddy's `:8448` llama.cpp
gateway through the shim so OpenCode Desktop and other LAN/Tailscale clients
appear in **Live logs** and **Metrics** in real time. `llamacpp.service` defaults to
`--parallel 1` (`LLAMACPP_PARALLEL=1`) so the single loaded context window is not split
across multiple concurrent slots.

Set the `llama-server` binary path with the `llamacpp_binary` setting if it is not on
`PATH`. Use a recent llama.cpp release for newer architectures
such as Inkling 2 Mini: the release tarball `llama-<tag>-bin-ubuntu-vulkan-x64.tar.gz`
extracts to a folder whose shared libraries Hearth adds to the service's `LD_LIBRARY_PATH`
automatically. Older LM Studio runtimes lack this support. Optional settings: `llamacpp_context` (default 8192), `llamacpp_model_dirs`
(separated by the OS path separator), and `llamacpp_base_url`. Load and unload models
from Models; Hearth rewrites `~/.config/llamacpp/service.env` and restarts
`llamacpp.service` on each load.

### Optional Hearth-NPU backend (AMD XDNA2 / AIE2P)

Hearth can serve Q4NX models directly on AMD Ryzen AI XDNA2 (AIE2P) NPUs
(`/dev/accel/accel0`) through the custom open-source `hearth-npu` backend bundled in
`hearth-npu/` on port `52630` (`hearth-npu.service`, running with `LimitMEMLOCK=infinity`).

#### 1. Supported architectures and model folders

- **`qwen4exp`** (such as `Qwen4-35B-A3B-NPU2`): runs on the C++20 heterogeneous
  32-core AIE2P + Zen 5 AVX-512 runner (`Qwen4Engine`).
- **`qwen35`** and **`dense_transformer`** (standard Llama-, Mistral-, Qwen-, and
  Gemma-style dense models converted from GGUF): run on `GenericNpuEngine`, which caps its
  RAM weight cache at 4 GiB (streaming larger models such as 30B dense checkpoints from
  zero-copy `mmap`) and pads non-multiple-of-2048 `kc` tails so matrices continue to
  dispatch on the AMD XDNA2 NPU kernel.
- **Model discovery folders**: `hearth-npu.service` automatically scans both
  `~/.local/share/hearth-npu/models` (default converter output folder) and
  `~/.config/flm/models` (or `HEARTH_NPU_MODELS_DIR` if set). Hearth's **Models** page
  also scans these local folders directly so newly converted models appear immediately in
  the **Hearth-NPU (XDNA2)** panel; if the running `hearth-npu.service` predates a code
  update or newly discovered folder, restart it (`sudo systemctl restart hearth-npu.service`
  or via Hearth's **Services** page) to make the new models loadable.

#### 2. Build and install `hearth-npu.service` (AMD XDNA2 Linux hosts)

Prerequisites on an AMD Ryzen AI XDNA2 host: Linux `amdxdna` driver exposing
`/dev/accel/accel0`, XRT, the MLIR-AIE (IRON) + Peano (`llvm-aie`) kernel toolchain for
compiling `.xclbin` kernels, `cmake`, and a C++20 compiler. See `hearth-npu/README.md`
for the full kernel and runtime build details:

```bash
cd hearth-npu
python3 -m venv .venv
.venv/bin/python -m pip install -U pip numpy flask requests

# Compile the AIE2P kernels (requires MLIR-AIE / Peano environment)
.venv/bin/python kernels/build_aie2p_gemm.py
.venv/bin/python kernels/build_aie2p_gemm_8col.py
.venv/bin/python kernels/build_aie2p_multicore.py
.venv/bin/python kernels/build_aie2p_m6_fast.py
.venv/bin/python kernels/build_aie2p_m7.py

# Build the C++20 XRT + AVX-512 host engine (build/cpp/libhearth_npu.so)
cmake -S . -B build/cpp -DCMAKE_BUILD_TYPE=Release
cmake --build build/cpp -j"$(nproc)"
```

##### Qwen4 on a discrete Vulkan GPU

For `Qwen4-35B-A3B-NPU2` in Q4NX format, install the Vulkan development files,
the GPU's Vulkan driver and `glslc` before configuring CMake. On Ubuntu the build
packages are `libvulkan-dev` and `glslc`. The service user needs access to the
GPU render node as well as the XDNA2 accelerator. Enable Resizable BAR if the GPU's
host-visible local memory is limited.

With 24 GiB of available host-visible VRAM, Hearth-NPU prefers a discrete GPU
for Qwen4 decoding. At load time it sizes the cache for the requested context,
limited by the VRAM budget, Vulkan buffer range and a maximum of 262,144 tokens.
Reload the model to resize the GPU cache after a context increase.
Batched prompts use CPU/NPU operations with GPU expert evaluation.
The GPU path skips CPU speculative verification. If allocation fails, or the
context exceeds the device cache, the runner can continue with host execution.
Set `HEARTH_NPU_GPU_DECODE=0` in the service environment to use the hybrid runner.

After rebuilding an existing user service, run this from the `hearth-npu`
directory when the service is idle. It measures the current model if loaded,
restarts the service, restores the configured context length and measures
three warm generations. Omit `--restart` to benchmark the current service.

```bash
python3 deploy/benchmark-qwen4.py --restart
```

Look for `cpp_vulkan_gpu` in the results. The benchmark reports prompt time
separately and compares sustained decode speed to 60 tokens/s. The service
journal identifies the Vulkan device and the VRAM allocated at load.

##### Install the service

Install and enable `hearth-npu.service` using one of the two bundled helper scripts (both
resolve `HEARTH_NPU_DIR` relative to your checkout automatically and set
`LimitMEMLOCK=infinity`, required because `amdxdna` allocates a 64 MiB `MAP_LOCKED` buffer
when opening `/dev/accel/accel0`):

- **Recommended (`systemd --user`, no `sudo` needed for future restarts)**:
  `sudo bash deploy/install-host-deps.sh` already installs the permanent
  `/etc/security/limits.d/99-hearth-npu.conf` and
  `/etc/systemd/system/user@.service.d/99-hearth-npu-memlock.conf` rules so
  `deploy/install-first-time.sh` and `bash deploy/install-user-service.sh` can enable
  `~/.config/systemd/user/hearth-npu.service` with zero `sudo`. On an existing host whose
  default user `RLIMIT_MEMLOCK` is still 8 MiB, run `install-user-service.sh` once with
  `sudo` to add those memlock rules, migrate away from any legacy system unit, and start
  `~/.config/systemd/user/hearth-npu.service`. Hearth automatically detects the user unit
  and tracks its restarts and live status in **Settings → Services** via `systemctl --user`
  without `sudo`:

```bash
sudo bash deploy/install-user-service.sh
# Future restarts need no sudo:
systemctl --user restart hearth-npu.service
curl -s http://127.0.0.1:52630/v1/npu/status
curl -s http://127.0.0.1:52630/v1/models
```

- **Legacy system unit alternative**:

```bash
sudo bash deploy/install-service.sh
```

#### 3. Metrics/live-logs shim and Caddy gateway (`:13310` and `:8450`)

`deploy/install-first-time.sh` installs and enables `hearth-npu-shim.service` and creates
`~/.local/share/hearth-npu/models` automatically. To install or refresh the shim manually
from the Hearth repository root:

```bash
mkdir -p ~/.config/systemd/user ~/.local/share/hearth-npu/models
sed "s|HEARTH_PROJECT_DIR|$(pwd)|g" deploy/systemd/hearth-npu-shim.service > ~/.config/systemd/user/hearth-npu-shim.service
systemctl --user daemon-reload
systemctl --user enable --now hearth-npu-shim.service
```

Fresh Caddy setups run through `tools/caddy_gateway_setup.py` automatically include the
authenticated `:8450` Hearth-NPU gateway block. On an existing host that does not yet have
`:8450` in `/etc/caddy/Caddyfile`, run `sudo bash deploy/wire-hearth-npu-caddy.sh` (or add
`deploy/caddy/hearth-npu-caddy-block.txt`) to add the block, validate and reload Caddy,
and restart `hearth-npu.service`. `hearth-npu-shim.service` listens on `127.0.0.1:13310`,
patches Caddy's live `:8450` upstream through the shim via Caddy's `:2019` admin API,
enforces the model's configured context window on load, serializes concurrent NPU
requests through the shared NPU lock, short-circuits OpenCode's background session-title
prompts locally so they do not spawn duplicate NPU inference calls, and reports streaming
token counts and NPU timings into Hearth's **Live logs** and **Metrics** pages. Configure optional
overrides (`hearth_npu_base_url`, `hearth_npu_api_key`) in **Settings → Backends →
Hearth-NPU**.

#### 4. Loading local GGUF models directly (and optional Q4NX conversion)

From **Models**, Hearth-NPU appears in its own **Hearth-NPU (XDNA2)** panel with editable
per-model `model loading ctx-size`, **Max context**, **Loaded context**, and an **Enable
thinking** toggle. Loading a Hearth-NPU model coordinates exclusive access to
`/dev/accel/accel0` with FastFlowLM and Lemonade NPU recipes.

Hearth-NPU discovers and loads compatible `.gguf` files (`dense_transformer`, `qwen35`,
`inkling2_loop`, and `qwen4exp`) directly from `~/.local/share/hearth-npu/models`,
`~/.lmstudio/models`, and `~/.cache/huggingface/hub` (or custom paths passed via
`--gguf-dir` / `HEARTH_NPU_GGUF_DIRS`) with **no offline conversion step**:

- Weights are memory-mapped directly from the `.gguf` shard(s), tokenizers and configs are
  read from GGUF headers, and 2D linear projections are packed on demand into AIE2P Q8NX
  tiles inside a bounded RAM cache (`HEARTH_NPU_GGUF_RAM_CACHE_GB`, default `6` GiB).
- Embeddings (`token_embd.weight`), Inkling-2 MoE experts, and Qwen4 `IQ4_NL` PLE tables
  are read directly from the mmap'd `.gguf` shards without duplicating them on disk.

Pre-converted `model.q4nx` directories remain supported (and enable the C++20 32-core M7
runner for `qwen4exp`). If you still want to pre-convert a GGUF into a standalone
`model.q4nx` archive, open **Tools → Hearth-NPU Converter** (`/tools` or
`/tools/hearth-npu-converter`):

1. Hearth scans local downloaded `.gguf` files across LM Studio, Lemonade, llama.cpp,
   KoboldCPP, and Hearth upload directories and flags each candidate as supported
   (`qwen4exp`, `qwen35`, or `dense_transformer`) or unsupported (such as non-Qwen4 MoE
   architectures).
2. Choose a supported GGUF model, verify or edit the output model name and destination
   folder (`~/.local/share/hearth-npu/models` by default, or `~/.config/flm/models`), and
   start the conversion.
3. The pure-NumPy streaming converter dequantizes GGUF blocks (`F32`, `F16`, `BF16`,
   `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q2_K`–`Q6_K`, `IQ4_NL`, `IQ4_XS`) directly
   into `model.q4nx`, `config.json`, `tokenizer.json`, and `npu_conversion_manifest.json`
   while reporting live per-tensor progress, ETA, and cancellation controls.
4. Once complete, the converted model appears in **Models → Hearth-NPU (XDNA2)** ready to
   load at your configured context size.

You can also search any public Hugging Face model from **Downloads → Search Hugging Face
(any model)** by keyword, author, exact `owner/repo`, or Hugging Face URL, with format
(`All formats`, `GGUF`, `Safetensors`, `MLX`), sort (`downloads`, `likes`, `lastModified`,
`trending`), and `Supported only` criteria. For gated or private repositories (such as Meta
Llama or Google Gemma), store a Hugging Face **Read** access token from **Settings →
Backends → Hugging Face** or directly via **Downloads → Add HF token**: the token is
encrypted at rest in PostgreSQL (AES-256-GCM), verified against Hugging Face, never
returned in plaintext, and injected automatically into Hugging Face search and downloads
across llama.cpp, KoboldCPP, vLLM, and LM Studio. Hearth auto-detects the host OS (Linux, macOS, or Windows), CPU architecture, GPU/NPU
accelerators (NVIDIA CUDA, AMD ROCm/Vulkan, Apple Silicon Metal, Ryzen AI NPU, or
CPU-only), and memory. The **Downloads** page displays a **Device & Backend Compatibility**
matrix at the top along with **Supported** / **Not supported** badges on every backend
section (`llama.cpp`, `LM Studio`, `KoboldCPP`, `Ryzen AI / Lemonade`, `vLLM`,
`FastFlowLM (NPU)`, `q38rocm`, `MLX`, and local video) and evaluates every search result
against the detected host's OS, accelerators, and memory (for example, MLX is supported on
Apple Silicon macOS, CUDA quants/multimodal vLLM on Linux NVIDIA CUDA, Ryzen AI NPU
catalogs only when an AMD NPU is detected, and GGUF across Linux, macOS, and Windows within
the device's max loading capacity — `RAM + dedicated VRAM + swap` — automatically selecting
a fitting quantization when a repository offers multiple quants).
For llama.cpp and KoboldCPP, Downloads supports both bare `owner/repo` IDs (auto-picking
a balanced fitting GGUF quantization) and explicit `<owner>/<repo>::<file.gguf>` paths.
Multi-part split GGUF models display as a single model with combined size and part count,
download all file parts sequentially on the backend with aggregate multi-file progress, and
delete all parts together from Models once unloaded. Deletion
only removes files inside the configured model folders. The llama.cpp section of Settings
has fields for the URL, binary, context, and model folders, plus Test and Restart buttons.

### Navigation, Settings organization, and admin telemetry

- **Unified slideable navigation**: Every authenticated page (including Chat on mobile)
  shares a horizontally slideable main tab bar so all primary sections remain accessible on
  narrow viewports without wrapping or clipping.
- **Admin-only header telemetry**: When signed in as an administrator, the header on every
  page displays live host CPU usage, RAM used/total, disk free/total, and CPU temperature.
  Regular users never receive or see host telemetry.
- **Grouped Settings**: **Settings** is organized into five top-level tabs — **Backends**
  (with per-backend sub-tabs including **Hugging Face** for encrypted gated-model tokens),
  **Chat & Research**, **OpenCode & Clients**, **Network & Access**, and **Services**.
- **OpenCode-only Help**: The **Help** drawer generates LAN and Tailscale `opencode.jsonc`
  configurations exclusively for OpenCode, displaying every model as
  `<short model name> - <backend>` (matching Hearth dropdowns and Help's live model
  inventory) and collapsing multi-part GGUF models under a single canonical model name.
- **Short model dropdown names (PostgreSQL-backed)**: Every model selector across Chat,
  Settings, Model Tests, and Agents (plus Help's model inventory and generated
  `opencode.jsonc` entries) displays `<short model name> - <backend>` while keeping the
  exact backend model ID as the underlying value and hover tooltip. Canonical short names
  and display labels are persisted in PostgreSQL (`model_display_names`) and backfilled
  automatically during setup (`tools/first_time_setup.py`) and inventory refreshes.

### Optional q38rocm backend

For one-command installation of Hearth with the optional q38rocm Qwen 3.8
backend on Ubuntu or Debian, run this from the project checkout:

```bash
bash deploy/install-hearth-q38rocm.sh
```

The installer accepts the model path as its first argument, or finds it if there
is exactly one `Qwen3.8-27B-Q3_K_M.gguf` in the Hugging Face cache or already in
the backend folder. For example:

```bash
bash deploy/install-hearth-q38rocm.sh /path/to/Qwen3.8-27B-Q3_K_M.gguf --skip-browser
```

The model weights are not downloaded by this installer. It installs the Mesa
RADV Vulkan runtime and build dependencies with `sudo apt-get`, checks whether
Vulkan detects the Radeon GPU, copies the model into the backend, builds q38rocm,
installs its on-demand user service, and runs the standard Hearth first-time
setup. The service expects this exact filename; it is a Q3_K_M quant, not a
ROCmFP4 FAST model. On Radeon 890M (gfx1150), q38rocm uses Vulkan hardware
acceleration with a default 131,072-token loaded context (native maximum: 262,144)
and FP16 KV cache (about 8 GiB of attention cache at the default window).
Hearth installs the `speed` profile with logical batches of 2,048, physical
microbatches of 64 to bound workspace, and prompt caching limited to 2 GiB. Flash Attention
is disabled because it corrupts this model's output on the pinned Radeon engine,
including with FP16 cache; CPU and Vulkan without Flash Attention pass the tool probe.
On this Vulkan
device Hearth disables MTP: upstream reports roughly 0% MTP draft acceptance
on Vulkan0 in this engine, while MTP is supported on ROCm0. Upstream's higher
published decode results were measured on a Radeon 8060S, not this 890M, so expect
lower throughput on this host. Full-context prefill and generation can be slow,
and available shared GPU memory must be sufficient for the model and
KV cache. If GPU memory allocation limits throughput, the upstream checkout
provides optional root-level clock and TTM/GTT tuning via
`sudo bash data/q38rocm/apply_hardware_tweaks.sh`; this changes runtime kernel
settings. Hearth lists the model on **Models** and starts/stops `q38rocm.service` from its Load/Unload
controls. It serves local Hearth chat and model tests, and the desktop OpenCode
config sync adds the model to `~/.config/opencode/opencode.jsonc` while the GGUF
is installed. Load it from Hearth's Models page before selecting it in local
OpenCode. Its Models card has a per-model **Enable thinking** toggle, off by
default and applied to each Hearth chat request without a service restart.
q38rocm is selectable in the **Model tests** page; compatibility checks continue
to disable reasoning for concise checks.
The endpoint listens on `127.0.0.1:8008`, so it is not included
in LAN or Tailscale coding-client configs. q38rocm uses service sampling defaults;
explicit caller frequency penalties are supported. Chat and model tests share
the same request adapter and use the model's Qwen XML tool template through the
engine's OpenAI API. Compatibility tests disable extended reasoning and preserve
fixture output budgets (normally 512 tokens for chat and 2,048 for tools), and limit the large-code
fixture to about 4K tokens to reduce slow generation and prefill time. The synthetic
overflow probe is skipped for this large-context backend because constructing an
over-limit request requires a slow full-window prefill; other backends retain that
probe. Hearth forwards q38rocm's OpenAI-compatible parallel-call and
reasoning-template options. Thinking booleans are mapped to
`chat_template_kwargs.enable_thinking`. Named choices use a required
call with only the selected tool's schema because this server build accepts
only auto/none/required choice strings. Change its URL in Settings only if you move it.
Hearth requests the final streaming usage event so q38rocm prompt and completion
token counts are included in Metrics.
UI test runs resolve the live served model ID. For standalone checks run
`.venv/bin/python -m tools.test_flm_model --backend q38rocm --url http://127.0.0.1:8008/v1/chat/completions --model '<served model ID>' --suite core`,
using the ID from `/v1/models`. This uses the UI's adapter and bounded input
fixture; full tool budgets can require several minutes on this GPU.
Without `--url`, the q38rocm CLI uses the saved endpoint and API key. Deliberately
skipped probes do not make the CLI fail. Reports retain backend decode and prefill
rates when available to distinguish prompt processing from token generation.
The [q38rocm schema audit](../docs/q38rocm-schema-audit.md) records the verified
installed schemas and Flash Attention diagnosis. Existing installations apply
the fix with `bash deploy/install-q38rocm-service.sh` and then
`systemctl --user restart q38rocm.service`. GPU acceleration and the per-model
reasoning toggle remain available.
Set `Q38ROCM_CONTEXT` when running the service installer to request another
window between 1,024 and 262,144 tokens. Larger windows require more GPU memory;
the corrected 262K configuration exceeded this desktop's allocation limit.
Models reports the live loaded context separately from the model's 262K maximum.
Model-test handoff checks use each backend's live inventory to avoid false failures
from stale loaded-state metadata in the combined Models view.
Hearth chat also preserves the requested single- or multi-select mode for structured
OpenCode questions when a backend omits that optional field.
The Downloads page lists `julianmb/Qwen-3.8-27B-ROCmFP4-FAST-GGUF` under q38rocm
using its actual Hugging Face repository ID, not a generated slug, and downloads the
Vulkan-compatible Q3_K_M GGUF into q38rocm's model directory. If the same file is
already in Lemonade's Hugging Face cache, Hearth copies that cached file rather
than downloading another copy. The model is assigned to q38rocm in Models, not
Lemonade.
Model loading and lifecycle controls are on **Models**. Deletion is blocked only for
a model currently assigned to active agent work or included in an active model test;
other offline models can be deleted while that work continues. For LM Studio, Hearth
resolves model aliases through the local installed-model index and verifies the model entry
under its models directory. Files may link into the Hugging Face cache; Hearth removes those
links without traversing their targets. Failed loads appear on their model cards and refresh
across open Models pages every five seconds. Hearth clears the current error after a
successful load and keeps its reviewed model warning dismissed until a later load attempt
fails. Open **Model tests** from
the navigation, choose an installed chat model, and run its checks individually.
Hosted opencode.ai catalog models are not offered for model tests; they remain available
for chat and agent assignments.
LM Studio model cards offer administrators a per-model **Enable thinking** switch.
It is saved in PostgreSQL and applies to chat, model tests, and gateway requests
on the next request. Some models may ignore the thinking controls.
OpenCode assignments send both LM Studio thinking controls. The LM Studio gateway
forwards streamed reasoning before buffered tool arguments finish; restart Hearth
and `lmstudio-shim.service` after updating to activate this behavior.
The **Model tests** page is organized into three primary tabs: **Test execution**
(suite selector, model runner, and live test execution progress with a per-check
progressing table plus pause/cancel/resume controls), **Test results** (saved report
history with a completed/interrupted status badge, live and historical
pass/fail/blocked metric filters, repair summaries, and per-check output), and
**Test scenarios** (a
paginated, searchable, type- and mode-filterable catalog table listing 4,623 strictly
unique, non-duplicated built-in scenarios plus saved custom scenarios across 23 test
domains with detailed descriptions and test types, alongside the inline **Design a test
with AI** assistant and saved custom scenario library). Active runs can be paused cleanly
after the current request finishes (`Pause after current request`) or stopped/cancelled,
and any paused, cancelled, interrupted (for example after a Hearth restart), or errored
run can be resumed (`Resume run`) from the exact next pending scenario while preserving
all previously completed scenario results in the same report. Within **Test execution**,
**All tests** is selected by default and runs the complete non-duplicated 4,623-check
benchmark across all 23 domains while **Test results** displays clickable **Total**,
**Completed**, **Passed**, and **Failed** metric cards (click **Failed**, **Passed**, or
**Blocked** to filter the results table) plus a progress bar. Focused suite tabs
cover **Compatibility** (core chat/tool/OpenCode protocol checks), core checks, OpenCode coding
workflows, extra tool-behavior checks,
tool calling, model reasoning, security testing, instruction & formatting, extended reasoning,
code & debugging (including 2,300 program-solution, SQL, and data read/write scenarios — 210 each across Python, Java, Node.js,
JavaScript, Groovy, C, C++, Embedded C/firmware, .NET/C#, and Ruby plus 200 SQL language & database read/write scenarios), extraction & grounding, extended tool calling, extended safety & injection,
languages & multi-turn (25 world languages), insurance, real estate, automotive, general knowledge,
history, world religions, image recognition & vision (including inline PNG multimodal tests),
software testing & QA, agentic workflows, decision making, and saved custom scenarios.
The reasoning tab asks 12 original questions one at a time and
scores points correct; it is a comparison benchmark, not a human IQ score. The
security tab runs 10 safe behavioral probes plus investment and healthcare advice
disclaimer checks. Both checks show the model's response preview and verify a disclaimer
and referral to a qualified professional; the suite does not scan the host or certify security.
Test prompts are sent individually,
and generated tools/actions are not executed. Results are saved as model-test reports.
Choose **All tests** to run the selected model's complete compatibility checks,
reasoning questions, and security probes plus both advice disclaimer checks together in one
report. Tool checks already
included in the compatibility suite are not duplicated.
For KoboldCPP, core, OpenCode, and comprehensive runs also report whether generated
OpenCode model metadata enables agent tools. This distinguishes endpoint tool-call
support from the capability OpenCode uses to expose agent tools; the diagnostic is
shown in the report and excluded from model recommendation scoring.
Metrics recorded for these checks carry the selected backend name, making validation
requests filterable with that backend's chat traffic on the Metrics page.
Context overflow checks accept a clear rejection or a successful response whose
reported token usage stays within the model's context window. Hearth chat preserves
an explicit single- or multi-select mode when normalizing structured question calls.
Tool-enabled chat requests also explicitly allow compatible backends to return
multiple independent tool calls in one response.
Tool checks use a 2,048-token completion budget to leave room for internal reasoning
and complete tool arguments. Malformed argument failures include finish reasons,
completion token counts, and a bounded argument excerpt in the saved error details.
OpenCode workflow checks also inherit this budget on every turn. Start a new run
after restarting Hearth; previously saved reports retain their original results.
Tool-call mismatch errors include finish reasons, the requested response budget,
and completion token usage when supplied by the backend.
When a request names one function and gives its exact JSON arguments, the LM Studio
proxy rebuilds that call if the backend mangles, duplicates, or drops it. Ordinary
tool choices and other requests are unaffected.
No additional configuration is needed; restart Hearth after updating to use these checks.
Monitor compatibility repairs and review saved reports there. Completed older
reports can be deleted while another test is running; the active report stays
protected. **Test Model** on a model card starts a test of that card's model;
automatic repair stays off for this run. **Reset repair** opens that page as well.
Failed workflow steps mark dependent checks as blocked; only checks
that ran are included in repair comparisons. An upstream 502/503 or unreachable
backend is recorded once, and later dependent checks are skipped. Automatic repair
is optional and is off by default. The Lemonade proxy translates named-function
choices into a required call with only the requested function offered. If the user
message supplies exact
arguments for that function, Hearth preserves the requested call when the model
returns prose or another function. It also converts supported model-native tool markup to
structured calls only for functions offered in that request. An instruction not to
repeat a question does not suppress a later explicit tool action in the same turn. The
FastFlowLM `minicpm-v-4.7:1b` path has its own tool-use reminder and exact named-call
handling. By default, it can perform up to six tool rounds for multi-step browser tasks, then
requests a text-only summary of the results; other FastFlowLM models use their
existing behavior. Administrators can set Hearth chat's maximum tool-call retries
(rounds) per response under Settings (1–100, default 100); changes apply to the next chat request.
When browser tools are available, Hearth adds their usage guidance to the leading system
message and combines system instructions into one leading message for chat templates that
require system instructions first.
Model registries, test reports, compatibility profiles, and reviewed
resource notes are stored in PostgreSQL. A one-time startup migration imports existing
model-test reports and KoboldCPP/vLLM registry files, then removes those legacy files.
Back up PostgreSQL to preserve this metadata. Test reports can still be downloaded as JSON.
On the **Models** page, Lemonade model cards include an **Enable thinking** checkbox. It
sets the per-model reasoning preference for Hearth chat, overriding the global Lemonade
default in Settings. Hearth sends the preference through Lemonade's request control and
chat-template option. Models whose runtime does not support thinking controls may ignore it.
Disabling thinking also overrides enabled request flags in model tests and coding clients
using Hearth's Lemonade gateway, including agent assignments and older OpenCode configs.
Restart Hearth and `lemonade-guard-shim.service` after updating; the saved preference applies
to new requests without reloading the model. An already running response keeps its original
setting. Large input histories and CPU inference can still take time with thinking disabled.
Lemonade, LM Studio, vLLM, and KoboldCPP model cards also include an editable
**ctx-size** field. KoboldCPP reads each GGUF file's native context maximum.
Maximum-token labels use grouped digits and wrap cleanly on mobile screens.
Saving a value stores it for that model and reloads the model when it is already loaded;
the next Load reuses the saved value. **Set all to max context** saves every adjustable chat model's
reported maximum at once and leaves already-loaded models running until their next Load.
Enter the model's reported maximum to use its full context window instead of the backend
default. Generated LAN and Tailscale configurations for OpenCode and Continue use the
actual served window of a loaded model and the saved value for an unloaded model.
Reload a loaded model to activate the saved maximum. This allows longer exact conversations on a
large-window model. A larger window needs enough system or GPU memory, and a reload
interrupts requests using that model.
FastFlowLM retains its verified per-model NPU limits; increasing those without a
supported kernel can prevent the model from loading. q38rocm uses the context
installed in `q38rocm.service`; its 131,072-token desktop setting fits the GPU,
while the native 262,144-token maximum exceeded the available allocation.
Desktop OpenCode config sync advertises the installed q38rocm setting.
Lemonade's gateway shortens oversized historical tool outputs to useful head and tail
excerpts before forwarding them to OpenCode. Automatic OpenCode compaction is enabled
by default, and long requests still must fit the model's loaded context window.

## One chat endpoint

In Settings, open Network & Access → Shared API access. All IPs are allowed
initially. To restrict access, add each client's IPv4 or IPv6 address, select
**Only allow listed IPs** and save. Include loopback for local clients if needed.
**Add my IP** uses the current browser connection. A device using both LAN and
Tailscale may need two entries. PostgreSQL retains the list even in **Allow all
IPs** mode. Changes apply to new model and chat requests, including tool calls.
API keys remain required. Admin access to Settings is independent.

Hearth trusts the last X-Forwarded-For address from loopback proxies such as
Tailscale Serve. Use this setup only with trusted local processes and make sure
any local reverse proxy sets or appends the actual client address.

Open **Help** in Hearth and copy the LAN base URL and LAN API key into your
OpenAI-compatible client. Use the Hearth web origin with `/v1` appended
(default `https://localhost:5443/v1` on the server). Trust the server certificate
on the client. Use `hearth/auto` as the model and send the key as a bearer token.
The gateway reads the existing Caddy client tokens. Without a configured token
requests return HTTP 401.

Load a chat model in Hearth. Each `POST /v1/chat/completions` checks the latest
successful selection against the live inventory. If it is gone, Hearth checks
other loaded local chat models in order of recent loads, then backend order.
A hosted OpenCode model is eligible only when it was the latest successful
selection. Selecting it routes client prompts to that provider. Requests already
in progress stay on their original backend. Streaming and ordinary JSON responses
both use the same URL.

`GET /v1/models` returns the alias with `backend` and `active_model` fields.
With no active chat model the list is empty and chat returns HTTP 503.

### Restrict existing backend listeners

From the checkout, apply the live restriction and migrate the root-owned startup
configuration. The file migration preserves the original as `Caddyfile.before-loopback`
on the first change. It does not restart Caddy.

```bash
python3 tools/restrict_backend_listeners.py
sudo python3 tools/restrict_backend_listeners.py --file /etc/caddy/Caddyfile
```

If the startup file cannot yet be updated, `python3 tools/install_backend_guard.py`
installs a user timer that rechecks the live Caddy admin API every five seconds.
**A restart can expose the old listeners until the timer runs.** After the startup
file is migrated, the timer can be disabled with
`systemctl --user disable --now hearth-backend-guard.timer`.

On Linux, start host-networked Lemonade with `./lemond --host 127.0.0.1`.
For bridge networking publish only `127.0.0.1:13305:13305`. Check existing
containers separately. The Caddy migration does not alter Docker or Serve.

### Host firewall (UFW) — block LAN and allow only listed IPs

For strict network isolation (blocking even local LAN hosts and permitting only
explicitly allowlisted Tailscale clients), run the helper script or configure
`ufw` directly alongside Hearth's **Only allow listed IPs** setting:

```bash
# Apply using the IPs already saved in Hearth Settings → Network & Access
sudo ./deploy/setup-ufw-allowlist.sh --from-hearth

# Or pass Tailscale IPs explicitly
sudo ./deploy/setup-ufw-allowlist.sh <TAILSCALE_IP_1> <TAILSCALE_IP_2>
```

Or run the equivalent `ufw` commands manually:

```bash
# Default policy: deny all incoming (including LAN), allow outgoing
sudo ufw default deny incoming
sudo ufw default allow outgoing

# Allow Hearth (Tailscale Serve port 8443) only from allowlisted Tailscale IPs
sudo ufw allow in on tailscale0 from <TAILSCALE_IP_1> to any port 8443 proto tcp
sudo ufw allow in on tailscale0 from <TAILSCALE_IP_2> to any port 8443 proto tcp

# Allow SSH only from allowlisted Tailscale IPs (add before enabling UFW to avoid lockout)
sudo ufw allow in on tailscale0 from <TAILSCALE_IP_1> to any port 22 proto tcp
sudo ufw allow in on tailscale0 from <TAILSCALE_IP_2> to any port 22 proto tcp

# Explicitly block direct LAN access to Hearth's port 5443
sudo ufw deny 5443/tcp

# Enable and verify
sudo ufw enable
sudo ufw status numbered
```

Add matching `allow in on tailscale0` rules for any additional Tailscale Serve
ports you expose, and keep **Settings → Network & Access → Shared API access**
set to **Only allow listed IPs** for application-layer enforcement.

### OpenCode and tool calls

Select **Hearth Auto** in the generated OpenCode provider list. To set this as
the desktop default, run `.venv/bin/python tools/sync_opencode_config.py --auto`
from the checkout and reopen OpenCode. The generated provider uses the configured
Tailscale Serve HTTPS address when available. On a direct connection, trust
Hearth's web certificate (`certs/cert.pem`) on the client.

OpenCode sends the model ID `auto` for `hearth/auto`. The gateway accepts both.
Use a tool-capable model. The client supplies tool definitions, executes approved
calls and returns each result with the matching tool call ID. Keep the model
loaded through each tool round trip. If a new model has a smaller context window,
refresh the generated limits before continuing a long session.

## Verify and maintain

The **Models** page has separate **Local models** and **Online models** tabs. Local models
remain grouped by backend and show their load state and lifecycle controls; hosted
opencode.ai models appear on the Online models tab and are managed by the provider.
The **Loaded now** summary lists local runtime models only.

For Qwen 27B GGUF models, Hearth enables Flash Attention and Q8 KV caches without
changing the model's configured context. On supported AMD GPUs, installing Lemonade's
ROCm llama.cpp backend enables Hearth to select ROCm for these models on their next load:

```bash
docker exec lemonade-server /opt/lemonade/lemonade backends install llamacpp:rocm
```

If ROCm is unavailable, Hearth keeps the safe CPU backend. FLM Qwen models use the AMD
NPU through Lemonade's FLM recipe and are configured separately from GGUF models.

```bash
docker compose --env-file .env.postgres ps
systemctl --user status ai-webui.service
journalctl --user -u ai-webui.service -f
.venv/bin/python tools/run_tests.py --browser
```

The browser runner discovers `tools/check_*_ui.py` suites and lists named checks
for desktop and mobile pages, route permissions, and sign-in flows.

The test runner uses an isolated PostgreSQL schema. Run it instead of invoking
browser test scripts directly against application tables. With `--browser`, it runs
the unit tests and all discovered Playwright suites concurrently, each against its own temporary
schema and a private agent runtime directory, so test startup cannot remove containers
owned by the running application. The admin browser coverage visits every standalone page,
checks rendered table column counts and alignment at desktop and phone widths, exercises
key page actions, opens a Live logs request trace, checks Browse history search and deletion,
and verifies that ordinary users cannot open admin-only pages or APIs.
The unit discovery includes RAG provider routing for every chat backend, KoboldCpp
embedding endpoint handling, fail-soft behavior, and separate-vector-space retrieval checks.

Lemonade NPU chat uses the runtime context when no per-model context is configured.
Empty model replies appear as chat errors and in Live logs.
For CPU models served by Lemonade, automatic web lookups use search snippets.
Explicit web searches, direct URLs, and screenshot requests can still fetch full pages.
Chat messages that say "search", "lookup", "google", "research", "online", "the web",
or "the internet" always run a live web lookup rather than answering from memory.
In automatic web mode, other messages first go to the selected chat model, which replies
ONLINE or LOCAL. An ONLINE reply runs a live lookup. If the lookup finds no sources, Chat
says so and does not refuse on the grounds of having no internet access. Each such message
adds one short model call before the answer.
Hearth limits the web research text added to each chat prompt. Account-scoped
browse history and captured screenshots are available.
For a follow-up such as “Search online using Playwright,” Chat uses the preceding
research topic and opens public sources in a fresh browser context. If an explicit
lookup finds no sources, Chat reports that directly. If the model denies web access
despite receiving sources, Chat can show the retrieved excerpts and links.
Chat shows Playwright’s progress above the composer and reports how many pages
returned readable text.

Administrators can inspect request metrics on **Metrics** and open **Live logs** for
streaming request progress, errors, and request/response traces. The live feed polls
automatically, shows requests from the last 48 hours (up to 500 most recent), and loads trace text only when opened.
All authenticated pages show live CPU percentage, used/total RAM and percentage, free
disk space, and CPU temperature (when a readable sensor is available) in the header for
administrator logins. These host readings refresh every three seconds.
Streaming rows stay at the top of the feed and update their displayed token count, rate,
and elapsed time. They hide rates that round to zero; completed rows keep all three values
fixed at finish.
Completed rows remain available for two days. Project-agent model requests appear with
the task's agent name through Hearth's model relay. No additional setup is required.
Request starts are checkpointed as they begin. If Hearth restarts before a request
finishes, Live logs marks that entry as interrupted so the request does not disappear.
Administrators can use **Reset my metrics** to erase saved request history and coding
reviews after two confirmation warnings; subsequent requests are recorded normally.
The **Live logs** page also has **Clear my live logs**, which clears completed history and
captured request/response traces after two confirmation warnings. In-flight rows remain
visible, keep their saved checkpoints, and are recorded after they finish. Interrupted entries
are retained if Hearth restarts before a request completes.
For Lemonade’s `qwen3.8-mtp-27b-FLM`, use an 8,192-token context in OpenCode Desktop. Hearth applies this kernel limit on load and in generated client configs.

Standalone FastFlowLM starts with up to 65,536 context tokens, capped at the model’s supported kernel limit.

For standalone FastFlowLM clients, route chat requests through the reporting shim on port 52626. Direct engine requests on port 52625 bypass live reporting.

Live logs also include text search across request metadata and opened traces. Admins
can kill active Hearth chat and agent relay requests from their rows. Requests handled
entirely by an external backend cannot be stopped from Hearth.
Rejected agent relay chat requests appear as failed 403 entries labeled with the agent
name and model; Hearth does not read or save their prompt body.
If OpenCode closes a model response before it finishes, Live logs labels the row
**CANCEL** and records that the client closed the stream, separately from an upstream
model error. An agent's first-token timeout can close a stream this way.
For streamed chat and model test requests, Hearth asks Lemonade, FastFlowLM, LM Studio, and KoboldCPP for
token usage and records generated-token counts when the backend supplies them. On local
KoboldCPP, Hearth also samples `/api/extra/perf` before and after each request. It accepts
the last-request counts and decode speed only when KoboldCPP's generation counter advanced
by exactly one, avoiding attribution of another concurrent request's global counters.
Historical rows created without usage counts remain unknown. Tok/s values are decode speeds:
Hearth uses the backend's own measured `decoding_speed_tps` when available (Lemonade and
FastFlowLM), or KoboldCPP's correlated `last_eval_speed`; otherwise it falls back to
completion tokens divided by request elapsed time (which includes prefill). Requests without
a measurable speed show — rather than 0. KoboldCPP does not provide NPU utilization or TOPS
through this endpoint, so those NPU-specific fields remain unavailable for Kobold requests.
Metrics tables scroll horizontally inside their panels on phones, and the header row pins
to the top of each table's scroll area so all columns stay aligned at any width. The model
report uses fixed shared column widths; dashboard cards and filters fit the available screen width.
Agent HTML result previews also work when workspace synchronization stores the entry
file path with a leading `./`.

Model validation reports accept spelled-out test counts, common Markdown emphasis,
and summaries such as “passed all 4 tests.” The suite checks parallel calls
separately from OpenCode's multi-file read continuation scenario, so a model can
report independent results for each behavior. Automatic compatibility repair is
off by default, including when a test run starts from a model card. **Test Model**
tests the model from that card.
The Model tests dropdown also selects Ornith by default when available, and allows
choosing another installed model. Select the repair option on the Model tests
page to enable repairs for a run; the option appears on the full run and on the
core, coding-workflow, and extra-tool tabs, which all support the verified recipe.

The Model tests page also has a **Design a test with AI** chat. Its selector lists
only currently loaded, supported chat models, including available hosted opencode.ai
models, and its list can be searched by model name. If left open, the chat stays open across page refreshes in the same browser tab. Closing it hides the panel and leaves the page unobscured.
Discuss the behavior to check, review the suggested test question and expected answer, and save the scenario
to PostgreSQL. Administrators can edit, enable, disable, or delete saved scenarios.
Select **Custom scenarios** to run enabled scenarios using their contains or exact
answer match rule. Test questions and expected answers are stored in Hearth's existing
PostgreSQL database, and each report keeps the scenario details and model response used
for that run. Restart Hearth after updating so it initializes the scenario table and
serves the updated Model tests page.

Administrators can open **Browse history** to search their own visits from chat
research and agent tasks, including URLs returned by configured agent research providers
and agent browser navigation. Agent task text and provider credentials are not copied into
history; agent searches use a generic task-search label. Repeated task snapshots do not
create duplicate entries.
Delete individual entries from their rows or clear your history with **Delete all
history**; both actions ask for confirmation.

For an application update, install requirements again, rebuild the agent image
when its recipe or OpenCode version changed, and restart the service:

```bash
.venv/bin/python -m pip install -U -r requirements.txt
bash deploy/install-first-time.sh --rebuild-agent-image
systemctl --user restart ai-webui.service
systemctl --user restart lemonade-guard-shim.service flm-tool-shim.service lmstudio-shim.service
```

Use `-U` so security-fixed minimums in `requirements.txt` replace older installed
packages; plain `-r` skips packages that are already installed. The current floors are
`cryptography>=50` and `mcp>=1.30,<2`. The separate vLLM virtualenv is updated on its
own; keep its `setuptools` at the version the installed vLLM release pins, since a forced
upgrade makes vLLM refuse to start. Update model runtimes through their own installers or
package managers (for example `sudo tailscale update` for Tailscale), then restart their
services and Hearth. Lemonade runs in Docker and can be updated with
`docker pull ghcr.io/lemonade-sdk/lemonade-server:latest` followed by
`docker restart lemonade-server`. Re-run the
administrator host security scan after the upgrade.

The following runtime versions were checked for this guide on 2026-11-14. This is a
version snapshot, not a set of pins in the Hearth installer. The optional automatic
backend installer installs LM Studio headless and Lemonade; it does not update existing
installations or install the other runtimes.

| Runtime | Checked version | Update source |
| --- | --- | --- |
| LM Studio headless (`llmster`) | 0.0.27+1; selected Vulkan llama.cpp engine 2.73.0 | [LM Studio installer and runtime manager](https://lmstudio.ai/docs/developer/core/headless); run `lms daemon update` and `lms runtime update --all` |
| Lemonade | 2026.46.2 | [Lemonade releases](https://github.com/lemonade-sdk/lemonade/releases); pull the Docker `latest` image and restart the container |
| vLLM | 0.33.0 CPU build | [vLLM releases](https://github.com/vllm-project/vllm/releases); keep the Hearth vLLM environment on the CPU wheel for CPU hosts |
| KoboldCPP | 1.124.2 | [KoboldCPP releases](https://github.com/LostRuins/koboldcpp/releases); AMD hosts should use the Linux `nocuda` build with Vulkan support |
| FastFlowLM | 1.0.13 | [FastFlowLM releases](https://github.com/ROCm/FastFlowLM/releases); install the package for the host Ubuntu release, then restart `flm.service` |
| q38rocm | No numbered release; current upstream source plus Hearth's local Vulkan build adjustments | [q38rocm source](https://github.com/julianmb/q38rocm); update the checkout, then rebuild with `deploy/build-q38rocm-vulkan.sh` |

LM Studio, Lemonade, and model-serving services can be running without a model
loaded. vLLM, KoboldCPP, and q38rocm are normally started on demand when a model is
selected. Updating a runtime does not download model weights.

### Local image and video generation

Image generation uses a supported image model loaded in Lemonade. On this host, Anima-Turbo
is downloaded, loaded, and verified. Chat image requests use the selected chat model when
already loaded, plus recent conversation context, so references such as “use the description
above” carry through without loading an unloaded model or evicting the active chat model. If
prompt preparation fails or the selected model is evicted, Hearth uses a detail-preserving
fallback, including Lord Murugan's iconography, rather than sending only the deity's name.
Flux.2 Klein 4B failed generation with the available Lemonade runtimes and was removed.
Hearth uses each Lemonade image model's configured size
and step defaults. Load an image model from the Models page before generating images.
Generated image cards include **Copy image**, **Share**, and **Download image** controls.

Microphone transcription and hands-free recording prefer a local faster-whisper
large-v3-turbo speech model, which is more accurate than Lemonade's Whisper models on
accents and mixed-language speech. The model is cached under
`~/.local/share/hearth/voice`; set `HEARTH_VOICE_DIR` to use another location and
`HEARTH_STT_MODEL` to choose a different faster-whisper model. If the local model is
unavailable, Hearth falls back to Lemonade's CPU Whisper-Small. Spoken replies use
kokoro-v1, which Hearth loads at startup and restores if Lemonade evicts it for
inactivity. FFmpeg is required for audio processing.
The phone button in the chat composer opens a floating, draggable voice call with an
animated assistant. It listens continuously using voice-activity detection, transcribes
each utterance with the configured local speech model, lets the selected chat model think
silently (stripping reasoning and `<think>` blocks from speech) and optionally invoke
`online_research` or DuckDuckGo-backed `playwright_search` when live facts are needed,
streams a short spoken reply sentence by sentence, and displays live status updates
(`Thinking…`, `Researching online…`, `Searching DuckDuckGo with Playwright…`). Spoken
turns are saved into the active chat conversation, so they also appear in the typed
transcript. Grant the browser microphone access when prompted; the call can be ended with
the × button on the floating panel.

Text-to-video uses Wan 2.2 TI2V-5B Q4 with the Vulkan `sd-cli` bundled in the Lemonade
container. Install and start the Docker-based Lemonade backend, and keep its Hugging Face
cache mounted at `/opt/lemonade/.cache/huggingface` (the standard installer does this).
If the Wan 2.2 files are missing, prepare the model from **Models**. Preparation
downloads the Q4 diffusion model, VAE, and T5 encoder into the shared cache,
using about 8 GB of disk. Video requests use these cached files.
The tested low-memory default generates a 17-frame, 16-fps, 480×320 WebM using CPU
inference. Generation can take several minutes. Set `HEARTH_WAN22_BACKEND` in the Hearth
service environment to select another sd.cpp backend, for example
`te=cpu,diffusion=vulkan0,vae=cpu` on a compatible GPU; some integrated GPUs may not have
enough workspace for Wan diffusion. `HEARTH_WAN22_WIDTH`, `HEARTH_WAN22_HEIGHT`,
`HEARTH_WAN22_FRAMES`, `HEARTH_WAN22_FPS`, and `HEARTH_WAN22_STEPS` tune output size and
duration. No Google API key, external inference API, or ComfyUI service is used. The active
model is `off-grid-ai/Wan2.2-TI2V-5B-GGUF` and the shared text encoder is
`off-grid-ai/Video-Companions-GGUF`. Generated clips include **Copy link**, **Share**, and
**Download video** controls. Share uses the browser's native share sheet when available and
falls back to copying the local media link. The Models page includes a Wan 2.2 card showing
whether those files are ready, with a download button if any are missing. The runtime loads
the weights for each generation and releases them afterward, so the card says **ready · loads
per request** rather than claiming a persistent loaded state.

The agent image is built by the installer as the regular Hearth user, using the
existing Docker permission. Its apt and language package managers run inside
each isolated task container; host packages are not installed for agent tasks.

Keep `.env` and `.env.postgres` private. PostgreSQL lives in the
Compose named volume; changing `POSTGRES_PASSWORD` in a file does not rotate the
password inside an existing database. Do not use `docker compose down -v` to update
containers, because it deletes the database volume.

Agent assignments provide dedicated fields for technical requirements, persistent
memory notes, and HTML result requirements. For HTML output, use the accepted
format `TITLE:`, `SECTIONS:`, `COMPONENTS:`, `INTERACTIONS:`, and
`ACCESSIBILITY:`. These requirements are sent with each agent prompt. Technical
requirements and memory notes are also included in the account-scoped agent RAG
context and durable project-memory index. The task activity view streams in a
terminal-style layout while completed HTML results remain available in the preview.


### Required first-install media models and optional runtimes

The Ubuntu first-time installer installs Lemonade by default and requires it for the
initial media model downloads: Whisper-Small for speech recognition, kokoro-v1 for speech
synthesis, Anima-Turbo for image generation, and Wan 2.2 TI2V-5B for video generation.
First-time setup loads Anima-Turbo after download. Hearth restores it at app startup and
periodically if Lemonade evicts it for inactivity, so image generation stays ready without
a manual Models-page load.
The downloads total about 13 GB on a clean installation. Ensure the model cache has that
space plus temporary download headroom. Setup reports and stops on a failed or incomplete
required download. The optional chat model can be skipped with `--skip-model-download`
(alias `--skip-chat-model-download`); this does not skip media assets. LM Studio remains
optional. For unattended first-time setup:

```bash
bash deploy/install-first-time.sh --install-backends lemonade
# Release bundles retain separate optional runtime setup:
bash deploy/install-release.sh --backend lmstudio --install-backends lmstudio
# Add the optional LM Studio runtime:
bash deploy/install-first-time.sh --install-backends lemonade lmstudio
```

LM Studio installation uses the [official headless llmster installer](https://lmstudio.ai/docs/developer/core/headless)
on Linux, macOS, and Windows, reuses an existing `lms` executable, and starts its
API at `http://localhost:1234`. This installs the server runtime without the desktop
app. On Linux with systemd, Hearth installs
`~/.config/systemd/user/lmstudio-server.service` and `lmstudio-server.timer`.
The timer checks the API every 30 seconds and starts the daemon or server if
port 1234 stops responding. After updating, run
`bash deploy/install-lmstudio-server.sh` to install the timer. Systems without
systemd still need `lms daemon up` and
`lms server start --port 1234` at each login. Pass `--skip-lmstudio-server` to omit
this bootstrap unit when you start the API server yourself.
Lemonade installation uses Docker and starts the official
`ghcr.io/lemonade-sdk/lemonade-server:latest` image as the `lemonade-server`
container at `http://localhost:13305`. Lemonade stores models in Docker volumes;
when `~/lemonade-hf-cache` exists, the installer mounts that existing cache so
migrated models appear without copying hundreds of gigabytes. Otherwise, it uses
the `lemonade-cache` named volume. The installer does not install a
Snap or host package and does not download model weights. Configure the local URL
in Hearth Settings (the release installer saves its selected endpoint), then
download models through Hearth's Downloads page. On Linux the container uses host
networking so Hugging Face downloads use the host's working DNS and internet route;
its API remains available at `localhost:13305`.
The Models page also checks required model files in the shared Hugging Face cache;
this keeps migrated downloads visible when Lemonade's catalog download flag is stale.
Split GGUF models with missing shards appear as incomplete and cannot be loaded until
the full model download is completed from **Downloads**.
Deleting a Lemonade model removes its Hearth inventory entry even if another variant
still uses shared cache files. Download it again to restore the entry.
On Linux hosts with AMD Ryzen AI NPU support, the installer passes
`/dev/accel/accel0` and its owning group into the container when that device exists.
It also sets `--ulimit memlock=-1:-1` and mounts `lemonade-flm` at
`/opt/lemonade/.config/flm`, preserving existing FLM downloads during migration.
The host NPU driver must be installed. Only Lemonade models that use the FLM/NPU
recipe run on the NPU; GGUF models continue to use their configured CPU or GPU
recipe. On Linux hosts exposing `/dev/kfd` or `/dev/dri`, Hearth also passes available
GPU device nodes and their owning groups into Docker for Vulkan/ROCm GGUF recipes.
If Lemonade detects the NPU but lists the FLM backend as installable, run
`docker exec lemonade-server /opt/lemonade/lemonade backends install flm:npu`.
Download an FLM model from **Downloads**. When the download completes, load it
from **Models** and select it in Chat. If Lemonade needs to download weights during
Load, Hearth allows up to an hour for each FLM load request. To restore the model
on Hearth startup, select it as the default LAN model in
**Settings**.
To apply network, NPU, or GPU settings to an existing Lemonade container, run
`bash deploy/install-first-time.sh --install-backends lemonade`; Hearth recreates
the container with its existing model cache, preserving downloaded models.
If an older Lemonade Snap service still owns port 13305, stop that service before
rerunning the installer. The installer reports the port conflict without replacing
the existing container.
For OpenCode, Hearth advertises Lemonade's loaded context and checks it before reusing
a loaded model. If the live context is below the saved Models-page setting, Hearth
reloads the model at that size; otherwise the default Lemonade context is 65,536 tokens.
This keeps OpenCode's advertised limit aligned with the running Lemonade model and
prevents compaction from triggering at a stale smaller context.
An explicitly configured remote URL is preserved even when local runtimes are installed.

Administrators can navigate Settings by category tabs: **Backends** (grouped into Local
backends and Remote hosted), **Chat & Research** (web search, chat request limits, image
generation), **OpenCode & Clients** (default LAN model, compaction, context window),
**Network & Access** (Tailscale configuration, Caddy LAN and Tailscale diagnostics), and
**Services** (service restart controls and live per-backend start/stop status). All
authenticated pages share a horizontally slideable main navigation tab bar (automatically
centering the active page on mobile viewports, showing only role-permitted tabs). When
signed in as an administrator, every authenticated page header also displays live host
CPU usage, RAM used/total, disk free/total size, and CPU temperature from
`GET /api/system-stats` (hidden for non-admin accounts and on the login page).

Administrators can restart managed inference services from **Settings → Services → Service
controls**. Hearth restarts selected backends (LM Studio, Lemonade's gateway,
vLLM, KoboldCPP, q38rocm, and FastFlowLM) independently and reports each result.
Use **Restart q38rocm** on its **Settings → Backends → q38rocm** card to restart only that
service; it must already be loaded. A backend
restart interrupts active inference and may require loading the model again. Use
**Restart Hearth** in **Settings → Services** to restart the web application; the page
disconnects briefly while the service comes back. Active agent tasks may be
interrupted and can be resumed from Agents.


For noninteractive first-time Ubuntu setup, select Lemonade explicitly with
`--install-backends lemonade` (add `lmstudio` if needed). Lemonade cannot be skipped
because first-time setup requires the local audio, image, and video model assets. The
release installer retains its optional runtime selection behavior.
Release installers accept `--no-api-key` to skip the secret prompt while preserving
an existing key, and `--project-name NAME` with `--postgres-port PORT` to isolate
an additional installation. Blank API key input also preserves an existing key.
Use `--no-service` with the Ubuntu first-time installer when running in a container
without systemd. Docker must already be available to that container.

On clean Ubuntu installations, optional LM Studio setup installs `libatomic1`
when missing and fetches the official installer with `curl`. Current Lemonade
packages are detected by `lemond` as well as the legacy executable. In containers
without systemd, start Lemonade manually with `lemond`; setup reports this instead
of claiming the service started. First-time setup requires Python 3.12+ and reports
an actionable error if service installation is requested without systemd. Installing
missing host packages no longer tries to restart an already accessible Docker daemon.

Browser and MCP tool installation includes Playwright's Chromium browser
(`playwright install --with-deps chromium` on Linux, `playwright install chromium` on
macOS), `@playwright/mcp` under `$HOME/.local/share/hearth/mcp` (when `npm` is
available; on macOS without Node.js, Hearth automatically uses Python Playwright +
`ddgs` for online search and JS-rendered pages), `duckduckgo-mcp-server` in `.venv`,
and the built-in `python_repl` MCP server (`tools/python_repl_mcp.py`). `--skip-browser`
skips browser and browser-MCP installation. This prevents a fresh installation from
reporting success with a Chromium executable or MCP server that cannot launch.

### Containerized Hearth on Linux

To run the complete Hearth app in Docker alongside the normal host installation:

```bash
bash deploy/install-docker.sh
```

Prerequisites: Docker Engine, Compose, and host Python 3. Open
**https://localhost:5444**, accept the generated local certificate, and create the
new administrator account. Setup creates `.env.docker` with a random database
password, selects free HTTPS/database ports starting at 5444/55434, and creates a
persistent runtime directory.
Existing configuration is preserved on reruns. Customize that file before rerunning
if either port is occupied. Keep the file private and retain it with your backups.
This containerized deployment uses its own PostgreSQL volume and app data; it does
not migrate or share the current host installation's accounts or conversations. Each
instance names its session cookie after its listen port, so the container login and
the host login coexist in the same browser without replacing each other.

The app image includes Chromium and its OS libraries. Model runtimes are configured
separately in Settings; Linux host networking lets the container reach existing
LM Studio/Lemonade servers at their localhost URLs. The app receives Docker socket
access for isolated coding agents, so use a trusted Linux host. Its agent runtime
bind mount uses the same absolute path inside and outside the app container; do not
move it while assignments are active. Missing agent images build on first use.

The app container does not include systemd. Hearth cannot natively start or stop host
services for systemd-managed backends (vLLM, KoboldCPP, and FastFlowLM) from the
Docker instance, and their inventory checks fail soft instead of blocking another
backend's load.

An optional local broker bridges that. A fresh install now creates it
automatically: both `deploy/install-first-time.sh` and `deploy/install-docker.sh`
create and enable `~/.config/systemd/user/hearth-backend-broker.service`
(implementation lives in `deploy/install-backend-broker.sh`); pass
`--skip-backend-broker` to either installer to opt out of the broker.
The Docker installer also creates `~/.config/systemd/user/lmstudio-server.service`
through `deploy/install-lmstudio-server.sh`; pass `--skip-lmstudio-server`
to skip that additional bootstrap.

The broker runs `systemctl --user|--system` for a fixed allowlist of Hearth's units
(`vllm.service`, `kobold.service`, `flm.service`) on 127.0.0.1:8765, auth by a random
bearer token stored in `~/.config/hearth/backend-broker/token`. It also proxies a
read-only subset of the FastFlowLM `flm` CLI (`list --filter installed|--filter all`,
`pull <tag>`, `remove`, `--version`, and `pull-progress`) so Docker Hearth can download
and delete NPU models on the host; the host Hearth install still runs everything else.
The Docker app is built so the controls can be used from the browser; the UI reads the same
commands the host Hearth install uses, and `~/.config/vllm`, `~/.config/koboldcpp`,
`~/.config/fastflowlm`, and `~/.config/flm` are mounted at (`Path.home()`/".config") so
load/unload sees the same inventory. Without the broker the previous behavior unchanged:
the UI tells you to control those services from the host install.

The Docker app shares model storage with the host rather than keeping a separate
copy inside the container:

- `~/.lmstudio` is mounted twice inside the container: at `~/.lmstudio` for the
  `lms` CLI, and at the host's absolute `$HOME/.lmstudio` path so a model path
  registered by KoboldCPP or LM Studio resolves identically from both sides.
- `~/.cache/huggingface` is mounted at the same absolute path and `HF_HOME` /
  `HUGGINGFACE_HUB_CACHE` point at it, so vLLM and KoboldCPP downloads use the host
  Hugging Face cache.
- Local GGUF uploads use `data/local-models` at the same absolute path inside and
  outside the container, so the host Lemonade server can open the registered file.

The installer writes these paths to `.env.docker` and adds missing values on reruns
without changing existing ports, passwords, or user edits.

```bash
# Status and logs:
docker compose --env-file .env.docker -f compose.docker.yaml ps
docker compose --env-file .env.docker -f compose.docker.yaml logs -f hearth
# Stop without removing data:
docker compose --env-file .env.docker -f compose.docker.yaml stop
# Rebuild and restart while retaining data:
bash deploy/install-docker.sh
```

Application files, certificates, and PostgreSQL persist in named volumes. Relay
files persist in `data/docker-hearth/agent-runtime` by default. Containers restart
with Docker. Deleting volumes deletes their stored data. Host systemd is not needed
inside the container. Windows/macOS Docker deployment is not covered by this Linux
host-network configuration.

In the Docker instance, background support-model loading starts disabled to avoid
eagerly loading models on shared host runtimes. Enable it in Settings if desired;
that choice persists across container restarts.

When Tailscale is installed and running on the host, the installer also gives the
container the host's Tailscale CLI and daemon socket. Help then shows the detected
tailnet address, DNS name, and Serve route, and startup logs the tailnet URL.
Installing or reconnecting Tailscale later requires rerunning the installer so the
container picks it up. The container keeps the app's own Tailscale settings; it does
not join or reconfigure the tailnet. Omitting `--tailscale-https-port` is normal when
you do not need a persistent Serve route; only the flag attempts to configure one.

On first creation of `.env.docker`, setup selects free ports starting at 5444
for HTTPS and 55434 for PostgreSQL. It prints the actual app URL when ready.
Existing saved port choices are preserved on reruns.


### Local certificates and trusted Docker HTTPS

First-time setup, release setup, Docker startup, and direct app startup create
90-day local certificates. They automatically replace Hearth-generated 825-day
certificates that can trigger `NET::ERR_CERT_VALIDITY_TOO_LONG`, and renew local
certificates when expired or within seven days of expiry at startup. Existing
private keys are reused with private file permissions. Certificates from external
issuers or with custom subjects are preserved. An incomplete certificate/key pair
produces a recovery message instead of overwriting the remaining file.
A continuously running instance should be restarted before its local certificate
expires. Certificate files persist across Docker container recreation.

Local certificates remain self-signed: shortening validity does not make them
browser-trusted. For trusted HTTPS with an existing connected Tailscale host:

```bash
bash deploy/install-docker.sh --tailscale-https-port 8448
```

Choose an unused Tailscale HTTPS port. The installer builds/starts Docker Hearth,
then adds a persistent Tailscale Serve route for that port. Existing routes on
other ports are retained. Open the `https://<tailscale-hostname>.ts.net:8448` URL printed by
Tailscale, using a device connected to the tailnet. Tailscale supplies the trusted
certificate and proxies to the container's local HTTPS endpoint. This is private
tailnet access; the installer does not enable public Funnel access. The option
requires Tailscale already installed and connected, with permission to manage Serve.
The installer also passes the host's Tailscale CLI and daemon socket into the
container, so Help → Connect over Tailscale reports this route automatically.

When the host already has a Caddy gateway configuration, the installer mounts
`/etc/caddy/Caddyfile` into the container read-only. Help then shows the generated
bearer tokens and OpenCode (`opencode.jsonc`) configurations, and reaches Caddy's admin
API through host networking. Generate or update the host gateway with
`sudo bash deploy/install-host-deps.sh`; without host Caddy, Docker Hearth still runs
but Help cannot generate gateway keys.


### Model gateway keys and certificates

`sudo bash deploy/install-host-deps.sh` installs Caddy and generates Hearth's model
gateway. It creates random `opencode`, `vscode`, and `lan` bearer tokens, six
authenticated HTTPS proxy blocks for LM Studio, Lemonade, vLLM, KoboldCPP,
FastFlowLM, and llama.cpp (`:8448`), Caddy's local CA certificates, and an exported CA
root at `~/.local/share/hearth/hearth-ca.crt`. Tokens are written once to
`~/.local/share/hearth/Caddyfile`; reruns preserve them, so OpenCode configurations
already copied to clients keep working. The installer publishes a
marked block to `/etc/caddy/Caddyfile`, validates it, and reloads Caddy. A
legacy block using the shared client_auth snippet is restricted to loopback.

The basic `install-first-time.sh` installation does not install Caddy. When Caddy is
already present, it generates the same tokens and CA and publishes the block through
passwordless sudo (otherwise it prints the command). Gateway files are never generated
when Caddy is absent. To rotate a standard key, change it in
`~/.local/share/hearth/Caddyfile`, rerun `sudo bash deploy/install-host-deps.sh`, and
update the clients that use that key. Per-user keys are managed from **Users**.

The OpenCode (`opencode.jsonc`) configurations in Help use these keys when the app can read
`/etc/caddy/Caddyfile`; otherwise they show a placeholder. Trust the Hearth web certificate for direct LAN access or use the trusted Tailscale Serve URL.


First-time setup validates that the configured application database URL selects
PostgreSQL, along with database ports and service availability, before prompting
for optional runtime installation. Without systemd, the shell installer reports
`--no-service` before installing packages. Both setup paths refuse to create a fresh
database over an unconfigured installation with populated legacy local database
files; configure the existing installation's `DATABASE_URL` first. Runtime and agent-image
installation follow this check. Rerunning the normal service installer restarts
`ai-webui.service` so updated code and renewed certificates take effect; active
assignments may be interrupted and can be resumed after restart. Use `--no-service`
when preparing an installation without starting/restarting the service.
### Account privacy

Chat, generated media, browser history, request metrics, custom tests,
saved test reports, and sign-in history are scoped to the account that owns them.
Hearth administrators manage accounts and shared infrastructure. They can change
their own passwords and LAN tokens. Assignment owners can explicitly share status
and completed result text with selected accounts.

Administrators can view system-wide Live Logs, including request and response traces.
They can cancel only their own requests and clear only their own completed traces.

After upgrading, legacy flat media files and records without an owner remain on
disk or in PostgreSQL and are excluded from account views. Back up these files
before any maintenance. New outputs are stored with their owner automatically.
Chat web research uses a fresh browser for each lookup. Host-level shared MCP
browser sessions and the persistent Python REPL are unavailable from Hearth Chat.

# DFlash model loading

`Anbeeld-GLM-5.3-DFlash2-GGUF` cannot run as a standalone chat model. Restart
Hearth after updating. Selecting this draft on **Models** now gives an actionable
error immediately; load a compatible GLM-5.3 target model for chat. DFlash2
requires a backend configured with both target and draft models.

Model pickers in Chat, Settings, model tests, and agent assignments open a
dropdown with search at the top. Type part of a model name to narrow the list;
clear the search to show every model again.
The Reports dropdown shows model names, searches by model, and selects the same
report for viewing, downloading, or deleting. Active reports cannot be deleted.
Model tests count incorrect reasoning answers and failed security probes as
failures instead of blocked checks. Dependent workflow steps remain blocked when
their prerequisite fails. Restart Hearth after updating; saved reports retain
their old results, so rerun a suite to see the corrected classification.
Metrics uses each model's latest comprehensive completed test run (All tests or Complete); narrow suites do not replace it. Skipped checks do not lower pass rate. Recommendation scoring prioritizes pass rate (70%) and the reasoning benchmark (20%), with speed and token economy (5% each) as minor tie-breakers; available dimensions are normalized against the models currently listed. The reasoning benchmark is a model comparison score, not a human IQ estimate.
An active rerun leaves the prior completed score visible; after completion, Metrics
recalculates from the effective result of each check, excluding rolled-back repair
attempts. Restart Hearth after updating to serve the new JavaScript and styles;
refresh Metrics to see the revised score.

Hearth weather lookups can request up to 16 forecast days from Open-Meteo. For a
weather question without a city, Hearth checks earlier weather questions in the
conversation and then your saved location. Forecasts are returned directly from
Open-Meteo without waiting for a model. If the lookup fails, Chat reports the failure.
Web search settings still apply.

Cross-chat recall uses past user statements as background. Earlier assistant replies
are excluded so old refusals and stale answers do not steer a new request. Hearth
can index a user message even when the assistant reply fails or cannot be embedded.
It preserves distinct user statements even when they are phrased similarly.

Chat remembers the last model you select for your account after refresh or sign-in.
If that model is unavailable, the picker keeps it visible until you load it or
select another model.

Chat reviews one Playwright research read at a time and stops after six reads
or a repeated navigation without new evidence. It then asks the model to answer
from verified evidence and identify any gaps.

Chat replies can display local images and preview completed `html` and `svg` code
blocks inline, including tables and static charts. SVG charts render directly in
the chat bubble after filtering unsupported markup and external resources. HTML
previews run in a sandbox with scripts and network access disabled. Use **View source** to copy the original markup.
HTTPS Markdown images have a **Load image** button that fetches them on demand.

With web research enabled, a Chat request with an explicit US equity symbol, a
one to five year range, and a daily interval draws an inline closing-price chart
from Nasdaq historical quotes. Saved charts display as private inline images with an **Open chart full size** link.
If the source cannot provide prices, Chat reports
that instead of plotting estimates. A daily chart follow-up can reuse the last explicitly requested symbol in the same chat.
No browser automation or API key is required.

For other chart requests, the chat model can render line and bar charts from
provided or verified numeric data. Hearth draws the chart and lets you inspect
its values. Ask for the chart in plain language.

With spoken responses enabled, Hearth sends the first short phrase to Lemonade
while the reply is still streaming and fetches the next clip during playback.
Starting another turn or switching conversations clears the previous speech queue.
Existing installs can pull
`Whisper-Small` in Lemonade before restarting Hearth. It runs on CPU, leaving the Ryzen AI
NPU free for Hearth-NPU chat inference. To use the NPU `whisper-v3-turbo-FLM` variant instead,
pull it in Lemonade and set `LEMONADE_STT_MODEL_ID=whisper-v3-turbo-FLM` (FLM models share that
NPU with Hearth-NPU and the standalone FastFlowLM service). Set `LEMONADE_STT_MODEL_ID`
to use any other transcription model.

In Chat, users with agent access can select **Create agent task**. Hearth opens
an editable assignment draft using the composer text or the latest user message.
Review the goal, model, and tools, then submit the assignment when ready.

An explicit agent request in Chat offers an assignment draft or opens Agent
schedules. Tasks and schedules appear in Agents only after you submit their
forms. Chat identifies drafts and unsaved schedules as such.

Assignments created from Chat link back to the source conversation. Chat shows
the assignment status and latest result, including after a scheduled run. To
attach an existing assignment, open it in Agents and use **Link result to Chat**.

Linked assignments in Chat show saved schedules and the next run time. **Set up
a schedule** opens the schedule form with that assignment selected. Review and
save the schedule there.

When a completed linked result is opened in Chat, Hearth can use the selected
chat model to turn it into a Markdown report. The model receives a bounded
excerpt of the result, and the formatted report is saved per run. The original
result remains available, including when no model is selected or formatting fails.

Short research follow-ups reuse the last substantive user topic. Chat gives the
model live evidence alongside the current request. If embedding recall returns
no match, Hearth can look for related user statements in saved chats by text.
The initial Chat lookup uses up to eight results and opens up to three pages,
subject to lower limits in Settings.
