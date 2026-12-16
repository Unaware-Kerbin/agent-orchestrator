# Agent Orchestrator

Agent Orchestrator is a window on **your computer**. You chat with models that already run here or on a box you started. Other apps (like Late) can use it as MCP.

Writes wait for **Approve**. Keys stay on this computer. Bind is loopback (`127.0.0.1`) unless you type one private IP on this computer.

## How it works

1. You start it on this computer (`npm run gui`, or the app from Releases).
2. You open the local page it prints. That URL is only for this machine.
3. To use a model server you already run, open **Model connections** in the sidebar and follow the [setup below](#connect-a-running-model). In Chat, **Auto** picks who speaks. Implement/install still waits for **Approve**.
4. To use the orchestrator from Late or another MCP client, open **Model connections → Advanced settings and MCP access** and click **Copy MCP URL**. The `/mcp` endpoint uses the same port as the web UI.

That is the whole idea.

![How Agent Orchestrator works on your computer](docs/assets/how-it-works.webp)

Chat on this computer, then **Copy MCP URL** for Late. The address is the host this process bound (loopback, or the private IP you typed) on the port it printed.

```
Chat (GUI or MCP)
  → Auto router (control tools | single agent | multi-agent debate)
      → Cursor (local or cloud) — can edit allowlisted directories
      → External models — text only
      → Local model server on 127.0.0.1 — never public
```

## Watch it

Real clips recorded against the live GUI on this computer (no fake media). Session tokens and API keys stay off-screen.

| Clip | What you see |
|---|---|
| [![Debate demo](docs/assets/orchestrator-demo.webp)](docs/assets/orchestrator-demo.mp4) | **Debate** on your computer: local Gemma, Cursor local, and Cursor cloud each get a turn. Gemini returned 429 and was skipped. Writes still wait for **Approve**. |
| [![GUI overview](docs/assets/gui-overview.webp)](docs/assets/gui-overview.mp4) | **GUI overview** — Chat rail, Settings pages, loopback bind. |
| [![Copy MCP URL](docs/assets/copy-mcp-url.webp)](docs/assets/copy-mcp-url.mp4) | **Copy MCP URL** — copies `http://127.0.0.1:<gui-port>/mcp` (Streamable HTTP). The HTML root is **not** MCP. |
| [![Local models Start/Stop](docs/assets/local-models-start-stop.webp)](docs/assets/local-models-start-stop.mp4) | **Local models** — Start / Stop for late-infer, Ollama, llama.cpp, and vLLM (Docker when present). |
| [![late-infer](docs/assets/late-infer.webp)](docs/assets/late-infer.mp4) | **late-infer** — Hub catalog, compile/OpenVINO path, serve on `127.0.0.1:8010`. |

<video src="docs/assets/orchestrator-demo.mp4" controls muted playsinline width="720" poster="docs/assets/orchestrator-demo.webp"></video>

Older stills under `docs/images/` (extract → Start Ollama → vLLM Docker → Late `/mcp`) remain accurate diagrams for the archive flow.

## What’s in the archive

Ollama and llama-server are in the zip/tarball. **Weights are not.** vLLM Start still needs Docker. Bind stays `127.0.0.1`. This app does not start inference on another host.

| What you get | Picture |
|---|---|
| What is packed | ![Archive includes Node, Ollama, llama-server; Mac is darwin zip](docs/images/installer-flow.png) |
| Start / Stop on Local models | ![Start Ollama, Start llama-server, vLLM Start with Docker](docs/images/local-start-stop.png) |
| GUI vs `/mcp` | ![Paste /mcp into Late, not the HTML token URL](docs/images/gui-vs-mcp.png) |

### Four steps

| 1 | 2 | 3 | 4 |
|---|---|---|---|
| [![Extract](docs/images/01-extract.png)](docs/images/01-extract.png) | [![Start Ollama](docs/images/02-start-ollama.png)](docs/images/02-start-ollama.png) | [![vLLM Docker](docs/images/03-vllm-docker.png)](docs/images/03-vllm-docker.png) | [![Late /mcp](docs/images/04-late-mcp.png)](docs/images/04-late-mcp.png) |

```mermaid
sequenceDiagram
  actor You
  participant GUI as GUI 127.0.0.1
  participant Ollama as Ollama :11434
  participant Late
  You->>GUI: extract archive → agent-orchestrator-gui
  You->>GUI: Local models → Start Ollama
  GUI->>Ollama: serve on loopback
  You->>Late: paste printed /mcp URL
  Late->>GUI: chat_send (isolated prompt)
  Note over GUI,Late: extra start_vllm / dispatch wait for Approve
  Note over GUI: no start_ollama MCP tool
```

## Install

Download a portable build from **[Releases](https://github.com/Unaware-Kerbin/agent-orchestrator/releases)** (tag [v0.1.4](https://github.com/Unaware-Kerbin/agent-orchestrator/releases/tag/v0.1.4)). GitHub Actions **Build installers** also packs on `main` (workflow artifacts). Filenames are in [release/README.md](release/README.md). Each archive includes Node 22. Extract it, then:

| Your computer | File | What you do |
|---|---|---|
| Linux | `agent-orchestrator-…-linux-….tar.gz` | Extract, run `./bin/agent-orchestrator-gui`. Same tarball on Debian, Fedora, Arch (no `.deb` / `.rpm`). |
| Mac (Apple silicon) | `agent-orchestrator-…-darwin-arm64.zip` | Extract, run `./bin/agent-orchestrator-gui`. Unsigned zip — **not** `mac-….tar.gz`. Metal/MLX in this pack. |
| Mac (Intel) | `agent-orchestrator-…-darwin-x64.zip` | Same. llama.cpp is CPU/BLAS. |
| Windows | `agent-orchestrator-…-win-x64.zip` | Extract, run `bin\agent-orchestrator-gui.cmd` |

That starts the GUI and Streamable HTTP **`/mcp` on the same port**. Copy the printed URL for Late. Stop with `--stop`. Bind stays `127.0.0.1` unless you set one private IP (see below). Ollama and llama.cpp are in the archive (Start on the Local models page). vLLM Start still needs Docker — if Docker is missing, **Start with Docker** stays hidden.

The Linux file is a portable tarball — it is not tied to one distro. There is no `.deb` or `.rpm` (this project packs a Node runtime archive, not an fpm/electron-builder installer).

Or install from source below.

## Quick start

Requires Node.js 22.13+.

```bash
npm install
cp .env.example .env
```

Put API keys in `.env` or enter them in **Model connections**. In `agents.config.yaml`, `apiKeyEnv` holds a variable name such as `GEMINI_API_KEY`.

```bash
# GUI (loopback, or one private IP — see Late on another computer)
npm run gui
```

The first `npm run gui` builds the engine on your computer.
It uses `late-infer` via `scripts/ensure-late-infer.js` or `npm run infer:build`.
later launches skip that build when the stamp matches this app version; an app version bump rebuilds.
MCP start (`npm start` / `npm run mcp:http`) does not build or spawn `late-infer`; only the GUI path does.

Open the token URL from stderr (`http://127.0.0.1:<gui-port>?token=…` on loopback, or the private IP you typed). The session token is stored at `.orchestrator/gui.secret` (gitignored). The GUI also serves Streamable HTTP at **`/mcp` on that same port** (no GUI token — Late never sends it). Copy the URL from stderr or use **Model connections → Advanced settings and MCP access → Copy MCP URL**. On listen it writes `.orchestrator/mcp.gui.url` (and last-writer `mcp.url`) plus `~/.config/agent-orchestrator/` (or `$XDG_CONFIG_HOME`) so a client like Late can find a non-default port. Dedicated `npm run mcp:http` writes `mcp.http.url` separately so it does not hide the GUI URL.

**Late** uses only the printed Streamable HTTP `/mcp` URL (same port as the GUI, or `npm run mcp:http`). Do not put this program in Cursor `mcpServers` for Late — that skips Late Approve and must not receive API keys. `npm start` / [`.cursor/mcp.json`](.cursor/mcp.json) is stdio for **this repo’s Cursor IDE**, not the Late operator path.

![Copy the /mcp URL — the HTML page is not MCP](docs/assets/http-mcp.webp)

The HTML root is the GUI. `/mcp` on that same port is Streamable HTTP (a JSON body, not the chat page). Paste the printed `/mcp` URL into Late.

### Windows

Same Node 22.13+ and `npm` commands work in PowerShell or cmd. Loopback bind is the default (`127.0.0.1`). One private IP is optional (see below).

```powershell
npm install
copy .env.example .env
npm run gui
```

Open the token URL from stderr. Stop with `npm run gui:stop`. Late still uses the printed `/mcp` URL. `npm start` is stdio for this checkout’s Cursor IDE only (`node` + `tsx/dist/cli.mjs`, not a Unix `.bin` shim) — not the Late operator path.

Local models on **your computer** talk to `127.0.0.1`:

- **Ollama** — packed installs include `runtime/bin/ollama`. Start it from Local models, or use one you already run (`%LOCALAPPDATA%\Programs\Ollama\ollama.exe`).
- **llama.cpp** — packed installs include `llama-server` (Vulkan/Metal; Intel Mac is CPU/BLAS). Start with `--host 127.0.0.1` and a GGUF path. Weights are not in the archive.
- **vLLM** — Windows CUDA wheel when you have NVIDIA + `nvidia-smi`; host `vllm` / `python -m vllm`. AMD: ROCm tools (`amd-smi`) when present.
- **Docker Desktop** — optional for vLLM. NVIDIA GPU in Docker Desktop can work when GPU support is enabled. **Intel XPU / `/dev/dri` images are a Linux path**; on Windows use WSL2 or a Linux host, or skip Intel Docker. If Docker is missing, vLLM Start-with-Docker stays hidden.

Hardware detect uses `nvidia-smi` (including `C:\Windows\System32` / NVIDIA NVSMI), Win32 video controllers, and vendor CLIs when present — not Linux `lspci` / sysfs. If probes fail, the GUI shows a reason instead of crashing.

State stays in `.orchestrator` under the repo (or `AGENT_ORCHESTRATOR_STATE_DIR`). Write-allowlist paths may use drive letters (`C:\Users\…`). POSIX `0600`/`0700` bits do **not** apply on NTFS; use folder ACLs if the machine is shared.

| Command | Purpose |
| --- | --- |
| `npm run gui` | Control plane on loopback GUI port (`AGENT_ORCHESTRATOR_GUI_PORT`, default 8787: web UI + `/mcp`) |
| `npm run gui:stop` | Stop that process |
| `npm run gui:restart` | Stop then start |
| `npm start` | Stdio MCP server |
| `npm run mcp:http` | Dedicated Streamable HTTP MCP (`AGENT_ORCHESTRATOR_MCP_PORT`, default 8790 `/mcp`) |

Late Settings is optional. Paste the printed `/mcp` URL, or leave Late’s address empty and let it read the advertised file. That URL uses the port this process actually bound — not a hardcoded 8787. `/MCP` is the same route. Late will not start this process and works with MCP off.

If the GUI port is already in use, the GUI is already running — use `gui:stop` or open the existing token URL. Stopping a local model container does **not** stop the GUI.

This checkout’s [`.cursor/mcp.json`](.cursor/mcp.json) is **Cursor IDE for developing this repo**, not the Late operator path. It does not pass API keys. Late pastes the printed `/mcp` URL and keeps Approve. `list_agents` re-reads env and GUI secrets without a full IDE restart.

## Chat

Home is a chat thread. The header (new chat, thread switcher, settings) and composer stay on screen; only messages scroll.

- **Auto** (default) — control tools for hardware/download/start; debate for plan/fix/review when two or more backends are ready, and whenever two or more local servers (vLLM, Ollama, llama.cpp) are running; otherwise a single agent.
- **Debate** — round-table: each ready model speaks in turn (one bubble per speaker), then a closer synthesizes.
- **Single** runs one model. Select a specific connection with **Choose a model** in the composer.

While a speaker runs, a **thinking** chip shows name, elapsed time, and phase so the UI does not look hung.

## Connect a running model

Use this for B-Line, native vLLM, Ollama, llama.cpp, or another server that accepts OpenAI-compatible chat completions. The orchestrator can connect to a server on this computer or to a URL it can reach on another machine.

1. Open **Model connections** in the sidebar and find **Connect a model**.
2. Enter a **Connection name** such as `b-line` and the exact **Model ID** served by your model.
3. Enter the **Server URL** through `/v1`, such as `http://127.0.0.1:8000/v1`. The B-Line / vLLM, Ollama, and llama.cpp presets fill in common local addresses. Use the actual host and port of your instance if they differ.
4. Paste the server’s **API key** if it requires a bearer token, then click **Save connection**. The key is stored in the gitignored `.orchestrator/secrets.env` file. The YAML records a reference to the key.
5. Click **Chat with this model** to start a chat with the connection selected. Open **Manage connection** on the model’s card to replace or clear its saved key.

Saving a connection registers the server for chat. Use **Local models** to manage the lifecycle of engines that the orchestrator runs. For a server that serves several models, add one connection per model ID and reuse the server URL.

### Give local models MCP lookups

1. Open **Model connections → MCP sources**. Enter a source name, the server’s **Streamable HTTP** MCP URL, and its bearer key if required. Remote endpoints use HTTPS. A loopback or private IP can use HTTP.
2. Click **Find lookup tools** and select the tools that the server advertises as read-only. Under **Model access**, choose **Allow only checked models**, **Block checked models**, or **Allow all local models**, then click **Save source**. New sources start with an empty allow list, which grants access to no models. Use a trusted MCP server and a credential with read-only access.
3. Start a chat with a local model using **Choose a model**. The orchestrator can ask the model to select a lookup in plain text, so native function calling is optional. Lookups appear under the reply. The server key stays in `.orchestrator/secrets.env`.

This works with B-Line, Ollama, llama.cpp, vLLM, late-infer, and compatible model endpoints on loopback or a private IP. Lookups run in single-model local chats. Debate, cloud chat, and write-approval turns use their existing routing. Open **Manage source** and clear its selected tools to pause it.

## On your computer (short how-tos)

| Do this | How | Picture |
|---|---|---|
| Start / Stop local servers | Open **Local models** in the sidebar or **Settings → Local models** in the chat header. Use **Start Ollama** / **Stop**, or start llama-server with an absolute `.gguf` path. Loopback only. Weights are not in the archive. | ![Start Ollama and llama-server](docs/images/local-start-stop.png) |
| vLLM | **Start with Docker** only if Docker is on this computer. Hidden when Docker is missing. Ollama / llama.cpp still work. | ![Search the catalog](docs/assets/local-models.webp) |
| MCP for Late | **Copy MCP URL** → paste `/mcp` into Late. HTML root is not MCP. Empty Late URL = folder. Send is `chat_send`. Extra `start_*` wait for Approve. Do **not** put this in Cursor `mcpServers`. | ![Copy the /mcp URL](docs/assets/http-mcp.webp) |
| Token-gated `/api` | Open the printed `?token=` URL. GUI `/api/*` needs that session token. `/mcp` does not (Late never sends it). On a private-IP bind, `/mcp` is trusted LAN — firewall to the laptop. | ![GUI on loopback only](docs/assets/security.webp) |
| MCP tools | `chat_send`, `list_agents`, `start_vllm`, `ollama_status`, `llamacpp_status`, … There is **no** `start_ollama` tool — Start Ollama is the Local models button. | ![GUI vs /mcp](docs/images/gui-vs-mcp.png) |

![Debate: several models each get a turn](docs/assets/chat.webp)

This clip is **Debate** on **your computer**: paste a prompt (do not drip-type). Local Gemma, Cursor local, and Cursor cloud each spoke. Gemini returned 429 and was skipped. Writes still wait for **Approve**.

![Delete a chat](docs/assets/chat-delete.webp)

**Delete** next to a thread removes that chat. It cannot be undone.

**Writes and installs wait for Approve.** Implement/install stays plan-only until you click **Approve** on the pending-actions card. After that, Cursor may write **only inside the write allowlist**. If Cursor is missing, **Approve** still writes with Node apply-patch in that granted folder. Host-wide installs (package managers, game engines, `sudo`) are called out and still wait. External models never edit files.

![Approve before a write](docs/assets/apply-patch.webp)

Grant a folder that already exists on this computer, then **Approve**. This capture created `notes.txt` (not `.env`) with Cursor local. The file still lands only inside the granted path.

## Settings

| Page | What it does |
| --- | --- |
| Model connections | Add a running server, start a chat with a saved model, and manage keys, nicknames, and logos. **Advanced settings and MCP access** contains **Listen host**, **Copy MCP URL**, and **Reload environment variables**. |
| MCP sources | Connect an external MCP endpoint and choose lookup tools for local chats. |
| Chat | Opt-in **Show tokens/sec (research)** on the composer (default off; estimate only) |
| Local models | Detect GPU VRAM, recommend weights that fit, download, start/stop/remove local servers. **Hugging Face token** (gated Gemma/Llama/Mistral): paste a Hub read token; status is configured/not; value is never returned |
| Allowlist | Directories Cursor may write to |
| Updates | Check GitHub for this app and Late. Ask before download. Cloud AI is not required. |
| Config | Edit `agents.config.yaml` (validated; no live keys) |
| Run workflow | Optional named pipelines |
| Theme | Appearance for this browser. Stored in localStorage (`orchestrator.gui.theme`), not in git. |

![Check for updates on your computer](docs/assets/updates.webp)

**Updates:** **Check for updates** asks GitHub for Late and this app. Then pick **Update Late**, **Update Orchestrator**, or **Update both**. Nothing downloads until you confirm **Download on your computer?** Cloud AI is not required.

Keys live in `.env` and `.orchestrator/secrets.env` (gitignored). On POSIX the orchestrator creates secret/state files as mode `0600` and directories as `0700`, then `chmod`s again after overwrite (Node’s `mode` option only applies when creating a new file). **Windows does not honor Unix permission bits** — Node can only toggle the read-only flag, not user vs group vs others. If other accounts use the machine, restrict the repo folder with NTFS ACLs (your user only). Use **Reload environment variables** after editing `.env` while the GUI is running.

**Cursor** (`cursor-local` and `cursor-cloud`) uses the env name `CURSOR_API_KEY`. In **Model connections**, expand the Cursor connection to paste a key, or set it in `.orchestrator/secrets.env` or `.env`. Get a key from [Cursor Dashboard → Integrations](https://cursor.com/dashboard/integrations). Never commit the value. If it is missing, chat shows **Cursor not configured** (one line, no stack). Local Cursor uses the MCP process working directory when that path is on the write allowlist — not a hardcoded home path.

Nicknames are stored on each backend in `agents.config.yaml` (`nickname: Arc Qwen`). Custom logos are PNG/JPEG/WebP files under `.orchestrator/logos/` (gitignored, 512 KiB max; SVG/HTML rejected by magic bytes). Chat bubbles and Settings use the nickname and logo when set.

The GUI **Theme** picker (sidebar, Chat → Settings, and Overview) is per browser/profile so people sharing a machine can keep their own look. It is not stored in git.

![Theme on this browser](docs/assets/theme.webp)

## Security

| Property | Behavior |
| --- | --- |
| Bind | GUI and HTTP MCP default to **`127.0.0.1`**. You may bind **one** private IP on this computer (RFC1918 or IPv6 ULA) via `mcp.listen_host`, GUI Settings, or `AGENT_ORCHESTRATOR_MCP_HOST` / `AGENT_ORCHESTRATOR_GUI_HOST`. `auto` (or Settings empty) is this computer's primary RFC1918 IPv4. Ports from `AGENT_ORCHESTRATOR_GUI_PORT` / `AGENT_ORCHESTRATOR_MCP_PORT` (defaults 8787 / 8790). `0.0.0.0`, `::`, and public addresses are refused. Local model HTTP stays loopback. |
| Auth | GUI `/api/*` requires the session token. Streamable HTTP `/mcp` does not (Late never sends it). Host + Origin are the boundary (loopback and the bound private host). Pairing a token on `/mcp` would break Late unless Late starts sending one. On a private-IP bind, treat `/mcp` as trusted LAN — firewall to the laptop. Do not tunnel `/mcp` to the public internet. Late Approve is Late’s sidecar when Late is the client. |
| GUI token | Open the printed `?token=` URL. The token is stored in sessionStorage and stripped from the address bar. EventSource `/api/events` still uses a query token because the browser cannot set `Authorization` on EventSource. Logo URLs use the same query form. |
| Origin | `Host` must be loopback or the bound private IP. GUI `/api` Origin must match this port. Streamable HTTP `/mcp` allows loopback Origin, the bound private host, or none (Late sidecar). Random websites (`evil.com`) are rejected. |
| Secrets | Never logged or shown in full. Not committed. POSIX files `0600`; Windows needs NTFS ACLs. |
| Writes | Realpath + allowlist; `..` and symlink escapes fail. |

Do not tunnel the GUI or vLLM. Cloud Cursor agents cannot reach localhost; the orchestrator passes **text** between local and cloud.

![GUI on loopback only](docs/assets/security.webp)

The rail shows the bind address. Local vLLM stays loopback. This page is for **your computer** (and, if you choose, one private IP on a trusted LAN).

## Write allowlist

Default: this workspace (`WORKSPACE_CWD` / `workspace.cwd`). Add more via Settings → Allowlist or `add_allowed_dir`. Chat offers one-click add when you name an absolute path that is not listed. Drag a folder onto Chat (or paste a path). The path must already exist on **this computer** (the one running the GUI).

![Grant a folder on this computer](docs/assets/write-allowlist.webp)

## Inference engines (this tree)

Local inference is **local-first**: engines bind loopback only (127.0.0.1 — never 0.0.0.0). Auto prefers control tools for hardware/download/start, debate when two or more local servers are ready, else a single agent. Writes and extra MCP starts wait for **Approve**.

![Search the local models catalog](docs/assets/local-models.webp)

[Local models Start/Stop demo](docs/assets/local-models-start-stop.mp4) · [late-infer demo](docs/assets/late-infer.mp4)

### What ships vs what stays on disk

| Piece | Where it lives | Notes |
|---|---|---|
| Portable archive | Releases zip/tarball to runtime/bin (Ollama, llama-server, Node, packed late-infer) | Weights are not in the archive. |
| Source late-infer | GUI path ensure-late-infer.js / infer:build to bin/late-infer | Candle/OpenVINO binary; Hub weights under .orchestrator/ |
| Model weights / IR | .orchestrator/models (+ gguf), LATE_COMPILED_DIR OpenVINO IR | Gitignored; stay on write allowlist |
| Secrets | .orchestrator/gui.secret and secrets.env | Never commit. |

### Ports (loopback)

| Engine | Default OpenAI-compat base | Start / Stop |
|---|---|---|
| late-infer | http://127.0.0.1:8010/v1 | GUI Local models; MCP start_late_infer / stop_late_infer |
| Ollama | http://127.0.0.1:11434/v1 | GUI Start Ollama / Stop only (no start_ollama MCP tool) |
| llama.cpp | http://127.0.0.1:8080/v1 | GUI Start with Hub GGUF or absolute .gguf |
| vLLM | free port in 8000-8099 on 127.0.0.1 | GUI Start with Docker or host wheel; MCP start_vllm / stop_vllm |

### Stop actually kills

**Stop** is not a UI soft-flag. stopLocalServer (and vLLM process-tree stop) sends SIGTERM, waits a short grace, then SIGKILLs any matching engine still listening on that loopback port — including orphans after a GUI restart (pidfile / cmdline / comm checks). Stopping late-infer clears :8010; Ollama :11434; llama-server :8080; vLLM the instance port.

### late-infer (OpenVINO / Candle)

- Release v0.1.9 packages the inference engine from Late v0.1.22. For source builds, the engine is built from the sibling Late crate (LATE_INFER_CRATE / LATE_CHECKOUT / Local_AI_Terminal_Emulator) into bin/ and runtime/bin. MCP-only processes do not build or spawn it.
- On Intel, `late-infer --compile-only --model HubId` prepares OpenVINO artifacts for Start. Qwen uses one model XML/BIN pair. Gemma 4 uses split language, text embedding, per-layer text embedding, and vision embedding XML/BIN pairs for text chat.
- The Late inference engine has been tested on Intel GPUs only. Gemma 4 E2B Instruct and Qwen3 4B Instruct were verified on an Intel Arc Pro B70 through Orchestrator MCP. NVIDIA/CUDA and AMD/ROCm have not been hardware-tested for Late inference. AMD GPU serving is not implemented in `late-infer`.
- The Hub catalog lists Hugging Face safetensors snapshots and uses `ovExportOk` and `loadable` to surface compatibility before downloading. GGUF downloads use the llama.cpp store.
- Hub store UI: checkbox to hide gated models or show them locked until license accept + HF read token; clearer gated path before Download.
- Default Hub id when unset: Qwen/Qwen2.5-0.5B-Instruct (prefers loadable ungated over Gemma2).

### Ollama

Packed binary preferred (runtime/bin), else PATH. Loopback only. Pull weights yourself, then Register Ollama backend. YAML type ollama; dummy apiKey ollama is not a secret.

### llama.cpp / GGUF Hub catalog

Packed llama-server (Vulkan Linux/Windows, Metal Apple silicon). GGUF Hub catalog (hub-gguf-catalog.ts) uses Hugging Face REST (filter=gguf) — not HTML scrape — with quant preference Q4_K_M. Downloads land in .orchestrator/models/gguf. YAML type llamacpp.

### vLLM

Host CUDA/ROCm wheel when present; else Docker. Intel XPU images are a Linux path. Stop one instance; Remove from mix drops YAML; Delete weights is a separate confirm.

### Approve-gated tools

Chat/MCP Approve gates writes (apply_patch, allowlisted paths) and extra starts such as start_vllm / dispatch. Late Approve sidecar applies when Late is the client.

## Local models (vendor-agnostic)

list_hardware probes whatever accelerators are present (NVIDIA CUDA, AMD ROCm, Intel XPU, or CPU if none). Recommendations use measured VRAM, not a single vendor. Missing NVIDIA is not treated as CPU only when another GPU exists.

Search the catalog by name (this clip types gemma). Recommended rows say whether a snapshot fits this computer.

A catalog model **fits** a single GPU when estimated weights plus ~20% KV-cache headroom are ≤ that GPU’s VRAM. `start_vllm` uses **every GPU on this computer** by default (`vllm serve --tensor-parallel-size N`). Pass `use_all_gpus=false` to stay on one card. A larger model can still *fit* via tensor parallel when weight shards fit in combined VRAM. Remaining memory on each card is used for the KV cache (`--gpu-memory-utilization 0.9`). The catalog is **not** tied to one vendor: it includes Qwen 2.5/3/3.5/3.8, Gemma 4 Instruct (prefer E2B; 12B on Intel XPU uses online FP8 text-only), Llama 3.1/3.3/4 Scout, Mistral 7B and Small 3.2, Phi-4, OLMo 2/3, IBM Granite 3.3/4.2, and DeepSeek-R1 Qwen distills. **Recommendations** list every catalog snapshot (no top-8 cap) with fit flags for this computer (fits / needs tensor parallel / too big). Newest Hub id is marked when a family has several names (Gemma 4 over Gemma 3, Qwen3.8 over Qwen2.5). Gemma 2 is skipped as old; Gemma 3 stays downloadable when gated terms are accepted. FP16 rows work on CUDA, ROCm, and Intel XPU; AWQ/GPTQ rows are CUDA/ROCm only. Official Gemma 3 ([Gemma Terms of Use](https://ai.google.dev/gemma/terms)) and Llama (Llama Community License / Llama 4 Community License) Hugging Face repos are **gated**. Gemma 4 Instruct is **ungated Apache-2.0** (E2B recommended; 12B/31B/26B-A4B on Intel llm-scaler 0.21+ use online FP8 + text-only MM limits). Community Llama AWQ snapshots in the catalog are ungated on Hugging Face but still under the Llama Community License. You can still download any other `org/name` snapshot that vLLM can load.

Download snapshots into `.orchestrator/models` (gitignored, must stay on the allowlist).

**Gated Hugging Face models** (Gemma, Llama, Mistral, and similar Hub gates):

1. While logged into your Hugging Face account, open the model card and **accept the license / access terms** (Gemma 3: Gemma Terms of Use; Llama 4: Llama 4 Community License).
2. Create a **read** access token at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens). Paste it in the GUI: **Settings → Local models → Hugging Face token** (stored as `HF_TOKEN` in gitignored `.orchestrator/secrets.env`). `HUGGING_FACE_HUB_TOKEN` in env or that same secrets file is also honored. Do not put the token in `agents.config.yaml` or git.
3. The GUI never returns the raw token (status is configured / not configured). Clear or paste a new token to rotate. POSIX file mode is `0600`; on Windows use NTFS ACLs if the machine is shared.

The download helper uses that stored token. If it is missing, a 401 from a gated repo still tells you to set `HF_TOKEN` in the GUI or env — never commit it.

`start_vllm` picks a serving stack from the detected backend:

- **CUDA** — host `vllm serve` when the CUDA wheel is installed
- **ROCm** — ROCm vLLM when present
- **XPU** — vendor Docker images if they are already local; otherwise a host XPU build
- **CPU** — not used as a serve path

The API is published on `127.0.0.1` only. `start_vllm` / GUI **Start with Docker** picks a free port in **8000–8099** and writes that `baseUrl` into `agents.config.yaml` (do not hardcode 8001/8003/8004). Start returns immediately (`202`); wait on the Local models page until `/v1/models` is healthy. The running server is registered as a backend automatically (dummy loopback token if the client requires Bearer — you do not copy a key from the container). Late infer stays on **127.0.0.1:8010**.

You can run **several models at once**. Each catalog id gets its own container, port, and backend (`vllm-<catalog-slug>`). **Stop** one instance; **Remove from mix** also drops that backend from YAML; **Delete weights** is a separate confirm.

```bash
pip install -r scripts/requirements-hf.txt   # downloads
# Then install the vLLM build that matches your GPU (CUDA, ROCm, or vendor XPU/Docker).
```

### Ollama

Ollama is a local OpenAI-compat API (`http://127.0.0.1:11434/v1`). Packed installs include the binary. Start it from **Local models → Start Ollama** (loopback only). Pull weights yourself (`ollama pull llama3.1`) or from Late. Then **Register Ollama backend**.

YAML type is `ollama`. Dummy `apiKey: ollama` is not a secret. Non-loopback hosts are refused.

### llama.cpp

Packed installs include [`llama-server`](https://github.com/ggml-org/llama.cpp) (Vulkan on Linux/Windows, Metal on Apple silicon; Intel Mac is CPU/BLAS from the official zip). GGUF files are **not** in the archive. Start from Local models with an absolute `.gguf` path, or:

```bash
llama-server -m /path/to/model.gguf --host 127.0.0.1 --port 8080
# Windows: llama-server.exe -m C:\path\to\model.gguf --host 127.0.0.1 --port 8080
```

Then use **Register backend** in **Local models** for the built-in llama.cpp integration. You can also add it from **Model connections** with `http://127.0.0.1:8080/v1` and the served model ID.

The built-in integration uses YAML type `llamacpp` and connects over loopback.

Ready vLLM, Ollama, and llama.cpp backends all participate in Auto debate when two or more local servers are up. File writes still go through Cursor.

## HTTP MCP (any client)

The GUI serves Streamable HTTP at **`http://<bind-host>:<gui-port>/mcp`** on the same process as the web UI (`AGENT_ORCHESTRATOR_GUI_PORT`, default 8787). A dedicated process is **`npm run mcp:http`** → `http://<bind-host>:<mcp-port>/mcp` (`AGENT_ORCHESTRATOR_MCP_PORT`, default 8790). `/MCP` is the same route. Late does not send a GUI token. Copy the URL that process printed (or GUI Settings → Copy MCP URL). Late works with MCP off.

### Late on another computer on your LAN

You start Orchestrator on this computer. Late only talks HTTP; it will not start this process. Cloud AI is not required for a private LAN address.

On the Orchestrator PC, pick one:

```bash
# Auto: this computer's primary RFC1918 IPv4 (here 192.168.2.139)
AGENT_ORCHESTRATOR_MCP_HOST=auto AGENT_ORCHESTRATOR_MCP_PORT=8790 npm run mcp:http

# Explicit IP
AGENT_ORCHESTRATOR_MCP_HOST=192.168.2.139 AGENT_ORCHESTRATOR_MCP_PORT=8790 npm run mcp:http
```

Bare `npm run mcp:http` stays `127.0.0.1` unless YAML `mcp.listen_host` is `auto` or an IP.

Or bind the GUI (same `/mcp` on the GUI port, default 8787):

```bash
AGENT_ORCHESTRATOR_GUI_HOST=auto npm run gui
```

Or open **Model connections → Advanced settings and MCP access**. Set **Listen host** to `auto` or a private IP such as `192.168.2.139`, or leave it blank for automatic selection. Save and restart. The GUI writes `mcp.listen_host` in `agents.config.yaml`. Environment variables override the YAML field.

Late on the other computer: paste the printed URL, for example **`http://192.168.2.139:8790/mcp`** (dedicated MCP) or **`http://192.168.2.139:8787/mcp`** (GUI). The HTML page is not MCP.

Firewall: allow the laptop (example `192.168.3.116`) to that host and port. If the two boxes are on different subnets (`.2` vs `.3`) you need routing — if ping already works, you are fine. SSH is not required.

This is one private IP on **your computer**, not every interface. `0.0.0.0` and public addresses are refused. `/mcp` has no GUI token because Late never sends one — use a trusted LAN and the firewall.

![Copy MCP URL vs the HTML root](docs/assets/http-mcp.webp)

Paste that `/mcp` URL. Opening the HTML page in a browser is the GUI, not MCP.

```http
POST /mcp HTTP/1.1
Host: 192.168.2.139:8790
Accept: application/json, text/event-stream
Content-Type: application/json
MCP-Protocol-Version: 2025-03-26
```

(Loopback is `Host: 127.0.0.1:<port>`.)

**Late:** Settings → MCP is optional. If you turn it on, Address = the printed `/mcp` URL from this process (GUI Settings can copy it). Save, then Check. List/status tools run; starts and writes still wait for Approve. You start the GUI or `npm run mcp:http`; Late will not start it and still chats when MCP is off.

Stdio (`tsx src/index.ts`) is for this repo’s Cursor IDE only. Late still uses the printed `/mcp` URL.

### Optional ClearPass / ISE / Active Directory

Off by default (`AGENT_ORCHESTRATOR_MCP_AUTH=local-token`). Set `RADIUS_SECRET` or `LDAP_BIND_PASSWORD` in `.env` or under **Model connections → Advanced settings and MCP access**.

LDAP/RADIUS verify the user, then `/mcp/login` returns a short-lived Bearer for `/mcp`. HTTP Basic username/password on `/mcp` also works when those plugins are on. If an allowlist is set, the AD `memberOf` / RADIUS `Filter-Id` must match or the result is 401.

**LDAPS (Active Directory)** — prefer `ldaps://` (port 636). Plain `ldap://` is refused.

```bash
AGENT_ORCHESTRATOR_MCP_AUTH=local-token,ldap
AGENT_ORCHESTRATOR_LDAP_URL=ldaps://dc.example.com:636
AGENT_ORCHESTRATOR_LDAP_BIND_DN=CN={username},CN=Users,DC=example,DC=com
AGENT_ORCHESTRATOR_LDAP_BASE_DN=DC=example,DC=com
AGENT_ORCHESTRATOR_LDAP_FILTER=(sAMAccountName={username})
AGENT_ORCHESTRATOR_LDAP_ALLOWED_GROUPS=CN=MCP Users,OU=Groups,DC=example,DC=com
# LDAP_BIND_PASSWORD in GUI secrets if you use a service bind DN
```

Windows and Linux: same env vars. Trust the DC certificate (or lab-only `AGENT_ORCHESTRATOR_LDAP_TLS_REJECT_UNAUTHORIZED=0`).

**RADIUS (ClearPass and Cisco ISE)** — Access-Request/Accept, PAP. Point the host at the NAD/RADIUS listener ClearPass or ISE already uses. Set a Filter-Id (or equivalent) on the accept profile and allowlist it here.

```bash
AGENT_ORCHESTRATOR_MCP_AUTH=local-token,radius
AGENT_ORCHESTRATOR_RADIUS_HOST=clearpass.example.com
AGENT_ORCHESTRATOR_RADIUS_PORT=1812
AGENT_ORCHESTRATOR_RADIUS_ALLOWED_FILTER_IDS=mcp-users
# RADIUS_SECRET in GUI secrets (writeSecureFile / POSIX 0600)
```

Login: not used by Late. HTTP MCP for Late is the printed `/mcp` URL with no GUI token.

## MCP tools

| Tool | Purpose |
| --- | --- |
| `list_agents` | Specialists, backends, allowlist, local runtime |
| `chat_send` / `chat_approve` / `chat_list` | Same router as the GUI |
| `dispatch` / `follow_up` / `run_workflow` | Named specialist or pipeline |
| `get_run` / `list_runs` | Async run status |
| `list_allowed_dirs` / `add_allowed_dir` / `remove_allowed_dir` | Write sandbox |
| `list_hardware` / `list_local_models` / `recommend_local_models` | Fit and catalog |
| `download_local_model` | Hugging Face snapshot |
| `start_vllm` / `stop_vllm` / `remove_vllm` / `vllm_status` / `delete_local_model` | Local vLLM servers |
| `ollama_status` / `llamacpp_status` | Probe loopback Ollama / llama-server. There is **no** `start_ollama` MCP tool — use Local models **Start Ollama**. |

## Default specialists

![Specialists on this computer](docs/assets/specialists.webp)

| Id | Typical backend | Role |
| --- | --- | --- |
| `planner` | Anthropic | Implementation plan |
| `builder` | Cursor local | Writes code |
| `reviewer` | OpenAI | Review |
| `pr-triage` | Cursor local | Failing checks |
| `gemini-planner` | Gemini | Extra external planner |
| `vllm-chat` | Local vLLM | Text-only local model |
| `ollama-chat` | Local Ollama | Text-only; daemon on 127.0.0.1:11434 |
| `cloud-builder` | Cursor cloud | Isolated cloud agent |

Only **Cursor** backends edit files. Point `backend` at any id in `agents.config.yaml`.

### Add a backend

```yaml
backends:
  groq:
    type: openai
    baseUrl: https://api.groq.com/openai/v1
    model: llama-3.3-70b-versatile
    apiKeyEnv: GROQ_API_KEY

specialists:
  groq-reviewer:
    description: Fast external review
    backend: groq
    fallback: reviewer
```

Gemini uses Google’s OpenAI-compatible endpoint. Set **one** current model id (the GUI lists ids from Google when the key works). Do not put comments or `pro / flash` lists in `model`.

`${ENV_NAME}` in YAML expands from the process environment.

### Cursor IDE only (not Late)

Do **not** add this to Cursor `mcpServers` when you use Late. Late’s path is the printed `/mcp` URL; Cursor `mcpServers` skips Late Approve and must not receive vault keys.

If you open **this** repo in Cursor to develop the orchestrator, stdio looks like:

```json
{
  "mcpServers": {
    "agent-orchestrator": {
      "type": "stdio",
      "command": "node",
      "args": [
        "/absolute/path/to/this-repo/node_modules/tsx/dist/cli.mjs",
        "/absolute/path/to/this-repo/src/index.ts"
      ],
      "env": {
        "AGENT_ORCHESTRATOR_CONFIG": "/absolute/path/to/this-repo/agents.config.yaml",
        "WORKSPACE_CWD": "${workspaceFolder}"
      }
    }
  }
}
```

On Windows use the same `node` + `tsx/dist/cli.mjs` form with `C:\…` paths (or `${workspaceFolder}` in Cursor). Do not point `command` at `node_modules/.bin/tsx` — that shim is a Unix shell script. Do not put `CURSOR_API_KEY` or other provider keys in this block.

Late: paste the printed `/mcp` URL in Late Settings. Leave Cursor `mcpServers` empty for that workflow.

## Development checks

From the repository root, use Node.js 22.13 or later and install the locked dependencies with `npm ci`. Then run:

```bash
npm run typecheck
npm test
npm run build
```

The type check emits no files. The test runner needs a writable temporary directory and permission to bind loopback sockets. The build writes compiled JavaScript and declarations to `dist/`. To keep an existing `dist/` intact, pass a different output directory with `npm run build -- --outDir /path/to/output`.

## What is not in git

`.env`, `.orchestrator/` (GUI token, secrets, chats, logos, allowlist, model weights, vLLM state), `gui.secret` / `secrets.env` if copied to the repo root, `node_modules/`, `runtime/` (portable bins/libs), local `bin/late-infer*` and `bin/agent-orchestrator*` wrappers, `target/`, and logs. See `.gitignore`.

## Changes

What shipped in each tag: [CHANGELOG.md](CHANGELOG.md).

## Licenses

This repository is [MIT](LICENSE). npm dependencies keep their own licenses under `node_modules` after `npm install` (including `@cursor/sdk` and `@modelcontextprotocol/server`). Model weights you download are **not** in this repo and remain under their upstream terms (Gemma Terms of Use, Llama Community License, Apache-2.0, MIT, and others as listed on each Hugging Face card).
