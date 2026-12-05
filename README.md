# dsh-agy-web

Use **DeepSeek Harness (`dsh`)**'s Web UI, session sidebar, trajectory viewer, approval cards, and community appearance/skin plugins — powered **100% by Google Antigravity (`agy acp`)** as the underlying agent harness.

**Zero DeepSeek Harness system prompts, zero DSH tools, zero DSH LLM calls.** Every prompt, skill, rule, MCP server, sandbox, tool execution, and model call runs natively inside `agy acp`.

---

## Architecture

```text
┌──────────────────────────────────────────────────────────┐
│  DeepSeek Harness Web UI  (@deepseek-ai/dsh-web-app)     │
│  Sidebar · Chat · Trajectory · Approval Cards · Skins    │
└───────────────────────────┬──────────────────────────────┘
                            │  SessionEvent / ctx.agents / ctx.approval
                            ▼
┌──────────────────────────────────────────────────────────┐
│  dsh-agent-agy-acp  (Cordis AgentFactory plugin)         │
│  Replaces @deepseek-ai/dsh-agent-loop via cordis.patch   │
│  · Disables DSH presets, system prompts & LLM adapters   │
│  · Exposes live `agy` models to the Web UI model picker  │
│  · Streams thoughts, text, tool calls & approval dialogs │
│  · Persists DSH ↔ ACP session bindings for resume        │
└───────────────────────────┬──────────────────────────────┘
                            │  JSON-RPC 2.0 over stdio
                            ▼
┌──────────────────────────────────────────────────────────┐
│  agy acp  (Google Antigravity native harness)            │
│  Native prompts · Skills · Rules · MCP · Tools · Sandbox │
└──────────────────────────────────────────────────────────┘
```

## Prerequisites

- **Node.js** `>= 24`
- **Google Antigravity CLI (`agy`)** installed and authenticated (`agy --help` / `agy acp --login`)

## Quick Start

```bash
git clone https://github.com/san-tian/dsh-agy-web.git
cd dsh-agy-web
npm install
npm run build
npm start
```

Open `http://127.0.0.1:3080` in your browser.

### Pass `dsh web` flags

Any extra CLI arguments are forwarded verbatim to `dsh web`:

```bash
# Custom port / headless server without auto-opening browser
npm start -- --port 3080 --host 127.0.0.1 --no-open

# Combine with additional DSH appearance / skin patches
npm start -- --patch /path/to/your-theme-plugin/cordis.patch.yml
```

## Environment Variables

| Variable | Default | Description |
| :--- | :--- | :--- |
| `AGY_BINARY` | `agy` | Path or executable name of the Antigravity CLI |
| `AGY_SANDBOX` | `0` | Set to `1` / `true` to pass `--sandbox` to `agy acp` |
| `AGY_SKIP_PERMISSIONS` | `0` | Set to `1` / `true` to pass `--dangerously-skip-permissions` to `agy acp` |
| `AGY_PROCESS_PER_SESSION` | `0` | Set to `1` / `true` to isolate each ACP session in its own worker process |
| `AGY_SYNC_HISTORY` | `1` | Set to `0` / `false` to disable automatic import of existing `agy` conversations on startup |
| `AGY_SYNC_HISTORY_LIMIT` | `30` | Maximum number of recent `agy` conversations imported into the DSH sidebar on startup |
| `DSH_HOME` | `~/.dsh-agy-web` | Isolated DSH data & session storage directory |

## Using with an existing `dsh` installation

You can also apply `cordis.patch.yml` directly as an overlay to `dsh web`:

```bash
npx @deepseek-ai/dsh web --patch /path/to/dsh-agy-web/cordis.patch.yml
```

## What's Mapped

- **Streaming output**: `agent_thought_chunk` → DSH reasoning blocks; `agent_message_chunk` → DSH text blocks (live 60fps `agent/assistant-stream` frames).
- **Tool execution**: `tool_call` / `tool_call_update` → DSH `tool/call` & `tool/result` events with step boundaries for the chat & trajectory views.
- **Interactive approvals**: `session/request_permission` → DSH native `ctx.approval.request()` UI cards (Allow / Reject / Cancel).
- **Model selection**: Live `availableModels` from `agy acp` populate the DSH Web UI model picker under provider `Antigravity (agy)`; switching models sends `session/set_model` to `agy acp`.
- **Session resume & fork**: DSH `SessionId` ↔ `agy` `sessionId` bindings are saved atomically in `$DSH_HOME/agy-acp-bindings.json` so resuming a conversation calls `session/resume`. Full-tail forks call `agy acp`'s native `session/fork`; mid-conversation forks automatically start a clean `session/new` seeded with the exact forked prefix context.
- **Background task & parallel tool resilience**: Keeps a persistent session-level `session/update` listener for unsolicited post-turn background wakeups, enforces strict DSH v4 step/tool ordering under interleaved parallel tool calls, and incrementally appends external `agy` updates directly to both cold and live idle sessions.
- **Auto titles & usage**: `session_info_update` titles and `usage_update` / turn token usage are synced into DSH.
- **Multimodal input**: Text, uploaded images (forwarded as ACP base64 `image` blocks), and file handles.

## Security Notice

`agy` has access to your local filesystem, shell, and MCP tools. **Do not expose this Web UI directly to the public internet.** Keep it bound to `127.0.0.1` and access remotely over SSH port forwarding, Tailscale, or an authenticated HTTPS reverse proxy.

## License

MIT
