# Connecting Claude Code, Codex CLI, Gemini CLI, and Cursor to Prosode (`v0.6.0`)

## Option A: Hosted Prosode Cloud (Zero GPU Setup, 1st Standard 9B Style Free + $3 Credits)

No API key to copy and no card required. Browser OAuth 2.1 + PKCE handles sign-in automatically. Includes 100% pure-user Standard 9B (`Qwen/Qwen3.5-9B-Base`, `$3/$10` per 1M tokens) + Prosode Pro 35B Thinking (`Qwen/Qwen3.5-35B-A3B` FP8, `$6/$20` per 1M tokens; included on every `$10` paid style or free upgrade for existing pre-launch styles via `enable_pro_voice`) under ONE slug, plus Cloud Style Playbooks (`get_voice_playbook`, `update_voice_playbook`, `GET`/`PATCH /v1/voices/:id/playbook`).

### Claude Code
```bash
claude mcp add --transport http prosode https://prosode.dev/v1/mcp
```

### Codex CLI
```bash
codex mcp add prosode --url https://prosode.dev/v1/mcp
codex mcp login prosode
```

### Gemini CLI
```bash
gemini extensions install https://github.com/jordan-gibbs/prosode
```

### Cursor (`.cursor/mcp.json`)
```json
{
  "mcpServers": {
    "prosode": {
      "type": "http",
      "url": "https://prosode.dev/v1/mcp"
    }
  }
}
```

## Option B: Self-Hosted Local GPU (Stdio MCP)

1. Train a pure-user LoRA + auto-distilled Playbook and start your local inference server (for 8GB+ GPUs, add `--low-vram --gguf --llamacpp-dir /path/to/llama.cpp` when training and `--backend llamacpp` when serving):
```bash
python engine/prosode_cli.py train --voice my_style --samples samples.jsonl --output ./adapters/my_style
python engine/prosode_cli.py playbook --adapter ./adapters/my_style
export PROSODE_INTERNAL_SECRET="local-dev-secret"
python engine/prosode_cli.py serve --port 8000
```

2. Register the zero-dependency local stdio MCP bridge in Claude Code (exposes `list_local_voices`, `get_voice_playbook`, `preview_cleanroom`, `draft_in_voice`, and `revise_in_voice`):
```bash
claude mcp add prosode-local \
  -e PROSODE_LOCAL_URL=http://127.0.0.1:8000 \
  -e PROSODE_INTERNAL_SECRET=local-dev-secret \
  -e PROSODE_ADAPTERS_DIR="$PWD/adapters" \
  -- python "$PWD/mcp/local_mcp_server.py"
```
