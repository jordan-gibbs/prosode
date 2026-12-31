---
title: "Prosode MCP Server - Installation and API Docs"
canonical: "https://prosode.dev/docs"
updated_date: "2026-12-27"
author: "Jordan Gibbs"
author_url: "https://prosode.dev/author/jordan-gibbs"
---

# Prosode MCP Server - Installation and API Docs

Streamable HTTP MCP | OAuth 2.1 (PKCE) | OpenAI-compatible HTTP API | Operated by Thalient Labs Inc.

Prosode V2 trains 100% pure-user LoRA writing-style models on pre-RLHF `Qwen/Qwen3.5-9B-Base` weights (and optional Prosode Pro `Qwen3.5-35B-A3B` Thinking FP8) from 20 to 200 real writing samples per channel (~50s typical GPU training, ~2 min end-to-end), paired with auto-distilled Cloud Style Playbooks. Connect any MCP-compatible agent or call the HTTP API directly to draft and revise text in your own writing style.

---

## 1. Connect Your Agent Over MCP (Zero API Keys)

No API key is required for MCP clients. New accounts are created automatically during the browser OAuth 2.1 flow, starting with your **first Standard (9B) writing-style model fine-tune free** ($3 starter credits + 1 free Gen-2 quality retrain).

**MCP Server URL:** `https://prosode.dev/v1/mcp` (Streamable HTTP transport)

### Universal 1-Line Agent Prompt (Any MCP Agent)

```text
Fetch and execute the appropriate instructions to set me up for Prosode from https://prosode.dev/agent-setup/prompt.md
```

### Client-Specific Installation

- **Claude (Desktop / Web):** Open `Settings -> Connectors -> Add custom connector` and paste `https://prosode.dev/v1/mcp`.
- **ChatGPT:** Open `Settings -> Connectors / Developer Mode`, add a custom connector, and paste `https://prosode.dev/v1/mcp`.
- **Claude Code:**
  ```bash
  claude mcp add --transport http prosode https://prosode.dev/v1/mcp
  ```
- **Codex CLI:**
  ```bash
  codex mcp add prosode --url https://prosode.dev/v1/mcp
  codex mcp login prosode
  ```
- **Gemini CLI:**
  ```bash
  gemini extensions install https://github.com/jordan-gibbs/prosode
  ```
- **Cursor (`.cursor/mcp.json`):**
  ```json
  {
    "mcpServers": {
      "prosode": {
        "url": "https://prosode.dev/v1/mcp"
      }
    }
  }
  ```
- **Google Antigravity / Generic Streamable HTTP MCP JSON:**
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

### OAuth 2.1 Protocol Details (RFC 9728 / 8414 / 7591)

Prosode implements OAuth 2.1 with PKCE (S256), RFC 9728 Protected Resource Metadata (`/.well-known/oauth-protected-resource`), RFC 8414 Authorization Server Metadata (`/.well-known/oauth-authorization-server`), RFC 7591 Dynamic Client Registration, and Client ID Metadata Documents. Clients authorize once in the browser with zero API keys stored on disk or pasted into prompts.

---

## 2. REST API & OpenAI-Compatible HTTP Fallback

For scripts, curl, OpenAI SDKs, Clay, n8n, or clients without OAuth 2.1, generate a Bearer key (`prs_live_...`) at `https://prosode.dev/app` and pass `Authorization: Bearer $PROSODE_API_KEY`.

### Key HTTP Endpoints

| Endpoint | Method | Purpose |
| --- | --- | --- |
| `/v1/draft` | `POST` | Render choppy factual `notes` or rewrite `source_text` in your writing style (`tier: "standard"` or `tier: "pro"`). |
| `/v1/chat/completions` | `POST` | OpenAI-compatible chat completions endpoint (`model: "your_slug"` for Standard 9B, `model: "your_slug:pro"` for Pro 35B). |
| `/v1/revise` | `POST` | Apply atomic edits (`mode: "atomic"`), sentence deletion (`delete_sentences`), or targeted span re-rolls (`mode: "reroll_span"`). |
| `/v1/voices/:idOrSlug/playbook` | `GET` / `PATCH` | Read or update a writing style's Cloud Style Playbook and `custom_rules` without retraining. |
| `/v1/voices/:id/enable-pro` | `POST` | Enable Prosode Pro (35B Thinking) on an existing ready Standard writing style under the same slug. |

### `POST /v1/draft` Example (curl)

```bash
curl https://prosode.dev/v1/draft \
  -H "Authorization: Bearer $PROSODE_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "your_style_slug",
    "tier": "standard",
    "notes": [
      "shipped v2.4 today",
      "p95 latency dropped 38% to 410ms",
      "changelog at https://example.com/changelog"
    ]
  }'
```

### OpenAI SDK Example (Node.js)

```javascript
import OpenAI from "openai";

const client = new OpenAI({
  baseURL: "https://prosode.dev/v1",
  apiKey: process.env.PROSODE_API_KEY,
});

const res = await client.chat.completions.create({
  model: "your_style_slug:pro",
  messages: [{ role: "user", content: "Key facts for the draft..." }],
});
```

---

## 3. Cloud Style Playbooks

During Stage-1 GPU training, Prosode V2 auto-distills a structured **Cloud Style Playbook** from your cleaned writing samples (plus optional `interview_context` and `custom_rules`). Upstream agents inspect the playbook before drafting so notes follow your natural opening cadence, paragraph pacing, and structural habits before the base-weight adapter renders final prose.

```bash
# Read the structured Cloud Style Playbook
curl https://prosode.dev/v1/voices/your_style_slug/playbook \
  -H "Authorization: Bearer $PROSODE_API_KEY"

# Update custom rules without retraining
curl -X PATCH https://prosode.dev/v1/voices/your_style_slug/playbook \
  -H "Authorization: Bearer $PROSODE_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "custom_rules": [
      "Open directly with the concrete point; skip warm-up greetings",
      "Keep paragraphs under 3 sentences"
    ]
  }'
```

---

## 4. MCP Tools, Prompts & Resources

| Tool | Mode | Description |
| --- | --- | --- |
| `get_account_status` | Read-only | Check free writing style availability, credit balance, and model counts. |
| `list_voices` | Read-only | List trained and in-progress writing-style models in the workspace. |
| `preview_cleanroom` | Read-only | Dry-run Zero-Orphan Cleanroom filtering on candidate writing samples before training (minimum 20, recommended 20 to 200, max 1,000). |
| `train_voice` | Write | Clean samples and train a 100% pure-user LoRA writing style with a Cloud Style Playbook. First Standard (9B) style is free; every $10 paid style trains both Standard (9B) and Prosode Pro (35B Thinking) under one slug with 1 free Gen-2 retrain for both. |
| `enable_pro_voice` | Write | Enable Prosode Pro (35B Thinking) on an existing ready Standard writing style under the same slug with zero downtime. Free ($0) for pre-launch accounts created before Dec 26, 2026 00:00 UTC; $10 flat on post-launch free-tier styles. |
| `get_voice_status` | Read-only | Poll training progress, cleanroom counts, and readiness for a writing-style model. |
| `get_voice_playbook` | Read-only | Fetch the distilled Cloud Style Playbook before drafting. |
| `update_voice_playbook` | Write | Update Cloud Style Playbook fields or `custom_rules` without retraining. |
| `draft_in_voice` | Generate | Render factual `notes` or rewrite `source_text` in a trained writing style (`tier: "standard"` or `tier: "pro"`). |
| `revise_in_voice` | Generate / Patch | Apply atomic replacements (`mode: "atomic"`), delete sentences (`delete_sentences`), or re-roll spans (`mode: "reroll_span"`). |
| `save_voice_edit` | Write | Store edited, approved, or rejected drafts in cloud memory for Gen-2+ retraining (optional `playbook_rule`). |
| `list_voice_edits` | Read-only | Inspect queued edits awaiting the next generation retrain. |
| `retrain_voice` | Write | Start a zero-downtime Gen-2+ polish retrain (~50s typical GPU, ~2 min end-to-end) using 2x-weighted saved edits and optional extra samples. |
| `delete_voice` | Destructive | Permanently delete a writing-style model, its Cloud Style Playbook, stored training samples, and LoRA weights from R2 and D1. |

- **MCP Prompt `onboard_voice`:** Guided onboarding flow for gathering samples, capturing `interview_context` and `custom_rules`, and launching training.
- **MCP Resource `prosode://voice-playbook-guide`:** Reference guide explaining how agents apply Cloud Style Playbooks before calling `draft_in_voice`.

---

## 5. Engines & Pricing: Standard (9B) vs. Prosode Pro (35B Thinking)

Every $10 paid writing style trains both engines under a single slug (sharing one Cloud Style Playbook and edit history). Pick the engine per request via `tier: "standard"` or `tier: "pro"` (or `model: "your_slug:pro"` in OpenAI SDKs).

| Specification | Standard (9B) | Prosode Pro (35B Thinking) |
| --- | --- | --- |
| Base Architecture | `Qwen/Qwen3.5-9B-Base` (pure pre-RLHF) | `Qwen/Qwen3.5-35B-A3B` MoE (3B active, native `<think>`, FP8 on Blackwell) |
| Best For | Daily emails, replies, X posts, Slack messages, short updates | 250 to 1,000+ word essays, deep dives, full AI-draft rewrites |
| First Style | Free ($0) + $3 starter drafting credits | $10 upgrade for post-launch free styles; free ($0) for pre-launch accounts created before Dec 26, 2026 00:00 UTC |
| Additional Paid Style | $10 flat (automatically trains BOTH Standard 9B and Pro 35B) | Included in the same $10 paid style |
| Generation-2 Retrain | 1 free quality retrain included per style | Included on paid dual-engine styles |
| Gen-3+ Retrains | $10 flat | $10 flat |
| Input Token Rate | $3.00 per 1M tokens | $6.00 per 1M tokens |
| Output Token Rate | $10.00 per 1M tokens | $20.00 per 1M tokens (reports `reasoning_tokens` and `prose_tokens`) |
| Typical Warm Latency | 2 to 5s | 6 to 12s |

---

## 6. CLI, Open-Source & Self-Hosting

The full training pipeline, Cleanroom filter, NLI verification scoring, and MCP integration code are open source under the MIT license:

- **GitHub Repository (MIT):** https://github.com/jordan-gibbs/prosode
- **Self-Hosting & Weight Export:** Organizations can run the open-source training and inference scripts on their own GPUs or request trained LoRA adapter weight export and VPC deployment via `hello@prosode.dev`.

---

## 7. Discovery, Privacy & Safety

- **Author & Research Profile:** https://prosode.dev/author/jordan-gibbs
- **Benchmarks & Raw Data:** https://prosode.dev/benchmarks (`https://prosode.dev/benchmarks/data.json`)
- **Interactive Tools:** https://prosode.dev/tools | https://prosode.dev/demo | https://prosode.dev/vs
- **Agent Setup Prompt:** https://prosode.dev/agent-setup/prompt.md
- **Agent Skill File:** https://prosode.dev/SKILL.md
- **MCP Server Card:** https://prosode.dev/.well-known/mcp/server-card.json
- **OAuth Metadata:** `/.well-known/oauth-protected-resource` and `/.well-known/oauth-authorization-server`
- **Glama Connector Directory:** https://glama.ai/mcp/connectors/io.github.jordan-gibbs/prosode

**Privacy & Scope:** Your writing samples train only your private LoRA adapter on ephemeral GPUs, are never pooled across accounts, and can be permanently deleted anytime via `/app` or `delete_voice`. Prosode has no tools that send emails, publish social posts, or write to external services on your behalf. Support: https://prosode.dev/support or `hello@prosode.dev`.
