# Prosode Agent Setup Instructions

Follow these steps to connect the user's workspace to **Prosode** (`https://prosode.dev`) over Streamable HTTP MCP with zero-key Browser OAuth 2.1, then guide them through training their first private writing-style model (first Standard 9B fine-tune is free with `$3.00` starter credits and `1` free Gen-2 quality retrain, training in ~50s on GPU / ~2 min end-to-end; every `$10` paid style trains BOTH Standard 9B `$3/$10` per 1M tokens and Prosode Pro 35B Thinking `$6/$20` per 1M tokens under one slug, with Pro training in ~8-15 min depending on sample count).

If the user's prompt requests a specific language (for example French, German, Japanese, or Spanish), conduct the entire setup and training guidance in that language.

## Step 1: Detect your own environment and register Prosode MCP

Do **not** ask the user to create or paste an API key. Prosode uses **Browser OAuth 2.1 (PKCE)** with RFC 7591 Dynamic Client Registration. Identify which agent, app, or IDE you are running in and execute the matching setup:

- **Claude (Desktop / Web Connectors)**: Point the user to **Settings -> Connectors -> Add custom connector**, paste `https://prosode.dev/v1/mcp`, and approve Browser OAuth once.
- **Claude Code**: Run in shell:
  ```bash
  claude mcp add --transport http prosode https://prosode.dev/v1/mcp
  ```
- **ChatGPT**: Point the user to **Settings -> Connectors / Developer Mode**, add a custom MCP connector with `https://prosode.dev/v1/mcp`, and approve Browser OAuth in their browser.
- **Gemini CLI**: Run in shell:
  ```bash
  gemini extensions install https://github.com/jordan-gibbs/prosode
  ```
- **Cursor**: Add to `.cursor/mcp.json` (project) or `~/.cursor/mcp.json` (global):
  ```json
  {
    "mcpServers": {
      "prosode": {
        "url": "https://prosode.dev/v1/mcp"
      }
    }
  }
  ```
- **Codex CLI**: Run both commands in shell:
  ```bash
  codex mcp add prosode --url https://prosode.dev/v1/mcp
  codex mcp login prosode
  ```
- **Antigravity / Windsurf / VS Code / Generic Streamable HTTP MCP client**: Add to the client's MCP config:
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
- **Headless / CI / Scripts (no browser OAuth)**: Only if browser OAuth is impossible, ask the user to create a Bearer API key at `https://prosode.dev/app` (`PROSODE_API_KEY`) and send `Authorization: Bearer $PROSODE_API_KEY`.

Tell the user to approve the browser OAuth prompt once when the client connects (or restart/reload the client if required for the new MCP server to register).

## Step 2: Verify connection and read full playbook

Once the `prosode` MCP server is connected:
1. Call `get_account_status` and `list_voices`.
2. Read `https://prosode.dev/SKILL.md` (and the `prosode://collection-playbook` and `prosode://voice-playbook-guide` MCP resources, or invoke the `onboard_voice` MCP prompt) for complete tool schemas, Cloud Style Playbook guidance, and drafting rules.

## Step 3: Collect samples for one realm of speech and train

Ask the user which **realm of speech** they want to train first (for example: emails, Slack messages, X/LinkedIn posts, client updates, or memos). Prosode natively trains multilingual writing style models (English, French, German, Japanese, Spanish, and more) with two engines under one slug: **Standard (9B)** on pre-RLHF `Qwen/Qwen3.5-9B-Base` for fast daily emails/posts (`$3/$10` per 1M tokens), and **Prosode Pro (35B Thinking)** on `Qwen/Qwen3.5-35B-A3B` for deeper long-form essays and full AI-draft rewrites (`$6/$20` per 1M tokens; included on every `$10` paid style, or unlocked on existing styles via `enable_pro_voice`).

Important quality rules:
- **Keep one realm of speech and one primary language per writing style model.** Nobody writes Slack messages the way they write cold emails or public posts. Do not mix different realms into one model: encourage the user to train separate private models for each realm of speech they write in regularly (first Standard 9B style free, `$10` flat per additional dual-engine Standard + Pro style).
- **Recommended target: 30 to 150 real human-written samples (`5,000+` total words)**; enforced API minimum is `20` clean samples (maximum `1,000`). Never include AI-written drafts or chat prompts as training samples.
- Offer to gather samples automatically so the user does not copy-paste by hand:
  - **Option A (their own writing style):** Gather from their sent emails, Slack messages, X/LinkedIn posts, GitHub PRs/issues, or local markdown/notes files.
  - **Option B (clone an admired public style):** Let the user paste a public newsletter, blog, or founder memo archive whose cadence they admire and extract 30 to 150 clean pieces.
- Run `preview_cleanroom` first to verify clean sample count, then call `train_voice` (optionally passing `interview_context` and `custom_rules` to steer the auto-distilled Cloud Style Playbook) and poll `get_voice_status` until `status === "ready"` (~50s on GPU, ~2 min end-to-end).

## Step 4: Draft, revise, and improve over time

- **Cloud Style Playbooks (`get_voice_playbook` / `update_voice_playbook`):**
  - Before drafting in a ready writing-style model, call `get_voice_playbook` (or `GET /v1/voices/:idOrSlug/playbook`) so your upstream notes match the writer's real opener rhythm, paragraph pacing, phrasing habits, and do-not-use rules off the bat.
  - Use `update_voice_playbook` (or `PATCH /v1/voices/:idOrSlug/playbook`) whenever the user states a new standing rule.
- **Drafting (`draft_in_voice`):**
  - When drafting from scratch, pass **clear, unpolished factual bullet points** via `notes` (plain facts, no prose polish, keeping who-does-what explicit). Open straight on the first concrete fact and end cleanly on the final concrete point: never put meta-writing about the writing itself (`Note:`, `The answer is:`, `Here's the thing:`), filler/throat-clearing intros, empty wrap-up/summary outros that add zero new facts, or unprompted colons and semicolons into your `notes` bullets. This lets the writing-style model compose in the writer's real cadence instead of mirroring AI sentence structure.
  - When translating existing text, pass the complete `source_text` containing every exact number, date, URL, name, and `@handle`.
  - Pass a `glossary` object for unfamiliar product names or acronyms so the pre-RLHF base model uses them accurately.
  - Lock POV, readership, tense, and intent cleanly via `person` (`"I" | "we" | "none" | "auto"`), `audience` (`"public" | "direct" | "team" | "auto"` or a short readership description; auto-defaults `"public"` for posts/articles so email-trained styles do not leak `"you"`/`"your"`), `tense` (`"past" | "present" | "future" | "auto"`), `goal` (short communicative intent, <= 200 chars), and `register` (`"casual" | "plain" | "technical" | "formal" | "auto"`).
  - Pass `tier: "standard"` (9B, fast short/daily drafts) or `tier: "pro"` (35B Thinking, long-form essays/rewrites when Pro is ready on the slug).
  - Never write new full clauses or full sentences with your own chat LLM (doing so overwrites the human token distribution). Surgical 1-4 word micro-patches (POV `we/our` -> `I/my`, audience `your <noun>` -> `the/my <noun>`, verb tense `I've bought` -> `I bought`, exact facts/punctuation) AND deleting leftover AI slop, hype filler, or zero-substance phrases (unless `get_voice_playbook` / real samples show it is a direct quirk of the writer's style) are safe and encouraged.
- **Revising (`revise_in_voice`):**
  - For surgical 1-4 word POV, audience, verb tense, fact, or punctuation micro-patches AND stripping zero-substance filler (`replace: ""` or `delete_sentences`), use `mode: "atomic"` at `$0` GPU cost (deleting junk cannot leak AI cadence).
  - For new clauses or paragraph rewrites, use `mode: "reroll_span"` with `paragraph_index` + positive `replacement_facts` (never editing instructions).
- **Continuous improvement (`save_voice_edit` + `retrain_voice`):**
  - Whenever the user tweaks a Prosode draft, call `save_voice_edit` with `original_draft` and exact `edited_text` (and optional `playbook_rule` when the correction reflects a recurring style rule).
  - Every writing-style model includes **1 free Generation-2 polish retrain** (zero downtime, 2x weight on saved edits, ~50s on GPU / ~2 min end-to-end). Offer to run `retrain_voice` once 5 to 15 edits accumulate.
