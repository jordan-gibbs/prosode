# CLAUDE.md

Read `SKILL.md` and `AGENTS.md` for full Prosode (`v0.6.0`) setup and drafting rules.

## Quickest Path (Zero GPU Setup, 1st Standard 9B Style Free + $3 Credits)

If the user wants Claude Code rendering prose in their real writing style immediately without renting or configuring a GPU, run:

```bash
claude mcp add --transport http prosode https://prosode.dev/v1/mcp
```

Browser OAuth 2.1 authenticates automatically (no card required). Then:
1. Ask 2-3 quick onboarding questions (channel/purpose, automated vs. manual workflow, recurring structure & taboos).
2. Gather 30-200 real writing samples for **one single format** (e.g. X replies separate from standalone X posts; Slack messages separate from long essays), preview them in one batch with `preview_cleanroom`, and train with `train_voice(..., interview_context=..., custom_rules=...)`.
3. Every paid `$10` writing style trains BOTH **Standard 9B** (`Qwen/Qwen3.5-9B-Base`, `$3/$10` per 1M tokens) and **Prosode Pro 35B Thinking** (`Qwen/Qwen3.5-35B-A3B` FP8, `$6/$20` per 1M tokens) under ONE slug, plus 1 free Gen-2 retrain for both, alongside an auto-distilled **Cloud Style Playbook** (`get_voice_playbook`, `update_voice_playbook`). Existing pre-launch accounts unlock Pro on any ready style for `$0` via `enable_pro_voice`.

## Self-Hosted Local GPU Path (MIT)

```bash
pip install -r engine/requirements.txt
pytest engine/test_backend.py engine/test_v2_engine_local.py engine/test_craft_and_reroll.py engine/test_eu_cleanroom.py -v
python engine/prosode_cli.py train --voice my_style --samples samples.jsonl --output ./adapters/my_style
python engine/prosode_cli.py playbook --adapter ./adapters/my_style
python engine/prosode_cli.py serve --port 8000
```

For 8GB+ GPUs (experimental), add `--low-vram --gguf --llamacpp-dir /path/to/llama.cpp` when training and `--backend llamacpp` when serving (see `README.md#low-vram-8gb-gpu`).

Register the local stdio MCP server:

```bash
claude mcp add prosode-local \
  -e PROSODE_LOCAL_URL=http://127.0.0.1:8000 \
  -e PROSODE_INTERNAL_SECRET=local-dev-secret \
  -e PROSODE_ADAPTERS_DIR="$PWD/adapters" \
  -- python "$PWD/mcp/local_mcp_server.py"
```

## Framing Locks, Zero-Fluff Guardrails & Editorial QA

Always call `get_voice_playbook(model=<slug>)` before drafting so your bullets follow the author's exact post anatomy and custom rules, then follow these rules:

1. **Naked choppy 5-12 word telegraphic `notes`:** Keep `target_words` ~1.0x-1.4x total note words on Standard 9B. Strip meta-intros/outros (`"Note:"`, `"Here's the thing:"`), unprompted colons/semicolons, and AI contrast templates (`"It's not X, it's Y"`). Pass `source_text` only for explicit 1-to-1 translation of an existing draft.
2. **Lock framing via explicit parameters:** Pass `tier` (`standard|pro`), `person` (`auto|I|we|none`), `audience` (`auto|public|direct|team` or readership string), `tense` (`auto|past|present|future`), `goal`, `register` (`auto|casual|plain|technical|formal`), `no_anecdotes`, `strict`, `sentence_audit`, `protected_spans`, `banned_strings`, `avoid`, and an explicit subject on every bullet.
3. **Define unfamiliar names/jargon in `glossary` & keep structured markdown outside:** Example: `{"Pangram": "an AI text detector"}`. Keep markdown tables, fenced code blocks, and headings verbatim in Claude; route only prose sections to `draft_in_voice`.
4. **Keep formats strictly separate per writing style:** X replies separate from standalone X posts; Reddit comments separate from long essays.
5. **Pass `return_candidates: 2-4` (4 for non-English) and run Pre-Delivery Editorial QA:** Inspect every sentence against the facts plus `faithfulness.issues`, `warnings`, `sentence_audit`, and `unsupported_sentences`. Use `$0` edge `revise_in_voice(mode="atomic")` (1-4 word micro-patches + slop/filler deletion via `replace: ""`) or `delete_sentences` (batch `drafts` supported), and `mode="reroll_span"` with positive `replacement_facts` only for whole clauses or sentences. Never author new full clauses/sentences with Claude on top of Prosode output.

Log user edits with `save_voice_edit(..., playbook_rule=...)` or update structural rules via `update_voice_playbook` (all custom rules survive Gen-2+ `retrain_voice`).
