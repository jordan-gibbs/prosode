# Changelog

All notable changes to Prosode are documented in this file.

## v0.5.1

### Engine & Inference Quality (`engine/cleanroom.py`, `engine/daytona_infer_server.py`, `engine/daytona_train_job.py`)
- **Post-selection em-dash / en-dash detox:** Preserves the editorial slop ranking penalty during candidate selection, and cleanly detoxes any leaked `—` / `–` on the final winning output whenever the source text has none.
- **Auto-capitalization of accidental lowercase ASCII sentence starts:** Fixes stray lowercase letters after sentence-ending punctuation while preserving domains (`prosode.dev`), paths/identifiers, camelCase (`snapshotAsOf`, `iOS`), and standard abbreviations (`e.g.`, `i.e.`, `etc.`, `vs.`).
- **Stricter anti-verbatim-echo enforcement:** Lowered the `verbatim_echo` 4-gram overlap threshold on non-short English prose from `0.88` to `0.58` (and non-English `0.92` to `0.88`), added explicit echo ranking cost, and enforced `verbatim_echo` in `strict=True` ranking so `translate` mode stops returning near-verbatim copies.
- **Human-band decoding defaults:** Updated `DEFAULT_DECODE_CONFIG` to `temperature=0.95`, `min_p=0.02`, `repetition_penalty=1.03` and kept quality retries in the human decoding band (`0.84–0.92`) instead of collapsing to `0.55`.
- **URL trailing-period masking fix:** Preserves trailing sentence punctuation when masking URLs during anchor extraction so the following sentence's opener is not misread as a mid-sentence proper noun.
- **`length_explosion` target-word awareness:** Evaluates length expansion against `max(src_words, target_words)` so choppy telegraphic notes expanding to an explicit `target_words` budget do not false-positive as `length_explosion`.

### Agent Skills & MCP Documentation
- Synced anti-slop telegraphic-notes guidance across `SKILL.md`, `plugin/skills/prosode/SKILL.md`, `skills/prosode/SKILL.md`, `AGENTS.md`, `CLAUDE.md`, `GEMINI.md`, `llms.txt`, `README.md`, `mcp/local_mcp_server.py`, and `server/src/mcp.js` (3–6 choppy 5–12 word bullets per ~200w section, `target_words` ~2–3x bullet words, keep AI contrast templates like `"It's not X, it's Y"` out of notes, prefer `mode="notes"` over `mode="translate"` on AI drafts).
- Bumped plugin/extension manifests (`plugin.json`, `.claude-plugin/*`, `.cursor-plugin/plugin.json`, `plugin/.claude-plugin/plugin.json`, `gemini-extension.json`, `server.json`) to `0.5.1`.

## v0.5.0

- Prosode V2 two-layer architecture: 100% pure-user pre-RLHF LoRA training (`prosode_v2_pure_user`) + auto-distilled Cloud Voice Playbooks (`get_voice_playbook`, `update_voice_playbook`).
- Experimental low-VRAM 8 GB GPU support via 4-bit QLoRA training and `llama.cpp` GGUF LoRA inference (`#5`).

## v0.4.1

- Pre-RLHF voice benchmarks, Pangram 4.1 proof block, and stylometric tool links.
