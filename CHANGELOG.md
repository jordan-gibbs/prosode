# Changelog

All notable changes to Prosode are documented in this file.

## v0.6.0

### Dual-Engine Architecture (Standard 9B + Prosode Pro 35B Thinking)
- Added **Prosode Pro 35B Thinking** (`Qwen/Qwen3.5-35B-A3B` FP8 MoE with native `<think>` planning) alongside **Standard 9B** (`Qwen/Qwen3.5-9B-Base`) under ONE writing-style slug, selectable per call via `tier: "standard" | "pro"` in `draft_in_voice`, `revise_in_voice`, `/v1/draft`, `/v1/revise`, and `/v1/chat/completions`.
- Added `enable_pro_voice` MCP tool and `POST /v1/voices/:id/enable-pro` endpoint so existing styles can add Prosode Pro 35B with zero downtime on Standard 9B (`$0` free upgrade on existing pre-launch accounts; every `$10` extra style trains both Standard + Pro plus 1 free Gen-2 retrain for both).
- Updated default pricing config to `$3` starter credits (no card), Standard 9B at `$3/$10` per 1M input/output tokens, and Prosode Pro 35B at `$6/$20` per 1M tokens (with `usage.reasoning_tokens` and `usage.prose_tokens` telemetry).
- Sanitized open-source `server/src/daytona.js` defaults to public `Qwen/Qwen3.5-35B-A3B` (overridable via `env.HEAVY_BASE_MODEL` / `env.DAYTONA_HEAVY_MODEL`) and empty default `PROSODE_HEAVY_STAGE0_R2_KEY` for clean self-hosting.

### Framing Locks, Zero-Fluff Guardrails & Pre-Delivery Editorial QA
- Added explicit framing controls across MCP and REST: `person` (`auto|I|we|none`), `audience` (`auto|public|direct|team` or short readership string, auto-defaulting `public` on posts/articles so email-trained styles do not leak `you`/`your`), `tense` (`auto|past|present|future`), `goal`, `register` (`auto|casual|plain|technical|formal`), `no_anecdotes`, `strict`, `sentence_audit`, `protected_spans`, `banned_strings`, `avoid`, and `return_candidates: 1-4`.
- Added post-selection em-dash/en-dash detox, accidental lowercase sentence-start auto-capitalization, stricter anti-verbatim-echo enforcement (`copy_ceiling`), and human-band decoding defaults.
- Upgraded Pre-Delivery Editorial QA in `revise_in_voice` / `/v1/revise`: instant `$0` edge `atomic` micro-patches (1-4 words + slop/filler pruning via `replace: ""`) and `delete_sentences` with batch `drafts` support, plus targeted `reroll_span` with positive `replacement_facts` for whole clauses or sentences.
- Added `engine/test_craft_and_reroll.py` and expanded `server/test_mcp_v2.mjs` (21 tests) and `server/test_playbook_v2.mjs`.

### Multilingual NLI Guardrail & EU Cleanroom
- Upgraded inference-time NLI verification to pair `cross-encoder/nli-deberta-v3-small` (English) with `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli` for French, German, Spanish, Japanese, and multilingual prose.
- Added European/multilingual cleanroom coverage and `engine/test_eu_cleanroom.py`.

### Spot-First Cold-Start Ladder, D1 Telemetry & Server Control Plane
- Added multi-GPU spot-first snapshot failover (`DAYTONA_INFER_SPOT_FIRST_LADDER`, `DAYTONA_INFER_FALLBACK_SNAPSHOTS`, per-snapshot cooldowns, Pro RTX PRO 6000 -> H100 failover, and single-flight `/v1/warm` deduping).
- Synced D1 migrations `0004_mcp_calls.sql` through `0009_mcp_calls_telemetry.sql` (including `mcp_calls` warming/snapshot/tier telemetry, first-touch attribution, Cloud Style Playbooks, and dual-engine voice columns).
- Synced all 6 Node test suites (`test_mcp_v2.mjs`, `test_oauth_and_retrain.mjs`, `test_playbook_v2.mjs`, `test_auth_linking.mjs`, `test_worker_daytona.mjs`, `test_seo_aeo.mjs`) and wired all Python + Node suites into GitHub Actions CI.

### Low-VRAM (`llama.cpp` + 8GB GPU) Fixes
- Fixed `llama.cpp` server restart and context sizing issues for low-VRAM local inference (#7).
- Added fail-fast `--gguf` converter check before launching long QLoRA training runs (#8).

## v0.5.0

- Shipped **Prosode V2 Two-Layer Architecture**: 100% pure-user pre-RLHF LoRA training (`prosode_v2_pure_user`, zero generic default-tone dilution, 30% shuffled bullet-order synthesis, adaptive step budget, ~45-60s GPU training) paired with auto-distilled **Cloud Style Playbooks** (`get_voice_playbook`, `update_voice_playbook`, `GET`/`PATCH /v1/voices/:id/playbook`) (#6).
- Merged experimental **Low-VRAM (8GB+ GPU)** support (`--low-vram` 4-bit QLoRA training + `--backend llamacpp` GGUF serving via `engine/llamacpp_serve.sh`) (#5, contributed by @Victor-Casado).
- Fixed long prose notes dropping trailing facts (#1) and clarified putting piece purpose in `context` rather than `source_text` (#2).

## v0.4.0

- Added MCP directory manifests (`plugin.json`, `.claude-plugin/`, `.cursor-plugin/`, `gemini-extension.json`, `server.json`, `plugin/`), Browser OAuth 2.1 + PKCE with CIMD client metadata resolution and extended OAuth state cap for OpenAI relays.
- Published Dec 2026 blind multi-detector benchmarks, Pangram 4.1 verbatim essay proof, and GitHub Actions CI.
