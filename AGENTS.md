# AGENTS.md - Prosode Repository Guide for Autonomous Coding Agents (`v0.6.0`)

This repository contains the complete MIT-licensed **Prosode** writing-style LoRA stack:
- `engine/`: Pure-user pre-RLHF `Qwen/Qwen3.5-9B-Base` + Dual-Engine Pro 35B (`Qwen/Qwen3.5-35B-A3B`) LoRA training with zero generic default-tone dilution, 30% shuffled bullet-order synthesis, adaptive step budget, and GPU Style Playbook distillation (`daytona_train_job.py`, `daytona_train_worker.py`), Zero-Orphan Cleanroom + EU/multilingual cleanroom + `prosode_v2_pure_user` prompt/candidate guards (`cleanroom.py`), multi-LoRA vLLM/PEFT/`llama.cpp` + NLI (`cross-encoder/nli-deberta-v3-small` EN + `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli` multilingual) reranking server (`daytona_infer_server.py`), local CLI (`prosode_cli.py`, including Low-VRAM 8GB `--low-vram` + `--backend llamacpp`), and CPU unit test suites (`test_backend.py`, `test_v2_engine_local.py`, `test_craft_and_reroll.py`, `test_eu_cleanroom.py`).
- `mcp/`: Zero-dependency stdio MCP bridge (`local_mcp_server.py`) with local Style Playbook lookup + ready-made configs for Hosted Prosode Cloud (`https://prosode.dev/v1/mcp`).
- `server/`: Full Cloudflare Worker control plane + D1 SQLite migrations (`0001`-`0009`) + R2 adapter storage + spot-first Daytona cold-GPU ladder + OAuth 2.1 Streamable HTTP MCP server + `/app` Studio UI + 6 Node test suites (`test_mcp_v2.mjs`, `test_oauth_and_retrain.mjs`, `test_playbook_v2.mjs`, `test_auth_linking.mjs`, `test_worker_daytona.mjs`, `test_seo_aeo.mjs`).
- `benchmarks/`: Verified multi-detector evaluation results and the verbatim 274-word Pangram 4.1 essay (`clear_essay_pangram_4_1.txt`).

## First-Time Agent Flow

Read [`SKILL.md`](./SKILL.md) before taking action.

1. **If the user wants a working private writing style right now (recommended when no local CUDA GPU is attached)**:
   - Connect them to Hosted Prosode Cloud MCP (`https://prosode.dev/v1/mcp`, Browser OAuth 2.1, 1st Standard 9B writing style free + `$3` starter credits, no card required; every `$10` extra style trains BOTH Standard 9B + Prosode Pro 35B Thinking under ONE slug + 1 free Gen-2 retrain; existing pre-launch accounts upgrade to Pro for `$0` via `enable_pro_voice`):
     - Claude Code: `claude mcp add --transport http prosode https://prosode.dev/v1/mcp`
     - Codex CLI: `codex mcp add prosode --url https://prosode.dev/v1/mcp`
     - Gemini CLI: `gemini extensions install https://github.com/jordan-gibbs/prosode`
   - Use Cloud Style Playbooks (`get_voice_playbook`, `update_voice_playbook`, `GET`/`PATCH /v1/voices/:id/playbook`, `train_voice(interview_context, custom_rules)`, `save_voice_edit(playbook_rule)`).
2. **If the user wants to self-host on their own GPU (24GB+ CUDA or experimental 8GB+ Low-VRAM)**:
   - Install dependencies: `pip install -r engine/requirements.txt`
   - Verify CPU tests pass: `pytest engine/test_backend.py engine/test_v2_engine_local.py engine/test_craft_and_reroll.py engine/test_eu_cleanroom.py -v`
   - Clean samples: `python engine/prosode_cli.py clean samples.jsonl`
   - Train V2 pure-user LoRA + Playbook: `python engine/prosode_cli.py train --voice my_style --samples samples.jsonl --output ./adapters/my_style` (add `--low-vram --gguf --llamacpp-dir /path/to/llama.cpp` for 8GB GPUs)
   - Inspect distilled Playbook: `python engine/prosode_cli.py playbook --adapter ./adapters/my_style`
   - Serve locally: `python engine/prosode_cli.py serve --port 8000` (add `--backend llamacpp` for 8GB GPUs)
   - Draft in style: `python engine/prosode_cli.py draft --adapter ./adapters/my_style --notes "- I cut GPU spend 70%\n- Our cold boot is now 18s" --return-candidates 2`
3. **If the user wants to self-host the full Cloudflare Worker SaaS / team control plane**:
   - Follow `server/SECRETS_CHECKLIST.md` starting from `server/wrangler.example.jsonc` (public defaults `Qwen/Qwen3.5-9B-Base` and `Qwen/Qwen3.5-35B-A3B`).

## Engineering Invariants (Do Not Break)

1. **Dual-Engine Base Models**: Standard uses pure pre-RLHF `Qwen/Qwen3.5-9B-Base` (or `google/gemma-4-E4B`; never `-Instruct`/`-Chat`/`-it`); Pro 35B uses `Qwen/Qwen3.5-35B-A3B` FP8 MoE with `<think>` planning.
2. **100% Pure-User Training (`prosode_v2_pure_user`)**: Keep zero generic default-tone dilution, 30% shuffled bullet-order synthesis, 2x `voice_edit` upsampling (never 4x double-counted), and adaptive step budgeting (~45-60s GPU training on Standard 9B).
3. **Framing Locks & Zero-Fluff Agent Guardrails**:
   - Load `get_voice_playbook` first and pass naked choppy 5-12 word telegraphic fragments in `notes` (`target_words` ~1.0x-1.4x note words on 9B; zero meta-intros/outros, zero unprompted colons/semicolons, zero AI contrast templates).
   - Lock framing via explicit params (`person`, `audience`, `tense`, `goal`, `register`, `no_anecdotes`, `strict`, `sentence_audit`, `protected_spans`, `banned_strings`, `avoid`) and include an explicit subject (`I`, `you`, `they`, `@handle`, or exact name) on every bullet.
   - Define unfamiliar names/jargon in `glossary`, keep formats strictly separate per writing style, and keep markdown tables/code blocks/headings verbatim outside `draft_in_voice`.
   - Pass `return_candidates: 2-4` (4 for non-English) and run Pre-Delivery Editorial QA (`faithfulness.issues`, `warnings`, `sentence_audit`, `unsupported_sentences`): use `$0` edge `revise_in_voice(mode="atomic")` (1-4 word micro-patches + slop/filler deletion via `replace: ""`) or `delete_sentences` (supports batch `drafts`), and `mode="reroll_span"` with positive `replacement_facts` for whole clauses or sentences. Never rewrite whole clauses/sentences with the calling frontier LLM.
4. **Verification**:
   - After editing `engine/`: `pytest engine/test_backend.py engine/test_v2_engine_local.py engine/test_craft_and_reroll.py engine/test_eu_cleanroom.py -v`
   - After editing `server/`: run all 6 suites (`node server/test_mcp_v2.mjs`, `node server/test_oauth_and_retrain.mjs`, `node server/test_playbook_v2.mjs`, `node server/test_auth_linking.mjs`, `node server/test_worker_daytona.mjs`, `node server/test_seo_aeo.mjs`).
