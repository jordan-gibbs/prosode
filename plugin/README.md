# Prosode Plugin for Claude (`v0.6.0`)

With Prosode, you can connect Claude to your private two-layer writing-style prose renderer: a **100% pure-user Dual-Engine LoRA** (**Standard 9B** `Qwen/Qwen3.5-9B-Base` for fast daily emails/posts + **Prosode Pro 35B Thinking** `Qwen/Qwen3.5-35B-A3B` FP8 for long essays and deep rewrites under ONE slug, backed by `DeBERTa-v3` / `mDeBERTa` multilingual NLI) paired with a **Cloud Style Playbook** (auto-distilled post anatomy, verbatim exemplars, and persistent custom rules) across channels like personal emails, Slack replies, PR reviews, newsletters, X replies, X posts, and essays.

## What this plugin includes

- **Remote MCP server** (`https://prosode.dev/v1/mcp`) with browser OAuth 2.1 sign-in (no API key setup required; 1st Standard 9B writing style + `$3` starter credits free; every `$10` extra style trains BOTH Standard 9B + Pro 35B + 1 free Gen-2 retrain; existing pre-launch accounts unlock Pro free via `enable_pro_voice`).
- **Prosode `v0.6.0` skill** (`skills/prosode/SKILL.md`) that guides Claude on onboarding (`train_voice(interview_context, custom_rules)`), keeping formats strictly separate per writing style, loading Cloud Style Playbooks (`get_voice_playbook`, `update_voice_playbook`), explicit framing locks (`tier`, `person`, `audience`, `tense`, `goal`, `register`, `no_anecdotes`, `strict`, `sentence_audit`, `protected_spans`, `banned_strings`, `avoid`), naked choppy 5-12 word `notes`, Pre-Delivery Editorial QA via `revise_in_voice` (`$0` edge `atomic` / `delete_sentences` + `reroll_span` with positive `replacement_facts`), and saving edits + `playbook_rule` entries for Generation 2+ retraining.

## Workspace scope and deletions

Your workspace determines what Prosode tools can do: they can create, upgrade (`enable_pro_voice`), and retrain writing styles in your workspace, read and update Cloud Style Playbooks, save your edits, and use your data to train private writing-style adapters. You can also permanently delete any custom writing style and its associated adapter weights inside your workspace (using the `delete_voice` tool). Prosode does not send emails, publish posts, process payments, or modify external accounts.

## Links

- Website: https://prosode.dev
- Documentation: https://prosode.dev/docs
- Support: https://prosode.dev/support
- Privacy policy: https://prosode.dev/privacy
