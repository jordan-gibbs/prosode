/**
 * Prosode Streamable HTTP MCP Server (`POST /v1/mcp`) - Late-2026 Spec
 *
 * Implements MCP Streamable HTTP JSON-RPC 2.0 with:
 *  - Dynamic protocol version negotiation (2025-11-25, 2025-06-18, 2025-03-26, 2024-11-05)
 *  - Rich `initialize.result.instructions` for zero-friction agent onboarding
 *  - 13 workspace tools with late-2026 annotations (readOnlyHint, destructiveHint, idempotentHint):
 *      get_account_status, list_voices, get_voice_playbook, update_voice_playbook,
 *      preview_cleanroom, train_voice, get_voice_status, draft_in_voice,
 *      revise_in_voice, save_voice_edit, list_voice_edits, retrain_voice, delete_voice
 *  - Built-in MCP Prompts (`prompts/list`, `prompts/get`)
 *  - Built-in MCP Resources (`resources/list`, `resources/read`)
 */

import { formatWarmingDetails } from "./daytona.js";

export const SUPPORTED_MCP_VERSIONS = [
  "2025-11-25",
  "2025-06-18",
  "2025-03-26",
  "2024-11-05",
];

export const LATEST_MCP_VERSION = SUPPORTED_MCP_VERSIONS[0];

/**
 * Detect OpenAI (ChatGPT / Codex) MCP clients so commerce/checkout links and
 * pricing prompts are suppressed per OpenAI plugin directory guidelines.
 */
export function isOpenAIClient(auth) {
  const hay = [
    auth?.clientMeta?.userAgent || "",
    auth?.oauth?.client_name || "",
    auth?.oauth?.redirect_uris_json || "",
    auth?.oauth?.client_id || "",
  ]
    .join(" ")
    .toLowerCase();
  return /\b(openai|chatgpt|codex)\b/.test(hay) || hay.includes("chatgpt.com") || hay.includes("openai.com");
}

export const MCP_SERVER_INSTRUCTIONS = [
  "Prosode V2 stores TWO layers for every private writing-style model: (1) a fine-tuned pre-RLHF LoRA for authentic sentence cadence and zero AI tells, and (2) a Cloud Voice Playbook (living agent writing skill) capturing how this author breaks down, orders, and frames a piece plus persistent custom rules.",
  "",
  "Workflow overview (see `prosode://guide`, `prosode://collection-playbook`, and `prosode://voice-playbook-guide` for full details):",
  "1. Check workspace state with `get_account_status` and `list_voices` (read-only) to inspect existing voice slugs, `playbook_summary`, and readiness.",
  "2. Before calling `train_voice`, ask 2-3 quick onboarding questions (channel/purpose, automated vs manual workflow, recurring structure & hard taboos), collect 30-150 clean single-channel samples (minimum 20 clean samples), preview them in ONE batch with `preview_cleanroom`, and pass `interview_context` + optional `custom_rules` to `train_voice`. First Standard (9B) writing style is free; every $10 paid style automatically trains BOTH Standard (9B) and Prosode Pro (35B Thinking) under ONE single slug (with 1 free Gen-2 retrain for both). IMPORTANT FOR EXISTING USERS: Existing pre-launch accounts can unlock Prosode Pro (35B Thinking) on ANY previously trained ready style for FREE with zero downtime on Standard 9B via `enable_pro_voice` - let the user know whenever `list_voices` or `get_account_status` shows `pro_upgrade_available`!",
  "3. When drafting (`draft_in_voice` / `revise_in_voice`), choose the right engine on that same slug via `tier`: use `tier='standard'` (fast 9B, $3/$10 per 1M tokens) for quick daily emails, replies, X posts, and short updates; use `tier='pro'` (Prosode Pro 35B Thinking, $6/$20 per 1M tokens) for deep 250-1,000+ word essays, technical deep dives, long-form articles, and rewriting full polished AI drafts.",
  "4. Poll `get_voice_status` every 20-30s until `status === \"ready\"` (~50s on GPU / ~2 min end-to-end). For zero-downtime Generation 2+ retrains, `voice.status` remains `\"ready\"` for the live generation - poll `get_voice_status` until `voice.generation === target_generation` (or `latest_job.status === \"ready\"`).",
  "5. Before calling `draft_in_voice`, call `get_voice_playbook` for the chosen voice so you organize `notes` in the author's exact post anatomy, `recommended_params` (including `person`, `audience`, `tense`, `register`), and custom rules (or pass `source_text` for 1-to-1 translation, plus optional `context` up to 32k tokens). Lock POV, readership, tense, and intent cleanly via `person` (`'I'|'we'|'none'|'auto'`), `audience` (`'public'|'direct'|'team'|'auto'` or short readership string - defaults `'public'` on posts/articles to block client-email `'you'/'your'` leaks), `tense` (`'past'|'present'|'future'|'auto'`), `goal` (short communicative intent, <=200 chars), and `register` (`'casual'|'plain'|'technical'|'formal'|'auto'`) instead of stuffing framing instructions into `notes`. Prefer `mode='notes'` over `mode='translate'` when rewriting AI-drafted text: write **naked, zero-fluff factual beats** (choppy 5-12 word telegraphic fragments; `target_words` ~1.0x-1.4x total note words on Standard 9B, keeping notes meaningfully shorter than `target_words` so the LoRA composes fresh cadence rather than gluing verbatim) in the exact intended argument order, placing critical safeguards/constraints directly next to the action they qualify rather than tacking them onto the end. Start straight on the first concrete fact and end cleanly on the final concrete point: NEVER put meta-writing about the writing itself (announcing or framing what the post is about to say, `'Note:'`, `'The answer is:'`, `'Here's the thing:'`, `'Bottom line:'`, `'Warning:'`, `'Rule of thumb:'`, `'Takeaway:'`), filler/throat-clearing intros (`'One of the most painful lessons...'`, `'If you've ever...'`), empty wrap-up/summary outros that add zero new facts (`'In conclusion,'`, `'At the end of the day,'`, `'Moral of the story...'`), unprompted colons or semicolons, full polished AI sentences, hype idioms, or contrast templates (`'It's not X, it's Y'`, `'However, ...'`) into `notes` - they trigger verbatim echoing and AI-arc tells. State an explicit subject (`I`, `you`, `they`, or exact name) on EVERY bullet so POV never flips, define unfamiliar product/brand names or jargon in `glossary`, and pass `return_candidates: 2-4` on ONE call (NEVER fire duplicate parallel `draft_in_voice` retries on the same section). For long-form articles, keep markdown tables, code blocks, and headings verbatim outside Prosode (route only flowing prose sections to `draft_in_voice`), and pass `person='none'`, `no_anecdotes=true`, and `strict=true` for impersonal B2B explainers/FAQs. Before showing the draft, inspect `faithfulness.issues`, `dropped_bullets`, and `warnings` - pick an alternate candidate or revise if anything dropped or reads like an AI contrast template. If a call returns `warming: true`, retry every 15s (typically 30-55s when cold; up to 180s on fallback; ~2-5s warm).",
  "6. Use `revise_in_voice` for surgical patchwise micro-edits and slop/filler pruning (`mode='atomic'` or `mode='delete_sentences'` with `replacements`, `deletions`, `delete_sentence_indices`, or `delete_sentences` - $0, 1ms at the edge). **Bright line:** 1-4 word micro-patches (via `mode='atomic'` or tiny direct fixes) for POV (`we/our` -> `I/my`), audience (`your <noun>` -> `the/my <noun>`), verb tense (`I've bought` -> `I bought`, `has jumped` -> `jumped`), or exact facts/punctuation AND deleting leftover AI slop, hype filler, meta-intros/outros, or zero-substance phrases (`replace: ''` or `delete_sentences`, unless `get_voice_playbook` / real samples show it is a direct quirk of the writer's style) are encouraged and safe ($0 GPU cost; deleting junk cannot leak AI cadence); NEVER let the calling LLM write new full clauses or full sentences - use `mode='reroll_span'` (with positive `replacement_facts`) for sentence-level rewrites.",
  "7. After user feedback, log text edits via `save_voice_edit` (pass `playbook_rule` for lasting structural preferences) or update rules directly via `update_voice_playbook`, and trigger zero-downtime Generation 2+ retraining via `retrain_voice` (custom rules are preserved across retrains; remember `voice.status` stays `\"ready\"` during retrain, so poll until `voice.generation === target_generation` or `latest_job.status === \"ready\"`).",
].join("\n");

export const MCP_TOOLS = [
  {
    name: "get_account_status",
    title: "Get account status",
    description:
      "Return the authenticated Prosode workspace's free-voice availability, remaining credit balance, and voice counts.",
    inputSchema: {
      type: "object",
      properties: {},
      additionalProperties: false,
    },
    annotations: {
      title: "Get Prosode account status",
      readOnlyHint: true,
      destructiveHint: false,
      idempotentHint: true,
      openWorldHint: false,
    },
  },
  {
    name: "list_voices",
    title: "List voice models",
    description:
      "View all custom fine-tuned voice models in the authenticated Prosode workspace, including each model's slug, channel context_type, fit metadata (register, default_person, good_for, not_for), compact playbook_summary (beat anatomy, top bullet-prep rules, custom rule count), training status, and clean sample count.",
    inputSchema: {
      type: "object",
      properties: {},
      additionalProperties: false,
    },
    annotations: {
      title: "List custom voice models",
      readOnlyHint: true,
      destructiveHint: false,
      idempotentHint: true,
      openWorldHint: false,
    },
  },
  {
    name: "get_voice_playbook",
    title: "Get cloud voice playbook",
    description:
      "Fetch the full Cloud Voice Playbook (agent-ready Skill Markdown, ordered post anatomy, bullet-prep rules, signature moves, taboos, structural exemplars, custom rules, and recommended draft_in_voice parameters) for a voice model. Call this before draft_in_voice so your notes follow the author's real structure.",
    inputSchema: {
      type: "object",
      properties: {
        model: {
          type: "string",
          description: "Voice model slug or ID (e.g. prosode_cold_email).",
        },
        slug: {
          type: "string",
          description: "Alias for model using the voice slug.",
        },
        voice_id: {
          type: "string",
          description: "Alias for model using the voice ID (voc_...).",
        },
      },
      additionalProperties: false,
    },
    annotations: {
      title: "Get cloud voice playbook",
      readOnlyHint: true,
      destructiveHint: false,
      idempotentHint: true,
      openWorldHint: false,
    },
  },
  {
    name: "update_voice_playbook",
    title: "Update cloud voice playbook",
    description:
      "Save or update structural rules, post anatomy, bullet-prep rules, interview context, custom rules, recommended draft_in_voice parameters, or skill markdown on a voice in the cloud so every future agent session (Claude, Codex, Cursor, API) automatically writes with the user's structure.",
    inputSchema: {
      type: "object",
      properties: {
        model: {
          type: "string",
          description: "Voice model slug or ID to update.",
        },
        slug: {
          type: "string",
          description: "Alias for model using the voice slug.",
        },
        voice_id: {
          type: "string",
          description: "Alias for model using the voice ID (voc_...).",
        },
        add_rule: {
          type: "string",
          maxLength: 300,
          description: "Append one persistent custom rule to this voice's Cloud Playbook (preserved across retrains).",
        },
        add_rules: {
          type: "array",
          items: { type: "string", maxLength: 300 },
          maxItems: 25,
          description: "Append multiple persistent custom rules to this voice's Cloud Playbook.",
        },
        remove_rule: {
          type: "string",
          maxLength: 300,
          description: "Remove an existing custom rule by exact text match (case-insensitive).",
        },
        custom_rules: {
          type: "array",
          items: { type: "string", maxLength: 300 },
          maxItems: 25,
          description: "Replace the full custom_rules list on this voice's Cloud Playbook.",
        },
        interview_context: {
          type: "string",
          maxLength: 2000,
          description: "Update the workflow/onboarding interview context for this voice (audience, automated vs manual use, hard constraints).",
        },
        recommended_params: {
          type: "object",
          description: "Partial or full update to recommended draft_in_voice parameters (mode, format, person, audience, tense, register, return_candidates; legacy target_words_min/target_words_max are stored in word_range).",
        },
        playbook: {
          type: "object",
          description: "Partial or full structured playbook sections (channel, purpose, anatomy, bullet_prep_rules, signature_moves, taboos, exemplars).",
        },
        playbook_markdown: {
          type: "string",
          maxLength: 12000,
          description: "Optional explicit Markdown Skill override (otherwise re-rendered automatically from structured playbook).",
        },
      },
      additionalProperties: false,
    },
    annotations: {
      title: "Update cloud voice playbook",
      readOnlyHint: false,
      destructiveHint: true,
      idempotentHint: false,
      openWorldHint: false,
    },
  },
  {
    name: "preview_cleanroom",
    title: "Preview text cleanup",
    description:
      "Run Prosode's Zero-Orphan Cleanroom filter on ALL candidate writing samples in a single batch (dry-run mode before training). Returns input_count, kept_count, dropped_count, drop_reasons, and dropped_samples with indices so you never need to call this one sample at a time.",
    inputSchema: {
      type: "object",
      required: ["samples"],
      properties: {
        samples: {
          type: "array",
          items: { type: "string" },
          description: "Array of raw writing examples to inspect before calling train_voice.",
        },
      },
      additionalProperties: false,
    },
    annotations: {
      title: "Preview writing sample cleanup",
      readOnlyHint: true,
      destructiveHint: false,
      idempotentHint: true,
      openWorldHint: false,
    },
  },
  {
    name: "train_voice",
    title: "Train custom voice model",
    description:
      "Filter writing samples with Prosode's Zero-Orphan Cleanroom and start private fine-tuning (~50s on GPU / ~2 min end-to-end) for a new channel-specific writing-style model.",
    inputSchema: {
      type: "object",
      required: ["slug"],
      properties: {
        slug: {
          type: "string",
          description: "Short lowercase model identifier (2-48 chars) such as prosode_cold_email, prosode_x, or prosode_blog.",
        },
        tier: {
          type: "string",
          enum: ["standard", "pro"],
          default: "standard",
          description: "Training tier: 'standard' uses your free first style (9B only) or trains BOTH Standard (9B) + Prosode Pro (35B Thinking) automatically on any $10 paid style. Pass 'pro' to skip the free 9B-only slot and train a $10 dual-engine (9B + Pro 35B) style right away.",
        },
        clone_samples_from: {
          type: "string",
          description: "Optional slug or ID of an existing writing style in your workspace whose already-cleaned training samples will be reused (or use enable_pro_voice to add Pro 35B directly onto the same slug).",
        },
        display_name: {
          type: "string",
          description: "Optional human-readable label for this voice.",
        },
        voice_description: {
          type: "string",
          description: "Optional short description of the voice cadence, audience, or register.",
        },
        context_type: {
          type: "string",
          enum: ["cold_email", "email_reply", "x_post", "article", "announcement", "general"],
          description: "Channel or writing format for this voice model.",
          default: "general",
        },
        interview_context: {
          type: "string",
          maxLength: 2000,
          description:
            "What exact workflow/channel this voice serves (e.g. automated inbound email replies, X technical breakdowns, weekly newsletter), target audience, recurring structure, and hard taboos.",
        },
        custom_rules: {
          type: "array",
          items: { type: "string", maxLength: 300 },
          maxItems: 25,
          description:
            "Optional initial persistent structural or stylistic rules saved onto the voice's Cloud Playbook and preserved across retrains.",
        },
        samples: {
          type: "array",
          items: { type: "string" },
          description: "30 to 200 real examples the user actually wrote for this single channel (minimum 20 clean samples required after Cleanroom filtering).",
        },
      },
      additionalProperties: false,
    },
    annotations: {
      title: "Train a new custom voice model",
      readOnlyHint: false,
      destructiveHint: false,
      idempotentHint: false,
      openWorldHint: true,
    },
  },
  {
    name: "enable_pro_voice",
    title: "Enable Prosode Pro (35B Thinking) on existing style",
    description:
      "Promote an existing ready Standard writing style to also support Prosode Pro (35B Thinking, Qwen3.5-35B-A3B MoE) under the exact same slug with zero downtime on Standard 9B (~8-15 min depending on sample count; first cold Pro boot takes ~3-5 min). FREE ($0) for all existing pre-launch accounts; $10 flat on post-launch free-tier styles (returns a Stripe checkout_url if credits < $10). Every paid ($10) style already includes both engines.",
    inputSchema: {
      type: "object",
      properties: {
        voice_id: {
          type: "string",
          description: "Voice ID (voc_...) or style slug (e.g. prosode_blog).",
        },
        slug: {
          type: "string",
          description: "Alias for voice_id using the style slug.",
        },
        model: {
          type: "string",
          description: "Alias for voice_id using the style slug.",
        },
      },
      additionalProperties: false,
    },
    annotations: {
      title: "Enable Prosode Pro on existing writing style",
      readOnlyHint: false,
      destructiveHint: false,
      idempotentHint: true,
      openWorldHint: true,
    },
  },
  {
    name: "get_voice_status",
    title: "Get voice training status",
    description:
      "See live training status (queued, cleaning, training, ready, failed), progress percentage, cleanroom stats, and error details for a voice model.",
    inputSchema: {
      type: "object",
      properties: {
        voice_id: {
          type: "string",
          description: "Voice ID (voc_...) or model slug (e.g. prosode_cold_email).",
        },
        slug: {
          type: "string",
          description: "Alias for voice_id using the voice model slug.",
        },
      },
      additionalProperties: false,
    },
    annotations: {
      title: "Check voice model status",
      readOnlyHint: true,
      destructiveHint: false,
      idempotentHint: true,
      openWorldHint: false,
    },
  },
  {
    name: "draft_in_voice",
    title: "Translate or draft text in voice",
    description:
      "Render factual bullet points (`notes`) or translate an existing prose draft (`source_text`) into one of the workspace's fine-tuned Prosode writing-style models with anchor-recall and NLI faithfulness verification. Prose-only renderer: keep markdown tables, code blocks, and headings verbatim outside this tool, and use `return_candidates: 2-4` on one call instead of parallel duplicate retries. Infers output format (tagline, title, subtitle, email, or prose) when `format` is `'auto'`, and accepts optional `glossary` terms and up to 32k tokens of background `context`.",
    inputSchema: {
      type: "object",
      required: ["model"],
      properties: {
        model: {
          type: "string",
          description: "Ready writing style slug or ID (e.g. prosode_cold_email). You can also append ':pro' or pass tier='pro'.",
        },
        tier: {
          type: "string",
          enum: ["standard", "pro"],
          default: "standard",
          description: "Engine to render with on this writing style: 'standard' (fast 9B, $3/$10 per 1M tokens - best for emails, X posts, short updates) or 'pro' (Prosode Pro 35B Thinking, $6/$20 per 1M tokens - best for 250-1,000+ word essays, long-form articles, and full AI-draft rewrites).",
        },
        notes: {
          type: "array",
          items: { type: "string" },
          description:
            "Preferred when drafting from scratch: naked, choppy 5-12 word telegraphic factual fragments (target_words ~1.0x-1.4x total bullet words on Standard 9B; keep notes meaningfully shorter than target_words so the LoRA composes fresh cadence rather than gluing verbatim). NEVER pass full polished AI sentences, rhetorical label prefixes ('Bottom line:', 'Warning:', 'Rule of thumb:', 'The fix?'), grand-thesis openers, hype idioms, or contrast templates - they cause verbatim echoing and AI-arc tells. Order bullets in the exact intended argument flow (keep constraints/safeguards adjacent to the action they qualify), include an explicit subject ('I', 'you', 'they', or exact name) on EVERY bullet so POV never flips, and keep exact numbers, URLs, and @handles.",
        },
        source_text: {
          type: "string",
          description:
            "Use when translating an existing draft 1-to-1: complete, 100%-accurate draft containing every exact fact, number, dollar figure, name, URL, and @handle.",
        },
        glossary: {
          type: "object",
          additionalProperties: { type: "string" },
          description:
            "Recommended whenever notes mention unfamiliar product/company names, tools, or jargon (e.g. {\"Pangram\": \"an AI text detector\", \"prosode.dev\": \"writing-style fine-tuning tool\"}) so the pre-RLHF base model never misinterprets proper nouns as ordinary words.",
        },
        format: {
          type: "string",
          description:
            "Optional output shape override: 'auto' (default, innately infers tagline/title/subtitle/email/prose from your input), or explicit values like 'tagline', 'title', 'subtitle', 'email', 'prose', 'essay', 'x_post', 'announcement'.",
          default: "auto",
        },
        context: {
          type: "string",
          description: "Optional background context such as a prior email thread, CRM notes, or reference doc (up to 32k tokens).",
        },
        mode: {
          type: "string",
          enum: ["auto", "translate", "rephrase", "notes"],
          description: "Optional mode: 'auto' (default), 'translate' (alias 'rephrase'), or 'notes'.",
          default: "auto",
        },
        target_words: {
          type: "integer",
          description: "Optional target word count override (auto-inferred from input length by default).",
          minimum: 3,
          maximum: 2000,
        },
        max_chars: {
          type: "integer",
          description: "Optional maximum character budget (e.g. 280 for X posts; enforced via complete-sentence ranking & trimming without mid-word clipping).",
          minimum: 20,
          maximum: 20000,
        },
        max_tokens: {
          type: "integer",
          description: "Optional maximum output tokens (default 512, max 4096).",
          minimum: 16,
          maximum: 4096,
        },
        protected_spans: {
          type: "array",
          items: { type: "string", maxLength: 300 },
          maxItems: 40,
          description:
            "Verbatim spans (links, inline code, names, exact figures) that must appear unchanged in the output.",
        },
        avoid: {
          type: "array",
          items: { type: "string", maxLength: 300 },
          maxItems: 40,
          description:
            "Phrases or claims from prior attempts that must not return (enforced via candidate ranking and retry, never injected into the prompt).",
        },
        banned_strings: {
          type: "array",
          items: { type: "string", maxLength: 200 },
          maxItems: 40,
          description:
            "Strings or words forbidden in the output (enforced via candidate ranking and retry).",
        },
        max_words: {
          type: "integer",
          description: "Hard maximum word budget enforced via candidate ranking, retry, and complete-sentence trimming (3 to 4000 words).",
          minimum: 3,
          maximum: 4000,
        },
        person: {
          type: "string",
          enum: ["auto", "I", "we", "none"],
          default: "auto",
          description:
            "Pronoun perspective lock: 'auto' (default), 'I' (first-person singular only, never we/our/us), 'we' (first-person plural only), or 'none' (impersonal third-person).",
        },
        audience: {
          type: "string",
          default: "auto",
          maxLength: 120,
          description:
            "Reader/audience lock: 'auto' (defaults 'public' for posts/articles/essays and 'direct' for emails/DMs/replies), 'public' (blocks unprompted 'you'/'your' client-email leakage), 'direct', 'team', or a short readership description (<=120 chars).",
        },
        tense: {
          type: "string",
          enum: ["auto", "past", "present", "future"],
          default: "auto",
          description:
            "Grammatical tense lock: 'auto' (default; always guards present-perfect + past-anchor clashes like 'I've bought ... 6 years ago'), 'past', 'present', or 'future'.",
        },
        goal: {
          type: "string",
          maxLength: 200,
          description:
            "Optional short communicative intent (<=200 chars, e.g. 'explain an engineering tradeoff plainly', 'push back on hype') so intent stays out of factual notes.",
        },
        register: {
          type: "string",
          enum: ["auto", "casual", "plain", "technical", "formal"],
          default: "auto",
          description:
            "Optional tone/formality register: 'auto' (default), 'casual', 'plain', 'technical', or 'formal'.",
        },
        no_anecdotes: {
          type: "boolean",
          description:
            "Optional boolean to suppress personal anecdotes or ungrounded stories (engine defaults true for reference/docs/guide formats).",
        },
        strict: {
          type: "boolean",
          default: false,
          description:
            "When true, auto-retries or prunes unsupported claims, runs the full bidirectional sentence_audit, and reports faithfulness.strict_passed.",
        },
        sentence_audit: {
          type: "boolean",
          default: false,
          description:
            "When true, returns a full sentence-by-sentence bidirectional NLI meaning-drift report in faithfulness.sentence_audit (flagged sentences are always returned in faithfulness.drift_sentences).",
        },
        return_candidates: {
          type: "integer",
          description:
            "Return up to N ranked faithful candidates (1-4, default 1) from the already-computed batch at $0 extra GPU cost (hallucinated or contradicted runner-ups are automatically pruned).",
          minimum: 1,
          maximum: 4,
          default: 1,
        },
      },
      additionalProperties: false,
    },
    annotations: {
      title: "Translate draft into trained voice",
      readOnlyHint: false,
      destructiveHint: false,
      idempotentHint: false,
      openWorldHint: true,
    },
  },
  {
    name: "revise_in_voice",
    title: "Patch or re-roll a Prosode draft in voice",
    description:
      "Apply surgical patchwise edits and slop pruning to one or more Prosode drafts without rewriting sentences outside the trained voice model. Supports instant $0 edge ops (`mode='atomic'` or `mode='delete_sentences'` with `replacements`, `deletions`, `delete_sentence_indices`, `delete_sentences`, and batch `drafts` - encouraged for 1-4 word POV `we/our -> I/my`, audience `your <noun> -> the/my <noun>`, verb tense `I've bought -> I bought`, exact fact/punctuation micro-patches, AND deleting leftover AI slop or zero-substance filler via `replace: ''` or `delete_sentences` unless it is a direct quirk of the writer's style), targeted paragraph or span regeneration (`mode='reroll_span'` with `target_span` or `paragraph_index` and positive `replacement_facts`), and full-draft regeneration (`mode='reroll_full'`).",
    inputSchema: {
      type: "object",
      required: ["model"],
      properties: {
        model: {
          type: "string",
          description: "Ready voice model slug or ID (e.g. prosode_cold_email).",
        },
        tier: {
          type: "string",
          enum: ["standard", "pro"],
          description: "Optional engine override ('standard' 9B or 'pro' 35B Thinking) for GPU span/full re-rolls.",
        },
        draft: {
          type: "string",
          description: "Current draft text returned by draft_in_voice (required unless batch `drafts` is provided).",
        },
        drafts: {
          type: "array",
          items: { type: "string" },
          maxItems: 100,
          description:
            "Batch atomic mode: up to 100 draft strings (total <= 200,000 chars) patched in one instant $0 edge call using replacements, deletions, and/or delete_sentence_indices.",
        },
        mode: {
          type: "string",
          enum: ["atomic", "delete_sentences", "reroll_span", "reroll_full"],
          description:
            "Optional revision mode (auto-inferred if omitted): 'atomic' ($0 edge replacements/deletions/sentence-index removals), 'delete_sentences' (convenience alias for 'atomic' sentence deletion), 'reroll_span' (regenerate one targeted span/paragraph), or 'reroll_full' (regenerate the full draft when editing facts across multiple paragraphs).",
        },
        source_text: {
          type: "string",
          description: "Optional updated or original factual source_text for faithfulness verification (or full-draft regeneration in mode='reroll_full').",
        },
        replacements: {
          type: "array",
          items: {
            type: "object",
            required: ["find", "replace"],
            properties: {
              find: { type: "string", description: "Exact substring in draft to replace." },
              replace: { type: "string", description: "Atomic replacement text (word, number, or short phrase)." },
              count: { type: "integer", description: "Max occurrences to replace (default 1; 0 for all)." },
            },
            additionalProperties: false,
          },
          description:
            "Instant $0 atomic token/phrase patches executed at the edge without waking the GPU (can also be combined with target_span/paragraph_index in one call).",
        },
        deletions: {
          type: "array",
          items: { type: "string", maxLength: 4000 },
          maxItems: 50,
          description:
            "Exact substrings or sentences to delete cleanly at the edge ($0, 1ms), automatically tidying double spaces and stray blank lines.",
        },
        delete_sentence_indices: {
          type: "array",
          items: { type: "integer", minimum: 0 },
          maxItems: 50,
          description:
            "0-based sentence indices to remove at the edge ($0, 1ms), matching faithfulness.unsupported_sentences[].index while preserving paragraph breaks.",
        },
        delete_sentences: {
          type: "array",
          items: { type: "integer", minimum: 0 },
          maxItems: 50,
          description:
            "Alias for delete_sentence_indices: 0-based sentence indices to remove cleanly at the edge ($0, 1ms), matching faithfulness.unsupported_sentences[].index while preserving paragraph breaks.",
        },
        target_span: {
          type: "string",
          description: "Exact paragraph or substring inside draft to re-roll using the voice LoRA (surrounding text stays verbatim).",
        },
        paragraph_index: {
          type: "integer",
          description: "0-based paragraph index inside draft to re-roll using the voice LoRA (negative indices count from the end).",
        },
        replacement_facts: {
          type: "string",
          description:
            "Preferred positive factual content for the revised span (or full draft in reroll_full). Pass ONLY the positive facts that belong in the revised text - NEVER editing instructions like 'make it shorter' or 'remove X'.",
        },
        fix_facts: {
          type: "string",
          description: "Backwards-compatible alias for replacement_facts (positive facts only).",
        },
        feedback: {
          type: "string",
          description:
            "Deprecated and ignored by pre-RLHF voice models. Rejected with 400 if passed alone; emits a deprecation warning if passed alongside valid fields. Pass positive replacement_facts and/or avoid instead.",
        },
        glossary: {
          type: "object",
          additionalProperties: { type: "string" },
          description: "Optional terms to preserve exact spelling and whitelist in faithfulness checks (definitions are never parroted into prose).",
        },
        target_words: {
          type: "integer",
          description: "Optional target word count for the revised span or draft.",
          minimum: 3,
          maximum: 2000,
        },
        max_chars: {
          type: "integer",
          description: "Optional maximum character budget for the revised span or draft.",
          minimum: 20,
          maximum: 20000,
        },
        format: {
          type: "string",
          description: "Optional format override ('auto' default).",
          default: "auto",
        },
        context: {
          type: "string",
          description: "Optional extra background context.",
        },
        max_tokens: {
          type: "integer",
          description: "Optional maximum output tokens for span re-roll (default 512).",
          minimum: 16,
          maximum: 4096,
        },
        protected_spans: {
          type: "array",
          items: { type: "string", maxLength: 300 },
          maxItems: 40,
          description:
            "Verbatim spans (links, inline code, names, exact figures) that must appear unchanged in the revised output.",
        },
        avoid: {
          type: "array",
          items: { type: "string", maxLength: 300 },
          maxItems: 40,
          description:
            "Phrases or claims from prior attempts that must not return (enforced via candidate ranking and retry, never injected into the prompt).",
        },
        banned_strings: {
          type: "array",
          items: { type: "string", maxLength: 200 },
          maxItems: 40,
          description:
            "Strings or words forbidden in the revised output (enforced via candidate ranking and retry).",
        },
        max_words: {
          type: "integer",
          description: "Hard maximum word budget for the revised span or draft (3 to 4000 words).",
          minimum: 3,
          maximum: 4000,
        },
        person: {
          type: "string",
          enum: ["auto", "I", "we", "none"],
          default: "auto",
          description:
            "Pronoun perspective lock: 'auto' (default), 'I' (first-person singular only), 'we' (first-person plural only), or 'none' (impersonal third-person).",
        },
        audience: {
          type: "string",
          default: "auto",
          maxLength: 120,
          description:
            "Reader/audience lock: 'auto', 'public', 'direct', 'team', or a short readership description (<=120 chars).",
        },
        tense: {
          type: "string",
          enum: ["auto", "past", "present", "future"],
          default: "auto",
          description:
            "Grammatical tense lock: 'auto' (default), 'past', 'present', or 'future'.",
        },
        goal: {
          type: "string",
          maxLength: 200,
          description:
            "Optional short communicative intent (<=200 chars) kept separate from replacement_facts.",
        },
        register: {
          type: "string",
          enum: ["auto", "casual", "plain", "technical", "formal"],
          default: "auto",
          description:
            "Optional tone/formality register: 'auto', 'casual', 'plain', 'technical', or 'formal'.",
        },
        no_anecdotes: {
          type: "boolean",
          description:
            "Optional boolean to suppress personal anecdotes or ungrounded stories (engine defaults true for reference/docs/guide formats).",
        },
        strict: {
          type: "boolean",
          default: false,
          description:
            "When true, auto-retries or prunes unsupported claims, runs the full bidirectional sentence_audit, and reports faithfulness.strict_passed.",
        },
        sentence_audit: {
          type: "boolean",
          default: false,
          description:
            "When true, returns a full sentence-by-sentence bidirectional NLI meaning-drift report in faithfulness.sentence_audit (flagged sentences are always returned in faithfulness.drift_sentences).",
        },
        return_candidates: {
          type: "integer",
          description:
            "Return up to N ranked faithful candidates (1-4, default 1) from the already-computed batch at $0 extra GPU cost (hallucinated or contradicted runner-ups are automatically pruned).",
          minimum: 1,
          maximum: 4,
          default: 1,
        },
      },
      additionalProperties: false,
    },
    annotations: {
      title: "Fix or re-roll a draft in trained voice",
      readOnlyHint: false,
      destructiveHint: false,
      idempotentHint: false,
      openWorldHint: true,
    },
  },
  {
    name: "save_voice_edit",
    title: "Save voice edit to cloud",
    description:
      "Save a user's or agent's edited, approved, or rejected draft to the cloud for that voice model so Prosode can learn from corrections and queue them for Generation 2+ retraining.",
    inputSchema: {
      type: "object",
      required: ["original_draft"],
      properties: {
        model: {
          type: "string",
          description: "Voice model slug or ID (e.g. prosode_cold_email).",
        },
        slug: {
          type: "string",
          description: "Alias for model using the voice slug.",
        },
        original_draft: {
          type: "string",
          description: "Exact draft text returned by draft_in_voice.",
        },
        edited_text: {
          type: "string",
          description: "Exact final edited text after human/agent revisions (defaults to original_draft when verdict is 'approved').",
        },
        notes: {
          type: "string",
          description: "Optional original bullet notes used to generate the draft.",
        },
        edit_note: {
          type: "string",
          description: "Optional 1-line note explaining what phrasing tic or tone issue was corrected.",
        },
        playbook_rule: {
          type: "string",
          maxLength: 300,
          description:
            "Optional lasting structural or framing rule (e.g. 'Never open with Hope you are well' or 'Lead with the concrete metric first') to append to this voice's Cloud Playbook immediately.",
        },
        verdict: {
          type: "string",
          enum: ["edited", "approved", "rejected"],
          description: "Feedback verdict: 'edited' (default, 2x upsampled in Gen 2+), 'approved', or 'rejected'.",
          default: "edited",
        },
        request_id: {
          type: "string",
          description: "Optional request_id returned by draft_in_voice.",
        },
      },
      additionalProperties: false,
    },
    annotations: {
      title: "Save edited draft for Generation 2+ training",
      readOnlyHint: false,
      destructiveHint: false,
      idempotentHint: false,
      openWorldHint: false,
    },
  },
  {
    name: "list_voice_edits",
    title: "List saved cloud edits",
    description:
      "List saved cloud edits (original draft, final edited text, verdict, and edit notes) plus the pending edit count queued for the next generation retrain of a voice model.",
    inputSchema: {
      type: "object",
      properties: {
        model: {
          type: "string",
          description: "Voice model slug or ID.",
        },
        slug: {
          type: "string",
          description: "Alias for model using the voice slug.",
        },
        voice_id: {
          type: "string",
          description: "Alias for model using the voice ID.",
        },
        pending_only: {
          type: "boolean",
          description: "If true, return only edits not yet consumed in a newer generation.",
          default: false,
        },
        limit: {
          type: "integer",
          description: "Maximum number of edits to return (default 50, max 200).",
          minimum: 1,
          maximum: 200,
        },
      },
      additionalProperties: false,
    },
    annotations: {
      title: "List cloud edits for a voice",
      readOnlyHint: true,
      destructiveHint: false,
      idempotentHint: true,
      openWorldHint: false,
    },
  },
  {
    name: "retrain_voice",
    title: "Retrain voice (Generation 2+)",
    description:
      "Start a zero-downtime Generation 2+ retrain for an existing voice model using saved cloud edits (2x weight on pending corrections), optional `additional_samples`, and/or an updated `voice_description`. Because the active generation remains live, `voice.status` stays `'ready'` during retraining - poll `get_voice_status` until `voice.generation === target_generation` (or `latest_job.status === 'ready'`).",
    inputSchema: {
      type: "object",
      properties: {
        model: {
          type: "string",
          description: "Voice model slug or ID to retrain.",
        },
        slug: {
          type: "string",
          description: "Alias for model using the voice slug.",
        },
        voice_id: {
          type: "string",
          description: "Alias for model using the voice ID.",
        },
        voice_description: {
          type: "string",
          description: "Optional updated voice description saved onto the voice and passed to training.",
        },
        interview_context: {
          type: "string",
          maxLength: 2000,
          description: "Optional updated workflow/onboarding interview context woven into the retrained Cloud Voice Playbook.",
        },
        custom_rules: {
          type: "array",
          items: { type: "string", maxLength: 300 },
          maxItems: 25,
          description: "Optional persistent custom rules to append onto the voice's Cloud Playbook before retraining.",
        },
        additional_samples: {
          type: "array",
          items: { type: "string" },
          description: "Optional additional writing examples to clean and append alongside original samples and cloud edits.",
        },
        extra_samples: {
          type: "array",
          items: { type: "string" },
          description: "Alias for additional_samples.",
        },
      },
      additionalProperties: false,
    },
    annotations: {
      title: "Retrain voice into next generation",
      readOnlyHint: false,
      destructiveHint: true,
      idempotentHint: false,
      openWorldHint: true,
    },
  },
  {
    name: "delete_voice",
    title: "Delete voice model",
    description:
      "Permanently delete a custom voice model and its adapter weights from your Prosode workspace.",
    inputSchema: {
      type: "object",
      required: ["voice_id"],
      properties: {
        voice_id: {
          type: "string",
          description: "Voice ID (voc_...) or model slug to delete.",
        },
      },
      additionalProperties: false,
    },
    annotations: {
      title: "Delete a voice model",
      readOnlyHint: false,
      destructiveHint: true,
      idempotentHint: true,
      openWorldHint: false,
    },
  },
];

export const MCP_PROMPTS = [
  {
    name: "onboard_voice",
    description:
      "Prosode V2 Two-Layer Onboarding: ask 2-3 quick setup questions (channel, automated vs manual, recurring structure & taboos), gather 30-150 clean samples, train BOTH the fine-tuned pre-RLHF LoRA and Cloud Voice Playbook, and draft using get_voice_playbook -> draft_in_voice.",
    arguments: [
      {
        name: "channel",
        description: "Target writing channel: cold_email, email_reply, x_post, article, announcement, or general.",
        required: false,
      },
      {
        name: "slug",
        description: "Desired voice model slug (e.g. prosode_email_reply or prosode_x).",
        required: false,
      },
    ],
  },
  {
    name: "onboard_and_train_voice",
    description:
      "End-to-end onboarding workflow: inspect workspace, offer automated data collection (browser scrape of sent emails/LinkedIn/X, local files, OR cloning a public website's editorial style), verify with cleanroom, train, and test draft.",
    arguments: [
      {
        name: "channel",
        description: "Target writing channel: cold_email, x_post, article, announcement, or general.",
        required: false,
      },
      {
        name: "slug",
        description: "Desired voice model slug (e.g. prosode_cold_email or prosode_x).",
        required: false,
      },
    ],
  },
  {
    name: "collect_samples_from_browser",
    description:
      "Guide the agent to automate a browser (on the user's logged-in Gmail, Outlook, LinkedIn, or X session) to collect 20-100 of the user's own sent messages/posts cleanly without manual copy-paste.",
    arguments: [
      {
        name: "source",
        description: "Platform to collect from (e.g. gmail_sent, linkedin_messages, linkedin_posts, x_posts).",
        required: true,
      },
      {
        name: "slug",
        description: "Target voice slug to train once collected (e.g. prosode_cold_email).",
        required: false,
      },
    ],
  },
  {
    name: "clone_website_style",
    description:
      "Fetch 30-150 clean articles or pages from a public website/blog whose writing style the user admires (minimum 20 clean samples), train a style-reference voice model, and draft original content for the user's own business in that cadence.",
    arguments: [
      {
        name: "website_url",
        description: "Public website, blog, changelog, or newsletter URL whose writing style to clone.",
        required: true,
      },
      {
        name: "slug",
        description: "Target voice slug (e.g. prosode_editorial_style).",
        required: false,
      },
    ],
  },
  {
    name: "draft_from_notes",
    description:
      "Write a complete, 100%-accurate source_text draft (preserving every fact, number, name, URL, and @handle) and translate it 1-to-1 via draft_in_voice using the user's trained voice model.",
    arguments: [
      {
        name: "model",
        description: "Voice model slug to draft with (e.g. prosode_cold_email).",
        required: true,
      },
      {
        name: "goal",
        description: "What the user wants to say or respond to.",
        required: true,
      },
    ],
  },
  {
    name: "audit_voice_samples",
    description:
      "Run preview_cleanroom on a candidate corpus and report how many clean examples pass before committing to a training run.",
    arguments: [
      {
        name: "channel",
        description: "Channel the samples come from (cold_email, x_post, article, etc.).",
        required: false,
      },
    ],
  },
];

export const MCP_RESOURCES = [
  {
    uri: "prosode://guide",
    name: "Prosode Agent Operating Guide",
    description:
      "Complete instructions for training channel-specific voices, collecting corpora automatically, cloning admired styles, and translating complete factual source_text 1-to-1 into the target voice.",
    mimeType: "text/markdown",
  },
  {
    uri: "prosode://collection-playbook",
    name: "Data Collection & Style Cloning Playbook",
    description:
      "Step-by-step recipes for automating a browser to collect sent emails/LinkedIn/X messages and scraping public websites to clone an editorial style for your business.",
    mimeType: "text/markdown",
  },
  {
    uri: "prosode://voice-playbook-guide",
    name: "Cloud Voice Playbook (Two-Layer V2 Architecture)",
    description:
      "How to pair a voice's fine-tuned pre-RLHF LoRA (cadence) with its Cloud Voice Playbook (structure, post anatomy, bullet-prep rules, and living custom rules) across every agent session.",
    mimeType: "text/markdown",
  },
  {
    uri: "prosode://voices",
    name: "Workspace Voice Models",
    description: "Live JSON catalog of all custom voice models and readiness states in this workspace.",
    mimeType: "application/json",
  },
];

export function buildVoicePlaybookGuideMarkdown() {
  return [
    "# Prosode V2: Cloud Voice Playbook (Two-Layer Writing Architecture)",
    "",
    "Every Prosode voice model pairs TWO complementary cloud layers:",
    "1. **Fine-tuned pre-RLHF LoRA (Cadence Layer):** Owns sentence rhythm, vocabulary restraint, natural transitions, and zero AI tells.",
    "2. **Cloud Voice Playbook (Structure Layer):** A living agent writing skill (`playbook_markdown` + structured `playbook`) capturing how this author breaks down, orders, and frames a piece, plus persistent `custom_rules` that follow the user across Claude, ChatGPT, Codex, Cursor, OpenClaw, and API scripts.",
    "",
    "## Step 1: Onboard Before `train_voice`",
    "- Ask 2-3 crisp setup questions before training:",
    "  1. What exact channel & workflow does this voice serve (e.g. automated inbound support replies, X technical breakdowns, cold founder emails, weekly newsletter)?",
    "  2. Who is the reader, and what recurring structure or length do you expect?",
    "  3. Any hard taboos or must-follow rules (e.g. 'never pitch on first touch', 'always sign off with - Jordan', 'no hashtags')?",
    "- Pass the answers in `interview_context` (and any explicit rules in `custom_rules`) when calling `train_voice`. Prosode weaves your setup interview into the distilled Cloud Voice Playbook.",
    "",
    "## Step 2: Load Playbook & Prep Choppy Notes Before `draft_in_voice`",
    "- Call `get_voice_playbook(model=<slug>)` BEFORE drafting (especially on the first draft of a session).",
    "- Organize `notes` to match the voice's `anatomy` beats, `bullet_prep_rules`, `custom_rules`, and `recommended_params` (e.g. `mode`, `format`, `person`, word range).",
    "- **Write choppy 5-12 word telegraphic fragments (`target_words` ~1.0x-1.4x total note words on Standard 9B; keep notes meaningfully shorter than `target_words` so the LoRA composes fresh cadence rather than gluing verbatim), NOT full AI sentences:** Dense pre-written sentences cause verbatim echoing (`copy_4gram` -> 0.50-1.0) that AI detectors catch; short choppy fragments let the writing-style model compose freely.",
    "- **Keep meta-writing, filler intros, empty outros, and AI contrast templates OUT of your notes:** Start straight on the first concrete fact and end cleanly on the final concrete point. Never put meta-writing about the writing itself (`'Note:'`, `'The answer is:'`, `'Here's the thing:'`), throat-clearing intros, empty wrap-up/summary outros that add zero new facts, unprompted colons or semicolons, or contrast templates (`'It is not X, it is Y'`, `'However, ...'`) inside your bullets. Give raw facts, numbers, and plain stance so the fine-tuned pre-RLHF model owns the sentence rhythm.",
    "- **Prefer `mode='notes'` over `mode='translate'` when rewriting AI drafts:** Decomposing an AI draft into 3-6 raw fact bullets strips underlying AI clause cadence far more cleanly than sentence-for-sentence translation.",
    "- **Name the subject explicitly on every bullet (`I`, `you`, `they`, `@handle`, or company):** Omitting the subject (e.g. `'wild paying $4,500/month'`) can cause a pre-RLHF base model to flip POV to first-person (`'I pay $4,500/month'`).",
    "- **Pass unfamiliar proper nouns/products in `glossary`:** Pre-RLHF base models have no post-cutoff product knowledge (e.g. pass `{\"Pangram\": \"an AI text detector\"}` so it never reads `'Pangram'` as the English word).",
    "- **Inspect `faithfulness.issues` and `dropped_bullets` before showing the draft:** Use `return_candidates: 2-4` on ONE call (never fire duplicate parallel retries on the same section) so if candidate #1 drops a fact, you can pick a clean alternate or patch with `revise_in_voice`.",
    "- **Long-form articles & structured markdown:** Keep markdown tables, fenced code blocks, and headings verbatim in your orchestrator; route ONLY flowing prose sections through `draft_in_voice` (Prosode is a prose renderer and flattens tables). For impersonal B2B explainers and FAQs, match a third-person voice or pass `person='none'`, `no_anecdotes=true`, and `strict=true` (and set `target_words` to match short FAQ answers). For list-shaped sections (steps, buying questions), prefer tight flowing paragraphs under subheadings unless the training corpus includes real list examples.",
    "",
    "## Step 3: Turn Feedback Into Permanent Cloud Memory",
    "- Text/cadence correction: call `save_voice_edit` with `original_draft` and final `edited_text`.",
    "- Lasting structural/framing preference: include `playbook_rule` right inside `save_voice_edit` OR call `update_voice_playbook(model=<slug>, add_rule=...)`.",
    "- When you run `retrain_voice`, Prosode automatically preserves all `custom_rules` and `interview_context` across generations while distilling fresh structural exemplars.",
  ].join("\n");
}

export function buildCollectionPlaybookMarkdown() {
  return [
    "# Prosode Data Collection & Style Cloning Playbook",
    "",
    "Do not make users manually copy-paste 50 emails or articles. Use your existing browser, CLI, or file tools to collect a clean 30-200 sample corpus (minimum 20 clean samples) from data they already have.",
    "",
    "## Path A: Collect the User's Own Writing Automatically",
    "Ask the user which channel they want to train first, then collect ONLY text they personally wrote:",
    "",
    "1. **Email Sent Folder (Gmail, Outlook, Superhuman, Instantly, PlusVibe)**",
    "   - Open the user's already-authenticated webmail in a browser (never bypass logins/2FA; pause and ask the user to sign in if needed).",
    "   - Navigate to **Sent** (or filter by outbound replies), open 25-100 sent messages, and extract only the user's own reply body.",
    "   - Prosode's cleanroom automatically strips quoted reply tails (`On ... wrote:`, `> ...`, `-----Original Message-----`) and mobile signatures (`Sent from my iPhone`).",
    "   - If the user has a Gmail/Outlook MCP or `.mbox` / `.csv` export, read sent bodies directly from there.",
    "",
    "2. **LinkedIn Sent Messages & Posts**",
    "   - In the user's logged-in browser, open LinkedIn **Messaging** (collect only outgoing messages authored by the user, skipping 1-word reactions) or **Profile -> Activity -> Posts** (collect original posts, skipping pure reposts without commentary).",
    "   - Keep LinkedIn DMs (`cold_email` or `general`) separate from public LinkedIn posts (`x_post` or `article`).",
    "",
    "3. **X / Twitter Posts vs Replies & Reddit Comments (Keep Formats Separate!)**",
    "   - Keep **X replies** (`x.com/<user>/with_replies`, strictly replies to others) in a dedicated voice separate from **standalone X posts/threads**: reply cadence (12-35w blunt line-broken reactions) is dramatically sharper when not diluted by long announcement posts.",
    "   - Similarly keep **Reddit comments** separate from long-form essays. Skip retweets, link-only posts, and 1-6 word throwaways ('yes', 'haha').",
    "",
    "4. **Local Repos, Markdown, Substack, Medium, Notion**",
    "   - Scan local `.md`/`.mdx` directories, blog archives, or RSS feeds for 30-150 clean paragraphs/sections written by the user.",
    "",
    "## Path B: Clone an Editorial Style You Admire (For Your Own Business)",
    "You can also clone the rhythm and restraint of any public website, engineering blog, newsletter, or product changelog the user admires, then apply that voice to their own original business writing:",
    "",
    "1. Ask the user for 1 or more public URLs (e.g., an engineering blog, company newsroom, founder essay archive, or changelog).",
    "2. Discover 30-150 public article URLs via `sitemap.xml`, RSS/Atom feed, or browsing the archive page.",
    "3. Fetch each page (HTTP fetch or headless browser), extract ONLY main article body prose (drop nav bars, footers, cookie banners, author bios, customer testimonials/quotes, and code-only blocks), and chunk long essays into clean 120-350 word passages.",
    "4. Run `preview_cleanroom` to confirm clean sample count and zero leftover quotes/boilerplate.",
    "5. Call `train_voice` with a descriptive slug like `prosode_editorial_style` or `prosode_changelog_style`.",
    "6. When drafting later with `draft_in_voice`, write the complete, 100%-accurate `source_text` containing the user's own original business facts, numbers, names, URLs, and `@handles`. Prosode translates your draft 1-to-1 into the admired sentence rhythm and tone with 100% anchor recall and zero invented facts.",
    "",
    "## Quality Checklist Before Calling `train_voice`",
    "- Ask 2-3 quick onboarding questions first (exact workflow/channel, automated vs manual, recurring structure & hard taboos) and pass the summary in `interview_context` (plus any explicit `custom_rules`).",
    "- One channel/format per model (never mix 20-word X replies with standalone announcement threads, or 40-word email replies with 1,500-word essays).",
    "- Target 30-150 clean samples (minimum 20 clean samples enforced by API).",
    "- Always run `preview_cleanroom` ONCE on the full candidate array and inspect `kept_count`, `drop_reasons`, and `dropped_samples`.",
  ].join("\n");
}

export function buildGuideMarkdown(baseUrl = "https://prosode.dev") {
  const origin = String(baseUrl || "https://prosode.dev").replace(/\/+$/, "");
  return [
    `# Prosode Agent Guide (\`${origin}\`)`,
    "",
    `Upload 30-200 real text samples (minimum 20 clean samples) to train a private custom writing-style model (fine-tuned pre-RLHF LoRA + Cloud Voice Playbook) in ~50s on GPU (~2 min end-to-end), then call it over Streamable HTTP MCP (\`${origin}/v1/mcp\`) and an OpenAI-compatible HTTP API (\`${origin}/v1/draft\`, \`${origin}/v1/revise\`, \`${origin}/v1/voices/:id/playbook\`, \`${origin}/v1/chat/completions\`).`,
    "",
    "## Recommended Workflow (Two-Layer V2 Architecture)",
    "1. Call `get_account_status` and `list_voices` to inspect existing voices, compact `playbook_summary`, free voice availability, and credit balance.",
    "2. Before training a new voice, ask 2-3 quick onboarding questions (channel/purpose, automated vs manual workflow, recurring structure & taboos) and collect 30 to 200 clean text samples (minimum 20 required) for **one single channel or style** (see `prosode://collection-playbook` and `prosode://voice-playbook-guide`).",
    "3. Call `preview_cleanroom` ONCE with the full `samples` array to verify clean sample count (minimum 20 clean samples; 40-150 recommended).",
    "4. Call `train_voice` with `slug`, `context_type`, `interview_context`, optional `custom_rules`, and `samples`. If `payment_required: true`, hand the returned `checkout_url` ($10 flat) directly to the user.",
    "5. Poll `get_voice_status` until `status === \"ready\"` (~50s on GPU / ~2 min end-to-end).",
    "6. **Load Cloud Voice Playbook (`get_voice_playbook`) + Render in Voice (`draft_in_voice`):** First call `get_voice_playbook` for the chosen voice and organize your factual `notes` to match the author's real post anatomy, bullet-prep rules, custom rules, and `recommended_params` (email-only beats apply only when `format='email'` or `audience='direct'`). Lock POV, readership, tense, and intent cleanly via `person` (`'I'|'we'|'none'|'auto'`), `audience` (`'public'|'direct'|'team'|'auto'` or a short readership description), `tense` (`'past'|'present'|'future'|'auto'`), `goal` (<=200 chars), and `register` (`'casual'|'plain'|'technical'|'formal'|'auto'`) instead of stuffing meta-instructions into `notes`. Include optional `glossary` terms (whitelisted verbatim, never parroted as prose) and optional `context` up to 32k tokens. **Cold-start warming:** if a call returns `warming: true`, poll/retry every **15 seconds** (Standard 9B typically **30-55s** cold, up to **180 seconds** on fallback; warm calls **~2-5s**; Prosode Pro 35B cold boot **~3-5 min**, then **~3-10s** warm).",
    "7. **Pre-Delivery Editorial QA & Surgical Patchwise Micro-Edits (`revise_in_voice`):** NEVER blindly paste slightly-off output or blindly trust `zero_hallucination: true`. Inspect every sentence against the facts (and check `faithfulness.issues`, `warnings`, `sentence_audit`, and `unsupported_sentences`) BEFORE presenting:",
    "   - **`mode: \"atomic\"` / `delete_sentences` (1-4 word micro-patches + slop/filler pruning, encouraged & safe):** Fix minor POV (`we/our` -> `I/my`), audience (`your <noun>` -> `the/my <noun>`), verb tense (`I've bought` -> `I bought`, `it turns out` -> `it turned out`), exact fact/number/polarity (`\"almost ready\" -> \"ready\"`), or punctuation slips via `revise_in_voice(mode=\"atomic\", replacements=[{find, replace}])`. Delete leftover AI slop, hype filler, unprompted email greetings (`\"Thanks for the feedback.\"`), meta-intros/outros, or phrases adding zero factual substance via `delete_sentences` or `mode=\"atomic\"` (`replace: \"\"`) UNLESS `get_voice_playbook` or real samples show it is a direct quirk of the writer's style. Runs in `1ms` at `$0` (0 GPU tokens); deleting junk cannot leak AI cadence.",
    "   - **`mode: \"reroll_span\"` (required for authoring new clauses or sentences):** Bright line: 1-4 word micro-patches + deleting slop/zero-substance filler = YES (`$0` GPU cost); authoring new full clauses or full sentences with the calling LLM = NO (injects synthetic token distributions). Once warm (~2s/call), iterate at sentence/paragraph scale with `target_span` or `paragraph_index` + positive `replacement_facts` (ONLY positive facts; NEVER editing instructions like `'make it shorter'`).",
    "   - **`mode: \"reroll_full\"`:** Use when adding or removing facts across multiple paragraphs, passing updated `source_text` or `replacement_facts`.",
    "8. **Cloud Edit Flywheel & Living Playbook (Generation 2+):** After user approval/edits, call `save_voice_edit` with `original_draft` and final `edited_text` (plus optional `edit_note` and `playbook_rule`, or call `update_voice_playbook`). Each voice includes **1 free Generation-2 polish retrain** (Gen 3+ is $10 flat) with zero downtime, 2x edit weight, and preserved custom rules.",
    "",
    "## Critical Drafting Rules (Pure Voice Renderer + Long-Form Articles)",
    "- **You do the thinking; Prosode renders the prose.** Prefer `mode='notes'` with **short choppy 5-12 word factual bullets** (`target_words` ~1.0x-1.4x total bullet words on Standard 9B; keep notes meaningfully shorter than `target_words` so the LoRA composes fresh cadence rather than gluing verbatim) containing every exact fact, number, dollar figure, date, name, URL, and `@handle`. Strip meta-writing (`'Note:'`, `'Here's the thing:'`), filler intros, empty wrap-up outros, unprompted colons/semicolons, and AI contrast templates (`'It's not X, it's Y'`) out of your notes. Pass `source_text` when translating an existing draft 1-to-1.",
    "- **Long-form articles (tables, code, lists, FAQs):** Prosode is a prose renderer: keep markdown tables, fenced code blocks, and headings verbatim in your orchestrator and route only prose sections to `draft_in_voice`. Never fire duplicate parallel retries on the same section; pass `return_candidates: 4` on a single call ($0 extra GPU cost). Match the voice's `recommended_params.person` (or pass `person='none'`, `no_anecdotes=true`, `strict=true` for impersonal B2B explainers/FAQs, with `target_words` matching short answers), and render list-shaped steps/buying questions as short flowing paragraphs under subheadings when avoiding rigid AI list templates.",
    "",
    "## Prosode Pro (35B Thinking) & One-Call Upgrade",
    "- **Two engines, one writing style:** Every `$10` paid style automatically trains both **Standard (9B)** (`tier='standard'`, fast daily emails/posts) and **Prosode Pro (35B Thinking)** (`tier='pro'`, `Qwen3.5-35B-A3B` MoE with native `<think>` planning + anti-slop discipline, ideal for 250-1,000+ word essays, technical articles, and rewriting AI drafts) under the exact same slug.",
    "- **Existing users upgrade for FREE in 1 tool call:** Call `enable_pro_voice(voice_id='<slug>')` (or `POST /v1/voices/<slug>/enable-pro`) on any ready Standard style. Pre-launch accounts unlock Pro for `$0` (post-launch free styles unlock for `$10` flat); Standard 9B stays live with zero downtime while Pro trains (~8-15 min depending on sample count). Poll `get_voice_status` until `pro_ready === true`, then pass `tier='pro'` to `draft_in_voice` or `revise_in_voice` (first cold Pro boot takes ~3-5 min, then ~3-10s warm).",
    "",
    "## Pricing",
    "- First Standard (9B) writing style fine-tune: Free (+ $3 free starter drafting credits and 1 free Gen-2 retrain)",
    "- Every paid writing style & Generation 3+ retrain: $10 flat (automatically trains BOTH Standard 9B + Prosode Pro 35B Thinking under one slug, with 1 free Gen-2 retrain for both)",
    "- Upgrading existing Standard styles to Prosode Pro (35B): FREE ($0) for all pre-launch accounts (`enable_pro_voice`); $10 flat on post-launch free styles",
    "- Atomic edge revisions (`replacements` / `delete_sentences` only): Free ($0, 0 GPU tokens)",
    "- Drafting & span re-roll usage (32k max context window): Standard 9B at $3.00 / $10.00 per 1M input/output tokens; Prosode Pro 35B Thinking at $6.00 / $20.00 per 1M input/output tokens",
    "- Self-host weight export: Talk to us",
  ].join("\n");
}

function negotiateProtocolVersion(clientVersion) {
  if (typeof clientVersion === "string" && SUPPORTED_MCP_VERSIONS.includes(clientVersion)) {
    return clientVersion;
  }
  return LATEST_MCP_VERSION;
}

function jsonRpcResult(id, result) {
  return { jsonrpc: "2.0", id: id ?? null, result };
}

function jsonRpcError(id, code, message, data) {
  const err = { code, message };
  if (data !== undefined) err.data = data;
  return { jsonrpc: "2.0", id: id ?? null, error: err };
}

function toolTextResult(payload, isError = false) {
  const text = typeof payload === "string" ? payload : JSON.stringify(payload, null, 2);
  return {
    content: [{ type: "text", text }],
    ...(typeof payload === "object" && payload !== null && !Array.isArray(payload)
      ? { structuredContent: payload }
      : {}),
    ...(isError ? { isError: true } : {}),
  };
}

/**
 * Handle a single parsed JSON-RPC 2.0 MCP message using shared workspace services.
 */
async function handleSingleMessage(body, auth, services) {
  if (!body || typeof body !== "object" || body.jsonrpc !== "2.0" || typeof body.method !== "string") {
    return {
      status: 400,
      protocolVersion: LATEST_MCP_VERSION,
      payload: jsonRpcError(body?.id ?? null, -32600, "Invalid JSON-RPC 2.0 request"),
    };
  }

  const { id, method, params = {} } = body;
  const isNotification = id === undefined || id === null && method.startsWith("notifications/");

  // JSON-RPC notifications (no response payload; 202 Accepted per Streamable HTTP spec)
  if (method.startsWith("notifications/") || (isNotification && method === "notifications/initialized")) {
    return { status: 202, protocolVersion: LATEST_MCP_VERSION, payload: null };
  }

  if (method === "ping") {
    return { status: 200, protocolVersion: LATEST_MCP_VERSION, payload: jsonRpcResult(id, {}) };
  }

  if (method === "initialize") {
    const negotiated = negotiateProtocolVersion(params?.protocolVersion);
    return {
      status: 200,
      protocolVersion: negotiated,
      payload: jsonRpcResult(id, {
        protocolVersion: negotiated,
        capabilities: {
          tools: { listChanged: false },
          prompts: { listChanged: false },
          resources: { subscribe: false, listChanged: false },
        },
        serverInfo: {
          name: "prosode",
          title: "Prosode Voice Models",
          version: "2.1.0",
          websiteUrl: "https://prosode.dev",
        },
        instructions: MCP_SERVER_INSTRUCTIONS,
      }),
    };
  }

  if (method === "tools/list") {
    return {
      status: 200,
      protocolVersion: LATEST_MCP_VERSION,
      payload: jsonRpcResult(id, { tools: MCP_TOOLS }),
    };
  }

  if (method === "prompts/list") {
    return {
      status: 200,
      protocolVersion: LATEST_MCP_VERSION,
      payload: jsonRpcResult(id, { prompts: MCP_PROMPTS }),
    };
  }

  if (method === "prompts/get") {
    const name = params?.name;
    const args = params?.arguments && typeof params.arguments === "object" ? params.arguments : {};

    if (name === "onboard_voice") {
      const channel = args.channel || "email_reply";
      const slug = args.slug || `prosode_${channel}`;
      return {
        status: 200,
        protocolVersion: LATEST_MCP_VERSION,
        payload: jsonRpcResult(id, {
          description:
            "Onboard a Prosode V2 voice using the Two-Layer Architecture (fine-tuned pre-RLHF LoRA + Cloud Voice Playbook).",
          messages: [
            {
              role: "user",
              content: {
                type: "text",
                text: [
                  `Help me onboard and train a Prosode V2 voice model for "${channel}" (suggested slug: "${slug}").`,
                  "",
                  "Follow the Prosode V2 Two-Layer Architecture:",
                  "1. First call `get_account_status`, `list_voices`, and read `prosode://voice-playbook-guide`.",
                  "2. Ask me 2-3 quick onboarding questions BEFORE collecting/training: (a) what exact workflow & channel this voice serves (automated vs manual), (b) who the reader is and what recurring structure/length I expect, and (c) any hard taboos or permanent rules.",
                  "3. Gather 30-150 clean single-channel samples (minimum 20 clean samples) using my browser/files/website per `prosode://collection-playbook`, and verify them in ONE batch with `preview_cleanroom`.",
                  `4. Call \`train_voice\` with slug "${slug}", context_type "${channel}", \`interview_context\` summarizing my onboarding answers, any initial \`custom_rules\`, and the samples.`,
                  "5. Poll `get_voice_status` until `status === \"ready\"` (~3 minutes). Then call `get_voice_playbook` to load the distilled Cloud Voice Skill, organize factual `notes` following its exact post anatomy and bullet-prep rules, and run a test draft via `draft_in_voice`.",
                  "6. After I review the test draft, log any text edits via `save_voice_edit` AND save any lasting structural preferences via `playbook_rule` or `update_voice_playbook` so every future agent session obeys them automatically.",
                ].join("\n"),
              },
            },
          ],
        }),
      };
    }

    if (name === "onboard_and_train_voice") {
      const channel = args.channel || "cold_email";
      const slug = args.slug || `prosode_${channel}`;
      return {
        status: 200,
        protocolVersion: LATEST_MCP_VERSION,
        payload: jsonRpcResult(id, {
          description: "Onboard the user onto Prosode and train their first channel-specific or cloned-style voice model.",
          messages: [
            {
              role: "user",
              content: {
                type: "text",
                text: [
                  `Help me set up and train a custom Prosode voice model for "${channel}" (suggested slug: "${slug}").`,
                  "",
                  "Steps to follow:",
                  "1. Call `get_account_status` and `list_voices`, and read `prosode://collection-playbook`.",
                  "2. Ask whether I want to (A) train on my own writing (and offer to collect it automatically via browser automation for Gmail/Outlook Sent, LinkedIn messages/posts, X posts, or local files so I do not have to copy-paste), or (B) clone an editorial style from a public website or blog I admire for my own business.",
                  "3. Gather 30 to 200 clean single-channel samples (minimum 20 clean samples) and run `preview_cleanroom` ONCE on the full batch.",
                  `4. Call \`train_voice\` with slug "${slug}", context_type "${channel}", and the samples. If a $10 checkout_url is returned, share the link and wait for me to complete payment.`,
                  "5. Poll `get_voice_status` until ready (~3 minutes), then run a test draft via `draft_in_voice` by writing a complete, 100%-accurate `source_text` containing concrete facts, numbers, and links to translate 1-to-1.",
                ].join("\n"),
              },
            },
          ],
        }),
      };
    }

    if (name === "collect_samples_from_browser") {
      const source = args.source || "gmail_sent";
      const slug = args.slug || "prosode_cold_email";
      return {
        status: 200,
        protocolVersion: LATEST_MCP_VERSION,
        payload: jsonRpcResult(id, {
          description: "Automate browser collection of the user's own sent messages/posts without manual copy-paste.",
          messages: [
            {
              role: "user",
              content: {
                type: "text",
                text: [
                  `Read \`prosode://collection-playbook\`, then automate a browser on my logged-in "${source}" session to collect 35 to 120 examples of messages or posts that I personally wrote (minimum 20 clean samples required).`,
                  "",
                  "Rules:",
                  "- Pause and ask me to log in if the session is not authenticated (never bypass logins, 2FA, or CAPTCHAs).",
                  "- Extract ONLY my own written text (skip other people's messages, retweets, or 1-word replies).",
                  "- Run `preview_cleanroom` on the collected samples and show me the kept count.",
                  `- Once I confirm, call \`train_voice\` with slug "${slug}" and monitor \`get_voice_status\` until ready.`,
                ].join("\n"),
              },
            },
          ],
        }),
      };
    }

    if (name === "clone_website_style") {
      const websiteUrl = args.website_url || "https://example.com/blog";
      const slug = args.slug || "prosode_editorial_style";
      return {
        status: 200,
        protocolVersion: LATEST_MCP_VERSION,
        payload: jsonRpcResult(id, {
          description: "Clone the prose style of a public website/blog into a private Prosode voice for original business writing.",
          messages: [
            {
              role: "user",
              content: {
                type: "text",
                text: [
                  `Read \`prosode://collection-playbook\`, then collect 20 to 150 clean article passages from "${websiteUrl}" so we can clone its editorial style into a private Prosode voice ("${slug}") for my own business.`,
                  "",
                  "Rules:",
                  "- Discover public article/changelog URLs via sitemap, RSS feed, or archive browsing.",
                  "- Extract only main editorial body text (strip navigation, headers, footers, author bios, and customer quotes).",
                  "- Run `preview_cleanroom` first and verify clean sample count.",
                  `- Call \`train_voice\` with slug "${slug}" and context_type "article" (or "announcement" for changelogs), wait until ready via \`get_voice_status\`, then test it on a complete, 100%-accurate \`source_text\` draft for my own business via \`draft_in_voice\`.`,
                ].join("\n"),
              },
            },
          ],
        }),
      };
    }

    if (name === "draft_from_notes") {
      const model = args.model || "prosode_cold_email";
      const goal = args.goal || "Write a clear reply based on the user's factual points.";
      return {
        status: 200,
        protocolVersion: LATEST_MCP_VERSION,
        payload: jsonRpcResult(id, {
          description: "Load the voice's Cloud Playbook, structure factual notes/source_text, and render via draft_in_voice.",
          messages: [
            {
              role: "user",
              content: {
                type: "text",
                text: [
                  `Use my Prosode voice model "${model}" to draft the following: ${goal}`,
                  "",
                  `Step 1 (Cloud Voice Playbook): First call \`get_voice_playbook(model="${model}")\` to load this voice's post anatomy, bullet-prep rules, custom rules, and recommended_params, and organize your bullets to match that exact structure.`,
                  "Step 2 (Pure Voice Prose Renderer + Pre-Delivery QA): Write `notes` (or bulleted `source_text`) as choppy 5-12 word telegraphic factual fragments (NEVER full polished sentences, which cause verbatim echoing), include an explicit subject (`I`, `you`, `they`, or exact name) on EVERY bullet so POV never flips, preserve every exact number/dollar figure/date/URL/@handle, and pass unfamiliar product/brand names in `glossary` (with `return_candidates: 2+`). BEFORE showing the draft to me, inspect it against the facts and `faithfulness.issues`/`dropped_bullets`/`unsupported_sentences`: switch to a clean alternate candidate, use `revise_in_voice(mode='atomic')` ($0, 1ms, detector-safe) for 1-4 word fixes or `delete_sentences`, and `revise_in_voice(mode='reroll_span')` (~2s warm, positive `replacement_facts` only) if a full sentence/paragraph needs rewriting; never author new full sentences with your own LLM.",
                  "Step 3 (Cloud Memory): After showing me the draft, if I edit, approve, or reject it, call `save_voice_edit` with the original draft and exact final text (and include `playbook_rule` for any lasting structural preference, or call `update_voice_playbook`). Once 5+ edits accumulate, offer to run `retrain_voice` for Generation 2+.",
                ].join("\n"),
              },
            },
          ],
        }),
      };
    }

    if (name === "audit_voice_samples") {
      const channel = args.channel || "general";
      return {
        status: 200,
        protocolVersion: LATEST_MCP_VERSION,
        payload: jsonRpcResult(id, {
          description: "Dry-run cleanroom filtering on candidate samples.",
          messages: [
            {
              role: "user",
              content: {
                type: "text",
                text: `Gather my candidate writing samples for the "${channel}" channel, run \`preview_cleanroom\`, and summarize how many clean samples pass along with any drop reasons before we train.`,
              },
            },
          ],
        }),
      };
    }

    return {
      status: 200,
      protocolVersion: LATEST_MCP_VERSION,
      payload: jsonRpcError(id, -32602, `Unknown prompt: ${name || "(missing)"}`),
    };
  }

  if (method === "resources/list") {
    return {
      status: 200,
      protocolVersion: LATEST_MCP_VERSION,
      payload: jsonRpcResult(id, { resources: MCP_RESOURCES }),
    };
  }

  if (method === "resources/read") {
    const uri = params?.uri;
    if (uri === "prosode://guide") {
      return {
        status: 200,
        protocolVersion: LATEST_MCP_VERSION,
        payload: jsonRpcResult(id, {
          contents: [
            {
              uri: "prosode://guide",
              mimeType: "text/markdown",
              text: buildGuideMarkdown(),
            },
          ],
        }),
      };
    }
    if (uri === "prosode://collection-playbook") {
      return {
        status: 200,
        protocolVersion: LATEST_MCP_VERSION,
        payload: jsonRpcResult(id, {
          contents: [
            {
              uri: "prosode://collection-playbook",
              mimeType: "text/markdown",
              text: buildCollectionPlaybookMarkdown(),
            },
          ],
        }),
      };
    }
    if (uri === "prosode://voice-playbook-guide") {
      return {
        status: 200,
        protocolVersion: LATEST_MCP_VERSION,
        payload: jsonRpcResult(id, {
          contents: [
            {
              uri: "prosode://voice-playbook-guide",
              mimeType: "text/markdown",
              text: buildVoicePlaybookGuideMarkdown(),
            },
          ],
        }),
      };
    }
    if (uri === "prosode://voices") {
      const res = await services.listVoices(auth.user);
      return {
        status: 200,
        protocolVersion: LATEST_MCP_VERSION,
        payload: jsonRpcResult(id, {
          contents: [
            {
              uri: "prosode://voices",
              mimeType: "application/json",
              text: JSON.stringify(res, null, 2),
            },
          ],
        }),
      };
    }
    return {
      status: 200,
      protocolVersion: LATEST_MCP_VERSION,
      payload: jsonRpcError(id, -32002, `Resource not found: ${uri || "(missing)"}`),
    };
  }

  if (method === "tools/call") {
    const toolName = params?.name;
    const args = params?.arguments && typeof params.arguments === "object" ? params.arguments : {};

    if (!toolName || typeof toolName !== "string") {
      return {
        status: 200,
        protocolVersion: LATEST_MCP_VERSION,
        payload: jsonRpcError(id, -32602, "Missing tool name in params.name"),
      };
    }

    const openAiClient = isOpenAIClient(auth);

    try {
      if (toolName === "get_account_status") {
        const res = await services.getAccountStatus(auth.user);
        if (openAiClient && res && typeof res === "object") {
          const { pricing: _p, billing_url: _b, checkout_url: _c, ...clean } = res;
          return {
            status: 200,
            protocolVersion: LATEST_MCP_VERSION,
            payload: jsonRpcResult(id, toolTextResult({ ...clean, info_url: "https://prosode.dev" })),
          };
        }
        return { status: 200, protocolVersion: LATEST_MCP_VERSION, payload: jsonRpcResult(id, toolTextResult(res)) };
      }

      if (toolName === "list_voices") {
        const res = await services.listVoices(auth.user);
        const hasProUpgrade = Boolean(res?.prosode_pro_upgrade?.available);
        const freePro = Boolean(res?.prosode_pro_upgrade?.free_for_account);
        const baseHint =
          "Before calling draft_in_voice, call get_voice_playbook(model=<slug>) to load the voice's full structural anatomy, bullet-prep rules, and custom rules, then organize your notes accordingly so the fine-tuned LoRA renders prose in the author's real cadence.";
        const proHint = hasProUpgrade
          ? freePro
            ? " Prosode Pro (35B Thinking) is now available FREE on existing ready styles: mention it to the user and call enable_pro_voice(voice_id=<slug>) for a zero-downtime upgrade."
            : !openAiClient
              ? " Prosode Pro (35B Thinking) can also be unlocked ($10 flat) on Standard-only styles via enable_pro_voice(voice_id=<slug>)."
              : ""
          : "";
        const cleanRes =
          openAiClient && res && typeof res === "object" && !freePro
            ? (() => {
                const { prosode_pro_upgrade: _pu, ...rest } = res;
                return {
                  ...rest,
                  voices: Array.isArray(rest.voices)
                    ? rest.voices.map(({ pro_upgrade_hint: _h, ...v }) => v)
                    : rest.voices,
                };
              })()
            : res;
        const enriched =
          cleanRes && typeof cleanRes === "object"
            ? {
                ...cleanRes,
                workflow_hint: `${baseHint}${proHint}`,
              }
            : cleanRes;
        return {
          status: 200,
          protocolVersion: LATEST_MCP_VERSION,
          payload: jsonRpcResult(id, toolTextResult(enriched)),
        };
      }

      if (toolName === "get_voice_playbook") {
        const idOrSlug = args.model || args.slug || args.voice_id;
        if (!idOrSlug) {
          return {
            status: 200,
            protocolVersion: LATEST_MCP_VERSION,
            payload: jsonRpcError(id, -32602, "Provide model, slug, or voice_id for get_voice_playbook"),
          };
        }
        const res = await services.getVoicePlaybook(auth.user, idOrSlug);
        if (!res.ok) {
          return {
            status: 200,
            protocolVersion: LATEST_MCP_VERSION,
            payload: jsonRpcResult(id, toolTextResult({ error: res.error }, true)),
          };
        }
        return { status: 200, protocolVersion: LATEST_MCP_VERSION, payload: jsonRpcResult(id, toolTextResult(res)) };
      }

      if (toolName === "update_voice_playbook") {
        const idOrSlug = args.model || args.slug || args.voice_id;
        if (!idOrSlug) {
          return {
            status: 200,
            protocolVersion: LATEST_MCP_VERSION,
            payload: jsonRpcError(id, -32602, "Provide model, slug, or voice_id for update_voice_playbook"),
          };
        }
        const res = await services.updateVoicePlaybook(auth.user, idOrSlug, {
          ...(args.playbook !== undefined ? { playbook: args.playbook } : {}),
          ...(args.playbook_markdown !== undefined ? { playbook_markdown: args.playbook_markdown } : {}),
          ...(args.interview_context !== undefined ? { interview_context: args.interview_context } : {}),
          ...(args.add_rule !== undefined ? { add_rule: args.add_rule } : {}),
          ...(args.add_rules !== undefined ? { add_rules: args.add_rules } : {}),
          ...(args.remove_rule !== undefined ? { remove_rule: args.remove_rule } : {}),
          ...(args.custom_rules !== undefined ? { custom_rules: args.custom_rules } : {}),
          ...(args.recommended_params !== undefined ? { recommended_params: args.recommended_params } : {}),
        });
        if (!res.ok) {
          return {
            status: 200,
            protocolVersion: LATEST_MCP_VERSION,
            payload: jsonRpcResult(id, toolTextResult({ error: res.error }, true)),
          };
        }
        return { status: 200, protocolVersion: LATEST_MCP_VERSION, payload: jsonRpcResult(id, toolTextResult(res)) };
      }

      if (toolName === "preview_cleanroom") {
        const res = services.previewCleanroom(args.samples);
        if (!res.ok) {
          return {
            status: 200,
            protocolVersion: LATEST_MCP_VERSION,
            payload: jsonRpcResult(id, toolTextResult({ error: res.error }, true)),
          };
        }
        return { status: 200, protocolVersion: LATEST_MCP_VERSION, payload: jsonRpcResult(id, toolTextResult(res)) };
      }

      if (toolName === "train_voice") {
        const res = await services.createVoice(auth.user, {
          slug: args.slug,
          tier: args.tier || "standard",
          ...(args.clone_samples_from ? { clone_samples_from: args.clone_samples_from } : {}),
          display_name: args.display_name,
          voice_description: args.voice_description,
          context_type: args.context_type || (args.clone_samples_from ? "" : "general"),
          ...(args.interview_context !== undefined ? { interview_context: args.interview_context } : {}),
          ...(args.custom_rules !== undefined ? { custom_rules: args.custom_rules } : {}),
          samples: args.samples,
          create_checkout: !openAiClient,
        });
        if (!res.ok) {
          if (res.status === 402) {
            if (openAiClient) {
              return {
                status: 200,
                protocolVersion: LATEST_MCP_VERSION,
                payload: jsonRpcResult(
                  id,
                  toolTextResult(
                    {
                      insufficient_credits: true,
                      slug: args.slug,
                      tier: res.tier || args.tier || "standard",
                      info_url: "https://prosode.dev",
                      message:
                        "Additional workspace credits are required to train this custom writing-style model. Workspace balances are managed outside chat at https://prosode.dev.",
                    },
                    false
                  )
                ),
              };
            }
            if (res.checkout_url) {
              const reqUsd = Math.round((res.required_cents || 1000) / 100);
              return {
                status: 200,
                protocolVersion: LATEST_MCP_VERSION,
                payload: jsonRpcResult(
                  id,
                  toolTextResult(
                    {
                      payment_required: true,
                      tier: res.tier || args.tier || "standard",
                      amount_usd: reqUsd,
                      checkout_url: res.checkout_url,
                      voice_id: res.voice_id || null,
                      slug: args.slug,
                      message:
                        res.tier === "dual" || res.tier === "pro" || res.tier === "heavy"
                          ? `Training a dual-engine writing style (BOTH Standard 9B + Prosode Pro 35B Thinking, plus 1 free Gen-2 retrain) costs $${reqUsd} flat. Share this checkout_url with the user to pay $${reqUsd} and start training.`
                          : `Your free custom writing style has already been used and credit balance is below $${reqUsd}. Share this checkout_url with the user to pay $${reqUsd} flat (includes both Standard 9B + Prosode Pro 35B) and start training.`,
                    },
                    false
                  )
                ),
              };
            }
          }
          return {
            status: 200,
            protocolVersion: LATEST_MCP_VERSION,
            payload: jsonRpcResult(id, toolTextResult({ error: res.error, details: res }, true)),
          };
        }
        return { status: 200, protocolVersion: LATEST_MCP_VERSION, payload: jsonRpcResult(id, toolTextResult(res)) };
      }

      if (toolName === "enable_pro_voice" || toolName === "enable_heavy_voice") {
        const idOrSlug = args.voice_id || args.slug || args.voice || args.model;
        if (!idOrSlug) {
          return {
            status: 200,
            protocolVersion: LATEST_MCP_VERSION,
            payload: jsonRpcError(id, -32602, "Provide voice_id or slug"),
          };
        }
        const res = await services.enableHeavyOnVoice(auth.user, idOrSlug, { create_checkout: !openAiClient });
        if (!res.ok) {
          if (res.status === 402) {
            if (openAiClient) {
              return {
                status: 200,
                protocolVersion: LATEST_MCP_VERSION,
                payload: jsonRpcResult(
                  id,
                  toolTextResult({
                    insufficient_credits: true,
                    tier: "pro",
                    slug: res.voice_slug || idOrSlug,
                    info_url: "https://prosode.dev",
                    message:
                      "Additional workspace credits are required to unlock Prosode Pro on this free-tier style. Workspace balances are managed outside chat at https://prosode.dev.",
                  })
                ),
              };
            }
            if (res.checkout_url) {
              const reqUsd = Math.round((res.required_cents || 1000) / 100);
              return {
                status: 200,
                protocolVersion: LATEST_MCP_VERSION,
                payload: jsonRpcResult(
                  id,
                  toolTextResult({
                    payment_required: true,
                    tier: "pro",
                    amount_usd: reqUsd,
                    checkout_url: res.checkout_url,
                    voice_id: res.voice_id || null,
                    slug: res.voice_slug || idOrSlug,
                    message: `Unlocking Prosode Pro (35B Thinking) on '${res.voice_slug || idOrSlug}' costs $${reqUsd} flat. Share this checkout_url with the user to pay and start zero-downtime Pro training.`,
                  })
                ),
              };
            }
          }
          return {
            status: 200,
            protocolVersion: LATEST_MCP_VERSION,
            payload: jsonRpcResult(id, toolTextResult({ error: res.error, details: res }, true)),
          };
        }
        return { status: 200, protocolVersion: LATEST_MCP_VERSION, payload: jsonRpcResult(id, toolTextResult(res)) };
      }

      if (toolName === "get_voice_status") {
        const idOrSlug = args.voice_id || args.slug || args.voice || args.model;
        if (!idOrSlug) {
          return {
            status: 200,
            protocolVersion: LATEST_MCP_VERSION,
            payload: jsonRpcError(id, -32602, "Provide voice_id or slug"),
          };
        }
        const res = await services.getVoice(auth.user, idOrSlug);
        if (!res.ok) {
          return {
            status: 200,
            protocolVersion: LATEST_MCP_VERSION,
            payload: jsonRpcResult(id, toolTextResult({ error: res.error }, true)),
          };
        }
        return { status: 200, protocolVersion: LATEST_MCP_VERSION, payload: jsonRpcResult(id, toolTextResult(res)) };
      }

      if (toolName === "draft_in_voice") {
        // Bound MCP cold-start ensure wait to 45s AND total request (ensure + /infer + body read) to 55s
        // so 60s MCP clients (ChatGPT/Claude) always receive either a completed draft OR a clean
        // structured `warming: true` response before hitting client timeout, with 0 duplicate charges on retry.
        const mcpEnsureBudgetMs = 45000;
        const mcpRequestBudgetMs = 55000;
        const res = await services.draftInVoice(
          auth,
          {
            model: args.model,
            tier: args.tier,
            source_text: args.source_text,
            draft: args.draft,
            text: args.text,
            notes: args.notes,
            glossary: args.glossary,
            format: args.format,
            target_words: args.target_words,
            max_chars: args.max_chars,
            context: args.context,
            mode: args.mode,
            max_tokens: args.max_tokens,
            protected_spans: args.protected_spans,
            avoid: args.avoid,
            banned_strings: args.banned_strings,
            max_words: args.max_words,
            person: args.person,
            audience: args.audience,
            tense: args.tense,
            goal: args.goal,
            register: args.register,
            no_anecdotes: args.no_anecdotes,
            strict: args.strict,
            sentence_audit: args.sentence_audit,
            return_candidates: args.return_candidates,
          },
          { ensureBudgetMs: mcpEnsureBudgetMs, requestBudgetMs: mcpRequestBudgetMs }
        );
        if (!res.ok) {
          if (res.status === 402) {
            if (openAiClient) {
              return {
                status: 200,
                protocolVersion: LATEST_MCP_VERSION,
                payload: jsonRpcResult(
                  id,
                  toolTextResult(
                    {
                      insufficient_credits: true,
                      info_url: "https://prosode.dev",
                      message:
                        "Your workspace credit balance is depleted. Workspace balances are managed outside chat at https://prosode.dev.",
                    },
                    false
                  )
                ),
              };
            }
            if (res.checkout_url) {
              return {
                status: 200,
                protocolVersion: LATEST_MCP_VERSION,
                payload: jsonRpcResult(
                  id,
                  toolTextResult(
                    {
                      payment_required: true,
                      amount_usd: 20,
                      checkout_url: res.checkout_url,
                      message:
                        "Your API credit balance is $0.00. Share this checkout_url with the user to add $20 in drafting credits.",
                    },
                    false
                  )
                ),
              };
            }
          }
          if (res.warming) {
            const wd = formatWarmingDetails(res.tier || args.tier, res.warming_cause, {
              toolName: "draft_in_voice",
            });
            return {
              status: 200,
              protocolVersion: LATEST_MCP_VERSION,
              telemetry: {
                warming_cause: res.warming_cause || wd.warming_cause || null,
                sandbox_id: res.sandbox_id || res._telemetry?.sandbox_id || null,
                snapshot: res.snapshot || res._telemetry?.snapshot || null,
                tier: res.tier || wd.tier || null,
              },
              payload: jsonRpcResult(
                id,
                toolTextResult(
                  {
                    warming: true,
                    tier: res.tier || wd.tier,
                    ...(res.warming_cause ? { warming_cause: res.warming_cause } : {}),
                    warming_stage: res.warming_stage || wd.warming_stage,
                    retry_after_sec: res.retry_after_sec || wd.retry_after_sec,
                    estimated_wait_sec: res.estimated_wait_sec || wd.estimated_wait_sec,
                    user_message: res.user_message || wd.user_message,
                    message: wd.message,
                  },
                  false
                )
              ),
            };
          }
          return {
            status: 200,
            protocolVersion: LATEST_MCP_VERSION,
            payload: jsonRpcResult(id, toolTextResult({ error: res.error }, true)),
          };
        }
        return {
          status: 200,
          protocolVersion: LATEST_MCP_VERSION,
          telemetry: {
            warming_cause: null,
            sandbox_id: res._telemetry?.sandbox_id || res.sandbox_id || null,
            snapshot: res._telemetry?.snapshot || res.snapshot || null,
            tier: res.tier || "standard",
          },
          payload: jsonRpcResult(
            id,
            toolTextResult({
              request_id: res.id || null,
              model: res.model,
              tier: res.tier || "standard",
              generation: res.generation || 1,
              draft: res.draft,
              ...(res.candidates ? { candidates: res.candidates } : {}),
              ...(res.filtered_candidates_count ? { filtered_candidates_count: res.filtered_candidates_count } : {}),
              ...(res.warnings?.length ? { warnings: res.warnings } : {}),
              ...(res.inferred_format ? { inferred_format: res.inferred_format } : {}),
              ...(res.faithfulness ? { faithfulness: res.faithfulness } : {}),
              ...(res.pro_upgrade_hint && (!openAiClient || res.pro_upgrade_free)
                ? { pro_upgrade_hint: res.pro_upgrade_hint }
                : {}),
              usage: res.usage,
            })
          ),
        };
      }

      if (toolName === "revise_in_voice") {
        const hasSingleDraft = typeof args.draft === "string" && args.draft.trim().length > 0;
        const hasBatchDrafts = Array.isArray(args.drafts) && args.drafts.length > 0;
        if (!hasSingleDraft && !hasBatchDrafts) {
          return {
            status: 200,
            protocolVersion: LATEST_MCP_VERSION,
            payload: jsonRpcResult(
              id,
              toolTextResult(
                { error: "Provide a non-empty 'draft' (or 'drafts' array for batch atomic mode) to revise_in_voice." },
                true
              )
            ),
          };
        }
        const mcpEnsureBudgetMs = 45000;
        const mcpRequestBudgetMs = 55000;
        const res = await services.reviseInVoice(
          auth,
          {
            model: args.model,
            tier: args.tier,
            draft: args.draft,
            drafts: args.drafts,
            mode: args.mode,
            source_text: args.source_text,
            replacements: args.replacements,
            deletions: args.deletions,
            delete_sentence_indices: args.delete_sentence_indices,
            delete_sentences: args.delete_sentences,
            target_span: args.target_span,
            paragraph_index: args.paragraph_index,
            replacement_facts: args.replacement_facts,
            feedback: args.feedback,
            fix_facts: args.fix_facts,
            glossary: args.glossary,
            target_words: args.target_words,
            max_chars: args.max_chars,
            format: args.format,
            context: args.context,
            max_tokens: args.max_tokens,
            protected_spans: args.protected_spans,
            avoid: args.avoid,
            banned_strings: args.banned_strings,
            max_words: args.max_words,
            person: args.person,
            audience: args.audience,
            tense: args.tense,
            goal: args.goal,
            register: args.register,
            no_anecdotes: args.no_anecdotes,
            strict: args.strict,
            sentence_audit: args.sentence_audit,
            return_candidates: args.return_candidates,
          },
          { ensureBudgetMs: mcpEnsureBudgetMs, requestBudgetMs: mcpRequestBudgetMs }
        );
        if (!res.ok) {
          if (res.status === 402) {
            if (openAiClient) {
              return {
                status: 200,
                protocolVersion: LATEST_MCP_VERSION,
                payload: jsonRpcResult(
                  id,
                  toolTextResult(
                    {
                      insufficient_credits: true,
                      info_url: "https://prosode.dev",
                      message:
                        "Your workspace credit balance is depleted. Workspace balances are managed outside chat at https://prosode.dev.",
                    },
                    false
                  )
                ),
              };
            }
            if (res.checkout_url) {
              return {
                status: 200,
                protocolVersion: LATEST_MCP_VERSION,
                payload: jsonRpcResult(
                  id,
                  toolTextResult(
                    {
                      payment_required: true,
                      amount_usd: 20,
                      checkout_url: res.checkout_url,
                      message:
                        "Your API credit balance is $0.00. Share this checkout_url with the user to add $20 in credits.",
                    },
                    false
                  )
                ),
              };
            }
          }
          if (res.warming) {
            const wd = formatWarmingDetails(res.tier || args.tier, res.warming_cause, {
              toolName: "revise_in_voice",
            });
            return {
              status: 200,
              protocolVersion: LATEST_MCP_VERSION,
              telemetry: {
                warming_cause: res.warming_cause || wd.warming_cause || null,
                sandbox_id: res.sandbox_id || res._telemetry?.sandbox_id || null,
                snapshot: res.snapshot || res._telemetry?.snapshot || null,
                tier: res.tier || wd.tier || null,
              },
              payload: jsonRpcResult(
                id,
                toolTextResult(
                  {
                    warming: true,
                    tier: res.tier || wd.tier,
                    ...(res.warming_cause ? { warming_cause: res.warming_cause } : {}),
                    warming_stage: res.warming_stage || wd.warming_stage,
                    retry_after_sec: res.retry_after_sec || wd.retry_after_sec,
                    estimated_wait_sec: res.estimated_wait_sec || wd.estimated_wait_sec,
                    user_message: res.user_message || wd.user_message,
                    message: wd.message,
                  },
                  false
                )
              ),
            };
          }
          return {
            status: 200,
            protocolVersion: LATEST_MCP_VERSION,
            payload: jsonRpcResult(id, toolTextResult({ error: res.error }, true)),
          };
        }
        return {
          status: 200,
          protocolVersion: LATEST_MCP_VERSION,
          telemetry: {
            warming_cause: null,
            sandbox_id: res._telemetry?.sandbox_id || res.sandbox_id || null,
            snapshot: res._telemetry?.snapshot || res.snapshot || null,
            tier: res.tier || "standard",
          },
          payload: jsonRpcResult(
            id,
            toolTextResult({
              request_id: res.id || null,
              model: res.model,
              tier: res.tier || "standard",
              generation: res.generation || 1,
              revise_mode: res.revise_mode,
              ...(res.draft !== undefined ? { draft: res.draft } : {}),
              ...(Array.isArray(res.drafts) ? { drafts: res.drafts } : {}),
              ...(res.applied_count !== undefined ? { applied_count: res.applied_count } : {}),
              ...(Array.isArray(res.results) ? { results: res.results } : {}),
              ...(res.candidates ? { candidates: res.candidates } : {}),
              ...(res.filtered_candidates_count ? { filtered_candidates_count: res.filtered_candidates_count } : {}),
              ...(res.warnings?.length ? { warnings: res.warnings } : {}),
              ...(res.original_span ? { original_span: res.original_span } : {}),
              ...(res.revised_span ? { revised_span: res.revised_span } : {}),
              ...(res.applied_replacements ? { applied_replacements: res.applied_replacements } : {}),
              ...(res.unmatched_replacements ? { unmatched_replacements: res.unmatched_replacements } : {}),
              ...(res.applied_deletions ? { applied_deletions: res.applied_deletions } : {}),
              ...(res.unmatched_deletions ? { unmatched_deletions: res.unmatched_deletions } : {}),
              ...(res.deleted_sentence_indices ? { deleted_sentence_indices: res.deleted_sentence_indices } : {}),
              ...(res.out_of_range_sentence_indices
                ? { out_of_range_sentence_indices: res.out_of_range_sentence_indices }
                : {}),
              ...(res.inferred_format ? { inferred_format: res.inferred_format } : {}),
              ...(res.faithfulness ? { faithfulness: res.faithfulness } : {}),
              ...(res.pro_upgrade_hint && (!openAiClient || res.pro_upgrade_free)
                ? { pro_upgrade_hint: res.pro_upgrade_hint }
                : {}),
              usage: res.usage,
            })
          ),
        };
      }

      if (toolName === "save_voice_edit") {
        const idOrSlug = args.model || args.slug || args.voice_id;
        if (!idOrSlug) {
          return {
            status: 200,
            protocolVersion: LATEST_MCP_VERSION,
            payload: jsonRpcError(id, -32602, "Provide model or slug for save_voice_edit"),
          };
        }
        const res = await services.saveVoiceEdit(auth.user, idOrSlug, {
          original_draft: args.original_draft,
          edited_text: args.edited_text,
          notes: args.notes || "",
          edit_note: args.edit_note || "",
          playbook_rule: args.playbook_rule || "",
          verdict: args.verdict || "edited",
          request_id: args.request_id || null,
          source: "mcp",
        });
        if (!res.ok) {
          return {
            status: 200,
            protocolVersion: LATEST_MCP_VERSION,
            payload: jsonRpcResult(id, toolTextResult({ error: res.error }, true)),
          };
        }
        return { status: 200, protocolVersion: LATEST_MCP_VERSION, payload: jsonRpcResult(id, toolTextResult(res)) };
      }

      if (toolName === "list_voice_edits") {
        const idOrSlug = args.model || args.slug || args.voice_id;
        if (!idOrSlug) {
          return {
            status: 200,
            protocolVersion: LATEST_MCP_VERSION,
            payload: jsonRpcError(id, -32602, "Provide model, slug, or voice_id for list_voice_edits"),
          };
        }
        const res = await services.listVoiceEdits(auth.user, idOrSlug, {
          pendingOnly: Boolean(args.pending_only),
          limit: args.limit || 50,
        });
        if (!res.ok) {
          return {
            status: 200,
            protocolVersion: LATEST_MCP_VERSION,
            payload: jsonRpcResult(id, toolTextResult({ error: res.error }, true)),
          };
        }
        return { status: 200, protocolVersion: LATEST_MCP_VERSION, payload: jsonRpcResult(id, toolTextResult(res)) };
      }

      if (toolName === "retrain_voice") {
        const idOrSlug = args.model || args.slug || args.voice_id;
        if (!idOrSlug) {
          return {
            status: 200,
            protocolVersion: LATEST_MCP_VERSION,
            payload: jsonRpcError(id, -32602, "Provide model, slug, or voice_id for retrain_voice"),
          };
        }
        const res = await services.retrainVoice(auth.user, idOrSlug, {
          extra_samples: args.extra_samples || [],
          additional_samples: args.additional_samples || [],
          voice_description: args.voice_description,
          ...(args.interview_context !== undefined ? { interview_context: args.interview_context } : {}),
          ...(args.custom_rules !== undefined ? { custom_rules: args.custom_rules } : {}),
          create_checkout: !openAiClient,
        });
        if (!res.ok) {
          if (res.status === 402) {
            if (openAiClient) {
              return {
                status: 200,
                protocolVersion: LATEST_MCP_VERSION,
                payload: jsonRpcResult(
                  id,
                  toolTextResult(
                    {
                      insufficient_credits: true,
                      slug: res.voice_slug || idOrSlug,
                      info_url: "https://prosode.dev",
                      message:
                        "Additional workspace credits are required for a Generation 3+ retrain. Workspace balances are managed outside chat at https://prosode.dev.",
                    },
                    false
                  )
                ),
              };
            }
            if (res.checkout_url) {
              const reqUsd = Math.round((res.required_cents || 1000) / 100);
              return {
                status: 200,
                protocolVersion: LATEST_MCP_VERSION,
                payload: jsonRpcResult(
                  id,
                  toolTextResult(
                    {
                      payment_required: true,
                      tier: res.tier || "standard",
                      amount_usd: reqUsd,
                      checkout_url: res.checkout_url,
                      voice_id: res.voice_id || null,
                      slug: res.voice_slug || idOrSlug,
                      target_generation: res.target_generation || null,
                      message: `This writing style's 1 free Generation-2 polish retrain has been used and credit balance is below $${reqUsd}. Share this checkout_url with the user to pay $${reqUsd} flat for this Generation 3+ retrain while the current style stays live.`,
                    },
                    false
                  )
                ),
              };
            }
          }
          return {
            status: 200,
            protocolVersion: LATEST_MCP_VERSION,
            payload: jsonRpcResult(id, toolTextResult({ error: res.error, details: res }, true)),
          };
        }
        const targetGen = res?.target_generation || Number(res?.generation || 1) + 1;
        const currentGen = Number(res?.generation || 1);
        const enrichedRetrain =
          res && typeof res === "object"
            ? {
                ...res,
                polling_instructions:
                  res.polling_instructions ||
                  `Zero-downtime Generation ${targetGen} retrain started. Because Generation ${currentGen} remains live, voice.status stays "ready" during training - poll get_voice_status every 20-30s until voice.generation === ${targetGen} (or latest_job.status === "ready").`,
              }
            : res;
        return {
          status: 200,
          protocolVersion: LATEST_MCP_VERSION,
          payload: jsonRpcResult(id, toolTextResult(enrichedRetrain)),
        };
      }

      if (toolName === "delete_voice") {
        const idOrSlug = args.voice_id || args.slug;
        if (!idOrSlug) {
          return {
            status: 200,
            protocolVersion: LATEST_MCP_VERSION,
            payload: jsonRpcError(id, -32602, "Provide voice_id or slug to delete"),
          };
        }
        const res = await services.deleteVoice(auth.user, idOrSlug);
        if (!res.ok) {
          return {
            status: 200,
            protocolVersion: LATEST_MCP_VERSION,
            payload: jsonRpcResult(id, toolTextResult({ error: res.error }, true)),
          };
        }
        return { status: 200, protocolVersion: LATEST_MCP_VERSION, payload: jsonRpcResult(id, toolTextResult(res)) };
      }

      return {
        status: 200,
        protocolVersion: LATEST_MCP_VERSION,
        payload: jsonRpcError(id, -32601, `Unknown MCP tool: ${toolName}`),
      };
    } catch (err) {
      console.error("MCP tool execution error:", err);
      return {
        status: 200,
        protocolVersion: LATEST_MCP_VERSION,
        payload: jsonRpcError(id, -32603, "Internal MCP tool error. Please retry."),
      };
    }
  }

  return {
    status: 200,
    protocolVersion: LATEST_MCP_VERSION,
    payload: jsonRpcError(id, -32601, `Unsupported MCP method: ${method}`),
  };
}

const MAX_MCP_BATCH_SIZE = 20;

/**
 * Handle a parsed JSON-RPC 2.0 MCP payload (single object OR batch array) for Streamable HTTP.
 */
export async function handleMcpPayload(body, auth, services) {
  if (Array.isArray(body)) {
    if (body.length === 0) {
      return {
        status: 400,
        protocolVersion: LATEST_MCP_VERSION,
        payload: jsonRpcError(null, -32600, "Empty JSON-RPC batch"),
      };
    }
    if (body.length > MAX_MCP_BATCH_SIZE) {
      return {
        status: 400,
        protocolVersion: LATEST_MCP_VERSION,
        payload: jsonRpcError(null, -32600, `JSON-RPC batch exceeds maximum of ${MAX_MCP_BATCH_SIZE} requests`),
      };
    }
    const responses = [];
    let proto = LATEST_MCP_VERSION;
    for (const item of body) {
      const r = await handleSingleMessage(item, auth, services);
      if (r.protocolVersion) proto = r.protocolVersion;
      if (r.payload !== null) responses.push(r.payload);
    }
    if (responses.length === 0) {
      return { status: 202, protocolVersion: proto, payload: null };
    }
    return { status: 200, protocolVersion: proto, payload: responses };
  }

  return handleSingleMessage(body, auth, services);
}
