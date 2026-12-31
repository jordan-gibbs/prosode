/**
 * Prosode Control Plane & API Router (Cloudflare Worker)
 *
 * Bindings:
 *  - env.DB            (D1: prosode-db)
 *  - env.ADAPTERS      (R2: prosode-adapters)
 *  - env.WAITLIST      (KV: PROSODE_WAITLIST)
 *  - env.INFER_SANDBOX (KV: PROSODE_INFER_SANDBOX, caches active Daytona inference sandbox)
 *  - env.ASSETS        (Static assets: ./public)
 */

import { maybeAttachFirstTouchCookie } from "./attribution.js";
import { maybeInjectXPixel } from "./x_pixel.js";
import { maybeInjectMetaPixel } from "./meta_pixel.js";
import {
  authenticateRequest,
  generateApiKey,
  generateId,
  verifyInternalSecret,
} from "./auth.js";
import {
  cleanSingleSample,
  cleanroomPreprocess,
  detoxDashesAndQuotes,
  parseRawSamplesInput,
} from "./cleanroom.js";
import {
  formatWarmingDetails,
  getWarmInferenceStatus,
  warmInferenceSandbox,
} from "./daytona.js";
import {
  calculateCostMicros,
  callInferenceEngine,
  callReviseEngine,
  createCheckoutSession,
  deleteSandboxById,
  dispatchTrainingJob,
  estimateTokens,
  getPricingConfig,
  handleStripeWebhook,
  isDaytonaConfigured,
  isLegacyHeavyUpgradeEligible,
  isTrainingSandboxDead,
  isWarmInferenceEnabled,
  microsToUsdString,
  pollAndBootstrapTrainingSandbox,
  sendEmail,
  sendVoiceFailedRefundEmail,
  sendVoiceReadyEmail,
} from "./integrations.js";
import {
  LATEST_MCP_VERSION,
  MCP_PROMPTS,
  MCP_RESOURCES,
  MCP_TOOLS,
  buildCollectionPlaybookMarkdown,
  buildGuideMarkdown,
  handleMcpPayload,
} from "./mcp.js";
import {
  buildAuthorizationServerMetadata,
  buildProtectedResourceMetadata,
  buildWwwAuthenticateHeader,
  handleOAuthApprove,
  handleOAuthClientLookup,
  handleOAuthRegister,
  handleOAuthRevoke,
  handleOAuthToken,
  listOAuthConnections,
  renderOAuthErrorHtml,
  revokeOAuthConnection,
  validateAuthorizeParams,
} from "./oauth.js";
import { BLOG_POSTS } from "./blog_manifest.js";
import {
  MAX_CUSTOM_RULE_CHARS,
  buildFallbackPlaybook,
  mergeDistilledPlaybook,
  mergePlaybookUpdate,
  normalizeInterviewContext,
  resolveVoicePlaybook,
  summarizePlaybookCompact,
} from "./playbook.js";

const BLOG_POST_SLUGS = new Set(BLOG_POSTS.map((post) => post.slug));

const BOFU_PAGES = [
  {
    path: "/pass-pangram",
    lastmod: "2026-12-28",
    title: "Pangram 4.2 AI Detector Benchmark (Dec 2026) - Prosode",
    description:
      "Live Dec 28, 2026 Pangram 4.2 benchmark (5/5 human controls, Prosode 9B 60% notes vs blader/humanizer 0% and VOICE.md 20%, plus AI-rewrite and dense-stat failures and blind GPT-5.4 quality) alongside historical Pangram 4.1 spot checks.",
  },
  {
    path: "/ai-humanizer-api",
    lastmod: "2026-12-22",
    title: "AI Humanizer API for Clay, n8n & Programmatic SEO",
    description:
      "OpenAI-compatible /v1 API and /v1/draft endpoint with bidirectional DeBERTa NLI verification at $3.00 / $10.00 Standard and $6.00 / $20.00 Pro per 1M tokens.",
  },
  {
    path: "/claude-writing-style-mcp",
    lastmod: "2026-12-26",
    title: "How to Make Claude Write Like You - Prosode",
    description:
      "Connect Claude.ai and Claude Desktop to private pre-RLHF writing-style models over zero-key Browser OAuth 2.1 Streamable HTTP MCP.",
  },
  {
    path: "/vs/spiral",
    lastmod: "2026-12-26",
    title: "Prosode vs. Spiral by Every (2026)",
    description:
      "Open-source private pre-RLHF writing-style LoRAs and pay-as-you-go Standard 9B / Pro 35B engines vs. Spiral by Every subscriptions.",
  },
  {
    path: "/vs/undetectable-ai",
    lastmod: "2026-12-26",
    title: "Prosode vs. Undetectable AI (2026)",
    description:
      "Inspectable open-source pre-RLHF writing-style LoRA fine-tuning vs. Undetectable AI paraphrasing, style replication API, and MCP.",
  },
  {
    path: "/vs/stealthwriter",
    lastmod: "2026-12-26",
    title: "Prosode vs. StealthWriter (2026)",
    description:
      "Channel-specific writing-style models and MCP/API workflows vs. StealthWriter Ghost 5.2 Mini/Pro web rewriting.",
  },
  {
    path: "/vs/phrasly",
    lastmod: "2026-12-26",
    title: "Prosode vs. Phrasly (2026)",
    description:
      "Self-serve OAuth 2.1 MCP and pay-as-you-go pre-RLHF writing-style LoRAs vs. Phrasly rewriting tiers and $100/mo API commitments.",
  },
  {
    path: "/vs/hix-bypass",
    lastmod: "2026-12-26",
    title: "Prosode vs. HIX Bypass (2026)",
    description:
      "Private writing-style LoRA adapters and OpenAI-compatible APIs vs. HIX Bypass multi-mode paraphrasing subscriptions.",
  },
  {
    path: "/vs/walter-writes",
    lastmod: "2026-12-26",
    title: "Prosode vs. Walter Writes AI (2026)",
    description:
      "Private per-author pre-RLHF writing-style fine-tuning vs. Walter Writes AI rewriting workflows, APIs, and pricing.",
  },
  {
    path: "/vs/gpthuman",
    lastmod: "2026-12-26",
    title: "Prosode vs. GPTHuman (2026)",
    description:
      "Per-author writing-style fine-tuning, open-source self-hosting, and pay-as-you-go MCP vs. GPTHuman word-credit subscriptions.",
  },
  {
    path: "/vs/stealthgpt",
    lastmod: "2026-12-26",
    title: "Prosode vs. StealthGPT (2026)",
    description:
      "Private Standard 9B / Pro 35B writing-style LoRAs and DeBERTa NLI audits vs. StealthGPT rewriting and $19/mo+ API plans.",
  },
  {
    path: "/vs/writehuman",
    lastmod: "2026-12-26",
    title: "Prosode vs. WriteHuman (2026)",
    description:
      "Real per-author writing-style fine-tuning and open-source MCP vs. WriteHuman per-request paraphrasing quotas.",
  },
  {
    path: "/vs/quillbot",
    lastmod: "2026-12-26",
    title: "Prosode vs. QuillBot (2026)",
    description:
      "Programmatic pre-RLHF writing-style fine-tuning and MCP/API vs. QuillBot browser-based paraphrasing (no public API).",
  },
  {
    path: "/clay-ai-humanizer",
    lastmod: "2026-12-22",
    title: "Clay Cold Email Personalization With an HTTP API",
    description:
      "Connect Clay HTTP enrichment tables to private pre-RLHF writing-style models at $3.00 / $10.00 Standard and $6.00 / $20.00 Pro per 1M tokens.",
  },
  {
    path: "/n8n-ai-humanizer",
    lastmod: "2026-12-26",
    title: "n8n AI Humanizer Workflow - Free JSON Template",
    description:
      "Importable n8n workflow JSON connecting HTTP Request nodes to Prosode with warming retries and bidirectional DeBERTa NLI checks.",
  },
  {
    path: "/chatgpt-writing-style-mcp",
    lastmod: "2026-12-26",
    title: "ChatGPT Writing Style MCP - Setup Guide",
    description:
      "Give ChatGPT Projects and connectors your real writing style over zero-key Browser OAuth 2.1 MCP after the Dec 2026 Custom GPT retirement.",
  },
  {
    path: "/cursor-writing-style-mcp",
    lastmod: "2026-12-26",
    title: "Cursor Writing Style MCP Server - Setup and Examples",
    description:
      "Wire .cursor/mcp.json to Prosode so PR descriptions, release notes, changelogs, and docs render in your real prose style.",
  },
  {
    path: "/pass-gptzero",
    lastmod: "2026-12-26",
    noindex: true,
    title: "GPTZero & Pre-RLHF Writing-Style Models - Prosode",
    description:
      "How pre-RLHF writing-style fine-tuning changes perplexity and burstiness compared to synonym swappers (controlled GPTZero benchmark pending).",
  },
  {
    path: "/pass-originality-ai",
    lastmod: "2026-12-26",
    noindex: true,
    title: "Originality.ai & Pre-RLHF Writing-Style Models - Prosode",
    description:
      "How private writing-style LoRAs and bidirectional NLI verification preserve author voice (controlled Originality.ai benchmark pending).",
  },
  {
    path: "/seo-agency-ai-humanizer",
    lastmod: "2026-12-22",
    title: "SEO Agency AI Humanizer & Multi-Client Brand Voice LoRAs",
    description:
      "Train isolated $10 per-client Standard 9B + Pro 35B writing-style LoRAs in ~50s on GPU with OpenAI-compatible n8n/Clay batch API.",
  },
  {
    path: "/claude-code-writing-style",
    lastmod: "2026-12-26",
    title: "CLAUDE.md Writing Style Template for Claude Code - Prosode",
    description:
      "Copyable prose CLAUDE.md template plus private pre-RLHF Qwen3.5-9B-Base and Pro 35B writing-style LoRAs over OAuth 2.1 MCP.",
  },
  {
    path: "/voice-md-claude-code",
    lastmod: "2026-12-26",
    title: "VOICE.md for Claude Code - Free Template and Examples",
    description:
      "Free copyable VOICE.md template and setup guide for Claude Code, plus where VOICE.md drifts on longer drafts and how to pair it with a private LoRA.",
  },
  {
    path: "/codex-writing-style-mcp",
    lastmod: "2026-12-26",
    title: "Codex MCP Writing Style Setup and AGENTS.md - Prosode",
    description:
      "Connect OpenAI Codex CLI to private Standard 9B and Pro 35B writing-style models via OAuth 2.1 MCP with DeBERTa NLI checks and $0 atomic patches.",
  },
  {
    path: "/gemini-cli-writing-style",
    lastmod: "2026-12-22",
    title: "Gemini CLI Writing-Style Extension & Pre-RLHF LoRA MCP",
    description:
      "Install the Prosode Gemini CLI extension to pair Gemini research with private writing-style models and Cloud Style Playbooks.",
  },
  {
    path: "/antigravity-writing-style-mcp",
    lastmod: "2026-12-22",
    title: "Google Antigravity Writing-Style MCP & Pre-RLHF LoRAs",
    description:
      "Connect Google Antigravity to private pre-RLHF writing-style LoRAs and Cloud Style Playbooks over zero-key Browser OAuth 2.1 MCP.",
  },
  {
    path: "/fr/humaniseur-ia-style",
    lastmod: "2026-12-26",
    title: "Humaniseur IA en français : LoRA pré-RLHF sur votre vrai style",
    description:
      "Supprimez les calques anglais RLHF de ChatGPT et Claude en entraînant un modèle privé sur 20 à 200 de vos vrais textes français en ~50s sur GPU.",
  },
  {
    path: "/fr/pourquoi-ia-sonne-faux-en-francais",
    lastmod: "2026-12-26",
    title: "Comment enlever le style ChatGPT d'un texte en français - Prosode",
    description:
      "Calques anglais, alignement RLHF et guide pratique : séparer analyse et rendu dans un LoRA pré-RLHF entraîné sur vos propres textes français.",
  },
  {
    path: "/vs/rephrasy",
    lastmod: "2026-12-26",
    title: "Prosode vs. Rephrasy AI (2026)",
    description:
      "Private per-author pre-RLHF writing-style LoRAs, open-source self-hosting, and DeBERTa NLI checks vs. Rephrasy AI API and MCP plans.",
  },
  {
    path: "/fiction-writing-style-lora",
    lastmod: "2026-12-22",
    title: "Fiction & Novel Writing-Style LoRA + MCP for Authors",
    description:
      "Pair Claude Code, Markdown chapter folders, and story-bible MCPs with a private pre-RLHF LoRA trained on your own chapters.",
  },
  {
    path: "/obsidian-claude-code-voice-md",
    lastmod: "2026-12-26",
    title: "Obsidian Vault, VOICE.md & CLAUDE.md Writing Style via MCP",
    description:
      "Pair your Obsidian vault, VOICE.md files, and Claude Code with a private pre-RLHF writing-style LoRA and Cloud Style Playbook.",
  },
  {
    path: "/academic-essay-writing-style",
    lastmod: "2026-12-26",
    title: "Academic & Essay Writing Style Preservation Without Drift",
    description:
      "Preserve your analytical cadence, citations, and quantitative claims during research synthesis with a private pre-RLHF LoRA and DeBERTa NLI checks.",
  },
];
const BOFU_PAGE_PATHS = new Set(BOFU_PAGES.map((p) => p.path));
const NOINDEX_BOFU_PATHS = new Set(BOFU_PAGES.filter((p) => p.noindex).map((p) => p.path));

function isStagingRequest(url, env) {
  const host = String(url?.hostname || "").toLowerCase();
  return (
    host.endsWith(".workers.dev") ||
    host.startsWith("staging.") ||
    String(env?.DAYTONA_PROJECT_LABEL || "").toLowerCase() === "prosode-staging"
  );
}

function prefersMarkdown(request) {
  const accept = String(request.headers.get("Accept") || "").toLowerCase();
  if (!accept.includes("text/markdown")) return false;
  let mdQ = -1;
  let htmlQ = -1;
  for (const part of accept.split(",")) {
    const [rawType, ...params] = part.trim().split(";");
    const media = rawType.trim();
    let q = 1;
    for (const p of params) {
      const [k, v] = p.trim().split("=");
      if (k === "q" && v !== undefined) {
        const parsed = Number.parseFloat(v);
        if (Number.isFinite(parsed)) q = parsed;
      }
    }
    if (media === "text/markdown") mdQ = Math.max(mdQ, q);
    if (media === "text/html") htmlQ = Math.max(htmlQ, q);
  }
  if (mdQ <= 0) return false;
  if (htmlQ < 0) return true;
  return mdQ > htmlQ;
}

const CORS_HEADERS = {
  "Access-Control-Allow-Origin": "*",
  "Access-Control-Allow-Methods": "GET, POST, PATCH, DELETE, OPTIONS",
  "Access-Control-Allow-Headers":
    "Authorization, Content-Type, X-API-Key, Accept, MCP-Protocol-Version, Mcp-Session-Id, X-Prosode-Attr",
  "Access-Control-Expose-Headers": "WWW-Authenticate, MCP-Protocol-Version, Mcp-Session-Id, Retry-After",
};

const VALID_CONTEXT_TYPES = new Set([
  "cold_email",
  "email_reply",
  "x_post",
  "article",
  "announcement",
  "general",
]);

function jsonResponse(data, status = 200, extraHeaders = {}) {
  return new Response(JSON.stringify(data), {
    status,
    headers: {
      "Content-Type": "application/json; charset=utf-8",
      ...CORS_HEADERS,
      ...extraHeaders,
    },
  });
}

const MAX_JSON_BODY_BYTES = 2 * 1024 * 1024; // 2 MB cap
const MAX_CONCURRENT_TRAIN_JOBS = 2;
const MIN_TRAIN_SAMPLES = 20;
const MAX_TRAIN_SAMPLES = 1000;
const MAX_ATOMIC_REPLACEMENTS = 50;
const MAX_ATOMIC_DELETIONS = 50;
const MAX_DELETE_SENTENCE_INDICES = 50;
const MAX_BATCH_ATOMIC_DRAFTS = 100;
const MAX_REPLACEMENT_FIND_CHARS = 4000;
const MAX_ATOMIC_DRAFT_CHARS = 200_000;
const MAX_GLOSSARY_TERMS = 50;
const MAX_GLOSSARY_CHARS = 8000;
const MAX_PHASE2_LIST_ITEMS = 40;
const MAX_PROTECTED_SPAN_CHARS = 300;
const MAX_AVOID_CHARS = 300;
const MAX_BANNED_STRING_CHARS = 200;
const MAX_AUDIENCE_CHARS = 120;
const MAX_GOAL_CHARS = 200;

const VALID_PERSONS = new Map([
  ["auto", "auto"],
  ["i", "I"],
  ["we", "we"],
  ["none", "none"],
]);
const VALID_TENSES = new Set(["auto", "past", "present", "future"]);
const VALID_REGISTERS = new Set(["auto", "casual", "plain", "technical", "formal"]);

const DEPRECATED_FEEDBACK_ONLY_ERROR =
  "'feedback' is ignored by pre-RLHF voice models. Pass positive 'replacement_facts' (and optional 'avoid' strings) or atomic 'replacements'/'deletions' instead.";
const DEPRECATED_FEEDBACK_WARNING =
  "'feedback' is deprecated and ignored by pre-RLHF voice models; pass positive 'replacement_facts' and/or 'avoid' instead.";

function normalizeStringListParam(raw, fieldName, { maxItems = MAX_PHASE2_LIST_ITEMS, maxItemChars = 300 } = {}) {
  if (raw === undefined || raw === null) {
    return { ok: true, value: null };
  }
  if (!Array.isArray(raw)) {
    return { ok: false, status: 400, error: `Invalid '${fieldName}'. Expected an array of strings.` };
  }
  if (raw.length > maxItems) {
    return { ok: false, status: 400, error: `Too many '${fieldName}' items (maximum ${maxItems}).` };
  }
  const out = [];
  const seen = new Set();
  for (const item of raw) {
    if (item === null || item === undefined) continue;
    if (typeof item !== "string") {
      return { ok: false, status: 400, error: `Invalid item in '${fieldName}'. All items must be strings.` };
    }
    const trimmed = item.trim();
    if (!trimmed) continue;
    if (trimmed.length > maxItemChars) {
      return {
        ok: false,
        status: 400,
        error: `Each item in '${fieldName}' must be at most ${maxItemChars} characters.`,
      };
    }
    if (!seen.has(trimmed)) {
      seen.add(trimmed);
      out.push(trimmed);
    }
  }
  return { ok: true, value: out.length > 0 ? out : null };
}

function parsePhase2ControlParams({
  protected_spans = undefined,
  avoid = undefined,
  banned_strings = undefined,
  max_words = undefined,
  person = undefined,
  audience = undefined,
  tense = undefined,
  goal = undefined,
  register = undefined,
  no_anecdotes = undefined,
  strict = undefined,
  sentence_audit = undefined,
  return_candidates = undefined,
} = {}) {
  const prot = normalizeStringListParam(protected_spans, "protected_spans", {
    maxItems: MAX_PHASE2_LIST_ITEMS,
    maxItemChars: MAX_PROTECTED_SPAN_CHARS,
  });
  if (!prot.ok) return prot;

  const av = normalizeStringListParam(avoid, "avoid", {
    maxItems: MAX_PHASE2_LIST_ITEMS,
    maxItemChars: MAX_AVOID_CHARS,
  });
  if (!av.ok) return av;

  const banned = normalizeStringListParam(banned_strings, "banned_strings", {
    maxItems: MAX_PHASE2_LIST_ITEMS,
    maxItemChars: MAX_BANNED_STRING_CHARS,
  });
  if (!banned.ok) return banned;

  let parsedMaxWords = null;
  if (max_words !== undefined && max_words !== null && String(max_words).trim() !== "") {
    const n = Number(max_words);
    if (!Number.isFinite(n) || !Number.isInteger(n) || n < 3 || n > 4000) {
      return {
        ok: false,
        status: 400,
        error: "Invalid 'max_words'. Provide an integer between 3 and 4000.",
      };
    }
    parsedMaxWords = n;
  }

  let resolvedPerson = "auto";
  if (person !== undefined && person !== null && String(person).trim() !== "") {
    const key = String(person).trim().toLowerCase();
    if (!VALID_PERSONS.has(key)) {
      return {
        ok: false,
        status: 400,
        error: "Invalid 'person'. Use one of: 'auto', 'I', 'we', 'none'.",
      };
    }
    resolvedPerson = VALID_PERSONS.get(key);
  }

  let resolvedAudience = "auto";
  if (audience !== undefined && audience !== null && String(audience).trim() !== "") {
    if (typeof audience !== "string") {
      return { ok: false, status: 400, error: "Invalid 'audience'. Expected a string ('auto', 'public', 'direct', 'team', or <= 120-char readership description)." };
    }
    const cleanAud = audience.replace(/\s+/g, " ").trim();
    if (cleanAud.length > MAX_AUDIENCE_CHARS) {
      return {
        ok: false,
        status: 400,
        error: `Invalid 'audience'. Must be at most ${MAX_AUDIENCE_CHARS} characters.`,
      };
    }
    const lowAud = cleanAud.toLowerCase();
    resolvedAudience = ["auto", "public", "direct", "team"].includes(lowAud) ? lowAud : cleanAud;
  }

  let resolvedTense = "auto";
  if (tense !== undefined && tense !== null && String(tense).trim() !== "") {
    const key = String(tense).trim().toLowerCase();
    if (!VALID_TENSES.has(key)) {
      return {
        ok: false,
        status: 400,
        error: "Invalid 'tense'. Use one of: 'auto', 'past', 'present', 'future'.",
      };
    }
    resolvedTense = key;
  }

  let resolvedGoal = null;
  if (goal !== undefined && goal !== null && String(goal).trim() !== "") {
    if (typeof goal !== "string") {
      return { ok: false, status: 400, error: "Invalid 'goal'. Expected a string (<= 200 characters)." };
    }
    const cleanGoal = goal.replace(/\s+/g, " ").trim();
    if (cleanGoal.length > MAX_GOAL_CHARS) {
      return {
        ok: false,
        status: 400,
        error: `Invalid 'goal'. Must be at most ${MAX_GOAL_CHARS} characters.`,
      };
    }
    resolvedGoal = cleanGoal || null;
  }

  let resolvedRegister = "auto";
  if (register !== undefined && register !== null && String(register).trim() !== "") {
    const key = String(register).trim().toLowerCase();
    if (!VALID_REGISTERS.has(key)) {
      return {
        ok: false,
        status: 400,
        error: "Invalid 'register'. Use one of: 'auto', 'casual', 'plain', 'technical', 'formal'.",
      };
    }
    resolvedRegister = key;
  }

  let resolvedNoAnecdotes = null;
  if (no_anecdotes !== undefined && no_anecdotes !== null) {
    if (typeof no_anecdotes !== "boolean") {
      return {
        ok: false,
        status: 400,
        error: "Invalid 'no_anecdotes'. Expected a boolean.",
      };
    }
    resolvedNoAnecdotes = no_anecdotes;
  }

  let resolvedStrict = false;
  if (strict !== undefined && strict !== null) {
    if (typeof strict !== "boolean") {
      return {
        ok: false,
        status: 400,
        error: "Invalid 'strict'. Expected a boolean.",
      };
    }
    resolvedStrict = strict;
  }

  let resolvedSentenceAudit = false;
  if (sentence_audit !== undefined && sentence_audit !== null) {
    if (typeof sentence_audit !== "boolean") {
      return {
        ok: false,
        status: 400,
        error: "Invalid 'sentence_audit'. Expected a boolean.",
      };
    }
    resolvedSentenceAudit = sentence_audit;
  }

  let resolvedReturnCandidates = 1;
  if (return_candidates !== undefined && return_candidates !== null && String(return_candidates).trim() !== "") {
    const n = Number(return_candidates);
    if (!Number.isFinite(n) || !Number.isInteger(n) || n < 1 || n > 4) {
      return {
        ok: false,
        status: 400,
        error: "Invalid 'return_candidates'. Provide an integer between 1 and 4.",
      };
    }
    resolvedReturnCandidates = n;
  }

  return {
    ok: true,
    values: {
      protected_spans: prot.value,
      avoid: av.value,
      banned_strings: banned.value,
      max_words: parsedMaxWords,
      person: resolvedPerson,
      audience: resolvedAudience,
      tense: resolvedTense,
      goal: resolvedGoal,
      register: resolvedRegister,
      no_anecdotes: resolvedNoAnecdotes,
      strict: resolvedStrict,
      sentence_audit: resolvedSentenceAudit,
      return_candidates: resolvedReturnCandidates,
    },
    payloadFields: {
      ...(prot.value ? { protected_spans: prot.value } : {}),
      ...(av.value ? { avoid: av.value } : {}),
      ...(banned.value ? { banned_strings: banned.value } : {}),
      ...(parsedMaxWords !== null ? { max_words: parsedMaxWords } : {}),
      person: resolvedPerson,
      ...(resolvedAudience !== "auto" ? { audience: resolvedAudience } : {}),
      ...(resolvedTense !== "auto" ? { tense: resolvedTense } : {}),
      ...(resolvedGoal ? { goal: resolvedGoal } : {}),
      ...(resolvedRegister !== "auto" ? { register: resolvedRegister } : {}),
      ...(resolvedNoAnecdotes !== null ? { no_anecdotes: resolvedNoAnecdotes } : {}),
      strict: resolvedStrict,
      ...(resolvedSentenceAudit ? { sentence_audit: true } : {}),
      return_candidates: resolvedReturnCandidates,
    },
  };
}

function mergeFaithfulness(baseFaith, rawFaith) {
  const raw = rawFaith && typeof rawFaith === "object" ? rawFaith : null;
  if (!baseFaith && !raw) return null;
  return {
    ...(baseFaith || {}),
    ...(Array.isArray(raw?.issues) ? { issues: raw.issues } : {}),
    ...(Array.isArray(raw?.unsupported_sentences)
      ? { unsupported_sentences: raw.unsupported_sentences }
      : {}),
    ...(Array.isArray(raw?.drift_sentences)
      ? { drift_sentences: raw.drift_sentences }
      : {}),
    ...(Array.isArray(raw?.sentence_audit)
      ? { sentence_audit: raw.sentence_audit }
      : {}),
    ...(Array.isArray(raw?.missing_protected_spans)
      ? { missing_protected_spans: raw.missing_protected_spans }
      : {}),
    ...(typeof raw?.strict_passed === "boolean"
      ? { strict_passed: raw.strict_passed }
      : {}),
    ...(Array.isArray(raw?.invented_quotes)
      ? { invented_quotes: raw.invented_quotes }
      : {}),
    ...(Array.isArray(raw?.rate_unit_mismatches)
      ? { rate_unit_mismatches: raw.rate_unit_mismatches }
      : {}),
    ...(Array.isArray(raw?.dropped_bullets)
      ? { dropped_bullets: raw.dropped_bullets }
      : {}),
  };
}

const MARKDOWN_TABLE_SEP_RE = /^\s*\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)+\|?\s*$/m;
const MARKDOWN_PIPE_ROW_RE = /^\s*\|.+\|\s*$/m;
const FENCED_CODE_BLOCK_RE = /(?:^|\n)```/;

function detectStructuredMarkdownWarnings(text) {
  const s = String(text || "");
  if (!s) return [];
  const hasTable = MARKDOWN_TABLE_SEP_RE.test(s) && MARKDOWN_PIPE_ROW_RE.test(s);
  const hasCodeFence = FENCED_CODE_BLOCK_RE.test(s);
  if (!hasTable && !hasCodeFence) return [];
  const found = [hasTable ? "markdown table" : null, hasCodeFence ? "fenced code block" : null]
    .filter(Boolean)
    .join(" and ");
  return [
    `markdown_table_or_code_detected: Input contains a ${found}. Prosode is a prose renderer and may flatten tables or code blocks; keep tables, code blocks, and headings verbatim in your orchestrator and route only prose sections to draft_in_voice.`,
  ];
}

function mergeWarnings(localWarnings = [], rawWarnings = null) {
  const out = [];
  const seen = new Set();
  for (const w of [...(localWarnings || []), ...(Array.isArray(rawWarnings) ? rawWarnings : [])]) {
    const s = String(w || "").trim();
    if (s && !seen.has(s)) {
      seen.add(s);
      out.push(s);
    }
  }
  return out;
}

function safeDecodeURIComponent(raw) {
  try {
    return decodeURIComponent(raw);
  } catch {
    return null;
  }
}

function normalizeGlossaryInput(raw) {
  if (!raw) return null;
  if (typeof raw === "string") {
    const trimmed = raw.trim().slice(0, MAX_GLOSSARY_CHARS);
    return trimmed || null;
  }
  if (typeof raw === "object" && !Array.isArray(raw)) {
    const out = {};
    let totalChars = 0;
    let count = 0;
    for (const [k, v] of Object.entries(raw)) {
      if (count >= MAX_GLOSSARY_TERMS) break;
      const key = String(k || "").trim().slice(0, 120);
      const val = String(v ?? "").trim().slice(0, 400);
      if (!key || !val) continue;
      if (totalChars + key.length + val.length > MAX_GLOSSARY_CHARS) break;
      out[key] = val;
      totalChars += key.length + val.length;
      count += 1;
    }
    return count > 0 ? out : null;
  }
  return null;
}

function isUnlimitedUser(env, user) {
  const email = String(user?.email || "").trim().toLowerCase();
  if (!email) return false;
  const raw = String(env?.UNLIMITED_EMAILS || "");
  const allowed = new Set(
    raw
      .split(",")
      .map((s) => s.trim().toLowerCase())
      .filter(Boolean)
  );
  return allowed.has(email);
}

async function readJsonBody(request, { expectObject = false } = {}) {
  const lenHdr = Number(request.headers.get("content-length") || 0);
  if (lenHdr > MAX_JSON_BODY_BYTES) {
    return { ok: false, status: 413, error: "Request body exceeds 2 MB limit." };
  }
  try {
    const raw = await request.text();
    if (raw.length > MAX_JSON_BODY_BYTES) {
      return { ok: false, status: 413, error: "Request body exceeds 2 MB limit." };
    }
    const data = JSON.parse(raw || "{}");
    if (expectObject && (!data || typeof data !== "object" || Array.isArray(data))) {
      return { ok: false, status: 400, error: "Request body must be a JSON object." };
    }
    return { ok: true, data };
  } catch {
    return { ok: false, status: 400, error: "Invalid JSON request body" };
  }
}

function normalizeSlug(rawSlug) {
  const s = String(rawSlug || "")
    .trim()
    .toLowerCase()
    .replace(/[^a-z0-9_-]+/g, "_")
    .replace(/^_+|_+$/g, "")
    .slice(0, 48);
  return s;
}

function safeParseJson(str) {
  if (!str) return null;
  try {
    return JSON.parse(str);
  } catch {
    return null;
  }
}

const VALID_EDIT_VERDICTS = new Set(["edited", "approved", "rejected"]);
const VALID_EDIT_SOURCES = new Set(["mcp", "playground", "api"]);
const VALID_DRAFT_MODES = new Set(["auto", "translate", "rephrase", "notes"]);
const RECOMMENDED_RETRAIN_THRESHOLD = 5;

function isBulletedNotesText(str) {
  const lines = String(str || "")
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter(Boolean);
  return lines.length > 0 && lines.every((l) => /^[-*•]\s+/.test(l));
}

function formatErrorString(raw, fallback = "Request failed.") {
  if (raw == null) return fallback;
  if (typeof raw === "string") {
    const s = raw.trim();
    return s || fallback;
  }
  if (Array.isArray(raw)) {
    const parts = raw
      .map((item) => {
        if (typeof item === "string") return item.trim();
        if (item && typeof item === "object") {
          const loc = Array.isArray(item.loc)
            ? item.loc.filter((seg) => seg !== "body").join(".")
            : "";
          const msg = item.msg || item.message || item.error || "";
          if (loc && msg) return `${loc}: ${msg}`;
          if (msg) return String(msg);
          try {
            return JSON.stringify(item);
          } catch {
            return "";
          }
        }
        return "";
      })
      .filter(Boolean);
    return parts.length ? parts.join("; ") : fallback;
  }
  if (typeof raw === "object") {
    const nested = raw.message || raw.error || raw.detail;
    if (nested && nested !== raw) return formatErrorString(nested, fallback);
    try {
      const s = JSON.stringify(raw);
      return s && s !== "{}" ? s : fallback;
    } catch {
      return fallback;
    }
  }
  return String(raw) || fallback;
}

function inferVoiceFit(row) {
  const ctx = String(row?.context_type || "general").trim().toLowerCase();
  const hay = [row?.slug, row?.display_name, row?.voice_description]
    .filter(Boolean)
    .join(" ")
    .toLowerCase();
  // Strip negated/quoted pronoun rules (e.g. 'never "I," "me," "my," or "we"') before matching personal/team cues
  const hayPositive = hay
    .replace(/\b(?:never|no|avoid|without|not)\s+(?:use\s+)?[^.;\n]{0,80}/g, " ")
    .replace(/["'\u201c\u201d][^"'\u201c\u201d]{1,24}["'\u201c\u201d]/g, " ");

  const isDocs = /\b(docs?|documentation|reference|guide|manual|spec|handbook|wiki|kb|api_docs)\b/.test(hay);
  const isExplicitSecondPerson =
    /\b(second[- ]person|deuxi[eè]me\s+personne|2e\s+personne|tu[- ]pov|tutoiement|tuteo|du[- ]form)\b/.test(hay);
  const isExplicitThirdPerson =
    /\b(third[- ]person|troisi[eè]me\s+personne|impersonal|never\s+(?:use\s+)?["'\u201c]?i\b|no\s+first[- ]person|avoid\s+first[- ]person)\b/.test(hay);
  const isLiteraryFiction = /\b(roman|r[eé]cit|litt[eé]raire|fiction|novel|novella|short\s+story|narrative\s+prose)\b/.test(hay);
  const isCriticism = /\b(reviews?|criticism|critique|album|track|film|book\s+reviews?|music\s+reviews?|journalism)\b/.test(hay);
  const hasTeamPronounCue = /\b(we|our|team|company|brand|official|corporate|agency|newsroom|org)\b/.test(hayPositive);
  const hasPersonalCue = /\b(personal|founder|solo|bio|memoir|first[- ]person|essays?|my|i\s+write|jordan)\b/.test(hayPositive);

  if (isExplicitSecondPerson) {
    return {
      register: isLiteraryFiction ? "literary_fiction" : "second_person_prose",
      default_person: "you",
      good_for: isLiteraryFiction
        ? ["literary fiction", "second-person narratives", "character scenes"]
        : ["second-person narratives", "direct reader prose", "guides"],
      not_for: ["impersonal third-person API reference docs", "first-person founder memos"],
    };
  }

  if (isDocs) {
    return {
      register: "technical_reference",
      default_person: isExplicitThirdPerson || !hasTeamPronounCue || /\b(impersonal|third[- ]person|neutral|objective)\b/.test(hay) ? "none" : "we",
      good_for: ["technical documentation", "reference guides", "API docs", "tutorials"],
      not_for: ["personal first-person essays", "casual social replies", "cold outbound emails"],
    };
  }

  if (ctx === "cold_email" || /\b(founder_memo|internal.*memo|engineering\s+memo)\b/.test(hay) || (ctx === "general" && /\b(cold_?email|outbound|email|memo|outreach|sales|inbox)\b/.test(hay))) {
    return {
      register: "direct_email",
      default_person: isExplicitThirdPerson ? "none" : hasTeamPronounCue && !hasPersonalCue ? "we" : "I",
      good_for: ["outbound emails", "direct replies", "short founder memos", "follow-ups"],
      not_for: [
        "impersonal third-person reference docs (unless person='none' + no_anecdotes=true or a reference voice is used)",
        "long-form essays",
      ],
    };
  }

  if (ctx === "x_post" || (ctx === "general" && /\b(x_post|twitter|tweet|indie_x|social|threads?)\b/.test(hay))) {
    return {
      register: "short_social",
      default_person: isExplicitThirdPerson ? "none" : hasTeamPronounCue && !hasPersonalCue ? "we" : "I",
      good_for: ["short social posts", "threads", "sharp replies", "punchy takes"],
      not_for: [
        "long-form reference docs",
        "formal corporate proposals",
        "multi-section technical manuals",
      ],
    };
  }

  if (ctx === "announcement" || (ctx === "general" && /\b(announcement|changelog|release|launch|update)\b/.test(hay))) {
    return {
      register: "product_announcement",
      default_person: isExplicitThirdPerson ? "none" : hasPersonalCue && !hasTeamPronounCue ? "I" : "we",
      good_for: ["product launches", "changelogs", "release notes", "customer updates"],
      not_for: ["casual 1-line replies", "impersonal API reference specs"],
    };
  }

  if (ctx === "article" || (ctx === "general" && /\b(essays?|blog|substack|newsletter|editorial|opinion|column|article|reviews?|criticism)\b/.test(hay))) {
    if (isExplicitThirdPerson) {
      return {
        register: isCriticism ? "editorial_criticism" : "editorial_article",
        default_person: "none",
        good_for: isCriticism
          ? ["reviews", "criticism", "third-person editorial articles", "analytical essays"]
          : ["third-person editorial articles", "explainers", "analytical pieces", "reference guides"],
        not_for: ["first-person personal memoirs", "casual DMs"],
      };
    }
    const isBrandEditorial = hasTeamPronounCue && !hasPersonalCue;
    if (isBrandEditorial) {
      return {
        register: "editorial_article",
        default_person: "we",
        good_for: ["company blog posts", "editorial articles", "case studies", "technical explainers"],
        not_for: ["personal first-person anecdotes", "ultra-short casual DMs"],
      };
    }
    return {
      register: "personal_essay",
      default_person: "I",
      good_for: ["long-form essays", "founder blog posts", "opinion pieces", "newsletters"],
      not_for: [
        "impersonal third-person reference docs (unless person='none' + no_anecdotes=true or a reference voice is used)",
        "ultra-short transactional emails",
      ],
    };
  }

  return {
    register: "general_prose",
    default_person: isExplicitThirdPerson ? "none" : hasTeamPronounCue && !hasPersonalCue ? "we" : hasPersonalCue ? "I" : "auto",
    good_for: ["general prose", "explanations", "updates"],
    not_for: [
      "strictly impersonal reference specs (pass person='none' + no_anecdotes=true or use a reference voice)",
    ],
  };
}

/**
 * Idempotently refund a failed paid training job (`cost_cents > 0`, `paid_via IN ('stripe_checkout', 'credits')`)
 * back into `users.credit_balance_micros` OR restore `voices.free_retrains_used` when a free Gen-2 retrain
 * (`paid_via === 'free_retrain'`) fails, exactly once using an atomic D1 compare-and-swap on `paid_via`.
 */
async function refundFailedPaidTrainingJob(
  env,
  { jobId, userId, voiceId = null, slug, costCents, paidVia, errorMessage, email }
) {
  const cents = Math.round(Number(costCents || 0));
  const pv = String(paidVia || "");
  if (jobId && userId && pv === "free_tier") {
    // Single atomic D1 transaction: restore user's free slot ONLY if job is still 'free_tier',
    // and mark job 'free_tier_refunded' together so a failed user update never strands paid_via.
    const batchRes = await env.DB.batch([
      env.DB.prepare(
        `UPDATE users
         SET free_voice_used = 0
         WHERE id = ? AND free_voice_used = 1
           AND EXISTS (
             SELECT 1 FROM training_jobs
             WHERE id = ? AND user_id = ? AND paid_via = 'free_tier'
           )`
      ).bind(userId, jobId, userId),
      env.DB.prepare(
        `UPDATE training_jobs
         SET paid_via = 'free_tier_refunded'
         WHERE id = ? AND user_id = ? AND paid_via = 'free_tier'`
      ).bind(jobId, userId),
    ]);
    if (Number(batchRes?.[1]?.meta?.changes || 0) !== 1) {
      return { refunded: false, duplicate: true, refund_micros: 0 };
    }
    return { refunded: true, free_voice_restored: true, refund_micros: 0 };
  }
  if (jobId && userId && pv === "free_retrain") {
    let targetVoiceId = voiceId;
    if (!targetVoiceId) {
      const jobRow = await env.DB.prepare(`SELECT voice_id FROM training_jobs WHERE id = ? LIMIT 1`)
        .bind(jobId)
        .first()
        .catch(() => null);
      targetVoiceId = jobRow?.voice_id || null;
    }
    if (!targetVoiceId) {
      return { refunded: false, refund_micros: 0 };
    }
    const batchRes = await env.DB.batch([
      env.DB.prepare(
        `UPDATE voices
         SET free_retrains_used = MAX(0, COALESCE(free_retrains_used, 1) - 1),
             updated_at = datetime('now')
         WHERE id = ? AND user_id = ?
           AND EXISTS (
             SELECT 1 FROM training_jobs
             WHERE id = ? AND user_id = ? AND paid_via = 'free_retrain'
           )`
      ).bind(targetVoiceId, userId, jobId, userId),
      env.DB.prepare(
        `UPDATE training_jobs
         SET paid_via = 'free_retrain_refunded'
         WHERE id = ? AND user_id = ? AND paid_via = 'free_retrain'`
      ).bind(jobId, userId),
    ]);
    if (Number(batchRes?.[1]?.meta?.changes || 0) !== 1) {
      return { refunded: false, duplicate: true, refund_micros: 0 };
    }
    return { refunded: true, free_retrain_restored: true, refund_micros: 0 };
  }
  if (!jobId || !userId || cents <= 0 || (pv !== "stripe_checkout" && pv !== "credits")) {
    return { refunded: false, refund_micros: 0 };
  }
  const refundMicros = cents * 10000;
  const batchRes = await env.DB.batch([
    env.DB.prepare(
      `UPDATE users
       SET credit_balance_micros = credit_balance_micros + ?
       WHERE id = ?
         AND EXISTS (
           SELECT 1 FROM training_jobs
           WHERE id = ? AND user_id = ? AND cost_cents > 0 AND paid_via IN ('stripe_checkout', 'credits')
         )`
    ).bind(refundMicros, userId, jobId, userId),
    env.DB.prepare(
      `UPDATE training_jobs
       SET paid_via = CASE
         WHEN paid_via = 'stripe_checkout' THEN 'stripe_checkout_refunded'
         WHEN paid_via = 'credits' THEN 'credits_refunded'
         ELSE paid_via
       END
       WHERE id = ? AND user_id = ? AND cost_cents > 0 AND paid_via IN ('stripe_checkout', 'credits')`
    ).bind(jobId, userId),
  ]);
  if (Number(batchRes?.[1]?.meta?.changes || 0) !== 1) {
    return { refunded: false, duplicate: true, refund_micros: 0 };
  }

  let refundEmail = null;
  if (email) {
    try {
      refundEmail = await sendVoiceFailedRefundEmail(env, {
        to: email,
        slug: slug || "your voice",
        refundUsd: (cents / 100).toFixed(2),
        errorMessage,
      });
    } catch {
      refundEmail = { ok: false };
    }
  }
  return { refunded: true, refund_micros: refundMicros, refund_usd: (cents / 100).toFixed(2), email: refundEmail };
}

function parseModelAndTier(rawModel, explicitTier = undefined) {
  let cleanModelId = String(rawModel || "").trim();
  let suffixTier = "";
  const m = cleanModelId.match(/^(.*):(pro|heavy|standard)$/i);
  if (m && m[1].trim()) {
    cleanModelId = m[1].trim();
    const matched = m[2].toLowerCase();
    suffixTier = matched === "heavy" ? "pro" : matched;
  }
  const rawExplicit = String(explicitTier || "").trim().toLowerCase();
  const normalizedExplicit = rawExplicit === "heavy" ? "pro" : rawExplicit;
  const requestedTier =
    normalizedExplicit === "pro" || normalizedExplicit === "standard"
      ? normalizedExplicit
      : suffixTier || null;
  return { cleanModelId, requestedTier };
}

function formatVoiceRow(row, latestJob = null, { freeLegacyProUpgrade = false } = {}) {
  if (!row) return null;
  const freeRetrainsUsed = Number(row.free_retrains_used || 0);
  const fit = inferVoiceFit(row);
  const resolvedPlaybook = resolveVoicePlaybook({ ...row, fit });
  const playbookSummary = summarizePlaybookCompact(resolvedPlaybook.playbook, {
    source: resolvedPlaybook.source,
  });
  const isLegacyProTierRow = row.tier === "heavy" || row.tier === "pro";
  const hasProReady =
    row.heavy_status === "ready" ||
    Boolean(row.r2_heavy_adapter_key) ||
    (isLegacyProTierRow && row.status === "ready");
  const effectiveProStatus = hasProReady
    ? "ready"
    : String(row.heavy_status || "none").trim().toLowerCase() || "none";
  const hasStandardAdapter =
    !isLegacyProTierRow || Boolean(row.r2_heavy_adapter_key);
  const engines = [];
  if (hasStandardAdapter) engines.push("standard");
  if (hasProReady) engines.push("pro");
  const canUpgradeToPro = row.status === "ready" && !hasProReady && effectiveProStatus === "none";
  const proUpgradeHint = canUpgradeToPro
    ? freeLegacyProUpgrade
      ? `Prosode Pro (35B Thinking) is FREE to enable on '${row.slug}' for your existing account (zero downtime on Standard 9B). Call enable_pro_voice(voice_id='${row.slug}') or POST /v1/voices/${row.slug}/enable-pro.`
      : `Unlock Prosode Pro (35B Thinking) on '${row.slug}' ($10 flat, zero downtime on Standard 9B) via enable_pro_voice(voice_id='${row.slug}') or POST /v1/voices/${row.slug}/enable-pro.`
    : null;
  // Strip internal infrastructure fields (r2_samples_key, r2_adapter_key, r2_heavy_adapter_key, user_id) from public API & MCP listings
  return {
    id: row.id,
    slug: row.slug,
    display_name: row.display_name,
    voice_description: row.voice_description || null,
    context_type: row.context_type,
    fit,
    base_model: row.base_model,
    tier: isLegacyProTierRow ? "pro" : "standard",
    engines,
    pro_ready: hasProReady,
    pro_status: effectiveProStatus,
    pro_recipe_version: row.heavy_recipe_version || (isLegacyProTierRow ? row.recipe_version || null : null),
    pro_error_message: row.heavy_error_message || null,
    ...(proUpgradeHint ? { pro_upgrade_available: true, pro_upgrade_hint: proUpgradeHint } : {}),
    status: row.status,
    generation: Number(row.generation || 1),
    free_retrains_used: freeRetrainsUsed,
    free_retrain_available: freeRetrainsUsed === 0,
    pending_edits_count: Number(row.pending_edits_count || 0),
    total_edits_count: Number(row.total_edits_count || 0),
    sample_count: Number(row.sample_count || 0),
    dropped_count: Number(row.dropped_count || 0),
    metrics: safeParseJson(row.metrics_json),
    has_playbook: resolvedPlaybook.has_custom_playbook,
    playbook_updated_at: row.playbook_updated_at || null,
    recipe_version: row.recipe_version || null,
    playbook_summary: playbookSummary,
    error_message: row.error_message || null,
    created_at: row.created_at,
    updated_at: row.updated_at,
    ...(row.latest_job_status ? { latest_job_status: row.latest_job_status } : {}),
    ...(latestJob ? { latest_job: latestJob } : {}),
  };
}

// ============================================================================
// SHARED WORKSPACE SERVICES (Used by REST endpoints, Stripe webhooks, and MCP)
// ============================================================================

function createServices(env, ctx = null) {
  const pricing = getPricingConfig(env);

  async function listVoices(user) {
    const { results } = await env.DB.prepare(
      `SELECT v.id, v.slug, v.display_name, v.voice_description, v.context_type, v.base_model,
              COALESCE(v.tier, 'standard') AS tier, v.status,
              v.r2_heavy_adapter_key, COALESCE(v.heavy_status, 'none') AS heavy_status,
              v.heavy_recipe_version, v.heavy_error_message,
              COALESCE(v.generation, 1) AS generation,
              COALESCE(v.free_retrains_used, 0) AS free_retrains_used,
              v.sample_count, v.dropped_count, v.r2_samples_key, v.r2_adapter_key,
              v.metrics_json, v.playbook_json, v.playbook_markdown, v.playbook_updated_at, v.recipe_version,
              v.error_message, v.created_at, v.updated_at,
              (SELECT COUNT(*) FROM voice_edits e
               WHERE e.voice_id = v.id AND e.consumed_in_generation IS NULL AND e.verdict != 'rejected') AS pending_edits_count,
              (SELECT COUNT(*) FROM voice_edits e
               WHERE e.voice_id = v.id) AS total_edits_count,
              (SELECT j.status FROM training_jobs j
               WHERE j.voice_id = v.id ORDER BY j.created_at DESC, j.rowid DESC LIMIT 1) AS latest_job_status,
              (SELECT j.progress_pct FROM training_jobs j
               WHERE j.voice_id = v.id ORDER BY j.created_at DESC, j.rowid DESC LIMIT 1) AS latest_job_progress_pct,
              (SELECT j.created_at FROM training_jobs j
               WHERE j.voice_id = v.id ORDER BY j.created_at DESC, j.rowid DESC LIMIT 1) AS latest_job_created_at
       FROM voices v
       WHERE v.user_id = ? AND v.status != 'deleted'
       ORDER BY v.created_at DESC`
    )
      .bind(user.id)
      .all();

    const freeLegacyPro = isLegacyHeavyUpgradeEligible(user, env) || isUnlimitedUser(env, user);
    const formatted = (results || []).map((r) => {
      const latestJob = r.latest_job_status
        ? {
            status: r.latest_job_status,
            progress_pct: Number(r.latest_job_progress_pct || 0),
            created_at: r.latest_job_created_at || null,
          }
        : null;
      return formatVoiceRow(r, latestJob, { freeLegacyProUpgrade: freeLegacyPro });
    });
    const upgradeableSlugs = formatted.filter((v) => v.pro_upgrade_available).map((v) => v.slug);
    return {
      ok: true,
      voices: formatted,
      ...(upgradeableSlugs.length > 0
        ? {
            prosode_pro_upgrade: {
              available: true,
              free_for_account: freeLegacyPro,
              upgradeable_slugs: upgradeableSlugs,
              tool: "enable_pro_voice",
              endpoint: "POST /v1/voices/{slug}/enable-pro",
              message: freeLegacyPro
                ? `Prosode Pro (35B Thinking) is now available and FREE to enable on your existing styles (${upgradeableSlugs.slice(0, 5).join(", ")}). Call enable_pro_voice(voice_id='<slug>') for zero-downtime upgrade (Standard 9B stays live while Pro trains).`
                : `Prosode Pro (35B Thinking) can be unlocked ($10 flat) on ${upgradeableSlugs.slice(0, 5).join(", ")} via enable_pro_voice(voice_id='<slug>').`,
            },
          }
        : {}),
    };
  }

  async function findVoiceForUser(userId, idOrSlug) {
    return env.DB.prepare(
      `SELECT v.id, v.user_id, v.slug, v.display_name, v.voice_description, v.context_type, v.base_model,
              COALESCE(v.tier, 'standard') AS tier, v.status,
              v.r2_heavy_adapter_key, COALESCE(v.heavy_status, 'none') AS heavy_status,
              v.heavy_recipe_version, v.heavy_error_message,
              COALESCE(v.generation, 1) AS generation,
              COALESCE(v.free_retrains_used, 0) AS free_retrains_used,
              v.sample_count, v.dropped_count, v.r2_samples_key, v.r2_adapter_key,
              v.metrics_json, v.playbook_json, v.playbook_markdown, v.playbook_updated_at, v.recipe_version,
              v.error_message, v.created_at, v.updated_at,
              (SELECT COUNT(*) FROM voice_edits e
               WHERE e.voice_id = v.id AND e.consumed_in_generation IS NULL AND e.verdict != 'rejected') AS pending_edits_count,
              (SELECT COUNT(*) FROM voice_edits e
               WHERE e.voice_id = v.id) AS total_edits_count,
              (SELECT j.status FROM training_jobs j
               WHERE j.voice_id = v.id ORDER BY j.created_at DESC LIMIT 1) AS latest_job_status
       FROM voices v
       WHERE v.user_id = ? AND v.status != 'deleted' AND (v.id = ? OR v.slug = ?)
       LIMIT 1`
    )
      .bind(userId, idOrSlug, idOrSlug)
      .first();
  }

  function buildRefundStatements(env, { jobId, userId, voiceId, costCents, paidVia }) {
    const cents = Math.round(Number(costCents || 0));
    const pv = String(paidVia || "");
    if (!jobId || !userId) return { kind: "none", stmts: [], refundMicros: 0, cents: 0 };
    if (pv === "free_tier") {
      return {
        kind: "free_tier",
        refundMicros: 0,
        cents: 0,
        stmts: [
          env.DB.prepare(
            `UPDATE users
             SET free_voice_used = 0
             WHERE id = ? AND free_voice_used = 1
               AND EXISTS (
                 SELECT 1 FROM training_jobs
                 WHERE id = ? AND user_id = ? AND paid_via = 'free_tier'
               )`
          ).bind(userId, jobId, userId),
          env.DB.prepare(
            `UPDATE training_jobs
             SET paid_via = 'free_tier_refunded'
             WHERE id = ? AND user_id = ? AND paid_via = 'free_tier'`
          ).bind(jobId, userId),
        ],
      };
    }
    if (pv === "free_retrain" && voiceId) {
      return {
        kind: "free_retrain",
        refundMicros: 0,
        cents: 0,
        stmts: [
          env.DB.prepare(
            `UPDATE voices
             SET free_retrains_used = MAX(0, COALESCE(free_retrains_used, 1) - 1),
                 updated_at = datetime('now')
             WHERE id = ? AND user_id = ?
               AND EXISTS (
                 SELECT 1 FROM training_jobs
                 WHERE id = ? AND user_id = ? AND paid_via = 'free_retrain'
               )`
          ).bind(voiceId, userId, jobId, userId),
          env.DB.prepare(
            `UPDATE training_jobs
             SET paid_via = 'free_retrain_refunded'
             WHERE id = ? AND user_id = ? AND paid_via = 'free_retrain'`
          ).bind(jobId, userId),
        ],
      };
    }
    if (cents > 0 && (pv === "stripe_checkout" || pv === "credits")) {
      const refundMicros = cents * 10000;
      return {
        kind: "paid",
        refundMicros,
        cents,
        stmts: [
          env.DB.prepare(
            `UPDATE users
             SET credit_balance_micros = credit_balance_micros + ?
             WHERE id = ?
               AND EXISTS (
                 SELECT 1 FROM training_jobs
                 WHERE id = ? AND user_id = ? AND cost_cents > 0 AND paid_via IN ('stripe_checkout', 'credits')
               )`
          ).bind(refundMicros, userId, jobId, userId),
          env.DB.prepare(
            `UPDATE training_jobs
             SET paid_via = CASE
               WHEN paid_via = 'stripe_checkout' THEN 'stripe_checkout_refunded'
               WHEN paid_via = 'credits' THEN 'credits_refunded'
               ELSE paid_via
             END
             WHERE id = ? AND user_id = ? AND cost_cents > 0 AND paid_via IN ('stripe_checkout', 'credits')`
          ).bind(jobId, userId),
        ],
      };
    }
    return { kind: "none", stmts: [], refundMicros: 0, cents: 0 };
  }

  async function reapStaleTrainingJobIfNeeded(user, voice, latestJob) {
    if (!voice || !latestJob) return { reaped: false, voice, latestJob };
    const jSt = String(latestJob.status || "").toLowerCase();
    // Recovery path: if a job was previously marked 'failed' but its refund/slot restoration
    // had not yet committed (e.g. transient DB fault), retry the atomic refund on poll!
    if (jSt === "failed") {
      const pv = String(latestJob.paid_via || "");
      const needsRetryRefund =
        pv === "free_tier" ||
        pv === "free_retrain" ||
        (Number(latestJob.cost_cents || 0) > 0 && (pv === "credits" || pv === "stripe_checkout"));
      if (needsRetryRefund) {
        const refRes = await refundFailedPaidTrainingJob(env, {
          jobId: latestJob.id,
          userId: user.id,
          voiceId: voice.id,
          slug: voice.slug,
          costCents: latestJob.cost_cents,
          paidVia: pv,
          errorMessage: voice.error_message || "Training worker terminated before completion.",
          email: user.email,
        }).catch(() => null);
        if (refRes?.free_retrain_restored) {
          return {
            reaped: false,
            voice: { ...voice, free_retrains_used: Math.max(0, Number(voice.free_retrains_used || 1) - 1) },
            latestJob: { ...latestJob, paid_via: `${pv}_refunded` },
          };
        }
        if (refRes?.refunded) {
          return {
            reaped: false,
            voice,
            latestJob: { ...latestJob, paid_via: `${pv}_refunded` },
          };
        }
      }
      return { reaped: false, voice, latestJob };
    }
    if (!["queued", "cleaning", "training"].includes(jSt)) {
      return { reaped: false, voice, latestJob };
    }
    const createdStr = String(latestJob.created_at || "").trim();
    const createdIso = createdStr.includes("T") ? (/[zZ]|[+-]\d{2}:?\d{2}$/.test(createdStr) ? createdStr : `${createdStr}Z`) : `${createdStr.replace(" ", "T")}Z`;
    const createdMs = Date.parse(createdIso);
    if (!Number.isFinite(createdMs)) return { reaped: false, voice, latestJob };
    const ageMin = (Date.now() - createdMs) / 60000;
    if (ageMin < 15) return { reaped: false, voice, latestJob };

    let shouldReap = ageMin >= 130;
    let deadReason = "ttl_timeout";
    if (!shouldReap && latestJob.provider_job_id && isDaytonaConfigured(env)) {
      const probe = await isTrainingSandboxDead(env, latestJob.provider_job_id);
      if (probe.dead) {
        shouldReap = true;
        deadReason = probe.reason || "sandbox_missing";
      }
    }
    if (!shouldReap) return { reaped: false, voice, latestJob };

    const failMsg = `Training worker terminated before completion (${deadReason}). Please retry.`;
    const isHeavyOnlyActive =
      voice.status === "ready" &&
      ["queued", "cleaning", "training"].includes(String(voice.heavy_status || "").toLowerCase());
    const stmts = [
      env.DB.prepare(
        `UPDATE training_jobs SET status = 'failed', finished_at = datetime('now') WHERE id = ?`
      ).bind(latestJob.id),
    ];
    let nextVoice = { ...voice, latest_job_status: "failed" };
    if (isHeavyOnlyActive) {
      stmts.push(
        env.DB.prepare(
          `UPDATE voices SET heavy_status = 'failed', heavy_error_message = ?, updated_at = datetime('now') WHERE id = ?`
        ).bind(failMsg, voice.id)
      );
      nextVoice = { ...nextVoice, heavy_status: "failed", heavy_error_message: failMsg };
    } else if (voice.status !== "ready") {
      stmts.push(
        env.DB.prepare(
          `UPDATE voices SET status = 'failed', error_message = ?, updated_at = datetime('now') WHERE id = ?`
        ).bind(failMsg, voice.id)
      );
      nextVoice = { ...nextVoice, status: "failed", error_message: failMsg };
    } else if (voice.heavy_status === "training" || voice.heavy_status === "queued") {
      const restoredHeavy = voice.r2_heavy_adapter_key ? "ready" : "failed";
      stmts.push(
        env.DB.prepare(
          `UPDATE voices SET heavy_status = ?, heavy_error_message = ?, error_message = ?, updated_at = datetime('now') WHERE id = ?`
        ).bind(restoredHeavy, failMsg, failMsg, voice.id)
      );
      nextVoice = { ...nextVoice, heavy_status: restoredHeavy, heavy_error_message: failMsg, error_message: failMsg };
    }
    const refundPlan = buildRefundStatements(env, {
      jobId: latestJob.id,
      userId: user.id,
      voiceId: voice.id,
      costCents: latestJob.cost_cents,
      paidVia: latestJob.paid_via,
    });
    if (refundPlan.stmts.length > 0) {
      stmts.push(...refundPlan.stmts);
    }
    // Commit failure transition AND refund/slot restoration in ONE atomic D1 transaction so a
    // transient user-update fault rolls back cleanly and the next poll retries without stranding the slot.
    let batchResults;
    try {
      batchResults = await env.DB.batch(stmts);
    } catch {
      return { reaped: false, voice, latestJob };
    }
    const refundedNow =
      refundPlan.stmts.length > 0 &&
      Number(batchResults?.[batchResults.length - 1]?.meta?.changes || 0) === 1;
    if (refundedNow && refundPlan.kind === "free_retrain") {
      nextVoice = {
        ...nextVoice,
        free_retrains_used: Math.max(0, Number(nextVoice.free_retrains_used || 1) - 1),
      };
    }
    if (refundedNow && refundPlan.kind === "paid" && user.email) {
      await sendVoiceFailedRefundEmail(env, {
        to: user.email,
        slug: voice.slug || "your voice",
        refundUsd: (refundPlan.cents / 100).toFixed(2),
        errorMessage: failMsg,
      }).catch(() => {});
    }
    return {
      reaped: true,
      voice: nextVoice,
      latestJob: {
        ...latestJob,
        status: "failed",
        ...(refundedNow ? { paid_via: `${latestJob.paid_via}_refunded` } : {}),
      },
    };
  }

  async function getVoice(user, idOrSlug) {
    let voice = await findVoiceForUser(user.id, idOrSlug);
    if (!voice) {
      return { ok: false, status: 404, error: "Voice not found" };
    }
    let latestJob = await env.DB.prepare(
      `SELECT id, provider, provider_job_id, status, progress_pct, cost_cents,
              paid_via, started_at, finished_at, created_at
       FROM training_jobs
       WHERE voice_id = ?
       ORDER BY created_at DESC
       LIMIT 1`
    )
      .bind(voice.id)
      .first();

    const reapRes = await reapStaleTrainingJobIfNeeded(user, voice, latestJob);
    if (reapRes.reaped) {
      voice = reapRes.voice;
      latestJob = reapRes.latestJob;
    }

    // Idempotent lazy bootstrap: if GPU sandbox was still creating during POST /v1/voices or /retrain,
    // launch training immediately once Daytona reports state === 'started'.
    if (
      latestJob &&
      latestJob.status === "queued" &&
      latestJob.provider_job_id &&
      isDaytonaConfigured(env)
    ) {
      const keepVoiceLive = voice.status === "ready" && Boolean(voice.r2_adapter_key);
      const nextGen = Number(voice.generation || 1) + 1;
      const targetAdapterKey = keepVoiceLive
        ? `adapters/${user.id}/${voice.id}/adapter_gen${nextGen}.tar.gz`
        : `adapters/${user.id}/${voice.id}/adapter.tar.gz`;
      const targetSamplesKey = keepVoiceLive
        ? `samples/${user.id}/${voice.id}/train_gen${nextGen}.jsonl`
        : voice.r2_samples_key;
      const webhookUrl = `${pricing.publicBaseUrl}/internal/jobs/${latestJob.id}/webhook`;
      const voiceInterviewCtx = extractVoiceInterviewContext(voice);
      const boot = await pollAndBootstrapTrainingSandbox(env, latestJob.provider_job_id, {
        job_id: latestJob.id,
        voice_id: voice.id,
        voice_description: describeVoice(voice),
        samples_r2_key: targetSamplesKey,
        base_model: voice.base_model,
        tier: voice.tier === "heavy" ? "heavy" : "standard",
        adapter_key: targetAdapterKey,
        callback_url: webhookUrl,
        format: voice.context_type || "post",
        ...(voiceInterviewCtx ? { interview_context: voiceInterviewCtx } : {}),
      });
      if (boot.launched) {
        const stmts = [
          env.DB.prepare(
            `UPDATE training_jobs SET status = 'training', progress_pct = 10, started_at = datetime('now') WHERE id = ?`
          ).bind(latestJob.id),
        ];
        if (!keepVoiceLive) {
          stmts.push(
            env.DB.prepare(
              `UPDATE voices SET status = 'training', updated_at = datetime('now') WHERE id = ?`
            ).bind(voice.id)
          );
          voice = { ...voice, status: "training" };
        }
        await env.DB.batch(stmts);
        voice = { ...voice, latest_job_status: "training" };
        latestJob = { ...latestJob, status: "training", progress_pct: 10 };
      } else if (boot.failed) {
        const bootFailMsg = boot.error || "Daytona training sandbox failed";
        const stmts = [
          env.DB.prepare(
            `UPDATE training_jobs SET status = 'failed', finished_at = datetime('now') WHERE id = ?`
          ).bind(latestJob.id),
        ];
        if (!keepVoiceLive) {
          stmts.push(
            env.DB.prepare(
              `UPDATE voices SET status = 'failed', error_message = ?, updated_at = datetime('now') WHERE id = ?`
            ).bind(bootFailMsg, voice.id)
          );
          voice = { ...voice, status: "failed", error_message: bootFailMsg };
        } else {
          const restoredHeavy =
            voice.heavy_status === "queued" || voice.heavy_status === "training"
              ? voice.r2_heavy_adapter_key
                ? "ready"
                : "failed"
              : voice.heavy_status;
          stmts.push(
            env.DB.prepare(
              `UPDATE voices
               SET error_message = ?,
                   heavy_error_message = CASE WHEN heavy_status IN ('queued', 'training') THEN ? ELSE heavy_error_message END,
                   heavy_status = CASE
                     WHEN heavy_status IN ('queued', 'training') THEN
                       CASE WHEN r2_heavy_adapter_key IS NOT NULL AND r2_heavy_adapter_key != '' THEN 'ready' ELSE 'failed' END
                     ELSE heavy_status
                   END,
                   updated_at = datetime('now')
               WHERE id = ?`
            ).bind(bootFailMsg, bootFailMsg, voice.id)
          );
          voice = {
            ...voice,
            error_message: bootFailMsg,
            heavy_status: restoredHeavy,
            ...(voice.heavy_status === "queued" || voice.heavy_status === "training"
              ? { heavy_error_message: bootFailMsg }
              : {}),
          };
        }
        await env.DB.batch(stmts);
        const refundRes = await refundFailedPaidTrainingJob(env, {
          jobId: latestJob.id,
          userId: user.id,
          voiceId: voice.id,
          slug: voice.slug,
          costCents: latestJob.cost_cents,
          paidVia: latestJob.paid_via,
          errorMessage: bootFailMsg,
          email: user.email,
        });
        if (refundRes?.free_retrain_restored) {
          voice = { ...voice, free_retrains_used: Math.max(0, Number(voice.free_retrains_used || 1) - 1) };
        }
        voice = { ...voice, latest_job_status: "failed" };
        latestJob = { ...latestJob, status: "failed" };
      }
    }

    const freeLegacyPro = isLegacyHeavyUpgradeEligible(user, env) || isUnlimitedUser(env, user);
    return { ok: true, voice: formatVoiceRow(voice, latestJob || null, { freeLegacyProUpgrade: freeLegacyPro }) };
  }

  function describeVoice(voice) {
    const custom = String(voice?.voice_description || "").trim().slice(0, 1800);
    if (custom) return custom;
    const label = voice.display_name || voice.slug || "custom voice";
    const ctx = voice.context_type || "general";
    return `Authentic ${ctx.replace(/_/g, " ")} writing voice for ${label}`;
  }

  function extractVoiceInterviewContext(voice) {
    const parsed = safeParseJson(voice?.playbook_json);
    if (parsed && parsed.interview_context) {
      return normalizeInterviewContext(parsed.interview_context);
    }
    return null;
  }

  async function queueAndDispatchTraining({
    user,
    voice,
    paidVia,
    costCents,
    targetAdapterKey = null,
    targetHeavyAdapterKey = null,
    trainEngines = null,
    samplesR2Key = null,
    keepVoiceLive = false,
    interviewContext = undefined,
  }) {
    const jobId = generateId("job");
    const resolvedEngines =
      trainEngines ||
      (voice.tier === "heavy" ? "heavy_only" : "standard_only");
    const adapterKey = targetAdapterKey || `adapters/${user.id}/${voice.id}/adapter.tar.gz`;
    const heavyAdapterKey =
      targetHeavyAdapterKey ||
      (resolvedEngines === "dual" || resolvedEngines === "heavy_only"
        ? `adapters/${user.id}/${voice.id}/heavy_adapter.tar.gz`
        : null);
    const samplesKey = samplesR2Key || voice.r2_samples_key;
    const webhookUrl = `${pricing.publicBaseUrl}/internal/jobs/${jobId}/webhook`;
    const resolvedInterviewCtx =
      interviewContext !== undefined
        ? normalizeInterviewContext(interviewContext)
        : extractVoiceInterviewContext(voice);

    await env.DB.prepare(
      `INSERT INTO training_jobs (id, voice_id, user_id, provider, status, progress_pct, cost_cents, paid_via)
       VALUES (?, ?, ?, 'daytona', 'queued', 0, ?, ?)`
    )
      .bind(jobId, voice.id, user.id, costCents, paidVia)
      .run();

    // Matches prosode-gpu/daytona_train_job.py manifest schema exactly
    const dispatch = await dispatchTrainingJob(
      env,
      {
        job_id: jobId,
        voice_id: voice.id,
        voice_description: describeVoice(voice),
        samples_r2_key: samplesKey,
        base_model: resolvedEngines === "heavy_only" ? pricing.heavyBaseModel : voice.base_model,
        heavy_base_model: pricing.heavyBaseModel,
        tier: resolvedEngines === "heavy_only" ? "heavy" : voice.tier === "heavy" ? "heavy" : "standard",
        train_engines: resolvedEngines,
        adapter_key: resolvedEngines === "heavy_only" ? heavyAdapterKey : adapterKey,
        ...(heavyAdapterKey ? { heavy_adapter_key: heavyAdapterKey } : {}),
        callback_url: webhookUrl,
        format: voice.context_type || "post",
        ...(resolvedInterviewCtx ? { interview_context: resolvedInterviewCtx } : {}),
      },
      {
        ctx,
        onBootstrapped: async ({ ok: bootOk, error: bootErr }) => {
          if (bootOk) {
            const stmts = [
              env.DB.prepare(
                `UPDATE training_jobs
                 SET status = 'training', progress_pct = MAX(progress_pct, 10), started_at = COALESCE(started_at, datetime('now'))
                 WHERE id = ? AND status = 'queued'`
              ).bind(jobId),
            ];
            if (!keepVoiceLive) {
              stmts.push(
                env.DB.prepare(
                  `UPDATE voices SET status = 'training', updated_at = datetime('now') WHERE id = ? AND status = 'queued'`
                ).bind(voice.id)
              );
            }
            await env.DB.batch(stmts);
          } else if (bootErr) {
            const bootErrMsg = String(bootErr).slice(0, 400);
            const stmts = [
              env.DB.prepare(
                `UPDATE training_jobs SET status = 'failed', finished_at = datetime('now') WHERE id = ? AND status = 'queued'`
              ).bind(jobId),
            ];
            if (!keepVoiceLive) {
              stmts.push(
                env.DB.prepare(
                  `UPDATE voices SET status = 'failed', error_message = ?, updated_at = datetime('now') WHERE id = ? AND status = 'queued'`
                ).bind(bootErrMsg, voice.id)
              );
            } else {
              stmts.push(
                env.DB.prepare(
                  `UPDATE voices
                   SET error_message = ?,
                       heavy_error_message = CASE WHEN heavy_status IN ('queued', 'training') THEN ? ELSE heavy_error_message END,
                       heavy_status = CASE
                         WHEN heavy_status IN ('queued', 'training') THEN
                           CASE WHEN r2_heavy_adapter_key IS NOT NULL AND r2_heavy_adapter_key != '' THEN 'ready' ELSE 'failed' END
                         ELSE heavy_status
                       END,
                       updated_at = datetime('now')
                   WHERE id = ?`
                ).bind(bootErrMsg, bootErrMsg, voice.id)
              );
            }
            await env.DB.batch(stmts);
            await refundFailedPaidTrainingJob(env, {
              jobId,
              userId: user.id,
              voiceId: voice.id,
              slug: voice.slug,
              costCents,
              paidVia,
              errorMessage: bootErrMsg,
              email: user.email,
            });
          }
        },
      }
    );

    if (dispatch.dispatched && dispatch.providerJobId) {
      const nextStatus = dispatch.launched ? "training" : "queued";
      const nextPct = dispatch.launched ? 10 : 5;
      await env.DB.prepare(
        `UPDATE training_jobs
         SET provider_job_id = ?,
             status = ?,
             progress_pct = ?,
             started_at = CASE WHEN ? THEN datetime('now') ELSE started_at END
         WHERE id = ?`
      )
        .bind(String(dispatch.providerJobId), nextStatus, nextPct, dispatch.launched ? 1 : 0, jobId)
        .run();
      if (!keepVoiceLive) {
        await env.DB.prepare(
          `UPDATE voices SET status = ?, updated_at = datetime('now') WHERE id = ?`
        )
          .bind(nextStatus, voice.id)
          .run();
      } else {
        await env.DB.prepare(`UPDATE voices SET updated_at = datetime('now') WHERE id = ?`)
          .bind(voice.id)
          .run();
      }
    } else if (dispatch.configured && !dispatch.dispatched) {
      await env.DB.prepare(
        `UPDATE training_jobs SET status = 'failed', finished_at = datetime('now') WHERE id = ?`
      )
        .bind(jobId)
        .run();
      if (!keepVoiceLive) {
        await env.DB.prepare(
          `UPDATE voices SET status = 'failed', error_message = ?, updated_at = datetime('now') WHERE id = ?`
        )
          .bind(dispatch.error || "Dispatch failed", voice.id)
          .run();
      } else {
        const dispErr = dispatch.error || "Dispatch failed";
        await env.DB.prepare(
          `UPDATE voices
           SET error_message = ?,
               heavy_error_message = CASE WHEN heavy_status IN ('queued', 'training') THEN ? ELSE heavy_error_message END,
               heavy_status = CASE
                 WHEN heavy_status IN ('queued', 'training') THEN
                   CASE WHEN r2_heavy_adapter_key IS NOT NULL AND r2_heavy_adapter_key != '' THEN 'ready' ELSE 'failed' END
                 ELSE heavy_status
               END,
               updated_at = datetime('now')
           WHERE id = ?`
        )
          .bind(dispErr, dispErr, voice.id)
          .run();
      }
      await refundFailedPaidTrainingJob(env, {
        jobId,
        userId: user.id,
        voiceId: voice.id,
        slug: voice.slug,
        costCents,
        paidVia,
        errorMessage: dispatch.error || "Dispatch failed",
        email: user.email,
      });
    }

    return { jobId, dispatch, adapterKey, samplesKey };
  }

  async function createVoice(user, body) {
    const slug = normalizeSlug(body?.slug || body?.model);
    if (!slug || slug.length < 2) {
      return {
        ok: false,
        status: 400,
        error: "Please provide a valid voice slug (2-48 lowercase letters, numbers, _ or -).",
      };
    }

    const reqTierRaw = String(body?.tier || "standard").trim().toLowerCase();
    const isProRequested = reqTierRaw === "pro" || reqTierRaw === "heavy";
    const voiceTier = isProRequested ? "pro" : "standard";
    const isHeavy = isProRequested;
    let displayName = String(body?.display_name || body?.name || slug).trim().slice(0, 80) || slug;
    let voiceDescription =
      typeof body?.voice_description === "string" && body.voice_description.trim()
        ? body.voice_description.trim().slice(0, 1000)
        : null;
    const rawCtx = String(body?.context_type || "").trim().toLowerCase();
    let contextType = VALID_CONTEXT_TYPES.has(rawCtx) ? rawCtx : "general";
    const baseModel = String(body?.base_model || (isHeavy ? pricing.heavyBaseModel : pricing.defaultBaseModel))
      .trim()
      .slice(0, 120);

    const existing = await env.DB.prepare(
      `SELECT id, status, r2_samples_key FROM voices WHERE user_id = ? AND slug = ? AND status != 'deleted' LIMIT 1`
    )
      .bind(user.id, slug)
      .first();
    if (existing) {
      if (existing.status === "pending_payment" || existing.status === "failed") {
        // Replace abandoned unpaid checkout or failed voice cleanly instead of blocking the slug
        if (existing.r2_samples_key) {
          await env.ADAPTERS.delete(existing.r2_samples_key).catch(() => {});
        }
        await env.DB.prepare(`DELETE FROM voices WHERE id = ? AND user_id = ?`)
          .bind(existing.id, user.id)
          .run();
      } else {
        return {
          ok: false,
          status: 409,
          error: `A voice with slug '${slug}' already exists in your workspace.`,
        };
      }
    }

    // Concurrency guard: prevent runaway GPU spend (max 2 active training jobs per user; 6 for unlimited admin)
    const maxConcurrentJobs = isUnlimitedUser(env, user) ? 6 : MAX_CONCURRENT_TRAIN_JOBS;
    const activeJobsRow = await env.DB.prepare(
      `SELECT COUNT(*) AS cnt FROM training_jobs
       WHERE user_id = ? AND status IN ('queued', 'cleaning', 'training')`
    )
      .bind(user.id)
      .first();
    if (Number(activeJobsRow?.cnt || 0) >= maxConcurrentJobs) {
      return {
        ok: false,
        status: 429,
        error: `You already have ${maxConcurrentJobs} voice training jobs running. Wait for one to finish before starting another.`,
      };
    }

    let rawSamples = parseRawSamplesInput(body?.samples ?? body?.raw_text ?? []);
    const cloneFrom = String(body?.clone_samples_from || "").trim();
    if (rawSamples.length === 0 && cloneFrom) {
      const srcVoice = await findVoiceForUser(user.id, cloneFrom);
      if (!srcVoice) {
        return {
          ok: false,
          status: 404,
          error: `Source writing style '${cloneFrom}' not found in your workspace.`,
        };
      }
      if (!srcVoice.r2_samples_key) {
        return {
          ok: false,
          status: 400,
          error: `Source writing style '${srcVoice.slug}' has no stored training samples to clone.`,
        };
      }
      const srcObj = await env.ADAPTERS.get(srcVoice.r2_samples_key);
      if (!srcObj) {
        return {
          ok: false,
          status: 404,
          error: `Could not load stored training samples for '${srcVoice.slug}'.`,
        };
      }
      const srcText = await srcObj.text();
      rawSamples = srcText
        .split(/\r?\n/)
        .map((ln) => ln.trim())
        .filter(Boolean)
        .map((ln) => {
          try {
            const parsed = JSON.parse(ln);
            return typeof parsed?.text === "string" ? parsed.text : ln;
          } catch {
            return ln;
          }
        })
        .filter(Boolean);
      if (!voiceDescription && srcVoice.voice_description) {
        voiceDescription = srcVoice.voice_description;
      }
      if (!rawCtx && srcVoice.context_type && VALID_CONTEXT_TYPES.has(srcVoice.context_type)) {
        contextType = srcVoice.context_type;
      }
      if (!body?.display_name && !body?.name && srcVoice.display_name) {
        displayName = isHeavy ? `${srcVoice.display_name} (Pro)`.slice(0, 80) : srcVoice.display_name;
      }
    }
    if (rawSamples.length === 0) {
      return {
        ok: false,
        status: 400,
        error: `Provide at least ${MIN_TRAIN_SAMPLES} real writing samples in 'samples' (or 'raw_text', or 'clone_samples_from').`,
      };
    }
    if (rawSamples.length > MAX_TRAIN_SAMPLES) {
      return {
        ok: false,
        status: 400,
        error: `Maximum ${MAX_TRAIN_SAMPLES} writing samples per voice (30 to 200 recommended).`,
      };
    }

    const cleanResult = cleanroomPreprocess(rawSamples);
    if (cleanResult.keptCount < MIN_TRAIN_SAMPLES) {
      return {
        ok: false,
        status: 400,
        error: `Only ${cleanResult.keptCount} clean samples remained after Zero-Orphan Cleanroom filtering (minimum ${MIN_TRAIN_SAMPLES} required; 40-150 recommended).`,
        cleanroom: {
          input_count: cleanResult.inputCount,
          kept_count: cleanResult.keptCount,
          dropped_count: cleanResult.droppedCount,
          drop_reasons: cleanResult.dropReasons,
          dropped_samples: cleanResult.droppedSamples,
          minimum_required: MIN_TRAIN_SAMPLES,
        },
      };
    }

    // Re-read fresh billing state from D1 before deciding free tier vs $10 credit vs checkout
    const freshUser = await env.DB.prepare(
      `SELECT id, email, stripe_customer_id, free_voice_used, credit_balance_micros FROM users WHERE id = ? LIMIT 1`
    )
      .bind(user.id)
      .first();
    if (!freshUser) {
      return { ok: false, status: 404, error: "User record not found" };
    }

    const voiceId = generateId("voc");
    const r2SamplesKey = `samples/${user.id}/${voiceId}/train.jsonl`;
    const jsonlPayload =
      cleanResult.cleaned
        .map((item, idx) =>
          JSON.stringify({
            id: `${voiceId}_${idx + 1}`,
            context_type: contextType,
            words: item.words,
            text: item.text,
          })
        )
        .join("\n") + "\n";

    // Optional initial Cloud Voice Playbook metadata (interview_context, custom_rules, playbook)
    const initialInterviewCtx = normalizeInterviewContext(body?.interview_context);
    const hasInitialCustomRules = Array.isArray(body?.custom_rules) && body.custom_rules.length > 0;
    const hasInitialPlaybookObj =
      body?.playbook && typeof body.playbook === "object" && !Array.isArray(body.playbook);
    let initialPlaybookJson = null;
    let initialPlaybookMarkdown = null;
    let initialPlaybookUpdatedAt = null;
    if (initialInterviewCtx || hasInitialCustomRules || hasInitialPlaybookObj) {
      const tempVoice = {
        id: voiceId,
        slug,
        display_name: displayName,
        voice_description: voiceDescription,
        context_type: contextType,
        generation: 1,
      };
      const fit = inferVoiceFit(tempVoice);
      const basePb = buildFallbackPlaybook(
        { ...tempVoice, fit },
        cleanResult.cleaned.slice(0, 12).map((s) => s.text)
      );
      const mergedPb = mergePlaybookUpdate(
        basePb,
        {
          ...(hasInitialPlaybookObj ? { playbook: body.playbook } : {}),
          ...(initialInterviewCtx ? { interview_context: initialInterviewCtx } : {}),
          ...(hasInitialCustomRules ? { add_rules: body.custom_rules } : {}),
        },
        { voice: { ...tempVoice, fit } }
      );
      initialPlaybookJson = JSON.stringify(mergedPb.playbook);
      initialPlaybookMarkdown = mergedPb.playbook_markdown;
      initialPlaybookUpdatedAt = new Date().toISOString();
    }

    let paidVia = null;
    let costCents = 0;
    // Option A Unified Billing: First Standard style is free (9B); every paid style ($10 flat)
    // trains BOTH Standard (9B) and Heavy (35B Thinking) under ONE single writing-style slug!
    const trainPriceCents = pricing.extraVoicePriceCents;
    const trainPriceMicros = pricing.extraVoicePriceMicros;

    if (isUnlimitedUser(env, freshUser)) {
      paidVia = "unlimited";
      costCents = 0;
    }

    // First Standard writing style is free (9B only); requesting tier='heavy' directly uses $10 dual-engine train
    if (!paidVia && !isHeavy && Number(freshUser.free_voice_used) === 0) {
      const claim = await env.DB.prepare(
        `UPDATE users SET free_voice_used = 1 WHERE id = ? AND free_voice_used = 0`
      )
        .bind(user.id)
        .run();
      if (claim?.meta?.changes === 1) {
        paidVia = "free_tier";
        costCents = 0;
      }
    }

    if (!paidVia && Number(freshUser.credit_balance_micros) >= trainPriceMicros) {
      const debit = await env.DB.prepare(
        `UPDATE users
         SET credit_balance_micros = credit_balance_micros - ?
         WHERE id = ? AND credit_balance_micros >= ?`
      )
        .bind(trainPriceMicros, user.id, trainPriceMicros)
        .run();
      if (debit?.meta?.changes === 1) {
        paidVia = "credits";
        costCents = trainPriceCents;
      }
    }

    if (!paidVia) {
      // Optionally create pending_payment voice + Stripe Checkout link when requested
      if (body?.create_checkout && env.STRIPE_SECRET_KEY) {
        await env.ADAPTERS.put(r2SamplesKey, jsonlPayload, {
          httpMetadata: { contentType: "application/x-ndjson" },
        });
        await env.DB.prepare(
          `INSERT INTO voices
             (id, user_id, slug, display_name, voice_description, context_type, base_model, tier, heavy_status, status, sample_count, dropped_count, r2_samples_key, playbook_json, playbook_markdown, playbook_updated_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, 'standard', 'queued', 'pending_payment', ?, ?, ?, ?, ?, ?)`
        )
          .bind(
            voiceId,
            user.id,
            slug,
            displayName,
            voiceDescription,
            contextType,
            pricing.defaultBaseModel,
            cleanResult.keptCount,
            cleanResult.droppedCount,
            r2SamplesKey,
            initialPlaybookJson,
            initialPlaybookMarkdown,
            initialPlaybookUpdatedAt
          )
          .run();

        const checkout = await createCheckoutSession(env, {
          user: freshUser,
          kind: "extra_voice",
          tier: "dual",
          amountCents: trainPriceCents,
          voiceId,
          voiceSlug: slug,
        });

        const priceUsdStr = (trainPriceCents / 100).toFixed(0);
        return {
          ok: false,
          status: 402,
          tier: "dual",
          error: isHeavy
            ? `Training a dual-engine writing style (Standard 9B + Prosode Pro 35B Thinking) costs $${priceUsdStr} flat (includes 1 free Gen-2 retrain). Complete checkout to start training.`
            : `Your 1 free Standard writing style has been used. Each additional style costs $${priceUsdStr} flat and includes BOTH Standard (9B) + Prosode Pro (35B Thinking) + 1 free Gen-2 retrain.`,
          voice_id: voiceId,
          required_cents: trainPriceCents,
          checkout_url: checkout.ok ? checkout.url : null,
        };
      }

      const priceUsdStr = (trainPriceCents / 100).toFixed(0);
      return {
        ok: false,
        status: 402,
        tier: "dual",
        error: isHeavy
          ? `Training a dual-engine writing style (Standard 9B + Prosode Pro 35B Thinking) costs $${priceUsdStr} flat. Add credits via /api/billing/checkout or pass create_checkout: true.`
          : `Your 1 free Standard writing style has been used. Each additional style costs $${priceUsdStr} flat and trains BOTH Standard (9B) + Prosode Pro (35B Thinking). Add credits via /api/billing/checkout or pass create_checkout: true.`,
        required_cents: trainPriceCents,
        credit_balance_micros: Number(freshUser.credit_balance_micros || 0),
      };
    }

    // Paid / unlimited styles train BOTH Standard (9B) + Heavy (35B Thinking) under one slug!
    // Free first-tier styles train Standard (9B) only (can unlock Heavy anytime via /enable-heavy).
    const trainDual = paidVia !== "free_tier";
    const initialHeavyStatus = trainDual ? "queued" : "none";
    const storedBaseModel = pricing.defaultBaseModel;

    // Upload cleaned training samples JSONL to R2
    await env.ADAPTERS.put(r2SamplesKey, jsonlPayload, {
      httpMetadata: { contentType: "application/x-ndjson" },
    });

    await env.DB.prepare(
      `INSERT INTO voices
         (id, user_id, slug, display_name, voice_description, context_type, base_model, tier, heavy_status, status, sample_count, dropped_count, r2_samples_key, playbook_json, playbook_markdown, playbook_updated_at)
       VALUES (?, ?, ?, ?, ?, ?, ?, 'standard', ?, 'queued', ?, ?, ?, ?, ?, ?)`
    )
      .bind(
        voiceId,
        user.id,
        slug,
        displayName,
        voiceDescription,
        contextType,
        storedBaseModel,
        initialHeavyStatus,
        cleanResult.keptCount,
        cleanResult.droppedCount,
        r2SamplesKey,
        initialPlaybookJson,
        initialPlaybookMarkdown,
        initialPlaybookUpdatedAt
      )
      .run();

    const voiceRow = await findVoiceForUser(user.id, voiceId);
    const { jobId, dispatch } = await queueAndDispatchTraining({
      user,
      voice: voiceRow,
      paidVia,
      costCents,
      trainEngines: trainDual ? "dual" : "standard_only",
      ...(initialInterviewCtx ? { interviewContext: initialInterviewCtx } : {}),
    });
    const updatedVoice = await findVoiceForUser(user.id, voiceId);

    if (dispatch.configured && !dispatch.dispatched) {
      return {
        ok: false,
        status: 503,
        error: formatErrorString(
          dispatch.error,
          "Training GPU dispatch failed. Your free writing-style slot or credits have been restored automatically."
        ),
        voice: formatVoiceRow(updatedVoice),
        job_id: jobId,
        train_engines: trainDual ? "dual" : "standard_only",
        provider: "daytona",
        provider_job_id: null,
        paid_via: paidVia,
        cost_cents: costCents,
        gpu_dispatched: false,
        refunded: paidVia === "free_tier" || paidVia === "credits",
      };
    }

    return {
      ok: true,
      status: 202,
      voice: formatVoiceRow(updatedVoice),
      job_id: jobId,
      train_engines: trainDual ? "dual" : "standard_only",
      provider: "daytona",
      provider_job_id: dispatch.providerJobId || null,
      paid_via: paidVia,
      cost_cents: costCents,
      gpu_dispatched: Boolean(dispatch.dispatched),
      ...(dispatch.configured ? {} : { note: "Training queued; DAYTONA_API_KEY not configured yet." }),
      cleanroom: {
        kept_count: cleanResult.keptCount,
        dropped_count: cleanResult.droppedCount,
        drop_reasons: cleanResult.dropReasons,
      },
    };
  }

  async function updateVoice(user, idOrSlug, body = {}) {
    const voice = await findVoiceForUser(user.id, idOrSlug);
    if (!voice) {
      return { ok: false, status: 404, error: "Voice not found" };
    }

    const hasName = body.name !== undefined || body.display_name !== undefined;
    const hasDesc = body.voice_description !== undefined;
    if (!hasName && !hasDesc) {
      return {
        ok: false,
        status: 400,
        error: "Provide 'name' (or 'display_name') and/or 'voice_description' to update.",
      };
    }

    let nextDisplayName = voice.display_name;
    if (hasName) {
      const rawName = String(body.display_name ?? body.name ?? "").trim().slice(0, 80);
      if (!rawName) {
        return { ok: false, status: 400, error: "Voice name cannot be empty." };
      }
      nextDisplayName = rawName;
    }

    let nextDescription = voice.voice_description || null;
    if (hasDesc) {
      const rawDesc = String(body.voice_description ?? "").trim().slice(0, 1000);
      nextDescription = rawDesc || null;
    }

    await env.DB.prepare(
      `UPDATE voices
       SET display_name = ?,
           voice_description = ?,
           updated_at = datetime('now')
       WHERE id = ? AND user_id = ?`
    )
      .bind(nextDisplayName, nextDescription, voice.id, user.id)
      .run();

    const updated = await findVoiceForUser(user.id, voice.id);
    return { ok: true, voice: formatVoiceRow(updated) };
  }

  async function deleteVoice(user, idOrSlug) {
    const voice = await findVoiceForUser(user.id, idOrSlug);
    if (!voice) {
      return { ok: false, status: 404, error: "Voice not found" };
    }

    // One-time unused free-voice refund check BEFORE deleting voice (training_jobs cascades on delete):
    // Restore free_voice_used = 0 at most once per user if they accidentally delete their first
    // free-tier voice before generating any drafts (still training/queued/failed OR < 60 min old).
    let eligibleForFreeRefund = false;
    try {
      const [userRow, freeJobRow, usageRow, otherVoicesRow] = await Promise.all([
        env.DB.prepare(
          `SELECT free_voice_used, COALESCE(free_voice_refunds, 0) AS free_voice_refunds
           FROM users WHERE id = ? LIMIT 1`
        )
          .bind(user.id)
          .first(),
        env.DB.prepare(
          `SELECT id FROM training_jobs
           WHERE voice_id = ? AND user_id = ? AND paid_via = 'free_tier'
           LIMIT 1`
        )
          .bind(voice.id, user.id)
          .first(),
        env.DB.prepare(
          `SELECT COUNT(*) AS cnt FROM usage_events WHERE voice_id = ? AND user_id = ?`
        )
          .bind(voice.id, user.id)
          .first(),
        env.DB.prepare(
          `SELECT COUNT(*) AS cnt FROM voices WHERE user_id = ? AND id != ?`
        )
          .bind(user.id, voice.id)
          .first(),
      ]);

      const freeUsed = Number(userRow?.free_voice_used || 0) === 1;
      const refundsUsed = Number(userRow?.free_voice_refunds || 0);
      const draftCount = Number(usageRow?.cnt || 0);
      const otherVoicesCount = Number(otherVoicesRow?.cnt || 0);
      const gen = Number(voice.generation || 1);
      const status = String(voice.status || "").toLowerCase();
      const rawCreated = voice.created_at ? String(voice.created_at).replace(" ", "T") : "";
      const createdMs = rawCreated ? Date.parse(rawCreated.endsWith("Z") ? rawCreated : `${rawCreated}Z`) : NaN;
      const ageMinutes = Number.isFinite(createdMs) ? (Date.now() - createdMs) / 60000 : 9999;
      const notYetReadyOrFresh =
        status === "queued" || status === "training" || status === "failed" || ageMinutes <= 60;

      if (
        freeUsed &&
        refundsUsed === 0 &&
        Boolean(freeJobRow) &&
        gen === 1 &&
        draftCount === 0 &&
        otherVoicesCount === 0 &&
        notYetReadyOrFresh
      ) {
        eligibleForFreeRefund = true;
      }
    } catch {
      eligibleForFreeRefund = false;
    }

    const r2Deletes = [];
    if (voice.r2_samples_key) r2Deletes.push(env.ADAPTERS.delete(voice.r2_samples_key));
    if (voice.r2_adapter_key) r2Deletes.push(env.ADAPTERS.delete(voice.r2_adapter_key));
    if (voice.r2_heavy_adapter_key) r2Deletes.push(env.ADAPTERS.delete(voice.r2_heavy_adapter_key));
    if (r2Deletes.length > 0) {
      await Promise.allSettled(r2Deletes);
    }

    await env.DB.prepare(`DELETE FROM voices WHERE id = ? AND user_id = ?`)
      .bind(voice.id, user.id)
      .run();

    let freeVoiceRestored = false;
    if (eligibleForFreeRefund) {
      try {
        const refundRes = await env.DB.prepare(
          `UPDATE users
           SET free_voice_used = 0, free_voice_refunds = COALESCE(free_voice_refunds, 0) + 1
           WHERE id = ? AND free_voice_used = 1 AND COALESCE(free_voice_refunds, 0) = 0`
        )
          .bind(user.id)
          .run();
        freeVoiceRestored = Number(refundRes?.meta?.changes || 0) === 1;
      } catch {
        freeVoiceRestored = false;
      }
    }

    return {
      ok: true,
      deleted: true,
      id: voice.id,
      slug: voice.slug,
      free_voice_restored: freeVoiceRestored,
      ...(freeVoiceRestored
        ? {
            note: "Your free first-voice slot was restored (1-time automatic refund because this voice was deleted before generating any drafts).",
          }
        : {}),
    };
  }

  async function enableHeavyOnVoice(user, idOrSlug, { create_checkout = false } = {}) {
    let voice = await findVoiceForUser(user.id, idOrSlug);
    if (!voice) {
      return { ok: false, status: 404, error: "Voice not found" };
    }
    if (voice.status !== "ready") {
      return {
        ok: false,
        status: 409,
        error: `Style '${voice.slug}' must finish initial training ('ready') before enabling Prosode Pro.`,
      };
    }
    const alreadyHeavy =
      voice.heavy_status === "ready" ||
      Boolean(voice.r2_heavy_adapter_key) ||
      voice.tier === "heavy" ||
      voice.tier === "pro";
    if (alreadyHeavy) {
      return {
        ok: true,
        status: 200,
        already_enabled: true,
        voice: formatVoiceRow(voice),
      };
    }
    if (["queued", "cleaning", "training"].includes(String(voice.heavy_status || "").toLowerCase())) {
      const activeJob = await env.DB.prepare(
        `SELECT id, provider, provider_job_id, status, progress_pct, cost_cents,
                paid_via, started_at, finished_at, created_at
         FROM training_jobs
         WHERE voice_id = ?
         ORDER BY created_at DESC
         LIMIT 1`
      )
        .bind(voice.id)
        .first();
      const reap = await reapStaleTrainingJobIfNeeded(user, voice, activeJob);
      if (reap.reaped) {
        voice = reap.voice;
      } else {
        return {
          ok: false,
          status: 409,
          error: `Prosode Pro (35B) training is already '${voice.heavy_status}' for '${voice.slug}'. Poll get_voice_status until pro_ready is true.`,
        };
      }
    }
    if (!voice.r2_samples_key) {
      return {
        ok: false,
        status: 400,
        error: `Style '${voice.slug}' has no stored training samples in R2 to promote to Prosode Pro.`,
      };
    }

    const maxConcurrentJobs = isUnlimitedUser(env, user) ? 6 : MAX_CONCURRENT_TRAIN_JOBS;
    const activeJobsRow = await env.DB.prepare(
      `SELECT COUNT(*) AS cnt FROM training_jobs
       WHERE user_id = ? AND status IN ('queued', 'cleaning', 'training')`
    )
      .bind(user.id)
      .first();
    if (Number(activeJobsRow?.cnt || 0) >= maxConcurrentJobs) {
      return {
        ok: false,
        status: 429,
        error: `You already have ${maxConcurrentJobs} training jobs running. Wait for one to finish first.`,
      };
    }

    const freshUser = await env.DB.prepare(
      `SELECT id, email, stripe_customer_id, credit_balance_micros, created_at FROM users WHERE id = ? LIMIT 1`
    )
      .bind(user.id)
      .first();
    if (!freshUser) {
      return { ok: false, status: 404, error: "User record not found" };
    }

    const unlockPriceCents = pricing.heavyVoicePriceCents;
    const unlockPriceMicros = pricing.heavyVoicePriceMicros;
    let paidVia = null;
    let costCents = 0;

    if (isUnlimitedUser(env, freshUser)) {
      paidVia = "unlimited";
      costCents = 0;
    } else if (isLegacyHeavyUpgradeEligible(freshUser, env)) {
      // Existing pre-launch users promote any previously trained ready style to Heavy for FREE!
      paidVia = "legacy_heavy_upgrade";
      costCents = 0;
    } else if (Number(freshUser.credit_balance_micros) >= unlockPriceMicros) {
      const debit = await env.DB.prepare(
        `UPDATE users
         SET credit_balance_micros = credit_balance_micros - ?
         WHERE id = ? AND credit_balance_micros >= ?`
      )
        .bind(unlockPriceMicros, user.id, unlockPriceMicros)
        .run();
      if (debit?.meta?.changes === 1) {
        paidVia = "credits";
        costCents = unlockPriceCents;
      }
    }

    if (!paidVia) {
      const priceUsdStr = (unlockPriceCents / 100).toFixed(0);
      if (create_checkout && env.STRIPE_SECRET_KEY) {
        const checkout = await createCheckoutSession(env, {
          user: freshUser,
          kind: "enable_pro",
          tier: "pro",
          amountCents: unlockPriceCents,
          voiceId: voice.id,
          voiceSlug: voice.slug,
        });
        return {
          ok: false,
          status: 402,
          tier: "pro",
          error: `Unlocking Prosode Pro (35B Thinking) on your free style '${voice.slug}' costs $${priceUsdStr} flat. Complete checkout to start training while Standard 9B stays live.`,
          voice_id: voice.id,
          voice_slug: voice.slug,
          required_cents: unlockPriceCents,
          checkout_url: checkout.ok ? checkout.url : null,
        };
      }
      return {
        ok: false,
        status: 402,
        tier: "pro",
        error: `Unlocking Prosode Pro (35B Thinking) on '${voice.slug}' costs $${priceUsdStr} flat. Add credits via /api/billing/checkout or pass create_checkout: true.`,
        voice_id: voice.id,
        voice_slug: voice.slug,
        required_cents: unlockPriceCents,
        credit_balance_micros: Number(freshUser.credit_balance_micros || 0),
      };
    }

    const gen = Number(voice.generation || 1);
    const heavyKey =
      gen > 1
        ? `adapters/${user.id}/${voice.id}/heavy_adapter_gen${gen}.tar.gz`
        : `adapters/${user.id}/${voice.id}/heavy_adapter.tar.gz`;

    await env.DB.prepare(
      `UPDATE voices SET heavy_status = 'queued', heavy_error_message = NULL, updated_at = datetime('now') WHERE id = ? AND user_id = ?`
    )
      .bind(voice.id, user.id)
      .run();

    const { jobId, dispatch } = await queueAndDispatchTraining({
      user,
      voice,
      paidVia,
      costCents,
      trainEngines: "heavy_only",
      targetHeavyAdapterKey: heavyKey,
      samplesR2Key: voice.r2_samples_key,
      keepVoiceLive: true,
    });
    const updatedVoice = await findVoiceForUser(user.id, voice.id);
    if (dispatch.configured && !dispatch.dispatched) {
      return {
        ok: false,
        status: 503,
        error: formatErrorString(
          dispatch.error,
          "Prosode Pro training GPU dispatch failed. Any deducted credits have been refunded automatically."
        ),
        voice: formatVoiceRow(updatedVoice),
        job_id: jobId,
        train_engines: "heavy_only",
        zero_downtime: true,
        paid_via: paidVia,
        cost_cents: costCents,
        provider: "daytona",
        provider_job_id: null,
        gpu_dispatched: false,
        refunded: paidVia === "credits",
      };
    }
    return {
      ok: true,
      status: 202,
      voice: formatVoiceRow(updatedVoice),
      job_id: jobId,
      train_engines: "heavy_only",
      zero_downtime: true,
      free_legacy_upgrade: paidVia === "legacy_heavy_upgrade",
      paid_via: paidVia,
      cost_cents: costCents,
      provider: "daytona",
      provider_job_id: dispatch.providerJobId || null,
      gpu_dispatched: Boolean(dispatch.dispatched),
      polling_instructions: `Zero-downtime Prosode Pro (35B Thinking) promotion started on '${voice.slug}'. Standard 9B remains live while Pro trains (~8-15 min depending on sample count); poll get_voice_status until voice.pro_ready === true, then call draft_in_voice with tier='pro' (first cold Pro draft boot takes ~3-5 min, then ~3-10s warm).`,
    };
  }

  async function unlockPaidVoice({ voiceId, userId, costCents, kind = "extra_voice" }) {
    const voice = await env.DB.prepare(
      `SELECT id, user_id, slug, display_name, voice_description, context_type, base_model,
              COALESCE(tier, 'standard') AS tier, status,
              r2_heavy_adapter_key, COALESCE(heavy_status, 'none') AS heavy_status,
              heavy_recipe_version, heavy_error_message,
              COALESCE(generation, 1) AS generation,
              COALESCE(free_retrains_used, 0) AS free_retrains_used,
              r2_samples_key, r2_adapter_key,
              playbook_json, playbook_markdown, playbook_updated_at, recipe_version
       FROM voices WHERE id = ? AND user_id = ? LIMIT 1`
    )
      .bind(voiceId, userId)
      .first();

    if (!voice) {
      return { unlocked: false, reason: "voice_not_found" };
    }

    if ((kind === "enable_pro" || kind === "enable_heavy") && voice.status === "ready") {
      const gen = Number(voice.generation || 1);
      const heavyKey =
        gen > 1
          ? `adapters/${userId}/${voice.id}/heavy_adapter_gen${gen}.tar.gz`
          : `adapters/${userId}/${voice.id}/heavy_adapter.tar.gz`;
      await env.DB.prepare(
        `UPDATE voices SET heavy_status = 'queued', heavy_error_message = NULL, updated_at = datetime('now') WHERE id = ?`
      )
        .bind(voice.id)
        .run();
      const { jobId, dispatch } = await queueAndDispatchTraining({
        user: { id: userId },
        voice,
        paidVia: "stripe_checkout",
        costCents,
        trainEngines: "heavy_only",
        targetHeavyAdapterKey: heavyKey,
        samplesR2Key: voice.r2_samples_key,
        keepVoiceLive: true,
      });
      return { unlocked: true, enable_heavy: true, job_id: jobId, dispatched: Boolean(dispatch.dispatched) };
    }

    if (voice.status === "pending_payment") {
      await env.DB.prepare(
        `UPDATE voices SET status = 'queued', heavy_status = 'queued', updated_at = datetime('now') WHERE id = ?`
      )
        .bind(voice.id)
        .run();

      const { jobId, dispatch } = await queueAndDispatchTraining({
        user: { id: userId },
        voice,
        paidVia: "stripe_checkout",
        costCents,
        trainEngines: "dual",
      });
      return { unlocked: true, job_id: jobId, dispatched: Boolean(dispatch.dispatched) };
    }

    // Gen 2+ paid retrain checkout completion: every paid ($10) Gen-3+ retrain trains BOTH Standard 9B + Heavy 35B
    // independently of whether the style previously had Heavy enabled, while keeping current Gen live!
    if (voice.status === "ready") {
      const nextGen = Number(voice.generation || 1) + 1;
      const genSamplesKey = `samples/${userId}/${voice.id}/train_gen${nextGen}.jsonl`;
      const genAdapterKey = `adapters/${userId}/${voice.id}/adapter_gen${nextGen}.tar.gz`;
      const genHeavyAdapterKey = `adapters/${userId}/${voice.id}/heavy_adapter_gen${nextGen}.tar.gz`;
      const hasHeavy = voice.heavy_status === "ready" || Boolean(voice.r2_heavy_adapter_key) || voice.tier === "heavy";
      const retrainEngines = voice.tier === "heavy" && !voice.r2_heavy_adapter_key ? "heavy_only" : "dual";
      const staged = await env.ADAPTERS.get(genSamplesKey);
      if (!staged) {
        return { unlocked: false, reason: "retrain_dataset_not_staged" };
      }
      if (!hasHeavy && retrainEngines === "dual") {
        await env.DB.prepare(
          `UPDATE voices SET heavy_status = 'queued', heavy_error_message = NULL, updated_at = datetime('now') WHERE id = ?`
        )
          .bind(voice.id)
          .run();
      }

      const { jobId, dispatch } = await queueAndDispatchTraining({
        user: { id: userId },
        voice,
        paidVia: "stripe_checkout",
        costCents,
        trainEngines: retrainEngines,
        samplesR2Key: genSamplesKey,
        targetAdapterKey: genAdapterKey,
        targetHeavyAdapterKey: genHeavyAdapterKey,
        keepVoiceLive: true,
      });
      return {
        unlocked: true,
        retrain: true,
        train_engines: retrainEngines,
        target_generation: nextGen,
        job_id: jobId,
        dispatched: Boolean(dispatch.dispatched),
      };
    }

    return { unlocked: false, reason: "voice_not_pending" };
  }

  async function getVoicePlaybook(user, idOrSlug) {
    const voice = await findVoiceForUser(user.id, idOrSlug);
    if (!voice) {
      return { ok: false, status: 404, error: "Voice not found" };
    }

    const fit = inferVoiceFit(voice);
    let sampleExcerpts = [];
    if (!voice.playbook_json && voice.r2_samples_key && env.ADAPTERS && typeof env.ADAPTERS.get === "function") {
      try {
        const obj = await env.ADAPTERS.get(voice.r2_samples_key);
        if (obj) {
          const raw = await obj.text();
          for (const line of raw.split(/\r?\n/)) {
            const trimmed = line.trim();
            if (!trimmed) continue;
            try {
              const rec = JSON.parse(trimmed);
              if (rec && typeof rec.text === "string" && rec.text.trim()) {
                sampleExcerpts.push(rec.text.trim());
                if (sampleExcerpts.length >= 12) break;
              }
            } catch {
              // ignore malformed line
            }
          }
        }
      } catch {
        sampleExcerpts = [];
      }
    }

    const resolved = resolveVoicePlaybook({ ...voice, fit }, sampleExcerpts);
    return {
      ok: true,
      voice_id: voice.id,
      slug: voice.slug,
      display_name: voice.display_name,
      generation: Number(voice.generation || 1),
      recipe_version: voice.recipe_version || null,
      has_custom_playbook: resolved.has_custom_playbook,
      source: resolved.source,
      playbook_updated_at: voice.playbook_updated_at || null,
      playbook: resolved.playbook,
      playbook_markdown: resolved.playbook_markdown,
      word_range: resolved.word_range,
      recommended_params: resolved.recommended_params,
      ...(resolved.email_beats_scoped_to_direct
        ? {
            email_beats_scoped_to_direct: true,
            audience_scoping_note: resolved.audience_scoping_note,
          }
        : {}),
    };
  }

  async function updateVoicePlaybook(user, idOrSlug, body = {}) {
    const voice = await findVoiceForUser(user.id, idOrSlug);
    if (!voice) {
      return { ok: false, status: 404, error: "Voice not found" };
    }

    const patch = body && typeof body === "object" && !Array.isArray(body) ? body : {};
    const recognizedKeys = [
      "playbook",
      "playbook_markdown",
      "interview_context",
      "add_rule",
      "add_rules",
      "remove_rule",
      "remove_rules",
      "custom_rules",
      "recommended_params",
      "channel",
      "purpose",
      "anatomy",
      "bullet_prep_rules",
      "signature_moves",
      "taboos",
      "exemplars",
    ];
    const hasValidField = recognizedKeys.some((k) => patch[k] !== undefined);
    if (!hasValidField) {
      return {
        ok: false,
        status: 400,
        error:
          "Provide at least one playbook update field (playbook, playbook_markdown, interview_context, add_rule, add_rules, remove_rule, custom_rules, or recommended_params).",
      };
    }

    const fit = inferVoiceFit(voice);
    const voiceWithFit = { ...voice, fit };
    const current = resolveVoicePlaybook(voiceWithFit);
    const merged = mergePlaybookUpdate(current.playbook, patch, {
      voice: voiceWithFit,
      existingMarkdown: voice.playbook_markdown || null,
    });

    const serializedJson = JSON.stringify(merged.playbook);
    await env.DB.prepare(
      `UPDATE voices
       SET playbook_json = ?,
           playbook_markdown = ?,
           playbook_updated_at = datetime('now'),
           updated_at = datetime('now')
       WHERE id = ? AND user_id = ?`
    )
      .bind(serializedJson, merged.playbook_markdown, voice.id, user.id)
      .run();

    const updated = await findVoiceForUser(user.id, voice.id);
    return {
      ok: true,
      voice_id: voice.id,
      slug: voice.slug,
      display_name: voice.display_name,
      generation: Number(voice.generation || 1),
      recipe_version: updated?.recipe_version || voice.recipe_version || null,
      has_custom_playbook: true,
      source: "stored",
      playbook_updated_at: updated?.playbook_updated_at || new Date().toISOString(),
      playbook: merged.playbook,
      playbook_markdown: merged.playbook_markdown,
      word_range: merged.playbook.word_range,
      recommended_params: merged.playbook.recommended_params,
    };
  }

  async function saveVoiceEdit(
    user,
    idOrSlug,
    {
      original_draft,
      edited_text,
      notes = "",
      edit_note = "",
      verdict = "edited",
      request_id = null,
      source = "api",
      playbook_rule = "",
    } = {}
  ) {
    const voice = await findVoiceForUser(user.id, idOrSlug);
    if (!voice) {
      return { ok: false, status: 404, error: "Voice not found" };
    }

    const normVerdict = String(verdict || "edited").trim().toLowerCase();
    if (!VALID_EDIT_VERDICTS.has(normVerdict)) {
      return {
        ok: false,
        status: 400,
        error: "Invalid verdict. Must be 'edited', 'approved', or 'rejected'.",
      };
    }

    const originalDraft = String(original_draft || "").trim();
    let editedText = String(edited_text || "").trim();
    if (normVerdict === "approved" && !editedText) {
      editedText = originalDraft;
    } else if (normVerdict === "rejected" && !editedText) {
      editedText = originalDraft;
    }

    if (!originalDraft && !editedText) {
      return {
        ok: false,
        status: 400,
        error: "Provide non-empty 'original_draft' and 'edited_text'.",
      };
    }
    if (!editedText) {
      return {
        ok: false,
        status: 400,
        error: "Provide non-empty 'edited_text' with the final text.",
      };
    }

    const finalOriginalDraft = originalDraft || editedText;
    const notesText = Array.isArray(notes)
      ? notes.map((n) => String(n).trim()).filter(Boolean).join("\n").slice(0, 8000)
      : String(notes || "").trim().slice(0, 8000);
    const editNoteText = String(edit_note || "").trim().slice(0, 1000);
    const requestId = request_id ? String(request_id).trim().slice(0, 128) : null;
    const normSource = String(source || "api").trim().toLowerCase();
    const safeSource = VALID_EDIT_SOURCES.has(normSource) ? normSource : "api";
    const generation = Number(voice.generation || 1);
    const editId = generateId("edt");
    const createdAt = new Date().toISOString();

    await env.DB.prepare(
      `INSERT INTO voice_edits
         (id, voice_id, user_id, generation, request_id, verdict, notes_text, original_draft, edited_text, edit_note, source, created_at)
       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`
    )
      .bind(
        editId,
        voice.id,
        user.id,
        generation,
        requestId,
        normVerdict,
        notesText || null,
        finalOriginalDraft,
        editedText,
        editNoteText || null,
        safeSource,
        createdAt
      )
      .run();

    const pendingRow = await env.DB.prepare(
      `SELECT COUNT(*) AS cnt
       FROM voice_edits
       WHERE voice_id = ? AND consumed_in_generation IS NULL AND verdict != 'rejected'`
    )
      .bind(voice.id)
      .first();
    const pendingEditsCount = Number(pendingRow?.cnt || 0);

    let playbookUpdated = false;
    let addedPlaybookRule = null;
    let customRulesCount = null;
    const rawPlaybookRule =
      typeof playbook_rule === "string"
        ? playbook_rule.replace(/\s+/g, " ").trim().slice(0, MAX_CUSTOM_RULE_CHARS)
        : "";
    if (rawPlaybookRule) {
      const fit = inferVoiceFit(voice);
      const voiceWithFit = { ...voice, fit };
      const currentPb = resolveVoicePlaybook(voiceWithFit);
      const mergedPb = mergePlaybookUpdate(
        currentPb.playbook,
        { add_rule: rawPlaybookRule },
        { voice: voiceWithFit, existingMarkdown: voice.playbook_markdown || null }
      );
      await env.DB.prepare(
        `UPDATE voices
         SET playbook_json = ?,
             playbook_markdown = ?,
             playbook_updated_at = datetime('now'),
             updated_at = datetime('now')
         WHERE id = ? AND user_id = ?`
      )
        .bind(JSON.stringify(mergedPb.playbook), mergedPb.playbook_markdown, voice.id, user.id)
        .run();
      playbookUpdated = true;
      addedPlaybookRule = rawPlaybookRule;
      customRulesCount = mergedPb.playbook.custom_rules.length;
    }

    return {
      ok: true,
      status: 201,
      edit: {
        id: editId,
        voice_id: voice.id,
        generation,
        request_id: requestId,
        verdict: normVerdict,
        notes_text: notesText || null,
        original_draft: finalOriginalDraft,
        edited_text: editedText,
        edit_note: editNoteText || null,
        source: safeSource,
        consumed_in_generation: null,
        created_at: createdAt,
      },
      voice_slug: voice.slug,
      generation,
      pending_edits_count: pendingEditsCount,
      recommended_retrain_threshold: RECOMMENDED_RETRAIN_THRESHOLD,
      playbook_updated: playbookUpdated,
      ...(addedPlaybookRule ? { playbook_rule: addedPlaybookRule, custom_rules_count: customRulesCount } : {}),
    };
  }

  async function listVoiceEdits(user, idOrSlug, { pendingOnly = false, limit = 50 } = {}) {
    const voice = await findVoiceForUser(user.id, idOrSlug);
    if (!voice) {
      return { ok: false, status: 404, error: "Voice not found" };
    }

    const safeLimit = Math.max(1, Math.min(200, Math.round(Number(limit) || 50)));
    const whereExtra = pendingOnly ? " AND consumed_in_generation IS NULL" : "";
    const { results } = await env.DB.prepare(
      `SELECT id, voice_id, generation, request_id, verdict, notes_text,
              original_draft, edited_text, edit_note, source, consumed_in_generation, created_at
       FROM voice_edits
       WHERE voice_id = ? AND user_id = ?${whereExtra}
       ORDER BY created_at DESC
       LIMIT ?`
    )
      .bind(voice.id, user.id, safeLimit)
      .all();

    return {
      ok: true,
      voice_id: voice.id,
      voice_slug: voice.slug,
      generation: Number(voice.generation || 1),
      pending_count: Number(voice.pending_edits_count || 0),
      total_count: Number(voice.total_edits_count || 0),
      recommended_retrain_threshold: RECOMMENDED_RETRAIN_THRESHOLD,
      edits: (results || []).map((r) => ({
        id: r.id,
        voice_id: r.voice_id,
        generation: Number(r.generation || 1),
        request_id: r.request_id || null,
        verdict: r.verdict,
        notes_text: r.notes_text || null,
        original_draft: r.original_draft,
        edited_text: r.edited_text,
        edit_note: r.edit_note || null,
        source: r.source,
        consumed_in_generation: r.consumed_in_generation != null ? Number(r.consumed_in_generation) : null,
        created_at: r.created_at,
      })),
    };
  }

  async function deleteVoiceEdit(user, idOrSlug, editId) {
    const voice = await findVoiceForUser(user.id, idOrSlug);
    if (!voice) {
      return { ok: false, status: 404, error: "Voice not found" };
    }

    const res = await env.DB.prepare(
      `DELETE FROM voice_edits WHERE id = ? AND voice_id = ? AND user_id = ?`
    )
      .bind(editId, voice.id, user.id)
      .run();

    if (!res?.meta?.changes) {
      return { ok: false, status: 404, error: "Voice edit not found" };
    }

    const pendingRow = await env.DB.prepare(
      `SELECT COUNT(*) AS cnt
       FROM voice_edits
       WHERE voice_id = ? AND consumed_in_generation IS NULL AND verdict != 'rejected'`
    )
      .bind(voice.id)
      .first();

    return {
      ok: true,
      deleted: true,
      id: editId,
      voice_slug: voice.slug,
      pending_edits_count: Number(pendingRow?.cnt || 0),
    };
  }

  async function retrainVoice(
    user,
    idOrSlug,
    {
      extra_samples = [],
      additional_samples = [],
      voice_description = undefined,
      interview_context = undefined,
      playbook = undefined,
      custom_rules = undefined,
      create_checkout = false,
    } = {}
  ) {
    const voice = await findVoiceForUser(user.id, idOrSlug);
    if (!voice) {
      return { ok: false, status: 404, error: "Voice not found" };
    }

    // Concurrency guard: prevent runaway GPU spend (max 2 active training jobs per user; 6 for unlimited admin)
    const maxConcurrentJobs = isUnlimitedUser(env, user) ? 6 : MAX_CONCURRENT_TRAIN_JOBS;
    const activeJobsRow = await env.DB.prepare(
      `SELECT COUNT(*) AS cnt FROM training_jobs
       WHERE user_id = ? AND status IN ('queued', 'cleaning', 'training')`
    )
      .bind(user.id)
      .first();
    if (Number(activeJobsRow?.cnt || 0) >= maxConcurrentJobs) {
      return {
        ok: false,
        status: 429,
        error: `You already have ${maxConcurrentJobs} voice training jobs running. Wait for one to finish before starting another.`,
      };
    }

    const rawExtraSamples = [
      ...parseRawSamplesInput(extra_samples ?? []),
      ...parseRawSamplesInput(additional_samples ?? []),
    ];
    if (rawExtraSamples.length > MAX_TRAIN_SAMPLES) {
      return {
        ok: false,
        status: 400,
        error: `Maximum ${MAX_TRAIN_SAMPLES} additional samples per retrain.`,
      };
    }
    const hasDescriptionUpdate =
      typeof voice_description === "string" && voice_description.trim().length > 0;
    const trimmedVoiceDescription = hasDescriptionUpdate
      ? voice_description.trim().slice(0, 1000)
      : null;
    const normalizedRetrainInterview =
      interview_context !== undefined ? normalizeInterviewContext(interview_context) : undefined;
    const hasRetrainPlaybookUpdate =
      normalizedRetrainInterview !== undefined ||
      (playbook && typeof playbook === "object" && !Array.isArray(playbook)) ||
      (Array.isArray(custom_rules) && custom_rules.length > 0);

    const { results: editRows } = await env.DB.prepare(
      `SELECT id, verdict, edited_text, edit_note, consumed_in_generation
       FROM voice_edits
       WHERE voice_id = ? AND user_id = ? AND verdict != 'rejected'
       ORDER BY created_at ASC`
    )
      .bind(voice.id, user.id)
      .all();

    const allEdits = editRows || [];
    const pendingEdits = allEdits.filter((e) => e.consumed_in_generation == null);

    if (
      pendingEdits.length === 0 &&
      rawExtraSamples.length === 0 &&
      !hasDescriptionUpdate &&
      !hasRetrainPlaybookUpdate
    ) {
      return {
        ok: false,
        status: 400,
        error: `No pending edits, additional_samples, or updated voice_description found for '${voice.slug}'. Save at least 1 edit, pass additional_samples, or provide an updated voice_description before retraining.`,
      };
    }

    // 1. Read cumulative base + prior-generation samples JSONL from R2.
    //    If this voice was upgraded to Gen >= 2 before r2_samples_key began advancing automatically,
    //    self-heal by checking train_gen{currentGen}.jsonl first so prior extra_samples are never lost.
    const currentGen = Number(voice.generation || 1);
    const nextGen = currentGen + 1;
    const candidateKeys = [];
    if (currentGen >= 2 && (!voice.r2_samples_key || /\/train\.jsonl$/i.test(voice.r2_samples_key))) {
      candidateKeys.push(`samples/${user.id}/${voice.id}/train_gen${currentGen}.jsonl`);
    }
    if (voice.r2_samples_key) {
      candidateKeys.push(voice.r2_samples_key);
    }

    const originalRecords = [];
    const seenCorpusTexts = new Set();
    let baseObj = null;
    for (const k of candidateKeys) {
      const candidate = await env.ADAPTERS.get(k);
      if (candidate) {
        baseObj = candidate;
        break;
      }
    }
    if (baseObj) {
      const rawJsonl = await baseObj.text();
      for (const line of rawJsonl.split(/\r?\n/)) {
        const trimmed = line.trim();
        if (!trimmed) continue;
        try {
          const parsed = JSON.parse(trimmed);
          if (!parsed || typeof parsed.text !== "string" || !parsed.text.trim()) continue;
          // Skip prior cloud-edit rows stored in train_genN.jsonl because step 2 re-merges
          // all non-rejected voice_edits cleanly with exact 1x/2x weighting (prevents double-counting).
          const recId = String(parsed.id || "");
          if (parsed.source === "voice_edit" || recId.startsWith("edt_")) continue;
          const cleanText = parsed.text.trim();
          const normKey = cleanText.toLowerCase().replace(/\s+/g, " ");
          if (seenCorpusTexts.has(normKey)) continue;
          seenCorpusTexts.add(normKey);
          originalRecords.push({
            id: recId || `${voice.id}_orig_${originalRecords.length + 1}`,
            context_type: parsed.context_type || voice.context_type || "general",
            words: Number(parsed.words || cleanText.split(/\s+/).length),
            text: cleanText,
          });
        } catch {
          // ignore malformed JSONL lines
        }
      }
    }

    // 2. Include all non-rejected cloud edits (pending 'edited' items get 2x upsampling weight)
    const editRecords = [];
    let pendingEditsUsed = 0;
    let historicalEditsUsed = 0;
    for (const edit of allEdits) {
      const cleaned = cleanSingleSample(edit.edited_text, { minWords: 3 });
      const text = cleaned.ok ? cleaned.text : detoxDashesAndQuotes(String(edit.edited_text || "").trim());
      const words = text.split(/\s+/).filter(Boolean).length;
      if (!text || words < 3) continue;

      const isPending = edit.consumed_in_generation == null;
      const weight = isPending && edit.verdict === "edited" ? 2 : 1;
      if (isPending) pendingEditsUsed += 1;
      else historicalEditsUsed += 1;

      for (let w = 0; w < weight; w += 1) {
        editRecords.push({
          id: `${edit.id}${weight > 1 ? `_w${w + 1}` : ""}`,
          source: "voice_edit",
          verdict: edit.verdict || "edited",
          ...(edit.edit_note ? { edit_note: String(edit.edit_note).trim().slice(0, 1000) } : {}),
          context_type: voice.context_type || "general",
          words,
          text,
        });
      }
    }

    // 3. Clean any optional additional_samples / extra_samples through Zero-Orphan Cleanroom
    const extraClean = rawExtraSamples.length > 0
      ? cleanroomPreprocess(rawExtraSamples)
      : { cleaned: [], keptCount: 0, droppedCount: 0, dropReasons: {} };
    const extraRecords = [];
    for (let idx = 0; idx < extraClean.cleaned.length; idx += 1) {
      const item = extraClean.cleaned[idx];
      const normKey = item.text.toLowerCase().replace(/\s+/g, " ");
      if (seenCorpusTexts.has(normKey)) continue;
      seenCorpusTexts.add(normKey);
      extraRecords.push({
        id: `${voice.id}_gen${nextGen}_extra_${idx + 1}`,
        context_type: voice.context_type || "general",
        words: item.words,
        text: item.text,
      });
    }

    const mergedRecords = [...originalRecords, ...editRecords, ...extraRecords];
    if (mergedRecords.length < MIN_TRAIN_SAMPLES) {
      return {
        ok: false,
        status: 400,
        error: `Only ${mergedRecords.length} clean training samples available for retrain (minimum ${MIN_TRAIN_SAMPLES} required).`,
      };
    }

    // Persist updated voice_description and/or playbook metadata on the voice before staging & dispatching to Daytona
    let voiceForDispatch = voice;
    if (hasDescriptionUpdate) {
      await env.DB.prepare(
        `UPDATE voices SET voice_description = ?, updated_at = datetime('now') WHERE id = ? AND user_id = ?`
      )
        .bind(trimmedVoiceDescription, voice.id, user.id)
        .run();
      voiceForDispatch = { ...voiceForDispatch, voice_description: trimmedVoiceDescription };
    }
    if (hasRetrainPlaybookUpdate) {
      const fit = inferVoiceFit(voiceForDispatch);
      const voiceWithFit = { ...voiceForDispatch, fit };
      const currentPb = resolveVoicePlaybook(voiceWithFit);
      const mergedPb = mergePlaybookUpdate(
        currentPb.playbook,
        {
          ...(playbook && typeof playbook === "object" && !Array.isArray(playbook) ? { playbook } : {}),
          ...(normalizedRetrainInterview !== undefined ? { interview_context: normalizedRetrainInterview } : {}),
          ...(Array.isArray(custom_rules) && custom_rules.length > 0 ? { add_rules: custom_rules } : {}),
        },
        { voice: voiceWithFit, existingMarkdown: voice.playbook_markdown || null }
      );
      const serializedPb = JSON.stringify(mergedPb.playbook);
      await env.DB.prepare(
        `UPDATE voices
         SET playbook_json = ?,
             playbook_markdown = ?,
             playbook_updated_at = datetime('now'),
             updated_at = datetime('now')
         WHERE id = ? AND user_id = ?`
      )
        .bind(serializedPb, mergedPb.playbook_markdown, voice.id, user.id)
        .run();
      voiceForDispatch = {
        ...voiceForDispatch,
        playbook_json: serializedPb,
        playbook_markdown: mergedPb.playbook_markdown,
      };
    }

    const genSamplesKey = `samples/${user.id}/${voice.id}/train_gen${nextGen}.jsonl`;
    const genAdapterKey = `adapters/${user.id}/${voice.id}/adapter_gen${nextGen}.tar.gz`;
    const jsonlPayload = mergedRecords.map((rec) => JSON.stringify(rec)).join("\n") + "\n";

    // Re-read fresh billing state from D1
    const freshUser = await env.DB.prepare(
      `SELECT id, email, stripe_customer_id, credit_balance_micros FROM users WHERE id = ? LIMIT 1`
    )
      .bind(user.id)
      .first();
    if (!freshUser) {
      return { ok: false, status: 404, error: "User record not found" };
    }

    // Stage merged Gen N+1 dataset in R2 (needed both for immediate training and Stripe checkout unlock)
    await env.ADAPTERS.put(genSamplesKey, jsonlPayload, {
      httpMetadata: { contentType: "application/x-ndjson" },
    });

    let paidVia = null;
    let costCents = 0;
    const hasHeavy = voice.heavy_status === "ready" || Boolean(voice.r2_heavy_adapter_key) || voice.tier === "heavy";
    const willBePaidRetrain = Number(voice.free_retrains_used || 0) > 0 || nextGen >= 3;
    const retrainTier = hasHeavy || willBePaidRetrain ? "dual" : "standard";
    const retrainPriceCents = pricing.extraVoicePriceCents;
    const retrainPriceMicros = pricing.extraVoicePriceMicros;

    if (isUnlimitedUser(env, freshUser)) {
      paidVia = "unlimited";
      costCents = 0;
    }

    // Every voice includes 1 free Generation-2 polish retrain
    if (!paidVia && Number(voice.free_retrains_used || 0) === 0) {
      const freeClaim = await env.DB.prepare(
        `UPDATE voices
         SET free_retrains_used = 1, updated_at = datetime('now')
         WHERE id = ? AND user_id = ? AND COALESCE(free_retrains_used, 0) = 0`
      )
        .bind(voice.id, user.id)
        .run();
      if (freeClaim?.meta?.changes === 1) {
        paidVia = "free_retrain";
        costCents = 0;
      }
    }

    if (!paidVia && Number(freshUser.credit_balance_micros) >= retrainPriceMicros) {
      const debit = await env.DB.prepare(
        `UPDATE users
         SET credit_balance_micros = credit_balance_micros - ?
         WHERE id = ? AND credit_balance_micros >= ?`
      )
        .bind(retrainPriceMicros, user.id, retrainPriceMicros)
        .run();
      if (debit?.meta?.changes === 1) {
        paidVia = "credits";
        costCents = retrainPriceCents;
      }
    }

    if (!paidVia) {
      if (create_checkout && env.STRIPE_SECRET_KEY) {
        const checkout = await createCheckoutSession(env, {
          user: freshUser,
          kind: "extra_voice",
          tier: retrainTier,
          amountCents: retrainPriceCents,
          voiceId: voice.id,
          voiceSlug: `${voice.slug} (Gen ${nextGen} retrain)`,
        });
        return {
          ok: false,
          status: 402,
          tier: retrainTier,
          error: `Your 1 free polish retrain for '${voice.slug}' has been used. Retraining to Generation ${nextGen} costs $${(
            retrainPriceCents / 100
          ).toFixed(0)}. Complete checkout to start training while Gen ${currentGen} stays live.`,
          voice_id: voice.id,
          voice_slug: voice.slug,
          target_generation: nextGen,
          required_cents: retrainPriceCents,
          checkout_url: checkout.ok ? checkout.url : null,
        };
      }

      return {
        ok: false,
        status: 402,
        tier: retrainTier,
        error: `Your 1 free polish retrain for '${voice.slug}' has been used. Retraining to Generation ${nextGen} costs $${(
          retrainPriceCents / 100
        ).toFixed(0)}. Add credits via /api/billing/checkout or pass create_checkout: true.`,
        voice_id: voice.id,
        voice_slug: voice.slug,
        target_generation: nextGen,
        required_cents: retrainPriceCents,
        credit_balance_micros: Number(freshUser.credit_balance_micros || 0),
      };
    }

    const keepVoiceLive = voice.status === "ready" && Boolean(voice.r2_adapter_key);
    const genHeavyAdapterKey = `adapters/${user.id}/${voice.id}/heavy_adapter_gen${nextGen}.tar.gz`;
    // Every paid Gen-3+ retrain ($10 credits, Stripe, or unlimited) trains BOTH Standard 9B + Heavy 35B
    // independently of whether this style already had Heavy enabled!
    const isPaidOrDualRetrain = paidVia !== "free_retrain" || hasHeavy;
    const retrainEngines =
      voice.tier === "heavy" && !voice.r2_heavy_adapter_key
        ? "heavy_only"
        : isPaidOrDualRetrain
          ? "dual"
          : "standard_only";
    if (!hasHeavy && retrainEngines === "dual") {
      await env.DB.prepare(
        `UPDATE voices SET heavy_status = 'queued', heavy_error_message = NULL, updated_at = datetime('now') WHERE id = ? AND user_id = ?`
      )
        .bind(voice.id, user.id)
        .run();
    }
    const { jobId, dispatch } = await queueAndDispatchTraining({
      user,
      voice: voiceForDispatch,
      paidVia,
      costCents,
      trainEngines: retrainEngines,
      samplesR2Key: genSamplesKey,
      targetAdapterKey: genAdapterKey,
      targetHeavyAdapterKey: isPaidOrDualRetrain ? genHeavyAdapterKey : null,
      keepVoiceLive,
    });
    const updatedVoice = await findVoiceForUser(user.id, voice.id);
    if (dispatch.configured && !dispatch.dispatched) {
      return {
        ok: false,
        status: 503,
        error: formatErrorString(
          dispatch.error,
          "Retrain GPU dispatch failed. Your free retrain or credits have been restored automatically."
        ),
        voice: formatVoiceRow(updatedVoice),
        job_id: jobId,
        train_engines: retrainEngines,
        generation: currentGen,
        target_generation: nextGen,
        zero_downtime: keepVoiceLive,
        paid_via: paidVia,
        cost_cents: costCents,
        provider: "daytona",
        provider_job_id: null,
        gpu_dispatched: false,
        refunded: paidVia === "free_retrain" || paidVia === "credits",
      };
    }

    return {
      ok: true,
      status: 202,
      voice: formatVoiceRow(updatedVoice),
      job_id: jobId,
      train_engines: retrainEngines,
      generation: currentGen,
      target_generation: nextGen,
      zero_downtime: keepVoiceLive,
      is_free_retrain: paidVia === "free_retrain",
      provider: "daytona",
      provider_job_id: dispatch.providerJobId || null,
      paid_via: paidVia,
      cost_cents: costCents,
      gpu_dispatched: Boolean(dispatch.dispatched),
      dataset_summary: {
        original_samples: originalRecords.length,
        pending_edits_used: pendingEditsUsed,
        historical_edits_used: historicalEditsUsed,
        extra_samples_kept: extraClean.keptCount,
        total_training_records: mergedRecords.length,
      },
      polling_instructions: keepVoiceLive
        ? `Zero-downtime Generation ${nextGen} retrain started. Because Generation ${currentGen} remains live, voice.status stays 'ready'; poll get_voice_status until voice.generation === ${nextGen} (or latest_job.status === 'ready').`
        : `Poll get_voice_status until voice.status === 'ready' and voice.generation === ${nextGen}.`,
      ...(dispatch.configured ? {} : { note: "Retrain queued; DAYTONA_API_KEY not configured yet." }),
    };
  }

  async function draftInVoice(
    auth,
    {
      model,
      tier = undefined,
      source_text = "",
      draft = "",
      text = "",
      notes = null,
      context = "",
      glossary = null,
      format = "auto",
      messages = null,
      mode = "auto",
      max_tokens = 512,
      temperature = 0.88,
      target_words = null,
      max_chars = null,
      protected_spans = undefined,
      avoid = undefined,
      banned_strings = undefined,
      max_words = undefined,
      person = undefined,
      audience = undefined,
      tense = undefined,
      goal = undefined,
      register = undefined,
      no_anecdotes = undefined,
      strict = undefined,
      sentence_audit = undefined,
      return_candidates = undefined,
    },
    callOptions = {}
  ) {
    const { cleanModelId: modelId, requestedTier } = parseModelAndTier(model, tier);
    if (!modelId) {
      return { ok: false, status: 400, error: "Missing 'model' (voice slug or ID)." };
    }

    const p2 = parsePhase2ControlParams({
      protected_spans,
      avoid,
      banned_strings,
      max_words,
      person,
      audience,
      tense,
      goal,
      register,
      no_anecdotes,
      strict,
      sentence_audit,
      return_candidates,
    });
    if (!p2.ok) {
      return p2;
    }

    const voice = await findVoiceForUser(auth.user.id, modelId);
    if (!voice) {
      return { ok: false, status: 404, error: `Voice '${modelId}' not found in your workspace.` };
    }
    if (voice.status !== "ready") {
      return {
        ok: false,
        status: 409,
        error: `Voice '${voice.slug}' is currently '${voice.status}' and not ready for drafting yet.`,
      };
    }

    // Real balance guard: block drafting at $0.00 and return clickable $20 top-up link
    const balRow = await env.DB.prepare(
      `SELECT id, email, stripe_customer_id, credit_balance_micros, created_at FROM users WHERE id = ? LIMIT 1`
    )
      .bind(auth.user.id)
      .first();
    const unlimited = isUnlimitedUser(env, balRow || auth.user);
    const balanceMicros = Number(balRow?.credit_balance_micros || 0);
    if (!unlimited && balanceMicros <= 0) {
      let checkoutUrl = null;
      if (env.STRIPE_SECRET_KEY && balRow) {
        const ck = await createCheckoutSession(env, {
          user: balRow,
          kind: "credits",
          amountCents: 2000,
        });
        if (ck.ok) checkoutUrl = ck.url;
      }
      return {
        ok: false,
        status: 402,
        error: "Your API credit balance is $0.00. Top up credits in Billing to continue drafting.",
        credit_balance_micros: 0,
        checkout_url: checkoutUrl,
      };
    }

    const resolvedSourceText = String(source_text || draft || text || "").trim();
    const normalizedNotes = Array.isArray(notes)
      ? notes.map((n) => String(n).trim()).filter(Boolean)
      : typeof notes === "string" && notes.trim()
        ? notes
            .split(/\n+/)
            .map((n) => n.replace(/^[-*•]\s*/, "").trim())
            .filter(Boolean)
        : [];

    const contextText = String(context || "");
    const cleanGlossary = normalizeGlossaryInput(glossary);
    const glossaryText = cleanGlossary
      ? typeof cleanGlossary === "string"
        ? cleanGlossary
        : JSON.stringify(cleanGlossary)
      : "";
    const messagesText = Array.isArray(messages)
      ? messages
          .map((m) => (typeof m?.content === "string" ? m.content : JSON.stringify(m?.content || "")))
          .join("\n")
      : "";

    const combinedInput = [resolvedSourceText, normalizedNotes.join("\n"), contextText, glossaryText, messagesText]
      .filter(Boolean)
      .join("\n\n");

    if (!combinedInput.trim()) {
      return { ok: false, status: 400, error: "Provide 'source_text' (or 'notes' / 'messages') to draft." };
    }

    const estimatedInputTokens = estimateTokens(combinedInput);
    if (estimatedInputTokens > pricing.maxContextTokens) {
      return {
        ok: false,
        status: 400,
        error: `Input exceeds maximum context window of ${pricing.maxContextTokens} tokens (estimated ${estimatedInputTokens} tokens).`,
        max_context_tokens: pricing.maxContextTokens,
        estimated_input_tokens: estimatedInputTokens,
      };
    }

    const clampedMaxTokens = Math.max(16, Math.min(4096, Number(max_tokens) || 512));
    const rawMode = String(mode || "auto").trim().toLowerCase();
    const normalizedMode = rawMode === "rephrase" ? "translate" : rawMode;
    const resolvedMode = VALID_DRAFT_MODES.has(rawMode) ? normalizedMode : "auto";
    const resolvedTemp =
      temperature !== undefined && temperature !== null && temperature !== "" && Number.isFinite(Number(temperature))
        ? Math.max(0.05, Math.min(2.0, Number(temperature)))
        : 0.88;
    const resolvedFormat = String(format || "auto").trim().toLowerCase().slice(0, 40) || "auto";

    const factsString =
      normalizedNotes.length > 0
        ? normalizedNotes.map((n) => (n.startsWith("-") ? n : `- ${n}`)).join("\n")
        : resolvedSourceText || messagesText;

    // Auto-bridge explicit hedge prohibitions saved in Playbook custom_rules into GPU avoid terms
    const mergedPayloadFields = { ...p2.payloadFields };
    try {
      const pbObj = voice.playbook_json ? JSON.parse(voice.playbook_json) : null;
      const customRules = Array.isArray(pbObj?.custom_rules) ? pbObj.custom_rules : [];
      const wantsNoHedges = customRules.some((r) => /\b(?:no|avoid|never\s+use|ban|without)\s+hedg/i.test(String(r || "")));
      if (wantsNoHedges) {
        const existingAvoid = Array.isArray(mergedPayloadFields.avoid) ? [...mergedPayloadFields.avoid] : [];
        const existingLower = new Set(existingAvoid.map((x) => String(x).toLowerCase()));
        for (const hedge of ["might", "generally", "perhaps", "seemingly"]) {
          if (!existingLower.has(hedge)) {
            existingAvoid.push(hedge);
            existingLower.add(hedge);
          }
        }
        mergedPayloadFields.avoid = existingAvoid.slice(0, 32);
      }
    } catch {
      // Ignore malformed playbook JSON
    }

    const isLegacyProRow = voice.tier === "heavy" || voice.tier === "pro";
    const voiceTier =
      requestedTier === "pro" || requestedTier === "heavy"
        ? "pro"
        : requestedTier === "standard"
          ? "standard"
          : isLegacyProRow && !voice.r2_heavy_adapter_key
            ? "pro"
            : "standard";
    const gpuTier = voiceTier === "pro" ? "heavy" : "standard";
    const resolvedAdapterKey =
      voiceTier === "pro"
        ? voice.r2_heavy_adapter_key || (isLegacyProRow ? voice.r2_adapter_key : null)
        : voice.r2_adapter_key || null;
    if (voiceTier === "pro" && !resolvedAdapterKey) {
      const hSt = String(voice.heavy_status || "none").toLowerCase();
      return {
        ok: false,
        status: 409,
        error:
          hSt === "queued" || hSt === "cleaning" || hSt === "training"
            ? `Prosode Pro (35B Thinking) for '${voice.slug}' is still '${hSt}'. Draft with tier='standard' now or poll get_voice_status until pro_ready is true.`
            : `Prosode Pro (35B Thinking) is not enabled on '${voice.slug}' yet. Call enable_pro_voice (POST /v1/voices/${voice.slug}/enable-pro) or click 'Enable Pro 35B' in /app - free for existing accounts, $10 flat for free-tier styles.`,
      };
    }
    // Matches prosode-gpu/daytona_infer_server.py InferRequest schema (innate structure + glossary + Phase 1/2 controls)
    const inferPayload = {
      voice_id: voice.id,
      tier: gpuTier,
      adapter_key: resolvedAdapterKey,
      ...(resolvedSourceText ? { source_text: resolvedSourceText } : {}),
      facts: factsString,
      voice_description: describeVoice(voice),
      format: resolvedFormat,
      voice_context_type: voice.context_type || "post",
      ...(target_words && Number(target_words) >= 3 ? { target_words: Math.min(2000, Math.round(Number(target_words))) } : {}),
      ...(max_chars && Number(max_chars) >= 20 ? { max_chars: Math.min(20000, Math.round(Number(max_chars))) } : {}),
      context: contextText || null,
      ...(cleanGlossary ? { glossary: cleanGlossary } : {}),
      ...mergedPayloadFields,
      mode: resolvedMode,
      num_candidates: voiceTier === "pro" ? 4 : 6,
      max_tokens: clampedMaxTokens,
      temperature: resolvedTemp,
    };
    const inferRes = await callInferenceEngine(env, inferPayload, {
      tier: gpuTier,
      ...(callOptions?.ensureBudgetMs ? { ensureBudgetMs: callOptions.ensureBudgetMs } : {}),
      ...(callOptions?.requestBudgetMs ? { requestBudgetMs: callOptions.requestBudgetMs } : {}),
    });

    if (!inferRes.ok) {
      if (inferRes.warming) {
        const wd = formatWarmingDetails(voiceTier, inferRes.warmingCause);
        return {
          ok: false,
          status: 503,
          warming: true,
          tier: wd.tier,
          ...(wd.warming_cause ? { warming_cause: wd.warming_cause } : {}),
          warming_stage: wd.warming_stage,
          estimated_wait_sec: wd.estimated_wait_sec,
          ...(inferRes.sandboxId ? { sandbox_id: inferRes.sandboxId } : {}),
          ...(inferRes.snapshot ? { snapshot: inferRes.snapshot } : {}),
          retry_after_sec: wd.retry_after_sec,
          user_message: wd.user_message,
          message: wd.message,
          error: wd.user_message,
        };
      }
      return {
        ok: false,
        status: inferRes.status || 502,
        error: formatErrorString(inferRes.error, "Inference request failed.").replace(/\bdaytona\b/gi, "inference"),
      };
    }

    const inputTokens = inferRes.inputTokens > 0 ? inferRes.inputTokens : estimatedInputTokens;
    const outputTokens = inferRes.outputTokens > 0 ? inferRes.outputTokens : estimateTokens(inferRes.text);
    const costMicros = unlimited
      ? 0
      : calculateCostMicros(inputTokens, outputTokens, env, balRow || auth.user, { tier: voiceTier });
    const usageId = generateId("usg");

    await env.DB.batch([
      env.DB.prepare(
        `INSERT INTO usage_events
           (id, user_id, voice_id, api_key_id, input_tokens, output_tokens, cost_micros, latency_ms)
         VALUES (?, ?, ?, ?, ?, ?, ?, ?)`
      ).bind(
        usageId,
        auth.user.id,
        voice.id,
        auth.apiKey?.id || null,
        inputTokens,
        outputTokens,
        costMicros,
        Math.round(inferRes.latencyMs || 0)
      ),
      env.DB.prepare(
        `UPDATE users
         SET credit_balance_micros = MAX(0, credit_balance_micros - ?)
         WHERE id = ?`
      ).bind(costMicros, auth.user.id),
    ]);

    const mergedFaithfulness = mergeFaithfulness(inferRes.faithfulness, inferRes.raw?.faithfulness);
    const localDraftWarnings = detectStructuredMarkdownWarnings(resolvedSourceText || factsString);
    const mergedWarnings = mergeWarnings(localDraftWarnings, inferRes.raw?.warnings);
    const returnedCandidates =
      p2.values.return_candidates > 1 && Array.isArray(inferRes.raw?.candidates)
        ? inferRes.raw.candidates.slice(0, p2.values.return_candidates)
        : null;
    const filteredCandidatesCount = Number(inferRes.raw?.filtered_candidates_count || 0);

    const hasProAlready =
      voice.heavy_status === "ready" || Boolean(voice.r2_heavy_adapter_key) || isLegacyProRow;
    const proPending = ["queued", "cleaning", "training"].includes(String(voice.heavy_status || "").toLowerCase());
    const freeProEligible = isLegacyHeavyUpgradeEligible(balRow || auth.user, env) || unlimited;
    const proUpgradeHint =
      voiceTier === "standard" && !hasProAlready && !proPending
        ? freeProEligible
          ? `Prosode Pro (35B Thinking) is available FREE to enable on '${voice.slug}' for deeper reasoning and long-form writing (zero downtime on Standard 9B). Let the user know or call enable_pro_voice(voice_id='${voice.slug}').`
          : `Prosode Pro (35B Thinking) can be unlocked on '${voice.slug}' ($10 flat) via enable_pro_voice(voice_id='${voice.slug}') for deeper reasoning and long-form drafts.`
        : null;

    return {
      ok: true,
      id: usageId,
      model: voice.slug,
      voice_id: voice.id,
      tier: voiceTier,
      generation: Number(voice.generation || 1),
      draft: inferRes.text,
      ...(returnedCandidates ? { candidates: returnedCandidates } : {}),
      ...(filteredCandidatesCount > 0 ? { filtered_candidates_count: filteredCandidatesCount } : {}),
      ...(mergedWarnings.length ? { warnings: mergedWarnings } : {}),
      ...(inferRes.inferredFormat ? { inferred_format: inferRes.inferredFormat } : {}),
      ...(mergedFaithfulness ? { faithfulness: mergedFaithfulness } : {}),
      ...(proUpgradeHint ? { pro_upgrade_hint: proUpgradeHint, pro_upgrade_free: freeProEligible } : {}),
      usage: {
        input_tokens: inputTokens,
        output_tokens: outputTokens,
        ...(inferRes.reasoningTokens > 0
          ? { reasoning_tokens: inferRes.reasoningTokens, prose_tokens: inferRes.proseTokens }
          : {}),
        total_tokens: inputTokens + outputTokens,
        cost_micros: costMicros,
        cost_usd: microsToUsdString(costMicros),
        latency_ms: Math.round(inferRes.latencyMs || 0),
      },
      _telemetry: {
        sandbox_id: inferRes.sandboxId || null,
        snapshot: inferRes.snapshot || null,
        tier: voiceTier,
      },
    };
  }

  function makeDeletionMarker(text) {
    let mark = "\uE000";
    while (String(text || "").includes(mark)) {
      mark += "\uE000";
    }
    return mark;
  }

  function tidyTextAfterScopedDeletions(text, marker) {
    const esc = marker.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    let out = String(text || "");
    // Tidy whitespace and punctuation ONLY around deletion markers (never mutate untouched spans!)
    out = out.replace(new RegExp(`([ \\t]+)(?:${esc}[ \\t]*)+([.,;:!?])`, "g"), `$2`);
    out = out.replace(new RegExp(`([ \\t]+)(?:${esc}[ \\t]*)+`, "g"), ` ${marker}`);
    out = out.replace(new RegExp(`(?:${esc}[ \\t]*)+([.,;:!?])`, "g"), `$1`);
    out = out.replace(new RegExp(`([.!?])[ \\t]*(?:${esc}[ \\t]*)+,[ \\t]*`, "g"), `$1 ${marker}`);
    out = out.replace(new RegExp(`[ \\t]*(?:${esc})+([ \\t]*\\r?\\n)`, "g"), `${marker}$1`);
    out = out.replace(new RegExp(`(\\r?\\n)[ \\t]*(?:${esc}[ \\t]*)+`, "g"), `$1${marker}`);
    out = out.replace(new RegExp(`^(?:[ \\t]*${esc}[ \\t]*)+`, "g"), marker);
    out = out.replace(new RegExp(`(?:[ \\t]*${esc}[ \\t]*)+$`, "g"), "");
    // Capitalize ONLY a plain lowercase English word newly exposed by a deletion marker at text/sentence/paragraph start
    out = out.replace(
      new RegExp(`(^|[.!?][ \\t]+|\\r?\\n\\r?\\n)(?:[ \\t]*${esc}[ \\t]*)+([a-z])(?=[a-z'\\u2019]*(?:\\s|[.,;:!?]|$))`, "g"),
      (_, pfx, ch) => `${pfx}${ch.toUpperCase()}`
    );
    out = out.split(marker).join("");
    out = out.replace(/\n{3,}/g, "\n\n");
    return out;
  }

  function tidyTextAfterDeletions(text) {
    return String(text || "")
      .replace(/[ \t]{2,}/g, " ")
      .replace(/(\w)[ \t]+([.,;:!?])/g, "$1$2")
      .replace(/([.!?])[ \t]*,[ \t]*/g, "$1 ")
      .replace(/[ \t]+\r?\n/g, "\n")
      .replace(/\r?\n[ \t]+/g, "\n")
      .replace(/\n{3,}/g, "\n\n")
      .trim();
  }

  function applyEdgeSentenceDeletions(draftText, deleteIndices) {
    const raw = String(draftText || "").trim();
    if (!raw || !Array.isArray(deleteIndices) || deleteIndices.length === 0) {
      return { text: raw, deleted: [], outOfRange: [] };
    }
    const parts = raw.split(/(?<=[.!?])(\s+)/);
    const entries = [];
    for (let i = 0; i < parts.length; i += 2) {
      entries.push({ text: parts[i], sep: parts[i + 1] || "" });
    }

    const indexSet = new Set();
    const outOfRange = [];
    for (const idx of deleteIndices) {
      if (idx < 0 || idx >= entries.length) {
        if (!outOfRange.includes(idx)) outOfRange.push(idx);
      } else {
        indexSet.add(idx);
      }
    }
    outOfRange.sort((a, b) => a - b);
    const deleted = [...indexSet].sort((a, b) => a - b);
    if (deleted.length === 0) {
      return { text: raw, deleted: [], outOfRange };
    }

    const keptIndices = [];
    for (let i = 0; i < entries.length; i += 1) {
      if (!indexSet.has(i)) keptIndices.push(i);
    }
    if (keptIndices.length === 0) {
      return { text: "", deleted, outOfRange };
    }

    let result = entries[keptIndices[0]].text;
    for (let k = 1; k < keptIndices.length; k += 1) {
      const prevIdx = keptIndices[k - 1];
      const currIdx = keptIndices[k];
      if (currIdx === prevIdx + 1) {
        result += entries[prevIdx].sep + entries[currIdx].text;
      } else {
        let hasParaBreak = false;
        let hasLineBreak = false;
        for (let m = prevIdx; m < currIdx; m += 1) {
          const sep = entries[m].sep || "";
          if (/\r?\n\s*\r?\n/.test(sep)) {
            hasParaBreak = true;
            break;
          }
          if (/\r?\n/.test(sep)) {
            hasLineBreak = true;
          }
        }
        const joiner = hasParaBreak ? "\n\n" : hasLineBreak ? "\n" : " ";
        result += joiner + entries[currIdx].text;
      }
    }

    return { text: result.replace(/\n{3,}/g, "\n\n").trim(), deleted, outOfRange };
  }

  function applyEdgeAtomicDeletions(draftText, deletions) {
    let updated = String(draftText || "");
    const applied = [];
    const unmatched = [];
    const delMarker = makeDeletionMarker(updated);

    for (const item of (deletions || []).slice(0, MAX_ATOMIC_DELETIONS)) {
      const delStr = String(item ?? "").slice(0, MAX_REPLACEMENT_FIND_CHARS);
      if (!delStr) continue;

      if (updated.includes(delStr)) {
        const parts = updated.split(delStr);
        const count = parts.length - 1;
        updated = parts.join(delMarker);
        applied.push({ text: delStr, count, match: "exact" });
        continue;
      }

      const trimmedDel = delStr.trim();
      if (!trimmedDel) {
        unmatched.push(delStr);
        continue;
      }

      const escaped = trimmedDel.replace(/[.*+?^${}()|[\]\\]/g, "\\$&").replace(/\s+/g, "\\s+");
      const re = new RegExp(escaped, "g");
      if (re.test(updated)) {
        let count = 0;
        updated = updated.replace(new RegExp(escaped, "g"), () => {
          count += 1;
          return delMarker;
        });
        applied.push({ text: delStr, count, match: "whitespace" });
      } else {
        unmatched.push(delStr);
      }
    }

    if (applied.length > 0) {
      updated = tidyTextAfterScopedDeletions(updated, delMarker);
    }

    return { text: updated, applied, unmatched };
  }

  function applyEdgeAtomicOps(draftText, { replacements = [], deletions = [], deleteSentenceIndices = [] } = {}) {
    const original = String(draftText || "").trim();
    let current = original;

    const sentRes =
      deleteSentenceIndices.length > 0
        ? applyEdgeSentenceDeletions(current, deleteSentenceIndices)
        : { text: current, deleted: [], outOfRange: [] };
    current = sentRes.text;

    const repRes =
      replacements.length > 0
        ? applyEdgeAtomicReplacements(current, replacements)
        : { text: current, applied: [], unmatched: [] };
    current = repRes.text;

    const delRes =
      deletions.length > 0
        ? applyEdgeAtomicDeletions(current, deletions)
        : { text: current, applied: [], unmatched: [] };
    current = delRes.text;

    const repCount = repRes.applied.reduce((acc, r) => acc + Number(r.count || 0), 0);
    const delCount = delRes.applied.reduce((acc, d) => acc + Number(d.count || 0), 0);
    const appliedCount = sentRes.deleted.length + repCount + delCount;

    return {
      text: current,
      changed: current !== original,
      appliedCount,
      repRes,
      delRes,
      sentRes,
    };
  }

  function applyEdgeAtomicReplacements(draftText, replacements) {
    let updated = String(draftText || "");
    const applied = [];
    const unmatched = [];
    const delMarker = makeDeletionMarker(updated);
    let usedDeletionMarker = false;

    for (const item of (replacements || []).slice(0, MAX_ATOMIC_REPLACEMENTS)) {
      if (!item || typeof item !== "object") continue;
      const findStr = String(item.find ?? item.old ?? "").slice(0, MAX_REPLACEMENT_FIND_CHARS);
      const repRaw = String(item.replace ?? item.new ?? "").slice(0, MAX_REPLACEMENT_FIND_CHARS);
      if (!findStr) continue;
      // Preserve intentional leading/trailing horizontal spaces in substring replacements (e.g. "I " -> "We ")
      const leadWs = repRaw.match(/^[\t ]+/)?.[0] || "";
      const trailWs = repRaw.trim() ? (repRaw.match(/[\t ]+$/)?.[0] || "") : "";
      const repCore = detoxDashesAndQuotes(repRaw);
      const repClean = repCore ? `${leadWs}${repCore}${trailWs}` : (repRaw.length > 0 && !repRaw.trim() ? repRaw : "");
      const subValue = repClean === "" ? delMarker : repClean;
      const maxCount = Number.isFinite(Number(item.count)) ? Math.max(0, Math.floor(Number(item.count))) : 1;

      if (updated.includes(findStr)) {
        let count = 0;
        if (maxCount === 0) {
          const parts = updated.split(findStr);
          count = parts.length - 1;
          updated = parts.join(subValue);
        } else {
          for (let i = 0; i < maxCount && updated.includes(findStr); i++) {
            updated = updated.replace(findStr, subValue);
            count += 1;
          }
        }
        if (repClean === "" && count > 0) usedDeletionMarker = true;
        applied.push({ find: findStr, replace: repClean, count, match: "exact" });
        continue;
      }

      const trimmedFind = findStr.trim();
      if (!trimmedFind) {
        unmatched.push(findStr);
        continue;
      }

      const escaped = trimmedFind.replace(/[.*+?^${}()|[\]\\]/g, "\\$&").replace(/\s+/g, "\\s+");
      const re = new RegExp(escaped, maxCount === 0 ? "g" : "");
      if (re.test(updated)) {
        let count = 0;
        updated = updated.replace(new RegExp(escaped, maxCount === 0 ? "g" : ""), () => {
          count += 1;
          return subValue;
        });
        if (repClean === "" && count > 0) usedDeletionMarker = true;
        applied.push({ find: findStr, replace: repClean, count, match: "whitespace" });
      } else {
        unmatched.push(findStr);
      }
    }

    if (usedDeletionMarker) {
      updated = tidyTextAfterScopedDeletions(updated, delMarker);
    }

    return { text: updated, applied, unmatched };
  }

  async function reviseInVoice(
    auth,
    {
      model,
      draft = "",
      drafts = undefined,
      mode = "",
      source_text = "",
      replacements = null,
      deletions = undefined,
      delete_sentence_indices = undefined,
      delete_sentences = undefined,
      target_span = "",
      paragraph_index = null,
      replacement_facts = "",
      feedback = "",
      fix_facts = "",
      context = "",
      glossary = null,
      format = "auto",
      target_words = null,
      max_chars = null,
      max_tokens = 512,
      temperature = 0.88,
      protected_spans = undefined,
      avoid = undefined,
      banned_strings = undefined,
      max_words = undefined,
      person = undefined,
      audience = undefined,
      tense = undefined,
      goal = undefined,
      register = undefined,
      no_anecdotes = undefined,
      strict = undefined,
      return_candidates = undefined,
      tier = undefined,
    },
    callOptions = {}
  ) {
    const { cleanModelId: modelId, requestedTier } = parseModelAndTier(model, tier);
    if (!modelId) {
      return { ok: false, status: 400, error: "Missing 'model' (voice slug or ID)." };
    }

    const isBatch = drafts !== undefined && drafts !== null;
    let cleanDraft = "";
    let batchDraftsInput = null;
    if (isBatch) {
      if (!Array.isArray(drafts)) {
        return { ok: false, status: 400, error: "Invalid 'drafts'. Expected an array of draft strings." };
      }
      if (drafts.length === 0) {
        return { ok: false, status: 400, error: "Provide at least one draft in 'drafts'." };
      }
      if (drafts.length > MAX_BATCH_ATOMIC_DRAFTS) {
        return {
          ok: false,
          status: 400,
          error: `Too many drafts in 'drafts' (maximum ${MAX_BATCH_ATOMIC_DRAFTS} per batch call).`,
        };
      }
      let totalBatchChars = 0;
      batchDraftsInput = [];
      for (const item of drafts) {
        if (typeof item !== "string") {
          return { ok: false, status: 400, error: "All items in 'drafts' must be strings." };
        }
        totalBatchChars += item.length;
        if (totalBatchChars > MAX_ATOMIC_DRAFT_CHARS) {
          return {
            ok: false,
            status: 400,
            error: `Total length of 'drafts' exceeds maximum of ${MAX_ATOMIC_DRAFT_CHARS} characters.`,
          };
        }
        batchDraftsInput.push(item);
      }
    } else {
      cleanDraft = String(draft || "").trim();
      if (!cleanDraft) {
        return { ok: false, status: 400, error: "Provide a non-empty 'draft' (or 'drafts' array) to revise." };
      }
      if (cleanDraft.length > MAX_ATOMIC_DRAFT_CHARS) {
        return { ok: false, status: 400, error: `Draft exceeds maximum length of ${MAX_ATOMIC_DRAFT_CHARS} characters.` };
      }
    }

    const rawReqMode = String(mode || "").trim().toLowerCase();
    if (rawReqMode && !["auto", "atomic", "delete_sentences", "reroll_span", "reroll_full"].includes(rawReqMode)) {
      return {
        ok: false,
        status: 400,
        error: "Invalid 'mode'. Use 'atomic', 'delete_sentences', 'reroll_span', or 'reroll_full'.",
      };
    }
    const reqMode = rawReqMode === "delete_sentences" ? "atomic" : rawReqMode;

    if (replacements !== null && replacements !== undefined && !Array.isArray(replacements)) {
      return { ok: false, status: 400, error: "Invalid 'replacements'. Expected an array of { find, replace } objects." };
    }
    const repList = Array.isArray(replacements) ? replacements : [];
    if (repList.length > MAX_ATOMIC_REPLACEMENTS) {
      return {
        ok: false,
        status: 400,
        error: `Too many replacements (maximum ${MAX_ATOMIC_REPLACEMENTS} per call).`,
      };
    }

    // Accept `delete_sentences` as a convenience alias (integers -> delete_sentence_indices, strings -> deletions)
    if (delete_sentences !== undefined && delete_sentences !== null) {
      if (!Array.isArray(delete_sentences)) {
        return {
          ok: false,
          status: 400,
          error: "Invalid 'delete_sentences'. Expected an array of sentence strings or 0-based integer indices.",
        };
      }
      const dsInts = [];
      const dsStrs = [];
      for (const item of delete_sentences) {
        if (typeof item === "number" && Number.isInteger(item)) dsInts.push(item);
        else if (typeof item === "string") dsStrs.push(item);
        else {
          return {
            ok: false,
            status: 400,
            error: "Invalid 'delete_sentences'. Items must be sentence strings or 0-based integer indices.",
          };
        }
      }
      if (dsInts.length > 0) {
        delete_sentence_indices = [...(Array.isArray(delete_sentence_indices) ? delete_sentence_indices : []), ...dsInts];
      }
      if (dsStrs.length > 0) {
        deletions = [...(Array.isArray(deletions) ? deletions : []), ...dsStrs];
      }
    }

    let delList = [];
    if (deletions !== undefined && deletions !== null) {
      if (!Array.isArray(deletions)) {
        return { ok: false, status: 400, error: "Invalid 'deletions'. Expected an array of strings." };
      }
      if (deletions.length > MAX_ATOMIC_DELETIONS) {
        return {
          ok: false,
          status: 400,
          error: `Too many deletions (maximum ${MAX_ATOMIC_DELETIONS} per call).`,
        };
      }
      for (const item of deletions) {
        if (typeof item !== "string") {
          return { ok: false, status: 400, error: "All items in 'deletions' must be strings." };
        }
        if (item.length > MAX_REPLACEMENT_FIND_CHARS) {
          return {
            ok: false,
            status: 400,
            error: `Each item in 'deletions' must be at most ${MAX_REPLACEMENT_FIND_CHARS} characters.`,
          };
        }
        if (item.length > 0) delList.push(item);
      }
    }

    let delSentenceList = [];
    if (delete_sentence_indices !== undefined && delete_sentence_indices !== null) {
      if (!Array.isArray(delete_sentence_indices)) {
        return {
          ok: false,
          status: 400,
          error: "Invalid 'delete_sentence_indices'. Expected an array of non-negative integers.",
        };
      }
      if (delete_sentence_indices.length > MAX_DELETE_SENTENCE_INDICES) {
        return {
          ok: false,
          status: 400,
          error: `Too many 'delete_sentence_indices' items (maximum ${MAX_DELETE_SENTENCE_INDICES} per call).`,
        };
      }
      for (const rawIdx of delete_sentence_indices) {
        const n = Number(rawIdx);
        if (!Number.isInteger(n) || n < 0 || n > 10000) {
          return {
            ok: false,
            status: 400,
            error: "Invalid 'delete_sentence_indices'. All indices must be non-negative integers.",
          };
        }
        delSentenceList.push(n);
      }
    }

    const p2 = parsePhase2ControlParams({
      protected_spans,
      avoid,
      banned_strings,
      max_words,
      person,
      audience,
      tense,
      goal,
      register,
      no_anecdotes,
      strict,
      return_candidates,
    });
    if (!p2.ok) {
      return p2;
    }

    let parsedParagraphIndex = null;
    if (paragraph_index !== null && paragraph_index !== undefined && String(paragraph_index).trim() !== "") {
      const n = Number(paragraph_index);
      if (!Number.isInteger(n) || n < -1000 || n > 1000) {
        return {
          ok: false,
          status: 400,
          error: "Invalid 'paragraph_index'. Provide an integer index (0-based, or negative from the end).",
        };
      }
      parsedParagraphIndex = n;
    }

    const cleanGlossary = normalizeGlossaryInput(glossary);
    const effectiveFacts = String(replacement_facts || fix_facts || "").trim();
    const hasReps = repList.length > 0;
    const hasDeletions = delList.length > 0;
    const hasDeleteSentenceIndices = delSentenceList.length > 0;
    const hasAtomicOps = hasReps || hasDeletions || hasDeleteSentenceIndices;
    const hasSpan = Boolean(String(target_span || "").trim() || parsedParagraphIndex !== null);
    const hasFacts = Boolean(effectiveFacts);
    const hasFeedback = Boolean(String(feedback || "").trim());
    const hasGlossary = Boolean(cleanGlossary);
    const hasAvoid = Boolean(p2.values.avoid);
    const hasBannedStrings = Boolean(p2.values.banned_strings);

    const hasValidAction =
      hasAtomicOps ||
      hasSpan ||
      hasFacts ||
      hasGlossary ||
      hasAvoid ||
      hasBannedStrings ||
      reqMode === "reroll_full";

    if (hasFeedback && !hasValidAction) {
      return {
        ok: false,
        status: 400,
        error: DEPRECATED_FEEDBACK_ONLY_ERROR,
      };
    }

    const localWarnings = hasFeedback ? [DEPRECATED_FEEDBACK_WARNING] : [];

    if (rawReqMode === "delete_sentences" && !hasDeleteSentenceIndices && !hasDeletions) {
      return {
        ok: false,
        status: 400,
        error: "mode='delete_sentences' requires non-empty 'delete_sentences' or 'delete_sentence_indices'.",
      };
    }
    if (reqMode === "atomic" && !hasAtomicOps) {
      return {
        ok: false,
        status: 400,
        error: "mode='atomic' requires at least one of 'replacements', 'deletions', 'delete_sentence_indices', or 'delete_sentences'.",
      };
    }
    if (reqMode === "reroll_span" && !hasSpan) {
      return { ok: false, status: 400, error: "mode='reroll_span' requires 'target_span' or 'paragraph_index'." };
    }
    if (!hasValidAction) {
      return {
        ok: false,
        status: 400,
        error:
          "Provide atomic ops ('replacements', 'deletions', 'delete_sentence_indices'), positive 'replacement_facts'/'fix_facts' + 'target_span'/'paragraph_index' (span re-roll), or mode='reroll_full'.",
      };
    }

    const hasGpuRerollFields =
      hasSpan ||
      hasFacts ||
      hasGlossary ||
      hasAvoid ||
      hasBannedStrings ||
      Boolean(p2.values.protected_spans) ||
      p2.values.max_words !== null ||
      p2.values.person !== "auto" ||
      p2.values.audience !== "auto" ||
      p2.values.tense !== "auto" ||
      Boolean(p2.values.goal) ||
      p2.values.register !== "auto" ||
      p2.values.no_anecdotes !== null ||
      p2.values.strict ||
      p2.values.return_candidates > 1 ||
      reqMode === "reroll_span" ||
      reqMode === "reroll_full";

    if (isBatch) {
      if (reqMode !== "atomic" && hasGpuRerollFields) {
        return {
          ok: false,
          status: 400,
          error:
            "'drafts' batch mode only supports atomic edge operations ('replacements', 'deletions', 'delete_sentence_indices').",
        };
      }
      if (!hasAtomicOps) {
        return {
          ok: false,
          status: 400,
          error:
            "'drafts' batch mode requires at least one of 'replacements', 'deletions', or 'delete_sentence_indices'.",
        };
      }
    }

    const voice = await findVoiceForUser(auth.user.id, modelId);
    if (!voice) {
      return { ok: false, status: 404, error: `Voice '${modelId}' not found in your workspace.` };
    }
    if (voice.status !== "ready") {
      return {
        ok: false,
        status: 409,
        error: `Voice '${voice.slug}' is currently '${voice.status}' and not ready yet.`,
      };
    }

    // Batch atomic mode: apply patches across up to 100 drafts in 1 instant $0 edge call
    if (isBatch) {
      const t0 = Date.now();
      const batchOutDrafts = [];
      const batchResults = [];
      let totalAppliedCount = 0;

      for (let i = 0; i < batchDraftsInput.length; i += 1) {
        const res = applyEdgeAtomicOps(batchDraftsInput[i], {
          replacements: repList,
          deletions: delList,
          deleteSentenceIndices: delSentenceList,
        });
        batchOutDrafts.push(res.text);
        totalAppliedCount += res.appliedCount;
        batchResults.push({
          index: i,
          draft: res.text,
          changed: res.changed,
          applied_count: res.appliedCount,
          ...(hasReps
            ? {
                applied_replacements: res.repRes.applied,
                unmatched_replacements: res.repRes.unmatched,
              }
            : {}),
          ...(hasDeletions
            ? {
                applied_deletions: res.delRes.applied,
                unmatched_deletions: res.delRes.unmatched,
              }
            : {}),
          ...(hasDeleteSentenceIndices
            ? {
                deleted_sentence_indices: res.sentRes.deleted,
                out_of_range_sentence_indices: res.sentRes.outOfRange,
              }
            : {}),
        });
      }

      return {
        ok: true,
        id: generateId("rev"),
        model: voice.slug,
        voice_id: voice.id,
        generation: Number(voice.generation || 1),
        revise_mode: "atomic_batch",
        drafts: batchOutDrafts,
        applied_count: totalAppliedCount,
        results: batchResults,
        ...(localWarnings.length ? { warnings: localWarnings } : {}),
        usage: {
          input_tokens: 0,
          output_tokens: 0,
          total_tokens: 0,
          cost_micros: 0,
          cost_usd: "0.0000",
          latency_ms: Math.max(1, Date.now() - t0),
        },
      };
    }

    // Pure atomic mode: execute instantly at the Cloudflare edge (<2ms, $0 GPU wake, $0 credits)
    if (reqMode === "atomic" || (hasAtomicOps && !hasGpuRerollFields)) {
      const t0 = Date.now();
      const patched = applyEdgeAtomicOps(cleanDraft, {
        replacements: repList,
        deletions: delList,
        deleteSentenceIndices: delSentenceList,
      });
      return {
        ok: true,
        id: generateId("rev"),
        model: voice.slug,
        voice_id: voice.id,
        generation: Number(voice.generation || 1),
        revise_mode: "atomic",
        draft: patched.text,
        applied_replacements: patched.repRes.applied,
        unmatched_replacements: patched.repRes.unmatched,
        ...(hasDeletions
          ? {
              applied_deletions: patched.delRes.applied,
              unmatched_deletions: patched.delRes.unmatched,
            }
          : {}),
        ...(hasDeleteSentenceIndices
          ? {
              deleted_sentence_indices: patched.sentRes.deleted,
              out_of_range_sentence_indices: patched.sentRes.outOfRange,
            }
          : {}),
        ...(localWarnings.length ? { warnings: localWarnings } : {}),
        usage: {
          input_tokens: 0,
          output_tokens: 0,
          total_tokens: 0,
          cost_micros: 0,
          cost_usd: "0.0000",
          latency_ms: Math.max(1, Date.now() - t0),
        },
      };
    }

    // If combining edge deletions/sentence-index removals with a GPU reroll, apply them at edge first
    let workingDraft = cleanDraft;
    let preEdgeSentRes = null;
    let preEdgeDelRes = null;
    if (hasDeleteSentenceIndices) {
      preEdgeSentRes = applyEdgeSentenceDeletions(workingDraft, delSentenceList);
      workingDraft = preEdgeSentRes.text || workingDraft;
    }
    if (hasDeletions) {
      preEdgeDelRes = applyEdgeAtomicDeletions(workingDraft, delList);
      workingDraft = preEdgeDelRes.text || workingDraft;
    }

    // Context window token cap for GPU revisions
    const glossaryText = cleanGlossary
      ? typeof cleanGlossary === "string"
        ? cleanGlossary
        : JSON.stringify(cleanGlossary)
      : "";
    const combinedReviseInput = [
      workingDraft,
      String(source_text || ""),
      String(target_span || ""),
      effectiveFacts,
      String(context || ""),
      glossaryText,
    ]
      .filter(Boolean)
      .join("\n\n");
    const estimatedInputTokens = estimateTokens(combinedReviseInput);
    if (estimatedInputTokens > pricing.maxContextTokens) {
      return {
        ok: false,
        status: 400,
        error: `Revision input exceeds maximum context window of ${pricing.maxContextTokens} tokens (estimated ${estimatedInputTokens} tokens).`,
        max_context_tokens: pricing.maxContextTokens,
        estimated_input_tokens: estimatedInputTokens,
      };
    }

    // GPU voice-LoRA span or full re-roll: enforce balance guard first
    const balRow = await env.DB.prepare(
      `SELECT id, email, stripe_customer_id, credit_balance_micros, created_at FROM users WHERE id = ? LIMIT 1`
    )
      .bind(auth.user.id)
      .first();
    const unlimited = isUnlimitedUser(env, balRow || auth.user);
    const balanceMicros = Number(balRow?.credit_balance_micros || 0);
    if (!unlimited && balanceMicros <= 0) {
      let checkoutUrl = null;
      if (env.STRIPE_SECRET_KEY && balRow) {
        const ck = await createCheckoutSession(env, {
          user: balRow,
          kind: "credits",
          amountCents: 2000,
        });
        if (ck.ok) checkoutUrl = ck.url;
      }
      return {
        ok: false,
        status: 402,
        error: "Your API credit balance is $0.00. Top up credits in Billing to continue revising.",
        credit_balance_micros: 0,
        checkout_url: checkoutUrl,
      };
    }

    const clampedMaxTokens = Math.max(16, Math.min(4096, Number(max_tokens) || 512));
    const resolvedTemp =
      temperature !== undefined && temperature !== null && temperature !== "" && Number.isFinite(Number(temperature))
        ? Math.max(0.05, Math.min(2.0, Number(temperature)))
        : 0.88;

    const isLegacyRevisePro = voice.tier === "heavy" || voice.tier === "pro";
    const voiceTier =
      requestedTier === "pro" || requestedTier === "heavy"
        ? "pro"
        : requestedTier === "standard"
          ? "standard"
          : isLegacyRevisePro && !voice.r2_heavy_adapter_key
            ? "pro"
            : "standard";
    const gpuReviseTier = voiceTier === "pro" ? "heavy" : "standard";
    const resolvedReviseAdapterKey =
      voiceTier === "pro"
        ? voice.r2_heavy_adapter_key || (isLegacyRevisePro ? voice.r2_adapter_key : null)
        : voice.r2_adapter_key || null;
    if (voiceTier === "pro" && !resolvedReviseAdapterKey) {
      return {
        ok: false,
        status: 409,
        error: `Prosode Pro (35B Thinking) is not enabled on '${voice.slug}' yet. Call enable_pro_voice (POST /v1/voices/${voice.slug}/enable-pro) or pass tier='standard'.`,
      };
    }
    const revisePayload = {
      voice_id: voice.id,
      tier: gpuReviseTier,
      adapter_key: resolvedReviseAdapterKey,
      draft: workingDraft,
      ...(reqMode && reqMode !== "auto" ? { mode: reqMode } : {}),
      ...(source_text ? { source_text: String(source_text) } : {}),
      ...(hasReps ? { replacements: repList } : {}),
      ...(String(target_span || "").trim() ? { target_span: String(target_span).trim() } : {}),
      ...(parsedParagraphIndex !== null ? { paragraph_index: parsedParagraphIndex } : {}),
      ...(effectiveFacts ? { replacement_facts: effectiveFacts, fix_facts: effectiveFacts } : {}),
      ...(String(feedback || "").trim() ? { feedback: String(feedback).trim() } : {}),
      voice_description: describeVoice(voice),
      format: String(format || "auto").trim().toLowerCase().slice(0, 40) || "auto",
      voice_context_type: voice.context_type || "post",
      ...(target_words && Number(target_words) >= 3 ? { target_words: Math.min(2000, Math.round(Number(target_words))) } : {}),
      ...(max_chars && Number(max_chars) >= 20 ? { max_chars: Math.min(20000, Math.round(Number(max_chars))) } : {}),
      context: String(context || "") || null,
      ...(cleanGlossary ? { glossary: cleanGlossary } : {}),
      ...p2.payloadFields,
      num_candidates: voiceTier === "pro" ? 4 : 6,
      max_tokens: clampedMaxTokens,
      temperature: resolvedTemp,
    };

    const revRes = await callReviseEngine(env, revisePayload, {
      tier: gpuReviseTier,
      ...(callOptions?.ensureBudgetMs ? { ensureBudgetMs: callOptions.ensureBudgetMs } : {}),
      ...(callOptions?.requestBudgetMs ? { requestBudgetMs: callOptions.requestBudgetMs } : {}),
    });
    if (!revRes.ok) {
      if (revRes.warming) {
        const wd = formatWarmingDetails(voiceTier, revRes.warmingCause);
        return {
          ok: false,
          status: 503,
          warming: true,
          tier: wd.tier,
          ...(wd.warming_cause ? { warming_cause: wd.warming_cause } : {}),
          warming_stage: wd.warming_stage,
          estimated_wait_sec: wd.estimated_wait_sec,
          ...(revRes.sandboxId ? { sandbox_id: revRes.sandboxId } : {}),
          ...(revRes.snapshot ? { snapshot: revRes.snapshot } : {}),
          retry_after_sec: wd.retry_after_sec,
          user_message: wd.user_message,
          message: wd.message,
          error: wd.user_message,
        };
      }
      return {
        ok: false,
        status: revRes.status || 502,
        error: formatErrorString(revRes.error, "Revision request failed.").replace(/\bdaytona\b/gi, "inference"),
      };
    }

    const inputTokens = revRes.inputTokens > 0 ? revRes.inputTokens : estimateTokens(workingDraft);
    const outputTokens = revRes.outputTokens > 0 ? revRes.outputTokens : estimateTokens(revRes.revisedSpan || revRes.text);
    const costMicros = unlimited
      ? 0
      : calculateCostMicros(inputTokens, outputTokens, env, balRow || auth.user, { tier: voiceTier });
    const usageId = generateId("rev");

    await env.DB.batch([
      env.DB.prepare(
        `INSERT INTO usage_events
           (id, user_id, voice_id, api_key_id, input_tokens, output_tokens, cost_micros, latency_ms)
         VALUES (?, ?, ?, ?, ?, ?, ?, ?)`
      ).bind(
        usageId,
        auth.user.id,
        voice.id,
        auth.apiKey?.id || null,
        inputTokens,
        outputTokens,
        costMicros,
        Math.round(revRes.latencyMs || 0)
      ),
      env.DB.prepare(
        `UPDATE users
         SET credit_balance_micros = MAX(0, credit_balance_micros - ?)
         WHERE id = ?`
      ).bind(costMicros, auth.user.id),
    ]);

    const mergedFaithfulness = mergeFaithfulness(revRes.faithfulness, revRes.raw?.faithfulness);
    const mergedWarnings = mergeWarnings(localWarnings, revRes.raw?.warnings);
    const returnedCandidates =
      p2.values.return_candidates > 1 && Array.isArray(revRes.raw?.candidates)
        ? revRes.raw.candidates.slice(0, p2.values.return_candidates)
        : null;

    return {
      ok: true,
      id: usageId,
      model: voice.slug,
      voice_id: voice.id,
      tier: voiceTier,
      generation: Number(voice.generation || 1),
      revise_mode: revRes.reviseMode || (reqMode === "reroll_full" ? "reroll_full" : hasSpan ? "reroll_span" : "reroll_full"),
      draft: revRes.text,
      ...(returnedCandidates ? { candidates: returnedCandidates } : {}),
      ...(mergedWarnings.length ? { warnings: mergedWarnings } : {}),
      ...(revRes.locator || revRes.raw?.locator ? { locator: revRes.locator || revRes.raw?.locator } : {}),
      ...(revRes.originalSpan ? { original_span: revRes.originalSpan } : {}),
      ...(revRes.revisedSpan ? { revised_span: revRes.revisedSpan } : {}),
      ...(revRes.appliedReplacements ? { applied_replacements: revRes.appliedReplacements } : {}),
      ...(preEdgeDelRes
        ? {
            applied_deletions: preEdgeDelRes.applied,
            unmatched_deletions: preEdgeDelRes.unmatched,
          }
        : {}),
      ...(preEdgeSentRes
        ? {
            deleted_sentence_indices: preEdgeSentRes.deleted,
            out_of_range_sentence_indices: preEdgeSentRes.outOfRange,
          }
        : {}),
      ...(revRes.inferredFormat ? { inferred_format: revRes.inferredFormat } : {}),
      ...(mergedFaithfulness ? { faithfulness: mergedFaithfulness } : {}),
      usage: {
        input_tokens: inputTokens,
        output_tokens: outputTokens,
        ...(revRes.reasoningTokens > 0
          ? { reasoning_tokens: revRes.reasoningTokens, prose_tokens: revRes.proseTokens }
          : {}),
        total_tokens: inputTokens + outputTokens,
        cost_micros: costMicros,
        cost_usd: microsToUsdString(costMicros),
        latency_ms: Math.round(revRes.latencyMs || 0),
      },
      _telemetry: {
        sandbox_id: revRes.sandboxId || null,
        snapshot: revRes.snapshot || null,
        tier: voiceTier,
      },
    };
  }

  async function getAccountStatus(user) {
    const freshUser = await env.DB.prepare(
      `SELECT id, email, free_voice_used, credit_balance_micros, created_at
       FROM users WHERE id = ? LIMIT 1`
    )
      .bind(user.id)
      .first();
    const counts = await env.DB.prepare(
      `SELECT COUNT(*) AS total,
              SUM(CASE WHEN status = 'ready' THEN 1 ELSE 0 END) AS ready,
              SUM(CASE WHEN status = 'ready' AND (heavy_status = 'ready' OR r2_heavy_adapter_key IS NOT NULL OR tier IN ('heavy','pro')) THEN 1 ELSE 0 END) AS pro_ready,
              SUM(CASE WHEN status = 'ready' AND COALESCE(heavy_status, 'none') = 'none' AND r2_heavy_adapter_key IS NULL AND COALESCE(tier, 'standard') NOT IN ('heavy','pro') THEN 1 ELSE 0 END) AS upgradeable_to_pro
       FROM voices WHERE user_id = ? AND status != 'deleted'`
    )
      .bind(user.id)
      .first();

    const unlimited = isUnlimitedUser(env, freshUser || user);
    const userPricing = getPricingConfig(env, freshUser || user);
    const freeUsed = unlimited ? false : Number(freshUser?.free_voice_used || 0) === 1;
    const balanceMicros = Number(freshUser?.credit_balance_micros || 0);
    const proReadyCount = Number(counts?.pro_ready || 0);
    const upgradeableToProCount = Number(counts?.upgradeable_to_pro || 0);
    const freeProEligible = userPricing.freeLegacyHeavyUpgrade || unlimited;
    return {
      ok: true,
      email: freshUser?.email || user.email || null,
      unlimited,
      free_voice_available: unlimited || !freeUsed,
      credit_balance_usd: Number((balanceMicros / 1_000_000).toFixed(4)),
      voices_total: Number(counts?.total || 0),
      voices_ready: Number(counts?.ready || 0),
      voices_pro_ready: proReadyCount,
      voices_upgradeable_to_pro: upgradeableToProCount,
      prosode_pro: {
        available: true,
        model: "Qwen3.5-35B-A3B Thinking (FP8)",
        eligible_for_free_upgrade: freeProEligible,
        upgradeable_styles_count: upgradeableToProCount,
        upgrade_tool: "enable_pro_voice",
        upgrade_endpoint: "POST /v1/voices/{slug}/enable-pro",
        summary:
          upgradeableToProCount > 0
            ? freeProEligible
              ? `Prosode Pro (35B Thinking) is now live! Your existing account can upgrade ${upgradeableToProCount} ready writing style(s) to Pro for FREE (zero downtime on Standard 9B) by calling enable_pro_voice(voice_id='<slug>').`
              : `Prosode Pro (35B Thinking) is live! You can unlock Pro on ${upgradeableToProCount} ready Standard style(s) for $10 flat via enable_pro_voice(voice_id='<slug>'), or every $10 paid style automatically includes both Standard 9B and Pro 35B.`
            : "Prosode Pro (35B Thinking) is live. Every $10 paid style automatically trains both Standard (9B) and Pro (35B Thinking) under one slug; switch anytime with tier='pro' on draft_in_voice.",
      },
      pricing: {
        tier: userPricing.pricingTier,
        legacy_grandfathered: userPricing.legacyPricing,
        free_legacy_pro_upgrade: userPricing.freeLegacyHeavyUpgrade,
        first_voice_usd: 0,
        first_retrain_per_voice_usd: 0,
        extra_voice_usd: userPricing.extraVoicePriceCents / 100,
        extra_retrain_usd: userPricing.extraVoicePriceCents / 100,
        dual_engine_included_on_paid: true,
        input_per_1m_usd: userPricing.inputPricePerMCents / 100,
        output_per_1m_usd: userPricing.outputPricePerMCents / 100,
        pro: {
          train_usd: userPricing.heavyVoicePriceCents / 100,
          unlock_on_free_style_usd: userPricing.freeLegacyHeavyUpgrade ? 0 : userPricing.heavyVoicePriceCents / 100,
          first_retrain_per_voice_usd: 0,
          extra_retrain_usd: userPricing.extraVoicePriceCents / 100,
          input_per_1m_usd: userPricing.heavyInputPricePerMCents / 100,
          output_per_1m_usd: userPricing.heavyOutputPricePerMCents / 100,
        },
        max_context_tokens: userPricing.maxContextTokens,
      },
      billing_url: `${userPricing.publicBaseUrl}/app`,
    };
  }

  function previewCleanroom(samplesInput) {
    const rawSamples = parseRawSamplesInput(samplesInput ?? []);
    if (rawSamples.length === 0) {
      return { ok: false, error: "Provide at least one writing sample in 'samples'." };
    }
    const result = cleanroomPreprocess(rawSamples);
    return {
      ok: true,
      input_count: result.inputCount,
      kept_count: result.keptCount,
      dropped_count: result.droppedCount,
      drop_reasons: result.dropReasons,
      dropped_samples: result.droppedSamples,
      ready_for_training: result.keptCount >= MIN_TRAIN_SAMPLES,
      minimum_required: MIN_TRAIN_SAMPLES,
      recommended_minimum: 40,
      sample_previews: result.cleaned.slice(0, 5).map((s) => ({
        words: s.words,
        preview: s.text.slice(0, 180),
      })),
    };
  }

  return {
    getAccountStatus,
    previewCleanroom,
    listVoices,
    getVoice,
    getVoicePlaybook,
    updateVoicePlaybook,
    createVoice,
    enableHeavyOnVoice,
    updateVoice,
    deleteVoice,
    unlockPaidVoice,
    saveVoiceEdit,
    listVoiceEdits,
    deleteVoiceEdit,
    retrainVoice,
    draftInVoice,
    reviseInVoice,
  };
}

function buildLlmsTxt(baseUrl) {
  return [
    "# Prosode",
    "",
    `> Prosode trains private writing-style LoRA models on 20 to 200 of your real emails, posts, or essays so Claude, ChatGPT, Codex, and Cursor render prose in your authentic cadence instead of RLHF assistant tone. Open-source MIT engine at https://github.com/jordan-gibbs/prosode; hosted MCP and API at ${baseUrl}.`,
    "",
    "## Engines & Current Pricing",
    "| Engine | Base Architecture | Best For | Training | Usage (per 1M tokens) |",
    "| --- | --- | --- | --- | --- |",
    "| Standard (`tier='standard'`) | Pre-RLHF `Qwen/Qwen3.5-9B-Base` LoRA | Fast daily emails, replies, posts | First style free (+ $3 credits, 1 free per writing style Gen-2 retrain) | $3.00 in / $10.00 out |",
    "| Prosode Pro (`tier='pro'`) | `Qwen/Qwen3.5-35B-A3B` Thinking LoRA | Long essays, deep rewrites | $10 flat trains BOTH Standard + Pro under one slug (+ 1 free per writing style Gen-2 retrain; $0 upgrade for pre-launch accounts) | $6.00 in / $20.00 out |",
    "",
    "## Pure Prose Renderer + Cloud Style Playbook + Pre-Delivery Editorial QA Workflow",
    "- Treat Prosode as a **pure writing-style prose renderer** paired with a **Cloud Style Playbook**: inspect `get_voice_playbook` (or `GET /v1/voices/:idOrSlug/playbook`) before drafting so your upstream notes match the writer's real opener rhythm, paragraph pacing, phrasing preferences, and do-not-use rules off the bat. You (the frontier agent) own 100% of the thinking, research, and fact selection. Prefer `mode='notes'` with **short choppy 5-12 word factual bullets** (`target_words` ~1.0x-1.4x total note words on Standard 9B; keep notes meaningfully shorter than `target_words` so the LoRA composes fresh cadence rather than gluing verbatim) that open straight on the first concrete fact and end on the final concrete point - stripping meta-writing about the writing itself (`'Note:'`, `'The answer is:'`, `'Here's the thing:'`), filler intros, empty wrap-up outros that add zero new facts, unprompted colons/semicolons, and AI contrast templates (`'It's not X, it's Y'`, `'However, ...'`) out of your notes, while keeping every exact fact, number, dollar figure, date, name, URL, and `@handle` so the LoRA owns the rhythm instead of echoing chat-model phrasing; pass full `source_text` only when translating an existing human draft 1-to-1.",
    "- Pass `notes` / `source_text` to `draft_in_voice` (MCP) or `POST /v1/draft` (or `POST /v1/chat/completions`), plus optional `glossary` terms (exact spelling & faithfulness whitelisting), optional `format` (`'auto'` default), optional `target_words`/`max_chars`, and explicit framing controls: `person` (`'auto'|'I'|'we'|'none'`), `audience` (`'auto'|'public'|'direct'|'team'` or short readership string - auto-defaults `'public'` on posts/articles so email-trained voices do not leak `'you'/'your'`), `tense` (`'auto'|'past'|'present'|'future'`), `goal` (short communicative intent, <=200 chars), and `register` (`'auto'|'casual'|'plain'|'technical'|'formal'`). During cold startup (`warming: true`), poll/retry every 15s (up to 150s when cold; ~2-5s once warm).",
    "- **Always inspect before presenting to the user** (check `faithfulness.issues` and `unsupported_sentences`, never blindly trust `zero_hallucination: true`):",
    "  - **1-4 word surgical micro-patches + slop/filler pruning (encouraged & safe):** Fix minor POV (`we/our` -> `I/my`), audience (`your <noun>` -> `the/my <noun>`), verb tense (`I've bought` -> `I bought`, `has jumped` -> `jumped`), exact facts/polarity (`'almost ready' -> 'ready'`), or punctuation slips via `revise_in_voice(mode='atomic', replacements=[{find, replace}])` (or tiny direct 1-4 word grammar fixes). Delete any leftover AI slop, hype filler, meta-intros/outros, or phrases adding zero factual substance (`'Here's the latest migration!'`, `'The best part?'`, `'without breaking a sweat'`) via `delete_sentences` or `mode='atomic'` (`replace: ''`) UNLESS `get_voice_playbook` / real samples show it is a direct quirk of the writer's actual style (`1ms`, `$0`, deleting junk never leaks AI cadence).",
    "  - **Whole-clause or full-sentence rewrites (NO calling-LLM rewrites):** Bright line: 1-4 word micro-patches + deleting slop/zero-substance filler = YES (`$0` GPU cost); authoring new full clauses or full sentences with your frontier LLM = NO. Once warm (~2s), call `revise_in_voice(mode='reroll_span', target_span|paragraph_index, replacement_facts='ONLY positive facts')` (or `mode='reroll_full'` for multi-paragraph fact edits).",
    "  - **Long-form articles & structured markdown:** Keep markdown tables, fenced code blocks, and headings verbatim in your orchestrator; route only prose sections to `draft_in_voice`. Never fire duplicate parallel retries on the same section; pass `return_candidates: 4` ($0 extra GPU cost) and use `person='none'`, `no_anecdotes=true`, and `strict=true` for impersonal B2B explainers/FAQs.",
    "  - **Cloud Style Playbook updates & memory:** Pass `interview_context` and `custom_rules` into `train_voice`, call `update_voice_playbook` (or `PATCH /v1/voices/:idOrSlug/playbook`) to refine standing rules without retraining, attach `playbook_rule` in `save_voice_edit` when correcting recurring habits, and use the `onboard_voice` prompt or `prosode://voice-playbook-guide` MCP resource for guided setup.",
    "",
    "## Connect via MCP (Zero-Key Browser OAuth 2.1, Primary Flow)",
    `- Endpoint: ${baseUrl}/v1/mcp`,
    `- Protocol: MCP Streamable HTTP (${LATEST_MCP_VERSION})`,
    `- Auth: Standard MCP Browser OAuth 2.1 + PKCE (S256) with RFC 9728 / RFC 8414 / RFC 7591 discovery (no manual API key needed for Claude Code, Codex, or Cursor). Bearer API keys (\`prs_live_...\`) also remain supported for curl, OpenAI SDK, CI, and n8n.`,
    `- Protected Resource Metadata: ${baseUrl}/.well-known/oauth-protected-resource`,
    `- Authorization Server Metadata: ${baseUrl}/.well-known/oauth-authorization-server`,
    `- Server Card: ${baseUrl}/.well-known/mcp/server-card.json`,
    `- Agent Skill: ${baseUrl}/SKILL.md`,
    "",
    "### Quick CLI Install (Zero-Key OAuth 2.1)",
    "```bash",
    `# Claude Code (opens browser sign-in automatically)`,
    `claude mcp add --transport http prosode ${baseUrl}/v1/mcp`,
    "",
    `# Codex CLI (opens browser sign-in automatically)`,
    `codex mcp add prosode --url ${baseUrl}/v1/mcp`,
    "```",
    "",
    "### Cursor / MCP JSON (Zero-Key OAuth 2.1)",
    "```json",
    "{",
    '  "mcpServers": {',
    '    "prosode": {',
    '      "type": "http",',
    `      "url": "${baseUrl}/v1/mcp"`,
    "    }",
    "  }",
    "}",
    "```",
    "",
    "### Headless / CI / curl Auth (Bearer API Key)",
    `- Create a \`prs_live_...\` key at ${baseUrl}/app and send \`Authorization: Bearer $PROSODE_API_KEY\`.`,
    "",
    "### MCP Tools",
    ...MCP_TOOLS.map((t) => `- \`${t.name}\`: ${t.description}`),
    "",
    "### MCP Prompts",
    ...MCP_PROMPTS.map((p) => `- \`${p.name}\`: ${p.description}`),
    "",
    "### MCP Resources",
    "- `prosode://voice-playbook-guide`: Guide to reading, updating, and applying Cloud Style Playbooks before drafting.",
    "",
    "## Direct HTTP / OpenAI-Compatible API",
    `- Draft / Translate endpoint: POST ${baseUrl}/v1/draft (accepts \`source_text\`, optional \`glossary\`, \`format\` ['auto' default], \`target_words\`, \`max_chars\`, or \`notes\`; returns \`draft\`, \`inferred_format\`, \`faithfulness\`, and \`usage\`)`,
    `- Targeted Revision endpoint: POST ${baseUrl}/v1/revise (accepts \`draft\` + \`mode\` ['atomic' | 'reroll_span' | 'reroll_full'], \`replacements\` or \`delete_sentences\` for instant $0 edge atomic patches, OR \`target_span\`/\`paragraph_index\` + positive \`replacement_facts\` + \`glossary\` for pre-RLHF LoRA span re-rolls)`,
    `- OpenAI Chat Completions: POST ${baseUrl}/v1/chat/completions (automatically translates prose user messages 1-to-1, or bulleted messages as notes; supports optional \`glossary\` and \`format\`)`,
    `- Voices API: GET/POST ${baseUrl}/v1/voices, GET/PATCH/DELETE ${baseUrl}/v1/voices/:id`,
    `- Cloud Style Playbook API: GET/PATCH ${baseUrl}/v1/voices/:idOrSlug/playbook (structured Cloud Style Playbook auto-distilled during Stage-1 GPU training, editable anytime via REST or MCP \`get_voice_playbook\` / \`update_voice_playbook\`)`,
    `- Cloud Edits API: POST/GET ${baseUrl}/v1/voices/:id/edits (supports optional \`playbook_rule\`), DELETE ${baseUrl}/v1/voices/:id/edits/:editId`,
    `- Retrain API: POST ${baseUrl}/v1/voices/:id/retrain (merges original corpus, upsampled cloud edits, optional additional_samples, and updated voice_description with zero downtime in ~50s on GPU / ~2 min end-to-end)`,
    "",
    "## Pricing",
    "- First Standard (9B) writing-style fine-tune: Free (+ $3 free starter drafting credits and 1 free Gen-2 retrain)",
    "- Every paid writing style or Gen-3+ retrain: $10 flat - automatically trains BOTH Standard (9B) AND Prosode Pro (35B Thinking) under one single slug (includes 1 free Gen-2 retrain for both engines)",
    "- Unlocking Prosode Pro (35B) on an existing style: FREE ($0) for all pre-launch existing accounts (`POST /v1/voices/:id/enable-pro` or MCP `enable_pro_voice`), $10 flat on post-launch free-tier Standard styles",
    "- Drafting usage (switch engines anytime via `tier='standard'` or `tier='pro'` on the same slug):",
    "  - Standard (9B): $3.00 / 1M input tokens, $10.00 / 1M output tokens",
    "  - Prosode Pro (35B Thinking): $6.00 / 1M input tokens, $20.00 / 1M output tokens (reports `usage.reasoning_tokens` and `usage.prose_tokens`)",
    "- Max context window: 32k tokens",
    "- Weight export for self-hosting: Talk to us",
    "",
    "## Guides, Benchmarks & Interactive Tools",
    `- Empirical Voice & Detector Benchmarks: ${baseUrl}/benchmarks (Raw JSON: ${baseUrl}/benchmarks/data.json)`,
    `- Interactive Blind Writing-Style Demo (Opus 5.6 vs. Pre-RLHF LoRA): ${baseUrl}/demo`,
    `- Free Tools Directory: ${baseUrl}/tools`,
    `- Free VOICE.md & SKILL.md Generator: ${baseUrl}/tools/voice-md-generator`,
    `- Free AI Writing & Stiffness Checker: ${baseUrl}/tools/slop-checker`,
    `- Prompt Bloat vs. Voice Fine-Tuning Cost Calculator: ${baseUrl}/tools/prompt-vs-finetune-calculator`,
    `- Competitor Comparisons Directory: ${baseUrl}/vs`,
    `- Founder & Research Profile (Jordan Gibbs): ${baseUrl}/author/jordan-gibbs`,
    `- Documentation: ${baseUrl}/docs (Markdown: ${baseUrl}/docs.md)`,
    `- Blog Index: ${baseUrl}/blog`,
    `- RSS Feed: ${baseUrl}/blog/rss.xml`,
    `- Complete Documentation & Full Articles: ${baseUrl}/llms-full.txt`,
    `- Localized Pages: French (${baseUrl}/fr), German (${baseUrl}/de), Japanese (${baseUrl}/ja), Spanish (${baseUrl}/es)`,
    "",
    "## High-Intent Guides & Comparisons",
    ...BOFU_PAGES.filter((p) => !p.noindex).map((p) => `- [${p.title}](${baseUrl}${p.path}) (Markdown: ${baseUrl}${p.path}.md): ${p.description}`),
    "",
    "## Technical Blog Posts",
    ...BLOG_POSTS.map((p) => `- [${p.title}](${baseUrl}/blog/${p.slug}): ${p.description}`),
  ].join("\n");
}

function buildSkillMarkdown(baseUrl) {
  return [
    "---",
    "name: prosode-voice",
    "description: Train 100% pure-user private channel-specific writing styles - first Standard (9B) style free, and every $10 paid style automatically trains BOTH Standard (9B, $3/$10 per 1M tokens) and Prosode Pro (35B Thinking, $6/$20 per 1M tokens) under ONE slug with 1 free Gen-2 retrain. Existing accounts can enable Pro on any ready style for free via enable_pro_voice. Pick tier='standard' or tier='pro' on draft_in_voice and revise_in_voice over Streamable HTTP MCP (OAuth 2.1) or OpenAI-compatible HTTP API.",
    "---",
    "",
    buildGuideMarkdown(baseUrl),
    "",
    buildCollectionPlaybookMarkdown(),
    "",
    "## Setup (Zero-Key Browser OAuth 2.1 MCP)",
    `- MCP URL: \`${baseUrl}/v1/mcp\``,
    `- Claude Code: \`claude mcp add --transport http prosode ${baseUrl}/v1/mcp\``,
    `- Codex CLI: \`codex mcp add prosode --url ${baseUrl}/v1/mcp\``,
    `- Cursor JSON: \`{"mcpServers":{"prosode":{"type":"http","url":"${baseUrl}/v1/mcp"}}}\` (no Authorization header needed; your client completes OAuth 2.1 PKCE in the browser)`,
    `- OAuth Resource Metadata: \`${baseUrl}/.well-known/oauth-protected-resource\``,
    `- Server Card: \`${baseUrl}/.well-known/mcp/server-card.json\``,
    `- Headless / CI / curl Bearer API keys: create at \`${baseUrl}/app\` and pass \`Authorization: Bearer <PROSODE_API_KEY>\``,
  ].join("\n");
}

function buildServerCard(baseUrl) {
  return {
    serverInfo: {
      name: "prosode",
      title: "Prosode Writing-Style Models",
      version: "2.1.0",
    },
    name: "prosode",
    title: "Prosode Writing-Style Models",
    description:
      "Fine-tuned private writing styles with two engines on one slug: Standard (9B, $3/$10 per 1M tokens) and Prosode Pro (35B Thinking, $6/$20 per 1M tokens). First Standard style free, $10 flat trains both engines + Cloud Style Playbook over MCP or HTTP API. Existing accounts unlock Pro free via enable_pro_voice.",
    version: "2.1.0",
    homepage: baseUrl,
    documentation: `${baseUrl}/llms.txt`,
    skill: `${baseUrl}/SKILL.md`,
    protocolVersion: LATEST_MCP_VERSION,
    remotes: [
      {
        type: "streamable-http",
        url: `${baseUrl}/v1/mcp`,
      },
    ],
    transport: {
      type: "streamable-http",
      endpoint: `${baseUrl}/v1/mcp`,
    },
    authentication: {
      type: "oauth2",
      flow: "authorization_code",
      pkce: "S256",
      resourceMetadataUrl: `${baseUrl}/.well-known/oauth-protected-resource`,
      authorizationServerMetadataUrl: `${baseUrl}/.well-known/oauth-authorization-server`,
      registrationEndpoint: `${baseUrl}/oauth/register`,
      scopes: ["mcp:tools", "voices:read", "voices:write", "draft:write", "offline_access"],
      fallback: {
        type: "bearer",
        header: "Authorization",
        prefix: "Bearer ",
        tokenUrl: `${baseUrl}/app`,
        envVar: "PROSODE_API_KEY",
      },
    },
    capabilities: {
      tools: MCP_TOOLS.map((t) => ({ name: t.name, title: t.title, annotations: t.annotations })),
      prompts: MCP_PROMPTS.map((p) => p.name),
      resources: MCP_RESOURCES.map((r) => r.uri),
    },
  };
}

function buildAgentCard(baseUrl) {
  return {
    name: "Prosode",
    description:
      "Private fine-tuned writing-style models trained on 20 to 200 real emails, posts, or articles in ~50s on GPU (~2 min end-to-end) with two engines under one slug: Standard (pre-RLHF Qwen3.5-9B-Base, $3/$10 per 1M tokens) and Prosode Pro (Qwen3.5-35B-A3B Thinking, $6/$20 per 1M tokens), paired with Cloud Style Playbooks and bidirectional DeBERTa NLI faithfulness checks.",
    url: `${baseUrl}/v1/mcp`,
    version: "2.1.0",
    protocolVersion: "0.3.0",
    supportedInterfaces: [
      {
        url: `${baseUrl}/v1/mcp`,
        protocolBinding: "HTTP+JSON",
        protocolVersion: "0.3.0",
      },
    ],
    provider: {
      organization: "Prosode",
      url: baseUrl,
      contactEmail: "hello@prosode.dev",
    },
    documentationUrl: `${baseUrl}/llms.txt`,
    capabilities: {
      streaming: true,
      pushNotifications: false,
      stateTransitionHistory: false,
      extensions: [
        {
          uri: "https://modelcontextprotocol.io/specification/2025-11-25",
          description: "MCP Streamable HTTP server with zero-key Browser OAuth 2.1 (PKCE)",
          required: false,
        },
      ],
    },
    defaultInputModes: ["text/plain", "text/markdown", "application/json"],
    defaultOutputModes: ["text/plain", "text/markdown", "application/json"],
    securitySchemes: {
      oauth2: {
        type: "oauth2",
        description: "Browser OAuth 2.1 with PKCE (S256) and RFC 7591 Dynamic Client Registration",
        flows: {
          authorizationCode: {
            authorizationUrl: `${baseUrl}/oauth/authorize`,
            tokenUrl: `${baseUrl}/oauth/token`,
            scopes: {
              "mcp:tools": "Invoke Prosode MCP tools",
              "voices:read": "Read trained writing-style models and saved edits",
              "voices:write": "Train, update, retrain, and manage private writing-style models",
              "draft:write": "Generate drafts and 1-to-1 voice translations",
            },
          },
        },
        metadataUrls: {
          protectedResource: `${baseUrl}/.well-known/oauth-protected-resource`,
          authorizationServer: `${baseUrl}/.well-known/oauth-authorization-server`,
          registration: `${baseUrl}/oauth/register`,
        },
      },
      bearerAuth: {
        type: "http",
        scheme: "bearer",
        bearerFormat: "prs_live_...",
        description: `Create a Bearer API key at ${baseUrl}/app for headless scripts, CI, or OpenAI SDK clients.`,
      },
    },
    security: [
      { oauth2: ["mcp:tools", "voices:read", "voices:write", "draft:write"] },
      { bearerAuth: [] },
    ],
    endpoints: {
      mcp: {
        transport: "streamable-http",
        protocolVersion: LATEST_MCP_VERSION,
        url: `${baseUrl}/v1/mcp`,
        serverCard: `${baseUrl}/.well-known/mcp/server-card.json`,
      },
      httpApi: {
        draft: `${baseUrl}/v1/draft`,
        revise: `${baseUrl}/v1/revise`,
        chatCompletions: `${baseUrl}/v1/chat/completions`,
        voices: `${baseUrl}/v1/voices`,
      },
      discovery: {
        llmsTxt: `${baseUrl}/llms.txt`,
        llmsFullTxt: `${baseUrl}/llms-full.txt`,
        skill: `${baseUrl}/SKILL.md`,
        blog: `${baseUrl}/blog`,
        rss: `${baseUrl}/blog/rss.xml`,
        oauthProtectedResource: `${baseUrl}/.well-known/oauth-protected-resource`,
        oauthAuthorizationServer: `${baseUrl}/.well-known/oauth-authorization-server`,
      },
    },
    skills: [
      {
        id: "train_voice",
        name: "Train Private Writing-Style Model",
        description:
          "Run Zero-Orphan Cleanroom filtering on 20 to 200 real writing samples and train a private writing-style LoRA adapter (first Standard 9B pre-RLHF Qwen3.5-9B-Base free; $10 paid styles train both Standard 9B and Prosode Pro 35B Thinking under one slug) in ~50s on GPU (~2 min end-to-end), with automatic Cloud Style Playbook synthesis.",
        tags: ["fine-tuning", "lora", "writing-style", "pre-rlhf"],
        inputModes: ["application/json", "text/plain"],
        outputModes: ["application/json"],
      },
      {
        id: "draft_in_voice",
        name: "1-to-1 Faithful Voice Translation and Drafting",
        description:
          "Translate complete factual source_text 1-to-1 into a trained writing-style model across a 32k context window with innate format inference, optional glossary definitions, and K=6 anchor-recall, zero-hallucination, and human logit-zone safeguards.",
        tags: ["writing", "voice-translation", "mcp", "openai-compatible"],
        inputModes: ["text/plain", "text/markdown", "application/json"],
        outputModes: ["text/plain", "text/markdown", "application/json"],
      },
      {
        id: "revise_in_voice",
        name: "Atomic Patch or Targeted Span Voice Re-Roll",
        description:
          "Fix factual slips or re-roll a single paragraph inside a Prosode draft without rewriting with a chat LLM: instant $0 edge atomic replacements or targeted pre-RLHF voice-LoRA span regeneration.",
        tags: ["revision", "atomic-edit", "span-reroll", "faithfulness"],
        inputModes: ["application/json"],
        outputModes: ["application/json"],
      },
      {
        id: "save_voice_edit",
        name: "Save Cloud Voice Edit",
        description:
          "Store before-and-after human or agent edits in the cloud for a writing-style model to queue preference pairs for Generation 2+ retraining.",
        tags: ["feedback", "edits", "voice-calibration"],
        inputModes: ["application/json"],
        outputModes: ["application/json"],
      },
      {
        id: "retrain_voice",
        name: "Zero-Downtime Gen-2+ Polish Retrain",
        description:
          "Run a zero-downtime Generation 2+ polish retrain (~50s on GPU, ~2 min end-to-end) merging the original corpus, 2x-weighted saved cloud edits, optional additional samples, and voice description (1 free Gen-2 retrain per voice).",
        tags: ["retrain", "polish", "zero-downtime"],
        inputModes: ["application/json"],
        outputModes: ["application/json"],
      },
    ],
  };
}

// ============================================================================
// MAIN CLOUDFLARE WORKER FETCH HANDLER
// ============================================================================

export default {
  async fetch(request, env, ctx) {
    try {
      const reqUrl = new URL(request.url);
      const res = await handleFetchRequest(request, env, ctx);
      const withCookie = maybeAttachFirstTouchCookie(request, res);
      const withX = maybeInjectXPixel(request, withCookie);
      const finalRes = maybeInjectMetaPixel(request, withX);
      if (isStagingRequest(reqUrl, env)) {
        const headers = new Headers(finalRes.headers);
        headers.set("X-Robots-Tag", "noindex, nofollow");
        return new Response(finalRes.body, {
          status: finalRes.status,
          statusText: finalRes.statusText,
          headers,
        });
      }
      return finalRes;
    } catch (err) {
      console.error("Prosode Worker unhandled exception:", err);
      return jsonResponse(
        { ok: false, error: "An internal error occurred. Please retry in a moment." },
        500
      );
    }
  },
};

async function handleFetchRequest(request, env, ctx) {
    const url = new URL(request.url);
    const { pathname } = url;
    const method = request.method.toUpperCase();
    const isStaging = isStagingRequest(url, env);
    const isGetOrHead = method === "GET" || method === "HEAD";

    // Single-hop canonicalization for public GET/HEAD pages (HTTP->HTTPS, www->apex,
    // duplicate slashes, raw .html, raw /<bofu>/index.md, trailing slashes, and consolidated aliases)
    if (
      isGetOrHead &&
      !pathname.startsWith("/api/") &&
      !pathname.startsWith("/v1/") &&
      !pathname.startsWith("/oauth/") &&
      !pathname.startsWith("/internal/") &&
      !pathname.startsWith("/.well-known/")
    ) {
      let targetProto = url.protocol;
      let targetHost = url.host;
      const isProdHost =
        !isStaging && (url.hostname === "prosode.dev" || url.hostname === "www.prosode.dev");
      if (isProdHost) {
        targetProto = "https:";
        targetHost = "prosode.dev";
      }

      let targetPath = pathname.replace(/\/{2,}/g, "/");
      if (targetPath === "/index.html") {
        targetPath = "/";
      } else if (/^\/(fr|de|ja|es)\/index\.html$/.test(targetPath)) {
        targetPath = targetPath.slice(0, -"/index.html".length);
      } else if (/^\/(docs|privacy|terms|support|app)\.html$/.test(targetPath)) {
        targetPath = targetPath.slice(0, -".html".length);
      } else if (targetPath === "/blog/index.html") {
        targetPath = "/blog";
      } else if (/^\/blog\/[a-z0-9-]+\.html$/.test(targetPath)) {
        targetPath = targetPath.slice(0, -".html".length);
      } else if (targetPath.endsWith("/index.html") && targetPath.length > "/index.html".length) {
        targetPath = targetPath.slice(0, -"/index.html".length);
      }

      if (targetPath.endsWith("/index.md")) {
        const candidateBofu = targetPath.slice(0, -"/index.md".length);
        if (BOFU_PAGE_PATHS.has(candidateBofu)) {
          targetPath = `${candidateBofu}.md`;
        }
      }

      if (targetPath.length > 1 && targetPath.endsWith("/")) {
        targetPath = targetPath.replace(/\/+$/, "");
      }

      if (targetPath === "/pangram-4-1") {
        targetPath = "/pass-pangram";
      } else if (targetPath === "/pass-turnitin" || targetPath === "/pass-turnitin.md") {
        targetPath = targetPath.endsWith(".md")
          ? "/academic-essay-writing-style.md"
          : "/academic-essay-writing-style";
      }

      if (targetProto !== url.protocol || targetHost !== url.host || targetPath !== pathname) {
        const dest = `${targetProto}//${targetHost}${targetPath}${url.search}`;
        return Response.redirect(dest, 301);
      }
    }

    if (
      method === "OPTIONS" &&
      (pathname.startsWith("/api/") ||
        pathname.startsWith("/v1/") ||
        pathname.startsWith("/oauth/") ||
        pathname.startsWith("/.well-known/"))
    ) {
      return new Response(null, { status: 204, headers: CORS_HEADERS });
    }

    // ------------------------------------------------------------------------
    // 0. LATE-2026 AX & OAUTH 2.1 DISCOVERY (RFC 9728, RFC 8414, RFC 7591)
    // ------------------------------------------------------------------------

    if (
      (pathname === "/.well-known/oauth-protected-resource" ||
        pathname === "/.well-known/oauth-protected-resource/v1/mcp") &&
      isGetOrHead
    ) {
      const pricing = getPricingConfig(env);
      const res = jsonResponse(buildProtectedResourceMetadata(pricing.publicBaseUrl), 200, {
        "Cache-Control": "public, max-age=300",
      });
      return method === "HEAD" ? new Response(null, { status: 200, headers: res.headers }) : res;
    }

    if (
      (pathname === "/.well-known/oauth-authorization-server" ||
        pathname === "/.well-known/openid-configuration") &&
      isGetOrHead
    ) {
      const pricing = getPricingConfig(env);
      const res = jsonResponse(buildAuthorizationServerMetadata(pricing.publicBaseUrl), 200, {
        "Cache-Control": "public, max-age=300",
      });
      return method === "HEAD" ? new Response(null, { status: 200, headers: res.headers }) : res;
    }

    if (pathname === "/.well-known/openai-apps-challenge" && isGetOrHead) {
      const challenge = String(env.OPENAI_APPS_CHALLENGE || "").trim();
      if (!challenge) {
        return new Response("Not found", { status: 404, headers: { "Content-Type": "text/plain; charset=utf-8", ...CORS_HEADERS } });
      }
      return new Response(method === "HEAD" ? null : challenge, {
        status: 200,
        headers: {
          "Content-Type": "text/plain; charset=utf-8",
          "Cache-Control": "no-store",
          ...CORS_HEADERS,
        },
      });
    }

    if (pathname === "/.well-known/glama.json" && isGetOrHead) {
      const claim = String(env.GLAMA_CLAIM || "").trim();
      if (!claim) {
        return jsonResponse({ ok: false, error: "Not configured" }, 404);
      }
      const res = jsonResponse(
        {
          $schema: "https://glama.ai/mcp/schemas/connector.json",
          claim,
        },
        200,
        { "Cache-Control": "public, max-age=300" }
      );
      return method === "HEAD" ? new Response(null, { status: 200, headers: res.headers }) : res;
    }

    if (pathname === "/oauth/register" && method === "POST") {
      const reg = await handleOAuthRegister(request, env);
      return jsonResponse(reg.body, reg.status, {
        "Cache-Control": "no-store",
        Pragma: "no-cache",
      });
    }

    if (pathname === "/oauth/authorize" && method === "GET") {
      const check = await validateAuthorizeParams(
        {
          response_type: url.searchParams.get("response_type"),
          client_id: url.searchParams.get("client_id"),
          redirect_uri: url.searchParams.get("redirect_uri"),
          code_challenge: url.searchParams.get("code_challenge"),
          code_challenge_method: url.searchParams.get("code_challenge_method"),
          state: url.searchParams.get("state"),
          scope: url.searchParams.get("scope"),
          resource: url.searchParams.get("resource"),
        },
        env
      );
      if (!check.ok) {
        return new Response(renderOAuthErrorHtml(check.error, check.error_description), {
          status: 400,
          headers: {
            "Content-Type": "text/html; charset=utf-8",
            "Cache-Control": "no-store",
          },
        });
      }
      if (env.ASSETS && typeof env.ASSETS.fetch === "function") {
        const pageUrl = new URL("/oauth-authorize.html", url.origin);
        const assetRes = await env.ASSETS.fetch(new Request(pageUrl.toString(), request));
        const headers = new Headers(assetRes.headers);
        headers.set("Cache-Control", "no-store");
        return new Response(assetRes.body, {
          status: assetRes.status,
          statusText: assetRes.statusText,
          headers,
        });
      }
      return new Response("<!DOCTYPE html><html><body>Prosode OAuth Authorize</body></html>", {
        status: 200,
        headers: {
          "Content-Type": "text/html; charset=utf-8",
          "Cache-Control": "no-store",
        },
      });
    }

    if (pathname === "/oauth/token" && method === "POST") {
      const tok = await handleOAuthToken(request, env);
      return jsonResponse(tok.body, tok.status, {
        "Cache-Control": "no-store",
        Pragma: "no-cache",
      });
    }

    if (pathname === "/oauth/revoke" && method === "POST") {
      const rev = await handleOAuthRevoke(request, env);
      return jsonResponse(rev.body, rev.status, {
        "Cache-Control": "no-store",
        Pragma: "no-cache",
      });
    }

    if (pathname === "/api/oauth/client" && method === "GET") {
      const res = await handleOAuthClientLookup(url, env);
      return jsonResponse(res.body, res.status, { "Cache-Control": "no-store" });
    }

    if (pathname === "/api/oauth/approve" && method === "POST") {
      const auth = await authenticateRequest(request, env, {
        allowApiKey: false,
        allowClerk: true,
        ctx,
      });
      if (!auth.ok) return jsonResponse({ ok: false, error: auth.error }, auth.status);

      const parsed = await readJsonBody(request);
      if (!parsed.ok) return jsonResponse({ ok: false, error: parsed.error }, parsed.status || 400);

      const res = await handleOAuthApprove(auth.user, parsed.data || {}, env);
      const payload =
        res.body && res.body.ok
          ? { ...res.body, user_id: auth.user.id, user_created_at: auth.user.created_at }
          : res.body;
      return jsonResponse(payload, res.status, {
        "Cache-Control": "no-store",
        Pragma: "no-cache",
      });
    }

    if (pathname === "/api/oauth/connections" && method === "GET") {
      const auth = await authenticateRequest(request, env, {
        allowApiKey: false,
        allowClerk: true,
        ctx,
      });
      if (!auth.ok) return jsonResponse({ ok: false, error: auth.error }, auth.status);
      return jsonResponse(await listOAuthConnections(auth.user, env));
    }

    const deleteOAuthConnMatch = pathname.match(/^\/api\/oauth\/connections\/([^/]+)$/);
    if (deleteOAuthConnMatch && method === "DELETE") {
      const auth = await authenticateRequest(request, env, {
        allowApiKey: false,
        allowClerk: true,
        ctx,
      });
      if (!auth.ok) return jsonResponse({ ok: false, error: auth.error }, auth.status);

      const res = await revokeOAuthConnection(auth.user, decodeURIComponent(deleteOAuthConnMatch[1]), env);
      return jsonResponse(res, res.status || (res.ok ? 200 : 404));
    }

    if (pathname === "/llms.txt" && isGetOrHead) {
      const pricing = getPricingConfig(env);
      return new Response(method === "HEAD" ? null : buildLlmsTxt(pricing.publicBaseUrl), {
        status: 200,
        headers: {
          "Content-Type": "text/markdown; charset=utf-8",
          "Cache-Control": "public, max-age=300",
          ...CORS_HEADERS,
        },
      });
    }

    if (pathname === "/llms-full.txt" && isGetOrHead) {
      const pricing = getPricingConfig(env);
      if (env.ASSETS && typeof env.ASSETS.fetch === "function") {
        const assetUrl = new URL("/llms-full.txt", url.origin);
        const assetRes = await env.ASSETS.fetch(new Request(assetUrl.toString(), request));
        if (assetRes.ok) {
          const headers = new Headers(assetRes.headers);
          headers.set("Content-Type", "text/markdown; charset=utf-8");
          headers.set("Cache-Control", "public, max-age=300");
          for (const [k, v] of Object.entries(CORS_HEADERS)) headers.set(k, v);
          return new Response(assetRes.body, {
            status: assetRes.status,
            statusText: assetRes.statusText,
            headers,
          });
        }
      }
      return new Response(buildLlmsTxt(pricing.publicBaseUrl), {
        status: 200,
        headers: {
          "Content-Type": "text/markdown; charset=utf-8",
          "Cache-Control": "public, max-age=300",
          ...CORS_HEADERS,
        },
      });
    }

    if ((pathname === "/SKILL.md" || pathname === "/skill.md") && isGetOrHead) {
      const pricing = getPricingConfig(env);
      return new Response(method === "HEAD" ? null : buildSkillMarkdown(pricing.publicBaseUrl), {
        status: 200,
        headers: {
          "Content-Type": "text/markdown; charset=utf-8",
          "Cache-Control": "public, max-age=300",
          ...CORS_HEADERS,
        },
      });
    }

    if (
      (pathname === "/.well-known/mcp/server-card.json" || pathname === "/.well-known/mcp.json") &&
      isGetOrHead
    ) {
      const pricing = getPricingConfig(env);
      const res = jsonResponse(buildServerCard(pricing.publicBaseUrl), 200, {
        "Cache-Control": "public, max-age=300",
      });
      return method === "HEAD" ? new Response(null, { status: 200, headers: res.headers }) : res;
    }

    if (pathname === "/.well-known/agent-card.json" && isGetOrHead) {
      const pricing = getPricingConfig(env);
      const res = jsonResponse(buildAgentCard(pricing.publicBaseUrl), 200, {
        "Cache-Control": "public, max-age=300",
      });
      return method === "HEAD" ? new Response(null, { status: 200, headers: res.headers }) : res;
    }

    if (pathname === "/.well-known/api-catalog" && isGetOrHead) {
      const base = getPricingConfig(env).publicBaseUrl;
      const payload = {
        linkset: [
          {
            anchor: `${base}/v1/mcp`,
            "service-desc": [
              { href: `${base}/.well-known/mcp/server-card.json`, type: "application/json" },
            ],
            "service-doc": [
              { href: `${base}/docs`, type: "text/html" },
              { href: `${base}/llms.txt`, type: "text/markdown" },
            ],
            status: [{ href: `${base}/api/health`, type: "application/json" }],
          },
          {
            anchor: `${base}/v1/draft`,
            "service-desc": [
              { href: `${base}/.well-known/agent-card.json`, type: "application/json" },
            ],
            "service-doc": [
              { href: `${base}/docs`, type: "text/html" },
              { href: `${base}/SKILL.md`, type: "text/markdown" },
            ],
            status: [{ href: `${base}/api/health`, type: "application/json" }],
          },
          {
            anchor: `${base}/v1/chat/completions`,
            "service-doc": [
              { href: `${base}/docs`, type: "text/html" },
              { href: `${base}/llms-full.txt`, type: "text/markdown" },
            ],
            status: [{ href: `${base}/api/health`, type: "application/json" }],
          },
        ],
      };
      return new Response(method === "HEAD" ? null : JSON.stringify(payload, null, 2), {
        status: 200,
        headers: {
          "Content-Type": 'application/linkset+json; profile="https://www.rfc-editor.org/info/rfc9727"',
          "Cache-Control": "public, max-age=300",
          ...CORS_HEADERS,
        },
      });
    }

    if ((pathname === "/auth.md" || pathname === "/.well-known/auth.md") && isGetOrHead) {
      const base = getPricingConfig(env).publicBaseUrl;
      const md = [
        "# Auth.md",
        "",
        "## Prosode Authentication Guide for AI Agents",
        "",
        "Prosode supports zero-key Browser OAuth 2.1 (PKCE S256 + RFC 7591 Dynamic Client Registration) for interactive MCP clients, and Bearer API keys for headless scripts and CI.",
        "",
        "## 1. Preferred: OAuth 2.1 PKCE + Dynamic Client Registration (MCP)",
        `- MCP Endpoint: \`${base}/v1/mcp\` (Streamable HTTP)`,
        `- Protected Resource Metadata (RFC 9728): \`${base}/.well-known/oauth-protected-resource\``,
        `- Authorization Server Metadata (RFC 8414): \`${base}/.well-known/oauth-authorization-server\``,
        `- Dynamic Client Registration (RFC 7591): \`POST ${base}/oauth/register\``,
        `- Authorization Endpoint: \`${base}/oauth/authorize\``,
        `- Token Endpoint: \`POST ${base}/oauth/token\``,
        "- Scopes: `mcp:tools voices:read voices:write draft:write offline_access`",
        "- New users create an account automatically during the browser consent step (first model fine-tune free, with 1 free Gen-2 quality retrain).",
        "",
        "## 2. Fallback: Bearer API Key (HTTP / OpenAI SDK / CI)",
        `- Create an API key at \`${base}/app\` (prefix: \`prs_live_...\`).`,
        "- Send `Authorization: Bearer prs_live_...` on requests to `/v1/mcp`, `/v1/draft`, `/v1/revise`, `/v1/chat/completions`, or `/v1/voices`.",
        "",
        "## Reference",
        `- Agent Skill: ${base}/SKILL.md`,
        `- Docs: ${base}/docs`,
        `- Support: ${base}/support`,
        "",
      ].join("\n");
      return new Response(method === "HEAD" ? null : md, {
        status: 200,
        headers: {
          "Content-Type": "text/markdown; charset=utf-8",
          "Cache-Control": "public, max-age=300",
          ...CORS_HEADERS,
        },
      });
    }

    if (
      (pathname === "/.well-known/agent-skills/index.json" ||
        pathname === "/.well-known/skills/index.json") &&
      isGetOrHead
    ) {
      const base = getPricingConfig(env).publicBaseUrl;
      const skillBody = buildSkillMarkdown(base);
      const digestBuf = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(skillBody));
      const digestHex = Array.from(new Uint8Array(digestBuf))
        .map((b) => b.toString(16).padStart(2, "0"))
        .join("");
      const payload = {
        $schema: "https://schemas.agentskills.io/discovery/0.2.0/schema.json",
        skills: [
          {
            name: "prosode",
            type: "skill-md",
            description:
              "Train private pre-RLHF writing-style LoRA models on 20-200 real samples and render factual drafts, revisions, and Generation-2 retrains over MCP.",
            url: `${base}/SKILL.md`,
            digest: `sha256:${digestHex}`,
          },
        ],
      };
      const res = jsonResponse(payload, 200, {
        "Cache-Control": "public, max-age=300",
      });
      return method === "HEAD" ? new Response(null, { status: 200, headers: res.headers }) : res;
    }

    // ------------------------------------------------------------------------
    // 1. HEALTH & PUBLIC CONFIG
    // ------------------------------------------------------------------------
    if (pathname === "/api/health" && method === "GET") {
      let dbOk = false;
      let r2Ok = false;
      let kvOk = false;

      try {
        const row = await env.DB.prepare("SELECT 1 AS ok").first();
        dbOk = Boolean(row && Number(row.ok) === 1);
      } catch {
        dbOk = false;
      }

      try {
        await env.ADAPTERS.list({ limit: 1 });
        r2Ok = true;
      } catch {
        r2Ok = false;
      }

      try {
        await env.WAITLIST.list({ limit: 1 });
        kvOk = true;
      } catch {
        kvOk = false;
      }

      const warmStatus = await getWarmInferenceStatus(env, { timeoutMs: 1500 }).catch(() => ({
        warm_standard: false,
        warm_pro: false,
      }));

      return jsonResponse({
        ok: dbOk && r2Ok && kvOk,
        service: "prosode",
        gpu_provider: "daytona",
        db: dbOk,
        r2: r2Ok,
        kv: kvOk,
        infer_kv: Boolean(env.INFER_SANDBOX),
        daytona_configured: isDaytonaConfigured(env),
        warm_inference: isWarmInferenceEnabled(env),
        warm_standard: Boolean(warmStatus?.warm_standard),
        warm_pro: Boolean(warmStatus?.warm_pro),
        clerk_configured: Boolean(env.CLERK_JWKS_URL || env.CLERK_ISSUER),
        stripe_configured: Boolean(env.STRIPE_SECRET_KEY && env.STRIPE_WEBHOOK_SECRET),
        resend_configured: Boolean(env.RESEND_API_KEY),
      });
    }

    if (pathname === "/api/config" && method === "GET") {
      const pricing = getPricingConfig(env);
      return jsonResponse({
        ok: true,
        gpu_provider: "daytona",
        warm_inference: isWarmInferenceEnabled(env),
        clerk_publishable_key: env.CLERK_PUBLISHABLE_KEY || null,
        clerk_configured: Boolean(env.CLERK_JWKS_URL || env.CLERK_ISSUER),
        stripe_configured: Boolean(env.STRIPE_SECRET_KEY),
        max_context_tokens: pricing.maxContextTokens,
        input_price_per_m_cents: pricing.inputPricePerMCents,
        output_price_per_m_cents: pricing.outputPricePerMCents,
        starter_credit_cents: pricing.starterCreditCents,
        starter_credit_micros: pricing.starterCreditMicros,
        extra_voice_price_cents: pricing.extraVoicePriceCents,
        public_base_url: pricing.publicBaseUrl,
        default_base_model: pricing.defaultBaseModel,
        enterprise_calendar_url: String(env.ENTERPRISE_CALENDAR_URL || "").trim() || null,
      });
    }

    // Live Zero-Orphan Cleanroom preview (public, bounded payload; mounted at both /api/* and /v1/*)
    if ((pathname === "/api/cleanroom/preview" || pathname === "/v1/cleanroom/preview") && method === "POST") {
      const parsed = await readJsonBody(request);
      if (!parsed.ok) return jsonResponse({ ok: false, error: parsed.error }, parsed.status || 400);
      const rawSamples = parseRawSamplesInput(parsed.data?.samples ?? parsed.data?.raw_text ?? []);
      if (rawSamples.length > 500) {
        return jsonResponse({ ok: false, error: "Preview limited to 500 samples at a time." }, 400);
      }
      const result = cleanroomPreprocess(rawSamples);
      const wordCounts = result.cleaned.map((s) => Number(s.words) || 0).sort((a, b) => a - b);
      const totalWords = wordCounts.reduce((acc, w) => acc + w, 0);
      const medianWords = wordCounts.length > 0 ? wordCounts[Math.floor((wordCounts.length - 1) / 2)] : 0;
      const warnings = [];
      let corpusLengthNote = null;
      if (result.keptCount >= MIN_TRAIN_SAMPLES && (medianWords < 50 || totalWords < 5000)) {
        corpusLengthNote =
          `Short-form corpus detected (median ${medianWords} words/sample, ${totalWords} total words). ` +
          "Great for short posts, replies, and emails; for 200+ word essays or articles, include 40+ multi-paragraph samples (~8,000+ total words) for strongest long-form cadence.";
        warnings.push(corpusLengthNote);
      }
      return jsonResponse({
        ok: true,
        input_count: result.inputCount,
        kept_count: result.keptCount,
        dropped_count: result.droppedCount,
        drop_reasons: result.dropReasons,
        dropped_samples: result.droppedSamples,
        median_words: medianWords,
        total_words: totalWords,
        ...(corpusLengthNote ? { corpus_length_note: corpusLengthNote, warnings } : {}),
        ready_for_training: result.keptCount >= MIN_TRAIN_SAMPLES,
        minimum_required: MIN_TRAIN_SAMPLES,
        recommended_minimum: 40,
        preview: result.cleaned.slice(0, 10),
      });
    }

    // ------------------------------------------------------------------------
    // 2. WAITLIST (Writes to BOTH KV WAITLIST and D1 waitlist_signups)
    // ------------------------------------------------------------------------
    if (pathname === "/api/waitlist" && method === "POST") {
      const parsed = await readJsonBody(request);
      if (!parsed.ok) {
        return jsonResponse({ ok: false, error: parsed.error || "Invalid request payload." }, parsed.status || 400);
      }

      const email = String(parsed.data?.email || "").trim().toLowerCase();
      const context = String(parsed.data?.context || "cold_email").trim().slice(0, 64);

      if (!email || !/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email) || email.length > 254) {
        return jsonResponse({ ok: false, error: "Please enter a valid email address." }, 400);
      }

      const now = new Date().toISOString();
      const referer = request.headers.get("referer") || "";
      const country = request.cf?.country || "";
      const record = { email, context, created_at: now, referer, country };

      await Promise.all([
        env.WAITLIST.put(`signup:${now}:${email}`, JSON.stringify(record)),
        env.WAITLIST.put(`email:${email}`, JSON.stringify(record)),
        env.DB.prepare(
          `INSERT INTO waitlist_signups (id, email, context, referer, country, created_at)
           VALUES (?, ?, ?, ?, ?, ?)`
        )
          .bind(generateId("wl"), email, context, referer, country, now)
          .run(),
      ]);

      const alertTo = env.ALERT_EMAIL || "jordan@jordangibbs.xyz";
      const alertPromise = sendEmail(env, {
        to: alertTo,
        subject: `New Prosode early access signup: ${email}`,
        text: `Email: ${email}\nFirst voice context: ${context}\nCountry: ${country || "unknown"}\nReferer: ${referer || "direct"}\nTime: ${now}\n`,
      }).catch(() => {});
      if (ctx && typeof ctx.waitUntil === "function") {
        ctx.waitUntil(alertPromise);
      }

      return jsonResponse({ ok: true, email, context });
    }

    // ------------------------------------------------------------------------
    // 2B. ENTERPRISE / TALK TO SALES INQUIRY (KV + D1 + Resend alert)
    // ------------------------------------------------------------------------
    if (pathname === "/api/contact-sales" && method === "POST") {
      const parsed = await readJsonBody(request);
      if (!parsed.ok) {
        return jsonResponse({ ok: false, error: parsed.error || "Invalid request payload." }, parsed.status || 400);
      }

      const data = parsed.data && typeof parsed.data === "object" ? parsed.data : {};
      // Silent honeypot for spam bots
      if (String(data.website || "").trim()) {
        return jsonResponse({
          ok: true,
          id: generateId("ent"),
          calendar_url: String(env.ENTERPRISE_CALENDAR_URL || "").trim() || null,
        });
      }

      const email = String(data.email || "").trim().toLowerCase();
      const name = String(data.name || "").trim().slice(0, 120);
      const company = String(data.company || "").trim().slice(0, 140);
      const teamSize = String(data.team_size || "50-250").trim().slice(0, 48);
      const focus = String(data.focus || "org_styles").trim().slice(0, 120);
      const notes = String(data.notes || "").trim().slice(0, 1500);

      if (!email || !/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email) || email.length > 254) {
        return jsonResponse({ ok: false, error: "Please enter a valid work email address." }, 400);
      }

      const now = new Date().toISOString();
      const id = generateId("ent");
      const referer = request.headers.get("referer") || "";
      const country = request.cf?.country || "";
      const record = {
        id,
        name,
        email,
        company,
        team_size: teamSize,
        focus,
        notes,
        referer,
        country,
        created_at: now,
      };

      const writes = [];
      if (env.WAITLIST) {
        writes.push(
          env.WAITLIST.put(`enterprise:${now}:${email}`, JSON.stringify(record)).catch(() => {})
        );
      }
      if (env.DB) {
        writes.push(
          (async () => {
            await env.DB.prepare(
              `CREATE TABLE IF NOT EXISTS enterprise_leads (
                id TEXT PRIMARY KEY,
                name TEXT,
                email TEXT NOT NULL,
                company TEXT,
                team_size TEXT,
                focus TEXT,
                notes TEXT,
                referer TEXT,
                country TEXT,
                created_at TEXT NOT NULL
              )`
            ).run();
            await env.DB.prepare(
              `INSERT INTO enterprise_leads (id, name, email, company, team_size, focus, notes, referer, country, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`
            )
              .bind(id, name, email, company, teamSize, focus, notes, referer, country, now)
              .run();
          })().catch(() => {})
        );
      }
      await Promise.all(writes);

      const alertTo = env.ALERT_EMAIL || "jordan@jordangibbs.xyz";
      const label = company || name || email;
      const alertLines = [
        `Lead ID: ${id}`,
        `Name: ${name || "(not provided)"}`,
        `Work email: ${email}`,
        `Company: ${company || "(not provided)"}`,
        `Team size: ${teamSize}`,
        `Primary focus: ${focus}`,
        `Notes: ${notes || "(none)"}`,
        `Country: ${country || "unknown"}`,
        `Referer: ${referer || "direct"}`,
        `Time: ${now}`,
      ];
      const alertPromise = sendEmail(env, {
        to: alertTo,
        subject: `Prosode Enterprise inquiry (${teamSize}): ${label}`,
        text: alertLines.join("\n") + "\n",
      }).catch(() => {});
      if (ctx && typeof ctx.waitUntil === "function") {
        ctx.waitUntil(alertPromise);
      }

      return jsonResponse({
        ok: true,
        id,
        email,
        calendar_url: String(env.ENTERPRISE_CALENDAR_URL || "").trim() || null,
      });
    }

    // ------------------------------------------------------------------------
    // 3. INTERNAL GPU TRAINING WEBHOOK (Bearer OR Daytona HMAC X-Prosode-Signature)
    // ------------------------------------------------------------------------
    const internalJobMatch = pathname.match(/^\/internal\/jobs\/([^/]+)\/webhook$/);
    if (internalJobMatch && method === "POST") {
      const rawBody = await request.text();
      const sec = await verifyInternalSecret(request, env, rawBody);
      if (!sec.ok) return jsonResponse({ ok: false, error: sec.error }, sec.status);

      const jobId = decodeURIComponent(internalJobMatch[1]);
      let body;
      try {
        body = JSON.parse(rawBody || "{}");
      } catch {
        return jsonResponse({ ok: false, error: "Invalid JSON request body" }, 400);
      }

      const job = await env.DB.prepare(
        `SELECT j.id, j.voice_id, j.user_id, j.status AS prev_status, j.provider_job_id, j.paid_via, j.cost_cents,
                v.slug, v.display_name, v.voice_description, v.context_type,
                v.sample_count, v.status AS voice_status, v.r2_adapter_key AS prev_adapter_key,
                v.playbook_json, v.playbook_markdown, v.recipe_version,
                COALESCE(v.generation, 1) AS prev_generation, u.email
         FROM training_jobs j
         JOIN voices v ON v.id = j.voice_id
         JOIN users u ON u.id = j.user_id
         WHERE j.id = ?
         LIMIT 1`
      )
        .bind(jobId)
        .first();

      if (!job) {
        return jsonResponse({ ok: false, error: "Training job not found" }, 404);
      }

      const nextStatus = String(body.status || "training").toLowerCase();
      const isTerminal = nextStatus === "ready" || nextStatus === "failed";
      const defaultPct =
        nextStatus === "ready" ? 100 : nextStatus === "training" ? 40 : nextStatus === "cleaning" ? 15 : 0;
      const progressPct = Math.max(
        0,
        Math.min(100, Math.round(Number(body.progress_pct ?? body.progress ?? defaultPct)))
      );
      const providerJobId = body.provider_job_id || body.call_id || null;
      const r2AdapterKey = body.r2_adapter_key || body.adapter_key || null;
      const r2HeavyAdapterKey = body.r2_heavy_adapter_key || null;
      const isHeavyOnlyWebhook = Boolean(body.heavy_only);
      const isStandardReadyMidDual = Boolean(body.standard_ready) && !isTerminal;
      const isDualReady = Boolean(body.dual_engine) && nextStatus === "ready";
      const incomingHeavyRecipe =
        typeof body.heavy_recipe_version === "string" && body.heavy_recipe_version.trim()
          ? body.heavy_recipe_version.trim().slice(0, 64)
          : isHeavyOnlyWebhook && typeof body.recipe_version === "string"
            ? body.recipe_version.trim().slice(0, 64)
            : null;
      const incomingHeavyStatus =
        typeof body.heavy_status === "string" && body.heavy_status.trim()
          ? body.heavy_status.trim().toLowerCase()
          : isHeavyOnlyWebhook
            ? nextStatus
            : isDualReady
              ? "ready"
              : null;
      const extraV2Metrics = {
        ...(body.pre2022_samples != null ? { pre2022_samples: Number(body.pre2022_samples) } : {}),
        ...(body.epochs != null ? { epochs: Number(body.epochs) } : {}),
        ...(body.total_steps != null ? { total_steps: Number(body.total_steps) } : {}),
        ...(body.shuffled_pairs != null ? { shuffled_pairs: Number(body.shuffled_pairs) } : {}),
        ...(body.voice_edits_count != null ? { voice_edits_count: Number(body.voice_edits_count) } : {}),
      };
      const baseMetrics =
        body.metrics ||
        body.audit_metrics ||
        (body.final_loss != null || body.train_seconds != null || body.clean_samples != null
          ? {
              train_loss: body.final_loss ?? null,
              duration_sec: body.total_seconds ?? body.train_seconds ?? null,
              train_seconds: body.train_seconds ?? null,
              adapter_bytes: body.adapter_bytes ?? null,
              clean_samples: body.clean_samples ?? null,
              clean_reasons: body.clean_reasons ?? null,
            }
          : null);
      const derivedMetrics =
        baseMetrics || Object.keys(extraV2Metrics).length > 0
          ? { ...(baseMetrics || {}), ...extraV2Metrics }
          : null;
      const metricsJson = derivedMetrics ? JSON.stringify(derivedMetrics) : null;
      const errorMessage = body.error_message || body.error || null;

      const genMatch = r2AdapterKey ? String(r2AdapterKey).match(/_gen(\d+)/i) : null;
      const matchedGen = genMatch ? Number(genMatch[1]) : null;
      const prevGeneration = Number(job.prev_generation || 1);
      const isGenerationUpgrade = nextStatus === "ready" && matchedGen != null && matchedGen > prevGeneration;
      const isRetrainExistingLive = job.voice_status === "ready" && Boolean(job.prev_adapter_key);
      const keepExistingLive = isRetrainExistingLive && nextStatus !== "ready";

      // Ingest distilled Cloud Voice Playbook + recipe_version from Daytona training on ready,
      // strictly preserving existing user custom_rules and interview_context across retrains!
      const incomingRecipeVersion =
        typeof body.recipe_version === "string" && body.recipe_version.trim()
          ? body.recipe_version.trim().slice(0, 64)
          : derivedMetrics?.recipe_version
            ? String(derivedMetrics.recipe_version).trim().slice(0, 64)
            : null;
      let nextPlaybookJson = null;
      let nextPlaybookMarkdown = null;
      if (nextStatus === "ready" || (isStandardReadyMidDual && !isRetrainExistingLive)) {
        const rawIncomingPlaybook = body.playbook_json ?? body.playbook ?? null;
        const parsedIncomingPlaybook =
          typeof rawIncomingPlaybook === "string"
            ? safeParseJson(rawIncomingPlaybook)
            : rawIncomingPlaybook && typeof rawIncomingPlaybook === "object" && !Array.isArray(rawIncomingPlaybook)
              ? rawIncomingPlaybook
              : null;
        const rawIncomingMd =
          typeof body.playbook_markdown === "string" && body.playbook_markdown.trim()
            ? body.playbook_markdown.trim()
            : null;

        if (parsedIncomingPlaybook || rawIncomingMd) {
          const existingPlaybook = safeParseJson(job.playbook_json);
          const targetGen = isGenerationUpgrade ? matchedGen : prevGeneration;
          const webhookVoiceObj = {
            id: job.voice_id,
            slug: job.slug,
            display_name: job.display_name || job.slug,
            voice_description: job.voice_description || null,
            context_type: job.context_type || "general",
            generation: targetGen,
          };
          const mergedDistilled = mergeDistilledPlaybook(existingPlaybook, parsedIncomingPlaybook, {
            voice: { ...webhookVoiceObj, fit: inferVoiceFit(webhookVoiceObj) },
            distilledMarkdown: rawIncomingMd,
            existingMarkdown: job.playbook_markdown || null,
            prevGeneration,
          });
          nextPlaybookJson = JSON.stringify(mergedDistilled.playbook);
          nextPlaybookMarkdown = mergedDistilled.playbook_markdown;
        }
      }

      const batchStmts = [
        env.DB.prepare(
          `UPDATE training_jobs
           SET status = ?,
               progress_pct = ?,
               provider_job_id = COALESCE(?, provider_job_id),
               started_at = COALESCE(started_at, datetime('now')),
               finished_at = CASE WHEN ? THEN datetime('now') ELSE finished_at END
           WHERE id = ?`
        ).bind(nextStatus, progressPct, providerJobId, isTerminal ? 1 : 0, jobId),
      ];

      if (isHeavyOnlyWebhook) {
        // Zero-downtime Heavy (35B) promotion onto an existing Standard voice:
        // keep Standard status='ready' and r2_adapter_key completely untouched!
        batchStmts.push(
          env.DB.prepare(
            `UPDATE voices
             SET heavy_status = ?,
                 r2_heavy_adapter_key = COALESCE(?, r2_heavy_adapter_key),
                 heavy_recipe_version = COALESCE(?, heavy_recipe_version),
                 heavy_error_message = ?,
                 updated_at = datetime('now')
             WHERE id = ?`
          ).bind(
            incomingHeavyStatus || nextStatus,
            nextStatus === "ready" ? r2HeavyAdapterKey || r2AdapterKey : null,
            incomingHeavyRecipe,
            nextStatus === "failed" ? errorMessage : null,
            job.voice_id
          )
        );
      } else if (isStandardReadyMidDual && !isRetrainExistingLive) {
        // Mid-point of a brand-new Gen-1 dual-engine job: publish Standard 9B live immediately while Heavy 35B finishes!
        // (For retrains of existing live voices, defer swapping adapters until both Standard and Heavy finish atomically.)
        batchStmts.push(
          env.DB.prepare(
            `UPDATE voices
             SET status = 'ready',
                 r2_adapter_key = COALESCE(?, r2_adapter_key),
                 heavy_status = 'training',
                 playbook_json = COALESCE(?, playbook_json),
                 playbook_markdown = COALESCE(?, playbook_markdown),
                 playbook_updated_at = CASE WHEN ? IS NOT NULL THEN datetime('now') ELSE playbook_updated_at END,
                 recipe_version = COALESCE(?, recipe_version),
                 updated_at = datetime('now')
             WHERE id = ?`
          ).bind(
            r2AdapterKey,
            nextPlaybookJson,
            nextPlaybookMarkdown,
            nextPlaybookJson,
            incomingRecipeVersion,
            job.voice_id
          )
        );
      } else if (isGenerationUpgrade) {
        const cleanSampleCount =
          Number.isFinite(Number(derivedMetrics?.clean_samples)) && Number(derivedMetrics.clean_samples) > 0
            ? Math.round(Number(derivedMetrics.clean_samples))
            : null;
        // Advance r2_samples_key to train_gen{matchedGen}.jsonl when present in R2 so future retrains
        // carry forward all additional_samples from earlier generations instead of reverting to Gen 1!
        const candidateGenSamplesKey = `samples/${job.user_id}/${job.voice_id}/train_gen${matchedGen}.jsonl`;
        let nextSamplesKey = null;
        if (env.ADAPTERS) {
          try {
            const exists =
              typeof env.ADAPTERS.head === "function"
                ? await env.ADAPTERS.head(candidateGenSamplesKey)
                : await env.ADAPTERS.get(candidateGenSamplesKey);
            if (exists) nextSamplesKey = candidateGenSamplesKey;
          } catch {
            // keep existing r2_samples_key if R2 check fails
          }
        }
        batchStmts.push(
          env.DB.prepare(
            `UPDATE voices
             SET status = 'ready',
                 generation = ?,
                 sample_count = COALESCE(?, sample_count),
                 r2_samples_key = COALESCE(?, r2_samples_key),
                 r2_adapter_key = COALESCE(?, r2_adapter_key),
                 r2_heavy_adapter_key = COALESCE(?, r2_heavy_adapter_key),
                 heavy_status = COALESCE(?, heavy_status),
                 heavy_recipe_version = COALESCE(?, heavy_recipe_version),
                 heavy_error_message = NULL,
                 metrics_json = COALESCE(?, metrics_json),
                 playbook_json = COALESCE(?, playbook_json),
                 playbook_markdown = COALESCE(?, playbook_markdown),
                 playbook_updated_at = CASE WHEN ? IS NOT NULL THEN datetime('now') ELSE playbook_updated_at END,
                 recipe_version = COALESCE(?, recipe_version),
                 error_message = NULL,
                 updated_at = datetime('now')
             WHERE id = ?`
          ).bind(
            matchedGen,
            cleanSampleCount,
            nextSamplesKey,
            r2AdapterKey,
            r2HeavyAdapterKey,
            incomingHeavyStatus,
            incomingHeavyRecipe,
            metricsJson,
            nextPlaybookJson,
            nextPlaybookMarkdown,
            nextPlaybookJson,
            incomingRecipeVersion,
            job.voice_id
          ),
          env.DB.prepare(
            `UPDATE voice_edits
             SET consumed_in_generation = ?
             WHERE voice_id = ? AND consumed_in_generation IS NULL`
          ).bind(matchedGen, job.voice_id)
        );
      } else if (keepExistingLive) {
        // Zero-downtime Gen N+1 retrain: keep Gen N status = 'ready' and active adapters untouched;
        // on terminal failure, ensure heavy_status exits 'training' back to 'ready' (if prior Heavy exists) or 'failed'.
        batchStmts.push(
          env.DB.prepare(
            `UPDATE voices
             SET error_message = ?,
                 heavy_error_message = CASE WHEN ? IS NOT NULL THEN ? ELSE heavy_error_message END,
                 heavy_status = CASE
                   WHEN ? = 1 AND heavy_status IN ('queued', 'training') THEN
                     CASE WHEN r2_heavy_adapter_key IS NOT NULL AND r2_heavy_adapter_key != '' THEN 'ready' ELSE 'failed' END
                   ELSE heavy_status
                 END,
                 updated_at = datetime('now')
             WHERE id = ?`
          ).bind(
            nextStatus === "failed" ? errorMessage : null,
            nextStatus === "failed" ? errorMessage : null,
            nextStatus === "failed" ? errorMessage : null,
            nextStatus === "failed" ? 1 : 0,
            job.voice_id
          )
        );
      } else {
        batchStmts.push(
          env.DB.prepare(
            `UPDATE voices
             SET status = ?,
                 r2_adapter_key = COALESCE(?, r2_adapter_key),
                 r2_heavy_adapter_key = COALESCE(?, r2_heavy_adapter_key),
                 heavy_status = COALESCE(?, heavy_status),
                 heavy_recipe_version = COALESCE(?, heavy_recipe_version),
                 heavy_error_message = CASE WHEN ? = 'failed' THEN ? ELSE NULL END,
                 metrics_json = COALESCE(?, metrics_json),
                 playbook_json = COALESCE(?, playbook_json),
                 playbook_markdown = COALESCE(?, playbook_markdown),
                 playbook_updated_at = CASE WHEN ? IS NOT NULL THEN datetime('now') ELSE playbook_updated_at END,
                 recipe_version = COALESCE(?, recipe_version),
                 error_message = ?,
                 updated_at = datetime('now')
             WHERE id = ?`
          ).bind(
            nextStatus,
            r2AdapterKey,
            r2HeavyAdapterKey,
            incomingHeavyStatus,
            incomingHeavyRecipe,
            nextStatus,
            errorMessage,
            metricsJson,
            nextPlaybookJson,
            nextPlaybookMarkdown,
            nextPlaybookJson,
            incomingRecipeVersion,
            errorMessage,
            job.voice_id
          )
        );
      }

      await env.DB.batch(batchStmts);

      let refundResult = null;
      if (nextStatus === "failed") {
        refundResult = await refundFailedPaidTrainingJob(env, {
          jobId: job.id,
          userId: job.user_id,
          voiceId: job.voice_id,
          slug: job.slug,
          costCents: job.cost_cents,
          paidVia: job.paid_via,
          errorMessage,
          email: job.email,
        });
      }

      let emailResult = null;
      const isSilentUpgrade = String(job.paid_via || "") === "silent_upgrade";
      if (nextStatus === "ready" && job.prev_status !== "ready" && job.email && !isSilentUpgrade) {
        emailResult = await sendVoiceReadyEmail(env, {
          to: job.email,
          slug: job.slug,
          sampleCount: job.sample_count,
          metrics: derivedMetrics,
        });
      }

      // Immediately reap strictly this job's ephemeral training GPU sandbox upon ready/failed ($0/hr idle)
      const reapSandboxId = body.sandbox_id || providerJobId || job.provider_job_id || null;
      if (isTerminal && reapSandboxId && isDaytonaConfigured(env)) {
        const reapPromise = deleteSandboxById(env, String(reapSandboxId)).catch(() => {});
        if (ctx && typeof ctx.waitUntil === "function") {
          ctx.waitUntil(reapPromise);
        }
      }

      return jsonResponse({
        ok: true,
        job_id: jobId,
        voice_id: job.voice_id,
        status: nextStatus,
        generation: isGenerationUpgrade ? matchedGen : prevGeneration,
        progress_pct: progressPct,
        playbook_updated: Boolean(nextPlaybookJson),
        ...(incomingRecipeVersion ? { recipe_version: incomingRecipeVersion } : {}),
        ...(refundResult?.refunded ? { refunded_micros: refundResult.refund_micros, refunded_usd: refundResult.refund_usd } : {}),
        email_sent: Boolean(emailResult?.ok || refundResult?.email?.ok),
      });
    }

    // ------------------------------------------------------------------------
    // 4. STRIPE WEBHOOK
    // ------------------------------------------------------------------------
    if (pathname === "/api/webhooks/stripe" && method === "POST") {
      const services = createServices(env, ctx);
      const result = await handleStripeWebhook(request, env, {
        onVoiceUnlocked: (opts) => services.unlockPaidVoice(opts),
      });
      if (!result.ok) {
        return jsonResponse({ ok: false, error: result.error }, result.status || 400);
      }
      return jsonResponse(result);
    }

    // ------------------------------------------------------------------------
    // 5. USER WORKSPACE ROUTES (/api/me, /api/keys, /api/billing/checkout)
    // ------------------------------------------------------------------------
    if (pathname === "/api/admin/send-email" && method === "POST") {
      const auth = await authenticateRequest(request, env, {
        allowApiKey: true,
        allowClerk: true,
        ctx,
      });
      if (!auth.ok) return jsonResponse({ ok: false, error: auth.error }, auth.status);
      if (!isUnlimitedUser(env, auth.user)) {
        return jsonResponse({ ok: false, error: "Forbidden" }, 403);
      }
      const parsed = await readJsonBody(request);
      if (!parsed.ok) {
        return jsonResponse({ ok: false, error: parsed.error || "Invalid JSON body" }, parsed.status || 400);
      }
      const to = String(parsed.data?.to || "").trim();
      const subject = String(parsed.data?.subject || "").trim().slice(0, 200);
      const text = String(parsed.data?.text || "").trim().slice(0, 12000);
      if (!to || !/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(to)) {
        return jsonResponse({ ok: false, error: "Provide a valid 'to' email address." }, 400);
      }
      if (!subject || !text) {
        return jsonResponse({ ok: false, error: "Provide non-empty 'subject' and 'text'." }, 400);
      }
      const sent = await sendEmail(env, { to, subject, text });
      if (!sent.ok) {
        return jsonResponse(
          { ok: false, error: sent.error || sent.reason || "Email dispatch failed", skipped: Boolean(sent.skipped) },
          sent.status || 502
        );
      }
      return jsonResponse({ ok: true, id: sent.id || null, to, subject });
    }

    if (pathname === "/api/me" && method === "GET") {
      const auth = await authenticateRequest(request, env, {
        allowApiKey: true,
        allowClerk: true,
        ctx,
      });
      if (!auth.ok) return jsonResponse({ ok: false, error: auth.error }, auth.status);

      const [voiceCounts, usageSummary] = await Promise.all([
        env.DB.prepare(
          `SELECT COUNT(*) AS total,
                  SUM(CASE WHEN status = 'ready' THEN 1 ELSE 0 END) AS ready
           FROM voices WHERE user_id = ? AND status != 'deleted'`
        )
          .bind(auth.user.id)
          .first(),
        env.DB.prepare(
          `SELECT COUNT(*) AS requests,
                  COALESCE(SUM(input_tokens), 0) AS input_tokens,
                  COALESCE(SUM(output_tokens), 0) AS output_tokens,
                  COALESCE(SUM(cost_micros), 0) AS cost_micros
           FROM usage_events
           WHERE user_id = ? AND created_at >= datetime('now', '-30 days')`
        )
          .bind(auth.user.id)
          .first(),
      ]);

      const unlimited = isUnlimitedUser(env, auth.user);
      const userPricing = getPricingConfig(env, auth.user);
      return jsonResponse({
        ok: true,
        auth_type: auth.authType,
        user: {
          id: auth.user.id,
          email: auth.user.email,
          unlimited,
          free_voice_used: unlimited ? false : Boolean(auth.user.free_voice_used),
          credit_balance_micros: auth.user.credit_balance_micros,
          credit_balance_usd: unlimited ? "Unlimited" : microsToUsdString(auth.user.credit_balance_micros),
          created_at: auth.user.created_at,
        },
        pricing: {
          tier: userPricing.pricingTier,
          legacy_grandfathered: userPricing.legacyPricing,
          free_legacy_pro_upgrade: userPricing.freeLegacyHeavyUpgrade,
          free_legacy_heavy_upgrade: userPricing.freeLegacyHeavyUpgrade,
          dual_engine_included_on_paid: true,
          input_price_per_m_cents: userPricing.inputPricePerMCents,
          output_price_per_m_cents: userPricing.outputPricePerMCents,
          extra_voice_price_cents: userPricing.extraVoicePriceCents,
          pro_input_price_per_m_cents: userPricing.heavyInputPricePerMCents,
          pro_output_price_per_m_cents: userPricing.heavyOutputPricePerMCents,
          pro_voice_price_cents: userPricing.heavyVoicePriceCents,
          heavy_input_price_per_m_cents: userPricing.heavyInputPricePerMCents,
          heavy_output_price_per_m_cents: userPricing.heavyOutputPricePerMCents,
          heavy_voice_price_cents: userPricing.heavyVoicePriceCents,
        },
        voices_summary: {
          total: Number(voiceCounts?.total || 0),
          ready: Number(voiceCounts?.ready || 0),
        },
        usage_30d: {
          requests: Number(usageSummary?.requests || 0),
          input_tokens: Number(usageSummary?.input_tokens || 0),
          output_tokens: Number(usageSummary?.output_tokens || 0),
          cost_micros: Number(usageSummary?.cost_micros || 0),
          cost_usd: microsToUsdString(usageSummary?.cost_micros || 0),
        },
      });
    }

    if (pathname === "/api/usage" && method === "GET") {
      const auth = await authenticateRequest(request, env, {
        allowApiKey: true,
        allowClerk: true,
        ctx,
      });
      if (!auth.ok) return jsonResponse({ ok: false, error: auth.error }, auth.status);

      const { results } = await env.DB.prepare(
        `SELECT u.id, COALESCE(v.slug, u.voice_id) AS model,
                u.input_tokens, u.output_tokens, u.cost_micros, u.latency_ms, u.created_at
         FROM usage_events u
         LEFT JOIN voices v ON v.id = u.voice_id
         WHERE u.user_id = ?
         ORDER BY u.created_at DESC
         LIMIT 25`
      )
        .bind(auth.user.id)
        .all();

      return jsonResponse({
        ok: true,
        events: (results || []).map((row) => ({
          id: row.id,
          model: row.model,
          input_tokens: Number(row.input_tokens || 0),
          output_tokens: Number(row.output_tokens || 0),
          cost_usd: microsToUsdString(row.cost_micros || 0),
          latency_ms: Number(row.latency_ms || 0),
          created_at: row.created_at,
        })),
      });
    }

    if (pathname === "/api/keys" && method === "GET") {
      const auth = await authenticateRequest(request, env, {
        allowApiKey: false,
        allowClerk: true,
        ctx,
      });
      if (!auth.ok) return jsonResponse({ ok: false, error: auth.error }, auth.status);

      const { results } = await env.DB.prepare(
        `SELECT id, name, key_prefix, last_used_at, created_at
         FROM api_keys
         WHERE user_id = ? AND revoked_at IS NULL
         ORDER BY created_at DESC`
      )
        .bind(auth.user.id)
        .all();

      return jsonResponse({ ok: true, keys: results || [] });
    }

    if (pathname === "/api/keys" && method === "POST") {
      const auth = await authenticateRequest(request, env, {
        allowApiKey: false,
        allowClerk: true,
        ctx,
      });
      if (!auth.ok) return jsonResponse({ ok: false, error: auth.error }, auth.status);

      const parsed = await readJsonBody(request);
      const name = String(parsed.ok ? parsed.data?.name || "Default key" : "Default key")
        .trim()
        .slice(0, 64) || "Default key";

      const keyId = generateId("key");
      const { plaintext, prefix, hash } = await generateApiKey();

      await env.DB.prepare(
        `INSERT INTO api_keys (id, user_id, name, key_prefix, key_hash)
         VALUES (?, ?, ?, ?, ?)`
      )
        .bind(keyId, auth.user.id, name, prefix, hash)
        .run();

      return jsonResponse(
        {
          ok: true,
          key: {
            id: keyId,
            name,
            key_prefix: prefix,
            plaintext,
            created_at: new Date().toISOString(),
          },
        },
        201
      );
    }

    const deleteKeyMatch = pathname.match(/^\/api\/keys\/([^/]+)$/);
    if (deleteKeyMatch && method === "DELETE") {
      const auth = await authenticateRequest(request, env, {
        allowApiKey: false,
        allowClerk: true,
        ctx,
      });
      if (!auth.ok) return jsonResponse({ ok: false, error: auth.error }, auth.status);

      const keyId = decodeURIComponent(deleteKeyMatch[1]);
      const res = await env.DB.prepare(
        `UPDATE api_keys SET revoked_at = datetime('now')
         WHERE id = ? AND user_id = ? AND revoked_at IS NULL`
      )
        .bind(keyId, auth.user.id)
        .run();

      if (!res?.meta?.changes) {
        return jsonResponse({ ok: false, error: "API key not found" }, 404);
      }
      return jsonResponse({ ok: true, revoked: true, id: keyId });
    }

    if (pathname === "/api/billing/checkout" && method === "POST") {
      const auth = await authenticateRequest(request, env, {
        allowApiKey: true,
        allowClerk: true,
        ctx,
      });
      if (!auth.ok) return jsonResponse({ ok: false, error: auth.error }, auth.status);

      const parsed = await readJsonBody(request);
      if (!parsed.ok) return jsonResponse({ ok: false, error: parsed.error }, parsed.status || 400);

      const session = await createCheckoutSession(env, {
        user: auth.user,
        kind: parsed.data?.kind || "credits",
        amountCents: parsed.data?.amount_cents,
        voiceId: parsed.data?.voice_id || null,
        voiceSlug: parsed.data?.voice_slug || null,
        successUrl: parsed.data?.success_url,
        cancelUrl: parsed.data?.cancel_url,
      });

      if (!session.ok) {
        return jsonResponse({ ok: false, error: session.error }, session.status || 502);
      }
      return jsonResponse({ ok: true, checkout_id: session.id, url: session.url, amount_cents: session.amount_cents });
    }

    // ------------------------------------------------------------------------
    // 6. VOICES API (/v1/voices, /v1/voices/:id)
    // ------------------------------------------------------------------------
    const services = createServices(env, ctx);

    if (pathname === "/v1/voices" && method === "GET") {
      const auth = await authenticateRequest(request, env, { ctx });
      if (!auth.ok) return jsonResponse({ ok: false, error: auth.error }, auth.status);
      return jsonResponse(await services.listVoices(auth.user));
    }

    if ((pathname === "/v1/voices" || pathname === "/v1/voices/train") && method === "POST") {
      const auth = await authenticateRequest(request, env, { ctx });
      if (!auth.ok) return jsonResponse({ ok: false, error: auth.error }, auth.status);

      const parsed = await readJsonBody(request, { expectObject: true });
      if (!parsed.ok) return jsonResponse({ ok: false, error: parsed.error }, parsed.status || 400);

      const result = await services.createVoice(auth.user, parsed.data);
      return jsonResponse(result, result.status || (result.ok ? 202 : 400));
    }

    const voicePlaybookMatch = pathname.match(/^\/v1\/voices\/([^/]+)\/playbook$/);
    if (voicePlaybookMatch && method === "GET") {
      const auth = await authenticateRequest(request, env, { ctx });
      if (!auth.ok) return jsonResponse({ ok: false, error: auth.error }, auth.status);

      const vId = safeDecodeURIComponent(voicePlaybookMatch[1]);
      if (!vId) return jsonResponse({ ok: false, error: "Malformed voice identifier." }, 400);

      const res = await services.getVoicePlaybook(auth.user, vId);
      return jsonResponse(res, res.status || (res.ok ? 200 : 404));
    }

    if (voicePlaybookMatch && method === "PATCH") {
      const auth = await authenticateRequest(request, env, { ctx });
      if (!auth.ok) return jsonResponse({ ok: false, error: auth.error }, auth.status);

      const vId = safeDecodeURIComponent(voicePlaybookMatch[1]);
      if (!vId) return jsonResponse({ ok: false, error: "Malformed voice identifier." }, 400);

      const parsed = await readJsonBody(request, { expectObject: true });
      if (!parsed.ok) return jsonResponse({ ok: false, error: parsed.error }, parsed.status || 400);

      const res = await services.updateVoicePlaybook(auth.user, vId, parsed.data || {});
      return jsonResponse(res, res.status || (res.ok ? 200 : 400));
    }

    const voiceEditItemMatch = pathname.match(/^\/v1\/voices\/([^/]+)\/edits\/([^/]+)$/);
    if (voiceEditItemMatch && method === "DELETE") {
      const auth = await authenticateRequest(request, env, { ctx });
      if (!auth.ok) return jsonResponse({ ok: false, error: auth.error }, auth.status);

      const vId = safeDecodeURIComponent(voiceEditItemMatch[1]);
      const eId = safeDecodeURIComponent(voiceEditItemMatch[2]);
      if (!vId || !eId) return jsonResponse({ ok: false, error: "Malformed voice or edit identifier." }, 400);

      const res = await services.deleteVoiceEdit(auth.user, vId, eId);
      return jsonResponse(res, res.status || (res.ok ? 200 : 404));
    }

    const voiceEditsMatch = pathname.match(/^\/v1\/voices\/([^/]+)\/edits$/);
    if (voiceEditsMatch && method === "GET") {
      const auth = await authenticateRequest(request, env, { ctx });
      if (!auth.ok) return jsonResponse({ ok: false, error: auth.error }, auth.status);

      const vId = safeDecodeURIComponent(voiceEditsMatch[1]);
      if (!vId) return jsonResponse({ ok: false, error: "Malformed voice identifier." }, 400);

      const pendingParam = url.searchParams.get("pending_only");
      const pendingOnly = pendingParam === "true" || pendingParam === "1";
      const limitParam = url.searchParams.get("limit");
      const res = await services.listVoiceEdits(auth.user, vId, {
        pendingOnly,
        limit: limitParam ? Number(limitParam) : 50,
      });
      return jsonResponse(res, res.status || (res.ok ? 200 : 404));
    }

    if (voiceEditsMatch && method === "POST") {
      const auth = await authenticateRequest(request, env, { ctx });
      if (!auth.ok) return jsonResponse({ ok: false, error: auth.error }, auth.status);

      const vId = safeDecodeURIComponent(voiceEditsMatch[1]);
      if (!vId) return jsonResponse({ ok: false, error: "Malformed voice identifier." }, 400);

      const parsed = await readJsonBody(request, { expectObject: true });
      if (!parsed.ok) return jsonResponse({ ok: false, error: parsed.error }, parsed.status || 400);

      const res = await services.saveVoiceEdit(auth.user, vId, parsed.data || {});
      return jsonResponse(res, res.status || (res.ok ? 201 : 400));
    }

    const voiceEnableProMatch = pathname.match(/^\/v1\/voices\/([^/]+)\/enable-(?:pro|heavy)$/);
    if (voiceEnableProMatch && method === "POST") {
      const auth = await authenticateRequest(request, env, { ctx });
      if (!auth.ok) return jsonResponse({ ok: false, error: auth.error }, auth.status);

      const vId = safeDecodeURIComponent(voiceEnableProMatch[1]);
      if (!vId) return jsonResponse({ ok: false, error: "Malformed voice identifier." }, 400);

      const parsed = await readJsonBody(request, { expectObject: true });
      if (!parsed.ok) return jsonResponse({ ok: false, error: parsed.error }, parsed.status || 400);

      const res = await services.enableHeavyOnVoice(auth.user, vId, parsed.data || {});
      return jsonResponse(res, res.status || (res.ok ? 202 : 400));
    }

    const voiceRetrainMatch = pathname.match(/^\/v1\/voices\/([^/]+)\/retrain$/);
    if (voiceRetrainMatch && method === "POST") {
      const auth = await authenticateRequest(request, env, { ctx });
      if (!auth.ok) return jsonResponse({ ok: false, error: auth.error }, auth.status);

      const vId = safeDecodeURIComponent(voiceRetrainMatch[1]);
      if (!vId) return jsonResponse({ ok: false, error: "Malformed voice identifier." }, 400);

      const parsed = await readJsonBody(request, { expectObject: true });
      if (!parsed.ok) return jsonResponse({ ok: false, error: parsed.error }, parsed.status || 400);

      const res = await services.retrainVoice(auth.user, vId, parsed.data || {});
      return jsonResponse(res, res.status || (res.ok ? 202 : 400));
    }

    const voiceIdMatch = pathname.match(/^\/v1\/voices\/([^/]+)$/);
    if (voiceIdMatch && method === "GET") {
      const auth = await authenticateRequest(request, env, { ctx });
      if (!auth.ok) return jsonResponse({ ok: false, error: auth.error }, auth.status);

      const vId = safeDecodeURIComponent(voiceIdMatch[1]);
      if (!vId) return jsonResponse({ ok: false, error: "Malformed voice identifier." }, 400);

      const res = await services.getVoice(auth.user, vId);
      return jsonResponse(res, res.status || (res.ok ? 200 : 404));
    }

    if (voiceIdMatch && method === "PATCH") {
      const auth = await authenticateRequest(request, env, { ctx });
      if (!auth.ok) return jsonResponse({ ok: false, error: auth.error }, auth.status);

      const vId = safeDecodeURIComponent(voiceIdMatch[1]);
      if (!vId) return jsonResponse({ ok: false, error: "Malformed voice identifier." }, 400);

      const parsed = await readJsonBody(request, { expectObject: true });
      if (!parsed.ok) return jsonResponse({ ok: false, error: parsed.error }, parsed.status || 400);

      const res = await services.updateVoice(auth.user, vId, parsed.data || {});
      return jsonResponse(res, res.status || (res.ok ? 200 : 400));
    }

    if (voiceIdMatch && method === "DELETE") {
      const auth = await authenticateRequest(request, env, { ctx });
      if (!auth.ok) return jsonResponse({ ok: false, error: auth.error }, auth.status);

      const vId = safeDecodeURIComponent(voiceIdMatch[1]);
      if (!vId) return jsonResponse({ ok: false, error: "Malformed voice identifier." }, 400);

      const res = await services.deleteVoice(auth.user, vId);
      return jsonResponse(res, res.status || (res.ok ? 200 : 404));
    }

    // ------------------------------------------------------------------------
    // 7. WARM, DRAFT & OPENAI-COMPATIBLE CHAT COMPLETIONS
    // ------------------------------------------------------------------------
    if (pathname === "/v1/warm" && method === "POST") {
      const auth = await authenticateRequest(request, env, { ctx });
      if (!auth.ok) return jsonResponse({ ok: false, error: auth.error }, auth.status);

      const parsed = await readJsonBody(request, { expectObject: true });
      if (!parsed.ok) return jsonResponse({ ok: false, error: parsed.error }, parsed.status || 400);

      const rawTier = String(parsed.data?.tier || "standard").trim().toLowerCase();
      if (rawTier !== "standard" && rawTier !== "pro" && rawTier !== "heavy") {
        return jsonResponse({ ok: false, error: "Invalid tier. Use 'standard' or 'pro'." }, 400);
      }
      const normTier = rawTier === "pro" || rawTier === "heavy" ? "pro" : "standard";
      const result = await warmInferenceSandbox(env, {
        tier: normTier,
        ctx,
        ensureBudgetMs: 12000,
      });
      return jsonResponse(result, result.ok ? 200 : result.status || 503);
    }

    if (pathname === "/v1/draft" && method === "POST") {
      const auth = await authenticateRequest(request, env, { ctx });
      if (!auth.ok) return jsonResponse({ ok: false, error: auth.error }, auth.status);

      const parsed = await readJsonBody(request, { expectObject: true });
      if (!parsed.ok) return jsonResponse({ ok: false, error: parsed.error }, parsed.status || 400);

      const result = await services.draftInVoice(auth, parsed.data || {});
      const {
        _telemetry: _draftTelemetry,
        sandbox_id: draftSandboxId,
        snapshot: draftSnapshot,
        ...publicDraftResult
      } = result || {};
      if (publicDraftResult.warming) {
        console.warn(
          `[rest:warming] route=/v1/draft user=${auth.user.id} tier=${publicDraftResult.tier || "standard"} cause=${publicDraftResult.warming_cause || "unknown"} sandbox=${draftSandboxId || _draftTelemetry?.sandbox_id || "none"} snapshot=${draftSnapshot || _draftTelemetry?.snapshot || "none"}`
        );
      }
      const extraHeaders = publicDraftResult.warming ? { "Retry-After": String(publicDraftResult.retry_after_sec || 15) } : {};
      return jsonResponse(publicDraftResult, publicDraftResult.status || (publicDraftResult.ok ? 200 : 400), extraHeaders);
    }

    if (pathname === "/v1/revise" && method === "POST") {
      const auth = await authenticateRequest(request, env, { ctx });
      if (!auth.ok) return jsonResponse({ ok: false, error: auth.error }, auth.status);

      const parsed = await readJsonBody(request, { expectObject: true });
      if (!parsed.ok) return jsonResponse({ ok: false, error: parsed.error }, parsed.status || 400);

      const result = await services.reviseInVoice(auth, parsed.data || {});
      const {
        _telemetry: _revTelemetry,
        sandbox_id: revSandboxId,
        snapshot: revSnapshot,
        ...publicRevResult
      } = result || {};
      if (publicRevResult.warming) {
        console.warn(
          `[rest:warming] route=/v1/revise user=${auth.user.id} tier=${publicRevResult.tier || "standard"} cause=${publicRevResult.warming_cause || "unknown"} sandbox=${revSandboxId || _revTelemetry?.sandbox_id || "none"} snapshot=${revSnapshot || _revTelemetry?.snapshot || "none"}`
        );
      }
      const extraHeaders = publicRevResult.warming ? { "Retry-After": String(publicRevResult.retry_after_sec || 15) } : {};
      return jsonResponse(publicRevResult, publicRevResult.status || (publicRevResult.ok ? 200 : 400), extraHeaders);
    }

    if (pathname === "/v1/chat/completions" && method === "POST") {
      const auth = await authenticateRequest(request, env, { ctx });
      if (!auth.ok) {
        return jsonResponse(
          { error: { message: auth.error, type: "authentication_error" } },
          auth.status
        );
      }

      const parsed = await readJsonBody(request, { expectObject: true });
      if (!parsed.ok) {
        return jsonResponse(
          { error: { message: parsed.error, type: "invalid_request_error" } },
          parsed.status || 400
        );
      }

      const body = parsed.data || {};
      const messages = Array.isArray(body.messages) ? body.messages : [];
      const userMsgs = messages.filter((m) => m.role === "user");
      const lastUserText = userMsgs.length > 0 ? String(userMsgs[userMsgs.length - 1].content || "") : "";
      const systemContext = messages
        .filter((m) => m.role === "system")
        .map((m) => String(m.content || ""))
        .join("\n\n");

      const bulleted = isBulletedNotesText(lastUserText);
      const result = await services.draftInVoice(auth, {
        model: body.model,
        tier: body.tier,
        source_text: bulleted ? "" : lastUserText,
        notes: bulleted ? lastUserText : null,
        context: systemContext,
        glossary: body.glossary || null,
        format: body.format || "auto",
        messages,
        mode: body.mode || "auto",
        max_tokens: body.max_tokens,
        temperature: body.temperature,
        target_words: body.target_words,
        max_chars: body.max_chars,
        protected_spans: body.protected_spans,
        avoid: body.avoid,
        banned_strings: body.banned_strings,
        max_words: body.max_words,
        person: body.person,
        audience: body.audience,
        tense: body.tense,
        goal: body.goal,
        register: body.register,
        no_anecdotes: body.no_anecdotes,
        strict: body.strict,
        sentence_audit: body.sentence_audit,
        return_candidates: body.return_candidates,
      });

      if (!result.ok) {
        if (result.warming) {
          const wd = formatWarmingDetails(result.tier || body.tier, result.warming_cause);
          const retrySec = result.retry_after_sec || wd.retry_after_sec;
          console.warn(
            `[rest:warming] route=/v1/chat/completions user=${auth.user.id} tier=${result.tier || wd.tier} cause=${result.warming_cause || "unknown"} sandbox=${result.sandbox_id || "none"} snapshot=${result.snapshot || "none"}`
          );
          return jsonResponse(
            {
              error: {
                message: result.user_message || result.error || wd.user_message,
                type: "server_warming",
                code: "engine_warming",
                warming: true,
                ...(result.warming_cause ? { warming_cause: result.warming_cause } : {}),
                warming_stage: result.warming_stage || wd.warming_stage,
                tier: result.tier || wd.tier,
                retry_after_sec: retrySec,
                estimated_wait_sec: result.estimated_wait_sec || wd.estimated_wait_sec,
              },
            },
            result.status || 503,
            { "Retry-After": String(retrySec) }
          );
        }
        return jsonResponse(
          {
            error: {
              message: result.error,
              type: result.status === 402 ? "insufficient_quota" : "invalid_request_error",
              ...(result.checkout_url ? { checkout_url: result.checkout_url } : {}),
            },
          },
          result.status || 400
        );
      }

      return jsonResponse({
        id: `chatcmpl-${result.id}`,
        object: "chat.completion",
        created: Math.floor(Date.now() / 1000),
        model: result.model,
        choices: [
          {
            index: 0,
            message: { role: "assistant", content: result.draft },
            finish_reason: "stop",
          },
        ],
        ...(result.candidates ? { candidates: result.candidates } : {}),
        ...(result.filtered_candidates_count ? { filtered_candidates_count: result.filtered_candidates_count } : {}),
        ...(result.warnings?.length ? { warnings: result.warnings } : {}),
        ...(result.inferred_format ? { inferred_format: result.inferred_format } : {}),
        ...(result.faithfulness ? { faithfulness: result.faithfulness } : {}),
        usage: {
          prompt_tokens: result.usage.input_tokens,
          completion_tokens: result.usage.output_tokens,
          total_tokens: result.usage.total_tokens,
        },
      });
    }

    // ------------------------------------------------------------------------
    // 8. STREAMABLE HTTP MCP SERVER (/v1/mcp, OAuth 2.1 prs_oauth_... OR prs_live_...)
    // ------------------------------------------------------------------------
    if (pathname === "/v1/mcp" && (method === "GET" || method === "HEAD")) {
      const baseUrl = getPricingConfig(env).publicBaseUrl;
      const auth = await authenticateRequest(request, env, {
        allowApiKey: true,
        allowClerk: false,
        ctx,
      });
      if (!auth.ok) {
        const res = jsonResponse(
          {
            ok: false,
            error: "Authentication required for Prosode MCP. Authorize via OAuth 2.1 or pass Authorization: Bearer prs_live_...",
            resource_metadata: `${baseUrl}/.well-known/oauth-protected-resource`,
          },
          401,
          {
            "WWW-Authenticate": buildWwwAuthenticateHeader(baseUrl, "mcp:tools"),
          }
        );
        return method === "HEAD" ? new Response(null, { status: 401, headers: res.headers }) : res;
      }
      const body405 = JSON.stringify({
        ok: false,
        error: "Streamable HTTP MCP endpoint expects POST JSON-RPC requests.",
        server_card: `${baseUrl}/.well-known/mcp/server-card.json`,
      });
      return new Response(method === "HEAD" ? null : body405, {
        status: 405,
        headers: {
          "Content-Type": "application/json; charset=utf-8",
          Allow: "POST, DELETE, OPTIONS",
          ...CORS_HEADERS,
        },
      });
    }

    if (pathname === "/v1/mcp" && method === "DELETE") {
      return new Response(null, { status: 204, headers: CORS_HEADERS });
    }

    if (pathname === "/v1/mcp" && method === "POST") {
      const baseUrl = getPricingConfig(env).publicBaseUrl;
      const auth = await authenticateRequest(request, env, {
        allowApiKey: true,
        allowClerk: false,
        ctx,
      });
      if (!auth.ok) {
        return jsonResponse(
          {
            jsonrpc: "2.0",
            id: null,
            error: {
              code: -32001,
              message: `${auth.error}. Connect via MCP Browser OAuth 2.1 (${baseUrl}/.well-known/oauth-protected-resource) or create an API key at ${baseUrl}/app.`,
            },
          },
          401,
          {
            "WWW-Authenticate": buildWwwAuthenticateHeader(baseUrl, "mcp:tools"),
          }
        );
      }

      const parsed = await readJsonBody(request);
      if (!parsed.ok) {
        return jsonResponse(
          {
            jsonrpc: "2.0",
            id: null,
            error: { code: -32700, message: parsed.error || "Parse error: invalid JSON" },
          },
          parsed.status || 400
        );
      }

      auth.clientMeta = {
        userAgent: request.headers.get("user-agent") || "",
      };

      const mcpStartMs = Date.now();
      const mcpRes = await handleMcpPayload(parsed.data, auth, services);
      const mcpLatencyMs = Date.now() - mcpStartMs;

      // Privacy-safe funnel telemetry for tools/call (metadata only, zero content, 90-day retention)
      if (parsed.data?.method === "tools/call" && env?.DB && auth?.user?.id) {
        const toolName = String(parsed.data?.params?.name || "unknown").slice(0, 64);
        const isErr = Boolean(mcpRes?.payload?.error) || Boolean(mcpRes?.payload?.result?.isError);
        let outcome = isErr ? "error" : "ok";
        const tel = mcpRes?.telemetry || null;
        let warmingCauseLog = tel?.warming_cause || null;
        let warmingSandboxLog = tel?.sandbox_id || null;
        let snapshotLog = tel?.snapshot || null;
        let tierLog = tel?.tier || null;
        if (!isErr) {
          const textPayload = mcpRes?.payload?.result?.content?.[0]?.text;
          if (typeof textPayload === "string" && textPayload.startsWith("{")) {
            try {
              const parsedOut = JSON.parse(textPayload);
              if (parsedOut?.tier && !tierLog) tierLog = String(parsedOut.tier).slice(0, 32);
              if (parsedOut?.warming) {
                outcome = "warming";
                if (!warmingCauseLog) warmingCauseLog = parsedOut.warming_cause || null;
                if (!warmingSandboxLog) warmingSandboxLog = parsedOut.sandbox_id || null;
              } else if (parsedOut?.payment_required || parsedOut?.insufficient_credits) outcome = "payment_required";
            } catch {
              // ignore
            }
          }
        }
        const clientName = String(auth?.oauth?.client_name || auth?.authType || "unknown").slice(0, 80);
        const ua = String(auth.clientMeta.userAgent || "").slice(0, 160);
        if (outcome === "warming") {
          console.warn(
            `[mcp:warming] user=${auth.user.id} client=${clientName} tool=${toolName} tier=${tierLog || "standard"} latency_ms=${mcpLatencyMs} cause=${warmingCauseLog || "unknown"} sandbox=${warmingSandboxLog || "none"} snapshot=${snapshotLog || "none"}`
          );
        }
        if (outcome === "error") {
          const rawErr =
            mcpRes?.payload?.error?.message ||
            mcpRes?.payload?.result?.content?.[0]?.text ||
            "unknown_error";
          console.error(
            `[mcp:error] user=${auth.user.id} client=${clientName} tool=${toolName} latency_ms=${mcpLatencyMs} detail=${String(rawErr).slice(0, 180)}`
          );
        }
        const logId = generateId("mcpc");
        const causeVal = warmingCauseLog ? String(warmingCauseLog).slice(0, 96) : null;
        const sbxVal = warmingSandboxLog ? String(warmingSandboxLog).slice(0, 96) : null;
        const snapVal = snapshotLog ? String(snapshotLog).slice(0, 96) : null;
        const tierVal = tierLog ? String(tierLog).slice(0, 32) : null;
        const logPromise = env.DB.prepare(
          `INSERT INTO mcp_calls (id, user_id, client_name, user_agent, tool_name, outcome, latency_ms, warming_cause, sandbox_id, snapshot, tier)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`
        )
          .bind(logId, auth.user.id, clientName, ua, toolName, outcome, mcpLatencyMs, causeVal, sbxVal, snapVal, tierVal)
          .run()
          .catch(() =>
            env.DB.prepare(
              `INSERT INTO mcp_calls (id, user_id, client_name, user_agent, tool_name, outcome, latency_ms)
               VALUES (?, ?, ?, ?, ?, ?, ?)`
            )
              .bind(logId, auth.user.id, clientName, ua, toolName, outcome, mcpLatencyMs)
              .run()
              .catch(() => {})
          );
        if (ctx && typeof ctx.waitUntil === "function") {
          ctx.waitUntil(logPromise);
        }
      }

      const mcpHeaders = {
        "MCP-Protocol-Version": mcpRes.protocolVersion || LATEST_MCP_VERSION,
      };
      if (mcpRes.payload === null) {
        return new Response(null, { status: mcpRes.status, headers: { ...CORS_HEADERS, ...mcpHeaders } });
      }
      return jsonResponse(mcpRes.payload, mcpRes.status, mcpHeaders);
    }

    // ------------------------------------------------------------------------
    // 9. STATIC PAGE ROUTES (/blog, /app, /privacy, /terms, /robots.txt, /sitemap.xml)
    // ------------------------------------------------------------------------
    if (pathname === "/robots.txt" && isGetOrHead) {
      if (isStaging) {
        return new Response(method === "HEAD" ? null : "User-agent: *\nDisallow: /\n", {
          status: 200,
          headers: {
            "Content-Type": "text/plain; charset=utf-8",
            "Cache-Control": "no-store",
            "X-Robots-Tag": "noindex, nofollow",
          },
        });
      }
      const base = getPricingConfig(env).publicBaseUrl;
      const crawlers = [
        "Googlebot",
        "Bingbot",
        "OAI-SearchBot",
        "ChatGPT-User",
        "GPTBot",
        "Claude-SearchBot",
        "Claude-User",
        "ClaudeBot",
        "PerplexityBot",
        "Google-Extended",
        "Applebot",
        "*",
      ];
      const rules = crawlers
        .map(
          (ua) =>
            `User-agent: ${ua}\nAllow: /\nDisallow: /api/\nDisallow: /internal/\nDisallow: /oauth/\nContent-Signal: search=yes, ai-input=yes, ai-train=yes`
        )
        .join("\n\n");
      return new Response(method === "HEAD" ? null : `${rules}\n\nSitemap: ${base}/sitemap.xml\n`, {
        status: 200,
        headers: { "Content-Type": "text/plain; charset=utf-8", "Cache-Control": "public, max-age=3600" },
      });
    }

    if (pathname === "/sitemap.xml" && isGetOrHead) {
      if (isStaging) {
        return new Response(method === "HEAD" ? null : "Staging sitemap disabled\n", {
          status: 404,
          headers: {
            "Content-Type": "text/plain; charset=utf-8",
            "Cache-Control": "no-store",
            "X-Robots-Tag": "noindex, nofollow",
          },
        });
      }
      const base = getPricingConfig(env).publicBaseUrl;
      const defaultLastmod = "2026-12-22";
      const updatedToday = "2026-12-26";
      const localizedLanders = [
        { lang: "en", path: "/", lastmod: "2026-12-30" },
        { lang: "fr", path: "/fr", lastmod: updatedToday },
        { lang: "de", path: "/de", lastmod: updatedToday },
        { lang: "ja", path: "/ja", lastmod: updatedToday },
        { lang: "es", path: "/es", lastmod: updatedToday },
      ];
      const hreflangXml =
        localizedLanders
          .map((l) => `    <xhtml:link rel="alternate" hreflang="${l.lang}" href="${base}${l.path}" />`)
          .join("\n") +
        `\n    <xhtml:link rel="alternate" hreflang="x-default" href="${base}/" />`;

      const localizedUrlNodes = localizedLanders.map(
        (l) =>
          `  <url>\n` +
          `    <loc>${base}${l.path}</loc>\n` +
          `    <lastmod>${l.lastmod}</lastmod>\n` +
          `${hreflangXml}\n` +
          `  </url>`
      );

      const staticEntries = [
        { path: "/benchmarks", lastmod: "2026-12-28" },
        { path: "/demo", lastmod: updatedToday },
        { path: "/vs", lastmod: updatedToday },
        { path: "/tools", lastmod: updatedToday },
        { path: "/tools/slop-checker", lastmod: updatedToday },
        { path: "/tools/prompt-vs-finetune-calculator", lastmod: updatedToday },
        { path: "/tools/voice-md-generator", lastmod: "2026-12-29" },
        { path: "/author/jordan-gibbs", lastmod: updatedToday },
        ...BOFU_PAGES.filter((p) => !p.noindex).map((p) => ({
          path: p.path,
          lastmod: p.lastmod || defaultLastmod,
        })),
        { path: "/blog", lastmod: "2026-12-30" },
        ...BLOG_POSTS.map((p) => ({
          path: `/blog/${p.slug}`,
          lastmod: p.updated_date || p.published_date || defaultLastmod,
        })),
        { path: "/docs", lastmod: updatedToday },
        { path: "/support", lastmod: defaultLastmod },
        { path: "/privacy", lastmod: defaultLastmod },
        { path: "/terms", lastmod: updatedToday },
      ];
      const xml =
        '<?xml version="1.0" encoding="UTF-8"?>\n' +
        '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9"\n' +
        '        xmlns:xhtml="http://www.w3.org/1999/xhtml">\n' +
        localizedUrlNodes.join("\n") +
        "\n" +
        staticEntries
          .map((e) => `  <url><loc>${base}${e.path}</loc><lastmod>${e.lastmod}</lastmod></url>`)
          .join("\n") +
        "\n</urlset>\n";
      return new Response(method === "HEAD" ? null : xml, {
        status: 200,
        headers: { "Content-Type": "application/xml; charset=utf-8", "Cache-Control": "public, max-age=3600" },
      });
    }

    if (pathname === "/blog/rss.xml" && isGetOrHead) {
      if (env.ASSETS && typeof env.ASSETS.fetch === "function") {
        const rssUrl = new URL("/blog/rss.xml", url.origin);
        const rssRes = await env.ASSETS.fetch(new Request(rssUrl.toString(), request));
        const headers = new Headers(rssRes.headers);
        headers.set("Content-Type", "application/rss+xml; charset=utf-8");
        headers.set("Cache-Control", "public, max-age=3600");
        for (const [k, v] of Object.entries(CORS_HEADERS)) headers.set(k, v);
        return new Response(rssRes.body, {
          status: rssRes.status,
          statusText: rssRes.statusText,
          headers,
        });
      }
      return new Response("Not Found", { status: 404 });
    }

    if ((pathname === "/blog" || pathname === "/blog/index.md") && isGetOrHead) {
      const base = getPricingConfig(env).publicBaseUrl;
      const wantMd = pathname === "/blog/index.md" || prefersMarkdown(request);
      if (env.ASSETS && typeof env.ASSETS.fetch === "function") {
        const targetPath = wantMd ? "/blog/index.md" : "/blog/index.html";
        const assetUrl = new URL(targetPath, url.origin);
        const assetRes = await env.ASSETS.fetch(new Request(assetUrl.toString(), request));
        const headers = new Headers(assetRes.headers);
        headers.set("Vary", "Accept");
        if (wantMd) {
          headers.set("Content-Type", "text/markdown; charset=utf-8");
          headers.set(
            "Link",
            `<${base}/blog>; rel="canonical", <${base}/blog/rss.xml>; rel="alternate"; type="application/rss+xml"`
          );
          for (const [k, v] of Object.entries(CORS_HEADERS)) headers.set(k, v);
        } else {
          headers.set(
            "Link",
            `<${base}/blog/index.md>; rel="alternate"; type="text/markdown", <${base}/blog/rss.xml>; rel="alternate"; type="application/rss+xml"`
          );
        }
        return new Response(assetRes.body, {
          status: assetRes.status,
          statusText: assetRes.statusText,
          headers,
        });
      }
      return new Response("Not Found", { status: 404 });
    }

    const blogSlugMatch = pathname.match(/^\/blog\/([a-z0-9-]+?)(\.md)?$/);
    if (blogSlugMatch && isGetOrHead) {
      const base = getPricingConfig(env).publicBaseUrl;
      const slug = blogSlugMatch[1];
      const explicitMd = Boolean(blogSlugMatch[2]);
      if (!BLOG_POST_SLUGS.has(slug)) {
        return new Response("Not Found", { status: 404 });
      }
      const wantMd = explicitMd || prefersMarkdown(request);
      if (env.ASSETS && typeof env.ASSETS.fetch === "function") {
        const targetPath = wantMd ? `/blog/${slug}.md` : `/blog/${slug}.html`;
        const assetUrl = new URL(targetPath, url.origin);
        const assetRes = await env.ASSETS.fetch(new Request(assetUrl.toString(), request));
        const headers = new Headers(assetRes.headers);
        headers.set("Vary", "Accept");
        if (wantMd) {
          headers.set("Content-Type", "text/markdown; charset=utf-8");
          headers.set("Link", `<${base}/blog/${slug}>; rel="canonical"`);
          for (const [k, v] of Object.entries(CORS_HEADERS)) headers.set(k, v);
        } else {
          headers.set("Link", `<${base}/blog/${slug}.md>; rel="alternate"; type="text/markdown"`);
        }
        return new Response(assetRes.body, {
          status: assetRes.status,
          statusText: assetRes.statusText,
          headers,
        });
      }
      return new Response("Not Found", { status: 404 });
    }

    if (pathname === "/" && isGetOrHead) {
      const base = getPricingConfig(env).publicBaseUrl;
      if (prefersMarkdown(request)) {
        return new Response(method === "HEAD" ? null : buildLlmsTxt(base), {
          status: 200,
          headers: {
            "Content-Type": "text/markdown; charset=utf-8",
            Link: `<${base}/>; rel="canonical"`,
            Vary: "Accept",
            ...CORS_HEADERS,
          },
        });
      }
      const htmlRes = await env.ASSETS.fetch(new Request(new URL("/index.html", url.origin).toString(), request));
      const nextHeaders = new Headers(htmlRes.headers);
      nextHeaders.set(
        "Link",
        `<${base}/llms.txt>; rel="alternate"; type="text/markdown", <${base}/llms-full.txt>; rel="alternate"; type="text/markdown", <${base}/SKILL.md>; rel="describedby"; type="text/markdown", <${base}/auth.md>; rel="describedby"; type="text/markdown", <${base}/.well-known/api-catalog>; rel="api-catalog", <${base}/.well-known/agent-skills/index.json>; rel="describedby"; type="application/json", <${base}/.well-known/mcp/server-card.json>; rel="describedby"; type="application/json", <${base}/.well-known/agent-card.json>; rel="describedby"; type="application/json"`
      );
      nextHeaders.set("Vary", "Accept");
      return new Response(htmlRes.body, { status: htmlRes.status, statusText: htmlRes.statusText, headers: nextHeaders });
    }

    const localeMatch = pathname.match(/^\/(fr|de|ja|es)$/);
    if (localeMatch && isGetOrHead) {
      const base = getPricingConfig(env).publicBaseUrl;
      const lang = localeMatch[1];
      const targetUrl = new URL(`/${lang}/index.html`, url.origin);
      const assetRes = await env.ASSETS.fetch(new Request(targetUrl.toString(), request));
      if (assetRes.status === 200) {
        const headers = new Headers(assetRes.headers);
        headers.set("Content-Language", lang);
        headers.set("Vary", "Accept");
        headers.set(
          "Link",
          `<${base}/llms.txt>; rel="alternate"; type="text/markdown", <${base}/SKILL.md>; rel="describedby"; type="text/markdown", <${base}/.well-known/mcp/server-card.json>; rel="describedby"; type="application/json"`
        );
        return new Response(assetRes.body, {
          status: assetRes.status,
          statusText: assetRes.statusText,
          headers,
        });
      }
      return assetRes;
    }

    const localeAppMatch = pathname.match(/^\/(fr|de|ja|es)\/app$/);
    if (localeAppMatch && isGetOrHead) {
      const lang = localeAppMatch[1];
      const appUrl = new URL("/app.html", url.origin);
      const assetRes = await env.ASSETS.fetch(new Request(appUrl.toString(), request));
      if (assetRes.status === 200) {
        const headers = new Headers(assetRes.headers);
        headers.set("Content-Language", lang);
        return new Response(assetRes.body, {
          status: assetRes.status,
          statusText: assetRes.statusText,
          headers,
        });
      }
      return assetRes;
    }

    if (pathname === "/app") {
      const appUrl = new URL("/app.html", url.origin);
      return env.ASSETS.fetch(new Request(appUrl.toString(), request));
    }

    if ((pathname === "/docs" || pathname === "/docs.md") && isGetOrHead) {
      const base = getPricingConfig(env).publicBaseUrl;
      const wantMd = pathname === "/docs.md" || prefersMarkdown(request);
      if (wantMd) {
        if (env.ASSETS && typeof env.ASSETS.fetch === "function") {
          const mdRes = await env.ASSETS.fetch(new Request(new URL("/docs.md", url.origin).toString(), request));
          if (mdRes.status === 200) {
            const headers = new Headers(mdRes.headers);
            headers.set("Content-Type", "text/markdown; charset=utf-8");
            headers.set("Vary", "Accept");
            headers.set("Link", `<${base}/docs>; rel="canonical"`);
            for (const [k, v] of Object.entries(CORS_HEADERS)) headers.set(k, v);
            return new Response(mdRes.body, { status: 200, headers });
          }
        }
        return new Response(method === "HEAD" ? null : buildLlmsTxt(base), {
          status: 200,
          headers: {
            "Content-Type": "text/markdown; charset=utf-8",
            Vary: "Accept",
            Link: `<${base}/docs>; rel="canonical"`,
            ...CORS_HEADERS,
          },
        });
      }
      const pageUrl = new URL("/docs.html", url.origin);
      const htmlRes = await env.ASSETS.fetch(new Request(pageUrl.toString(), request));
      const headers = new Headers(htmlRes.headers);
      headers.set("Vary", "Accept");
      headers.set("Link", `<${base}/docs.md>; rel="alternate"; type="text/markdown"`);
      return new Response(htmlRes.body, { status: htmlRes.status, statusText: htmlRes.statusText, headers });
    }

    if ((pathname === "/benchmarks" || pathname === "/benchmarks/index.md" || pathname === "/benchmarks.md") && isGetOrHead) {
      const base = getPricingConfig(env).publicBaseUrl;
      const wantMd = pathname === "/benchmarks/index.md" || pathname === "/benchmarks.md" || prefersMarkdown(request);
      const targetPath = wantMd ? "/benchmarks/index.md" : "/benchmarks/index.html";
      const assetRes = await env.ASSETS.fetch(new Request(new URL(targetPath, url.origin).toString(), request));
      const headers = new Headers(assetRes.headers);
      headers.set("Vary", "Accept");
      if (wantMd) {
        headers.set("Content-Type", "text/markdown; charset=utf-8");
        headers.set(
          "Link",
          `<${base}/benchmarks>; rel="canonical", <${base}/benchmarks/data.json>; rel="alternate"; type="application/json"`
        );
        for (const [k, v] of Object.entries(CORS_HEADERS)) headers.set(k, v);
      } else {
        headers.set(
          "Link",
          `<${base}/benchmarks/index.md>; rel="alternate"; type="text/markdown", <${base}/benchmarks/data.json>; rel="alternate"; type="application/json"`
        );
      }
      return new Response(assetRes.body, { status: assetRes.status, statusText: assetRes.statusText, headers });
    }

    if (pathname === "/benchmarks/data.json" && isGetOrHead) {
      const assetRes = await env.ASSETS.fetch(new Request(new URL("/benchmarks/data.json", url.origin).toString(), request));
      const headers = new Headers(assetRes.headers);
      headers.set("Content-Type", "application/json; charset=utf-8");
      for (const [k, v] of Object.entries(CORS_HEADERS)) headers.set(k, v);
      return new Response(assetRes.body, { status: assetRes.status, statusText: assetRes.statusText, headers });
    }

    if (pathname === "/n8n-ai-humanizer/prosode-n8n-workflow.json" && isGetOrHead) {
      const assetRes = await env.ASSETS.fetch(
        new Request(new URL("/n8n-ai-humanizer/prosode-n8n-workflow.json", url.origin).toString(), request)
      );
      const headers = new Headers(assetRes.headers);
      headers.set("Content-Type", "application/json; charset=utf-8");
      for (const [k, v] of Object.entries(CORS_HEADERS)) headers.set(k, v);
      return new Response(assetRes.body, { status: assetRes.status, statusText: assetRes.statusText, headers });
    }

    if (
      (pathname === "/vs" ||
        pathname === "/tools" ||
        pathname === "/tools/slop-checker" ||
        pathname === "/tools/prompt-vs-finetune-calculator" ||
        pathname === "/tools/voice-md-generator" ||
        pathname === "/demo" ||
        pathname === "/author/jordan-gibbs") &&
      isGetOrHead
    ) {
      const pageUrl = new URL(`${pathname}/index.html`, url.origin);
      return env.ASSETS.fetch(new Request(pageUrl.toString(), request));
    }

    if (isGetOrHead && env.ASSETS && typeof env.ASSETS.fetch === "function") {
      const base = getPricingConfig(env).publicBaseUrl;
      const explicitMd = pathname.endsWith(".md");
      const trimmedPath = (explicitMd ? pathname.slice(0, -3) : pathname).replace(/\/+$/, "");
      if (BOFU_PAGE_PATHS.has(trimmedPath)) {
        const wantMd = explicitMd || prefersMarkdown(request);
        const targetPath = wantMd ? `${trimmedPath}/index.md` : `${trimmedPath}/index.html`;
        const assetRes = await env.ASSETS.fetch(new Request(new URL(targetPath, url.origin).toString(), request));
        const headers = new Headers(assetRes.headers);
        headers.set("Vary", "Accept");
        if (NOINDEX_BOFU_PATHS.has(trimmedPath)) {
          headers.set("X-Robots-Tag", "noindex, follow");
        }
        if (wantMd) {
          headers.set("Content-Type", "text/markdown; charset=utf-8");
          headers.set("Link", `<${base}${trimmedPath}>; rel="canonical"`);
          for (const [k, v] of Object.entries(CORS_HEADERS)) headers.set(k, v);
        } else {
          headers.set("Link", `<${base}${trimmedPath}.md>; rel="alternate"; type="text/markdown"`);
        }
        return new Response(assetRes.body, {
          status: assetRes.status,
          statusText: assetRes.statusText,
          headers,
        });
      }
    }

    if (pathname === "/support" && isGetOrHead) {
      const pageUrl = new URL("/support.html", url.origin);
      return env.ASSETS.fetch(new Request(pageUrl.toString(), request));
    }

    if (pathname === "/privacy" && isGetOrHead) {
      const pageUrl = new URL("/privacy.html", url.origin);
      return env.ASSETS.fetch(new Request(pageUrl.toString(), request));
    }

    if (pathname === "/terms" && isGetOrHead) {
      const pageUrl = new URL("/terms.html", url.origin);
      return env.ASSETS.fetch(new Request(pageUrl.toString(), request));
    }

    // Return clean 404 JSON for unknown /api/*, /v1/*, /oauth/*, or /internal/* paths
    if (
      pathname.startsWith("/api/") ||
      pathname.startsWith("/v1/") ||
      pathname.startsWith("/oauth/") ||
      pathname.startsWith("/internal/")
    ) {
      return jsonResponse({ ok: false, error: `Route not found: ${method} ${pathname}` }, 404);
    }

    return env.ASSETS.fetch(request);
}
