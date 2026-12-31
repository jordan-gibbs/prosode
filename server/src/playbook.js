/**
 * Prosode V2 Canonical Cloud Voice Playbook Engine ("Living Agent Writing Skill")
 *
 * Every voice stores BOTH:
 *  1. Fine-tuned pre-RLHF LoRA weights (sentence rhythm, lexical cadence, zero AI tells)
 *  2. Structured Cloud Voice Playbook (how this author breaks down, orders, and frames
 *     a piece, plus living custom rules & onboarding interview context)
 *
 * Pure ES module compatible with Cloudflare Workers and Node.js.
 */

export const PLAYBOOK_VERSION = "v2";

export const VALID_PLAYBOOK_CHANNELS = new Set([
  "x_post",
  "email_reply",
  "cold_email",
  "article",
  "announcement",
  "general",
]);

export const VALID_RECOMMENDED_MODES = new Set(["auto", "notes", "translate"]);
export const VALID_RECOMMENDED_PERSONS = new Map([
  ["auto", "auto"],
  ["i", "I"],
  ["we", "we"],
  ["none", "none"],
]);

export const MAX_PURPOSE_CHARS = 400;
export const MAX_ANATOMY_BEATS = 8;
export const MAX_BULLET_PREP_RULES = 12;
export const MAX_SIGNATURE_MOVES = 10;
export const MAX_TABOOS = 12;
export const MAX_EXEMPLARS = 3;
export const MAX_EXEMPLAR_EXCERPT_CHARS = 280;
export const MAX_INTERVIEW_CONTEXT_CHARS = 2000;
export const MAX_CUSTOM_RULES = 25;
export const MAX_CUSTOM_RULE_CHARS = 300;
export const MAX_PLAYBOOK_MARKDOWN_CHARS = 12000;

function clipText(val, maxLen) {
  const s = String(val ?? "")
    .replace(/\r\n/g, "\n")
    .trim();
  if (!s) return "";
  return s.length > maxLen ? `${s.slice(0, Math.max(1, maxLen - 1)).trimEnd()}…` : s;
}

function cleanOneLine(val, maxLen) {
  const s = String(val ?? "")
    .replace(/\s+/g, " ")
    .trim();
  if (!s) return "";
  return s.length > maxLen ? `${s.slice(0, Math.max(1, maxLen - 1)).trimEnd()}…` : s;
}

function dedupeStringList(items, { maxItems = 12, maxChars = 240 } = {}) {
  if (!Array.isArray(items)) return [];
  const out = [];
  const seen = new Set();
  for (const item of items) {
    if (typeof item !== "string" && typeof item !== "number") continue;
    const cleaned = cleanOneLine(item, maxChars);
    if (!cleaned) continue;
    const key = cleaned.toLowerCase();
    if (seen.has(key)) continue;
    seen.add(key);
    out.push(cleaned);
    if (out.length >= maxItems) break;
  }
  return out;
}

export function normalizeInterviewContext(raw) {
  if (raw === undefined || raw === null) return null;
  if (typeof raw === "string") {
    const trimmed = raw.replace(/\r\n/g, "\n").trim();
    if (!trimmed) return null;
    return trimmed.slice(0, MAX_INTERVIEW_CONTEXT_CHARS);
  }
  if (typeof raw === "object" && !Array.isArray(raw)) {
    const cleanObj = {};
    let keys = 0;
    for (const [k, v] of Object.entries(raw)) {
      if (keys >= 24) break;
      const key = cleanOneLine(k, 64);
      if (!key || v === undefined || v === null) continue;
      if (typeof v === "string") {
        const sv = v.replace(/\r\n/g, "\n").trim().slice(0, 400);
        if (sv) {
          cleanObj[key] = sv;
          keys += 1;
        }
      } else if (typeof v === "boolean" || (typeof v === "number" && Number.isFinite(v))) {
        cleanObj[key] = v;
        keys += 1;
      } else if (Array.isArray(v)) {
        const arr = dedupeStringList(v, { maxItems: 10, maxChars: 160 });
        if (arr.length > 0) {
          cleanObj[key] = arr;
          keys += 1;
        }
      }
    }
    if (keys === 0) return null;
    const serialized = JSON.stringify(cleanObj);
    if (serialized.length <= MAX_INTERVIEW_CONTEXT_CHARS) {
      return cleanObj;
    }
    // Trim down to a concise text representation if serialized object exceeds cap
    return formatInterviewContextText(cleanObj).slice(0, MAX_INTERVIEW_CONTEXT_CHARS);
  }
  return null;
}

export function formatInterviewContextText(interviewContext) {
  if (!interviewContext) return "";
  if (typeof interviewContext === "string") {
    return interviewContext.trim().slice(0, MAX_INTERVIEW_CONTEXT_CHARS);
  }
  if (typeof interviewContext === "object" && !Array.isArray(interviewContext)) {
    const parts = [];
    for (const [k, v] of Object.entries(interviewContext)) {
      if (v === undefined || v === null) continue;
      const valStr = Array.isArray(v) ? v.join(", ") : String(v);
      if (valStr.trim()) {
        parts.push(`${k.replace(/_/g, " ")}: ${valStr.trim()}`);
      }
    }
    return parts.join("; ").slice(0, MAX_INTERVIEW_CONTEXT_CHARS);
  }
  return "";
}

export function inferPlaybookChannel(voice = {}, explicitChannel = null) {
  const rawExplicit = String(explicitChannel || "").trim().toLowerCase();
  if (VALID_PLAYBOOK_CHANNELS.has(rawExplicit)) return rawExplicit;

  const ctx = String(voice?.context_type || "").trim().toLowerCase();
  const rawHay = [voice?.slug, voice?.display_name, voice?.voice_description]
    .filter(Boolean)
    .join(" ")
    .toLowerCase();
  // Include underscore/hyphen-split tokens so slugs like 'jordan_reddit' or 'founder_x_replies' match \b word boundaries cleanly.
  const hay = `${rawHay} ${rawHay.replace(/[_-]+/g, " ")}`;

  if (ctx === "email_reply" || /\b(email_?reply|inbound|support_?repl|inbox_?repl|reply_?email)\b/.test(hay)) {
    return "email_reply";
  }
  if (ctx === "cold_email" || /\b(cold_?email|outbound|outreach|sales_?email|prospect)\b/.test(hay)) {
    return "cold_email";
  }
  // Match explicit non-email platforms BEFORE generic 'reply'/'replies' (e.g. 'Reddit replies')!
  if (/\b(reddit|subreddit|r\/[a-z0-9_]+|hacker\s*news|forum|discussion|community|comment)\b/.test(hay)) {
    return "general";
  }
  if (ctx === "x_post" || /\b(x_post|x\s+(?:posts?|replies|threads?)|twitter|tweet|indie_x|social|thread|linkedin_post|linkedin(?!\s*(?:dm|message|inbox|outreach)))\b/.test(hay)) {
    return "x_post";
  }
  if (ctx === "announcement" || /\b(announcement|changelog|release|launch|ship_?note)\b/.test(hay)) {
    return "announcement";
  }
  if (ctx === "article" || /\b(article|essay|blog|substack|newsletter|docs?|reference|guide|memo)\b/.test(hay)) {
    return "article";
  }
  if (/\b(email|gmail|outlook|inbox|mail|reply|replies)\b/.test(hay)) {
    return "email_reply";
  }
  return "general";
}

function normalizeAnatomy(rawAnatomy, fallbackAnatomy = []) {
  const src = Array.isArray(rawAnatomy) ? rawAnatomy : [];
  const out = [];
  for (const item of src) {
    if (out.length >= MAX_ANATOMY_BEATS) break;
    if (typeof item === "string") {
      const beat = cleanOneLine(item, 80);
      if (beat) out.push({ beat, goal: "", typical_length: "" });
      continue;
    }
    if (!item || typeof item !== "object") continue;
    const beat = cleanOneLine(item.beat ?? item.name ?? item.stage ?? "", 80);
    const goal = cleanOneLine(item.goal ?? item.purpose ?? item.description ?? "", 220);
    const typicalLength = cleanOneLine(item.typical_length ?? item.length ?? item.size ?? "", 80);
    if (!beat && !goal) continue;
    out.push({
      beat: beat || `Beat ${out.length + 1}`,
      goal,
      typical_length: typicalLength,
    });
  }
  return out.length > 0 ? out : fallbackAnatomy;
}

function normalizeExemplars(rawExemplars, fallbackExemplars = []) {
  const src = Array.isArray(rawExemplars) ? rawExemplars : [];
  const out = [];
  for (const item of src) {
    if (out.length >= MAX_EXEMPLARS) break;
    if (!item || typeof item !== "object") continue;
    const label = cleanOneLine(item.label ?? item.title ?? `Example ${out.length + 1}`, 80);
    const beatBreakdown = cleanOneLine(item.beat_breakdown ?? item.beats ?? item.structure ?? "", 240);
    const excerpt = clipText(item.excerpt ?? item.text ?? "", MAX_EXEMPLAR_EXCERPT_CHARS);
    if (!excerpt && !beatBreakdown) continue;
    out.push({
      label: label || `Example ${out.length + 1}`,
      beat_breakdown: beatBreakdown,
      excerpt,
    });
  }
  return out.length > 0 ? out : fallbackExemplars;
}

function clampInt(val, min, max, fallback = null) {
  if (val === undefined || val === null || String(val).trim() === "") return fallback;
  const n = Math.round(Number(val));
  if (!Number.isFinite(n)) return fallback;
  return Math.max(min, Math.min(max, n));
}

function clampFloat(val, min, max, fallback) {
  if (val === undefined || val === null || String(val).trim() === "") return fallback;
  const n = Number(val);
  if (!Number.isFinite(n)) return fallback;
  return Number(Math.max(min, Math.min(max, n)).toFixed(2));
}

function normalizePerson(raw, fallback = "auto") {
  const key = String(raw || "").trim().toLowerCase();
  if (VALID_RECOMMENDED_PERSONS.has(key)) return VALID_RECOMMENDED_PERSONS.get(key);
  return fallback;
}

function normalizeWordRange(rawRange, rawRecommendedParams, fallbackRange) {
  const rSrc = rawRange && typeof rawRange === "object" && !Array.isArray(rawRange) ? rawRange : {};
  const pSrc =
    rawRecommendedParams && typeof rawRecommendedParams === "object" && !Array.isArray(rawRecommendedParams)
      ? rawRecommendedParams
      : {};
  const fb = fallbackRange || { min: 30, max: 140 };
  const minW = clampInt(rSrc.min ?? pSrc.target_words_min, 5, 2000, fb.min ?? null);
  let maxW = clampInt(rSrc.max ?? pSrc.target_words_max, 5, 2500, fb.max ?? null);
  if (minW !== null && maxW !== null && maxW < minW) {
    maxW = minW;
  }
  return { min: minW, max: maxW };
}

function normalizeRecommendedParams(raw, fallbackParams) {
  const src = raw && typeof raw === "object" && !Array.isArray(raw) ? raw : {};
  const base = fallbackParams || {
    mode: "notes",
    format: "auto",
    person: "auto",
    return_candidates: 2,
  };

  const rawMode = String(src.mode ?? base.mode ?? "notes").trim().toLowerCase();
  const mode = VALID_RECOMMENDED_MODES.has(rawMode) ? rawMode : base.mode || "notes";
  const format = cleanOneLine(src.format ?? base.format ?? "auto", 40).toLowerCase() || "auto";
  const person = normalizePerson(src.person ?? base.person, base.person || "auto");
  const rawAud = cleanOneLine(src.audience ?? base.audience ?? "", 120);
  const audience = rawAud ? (["auto", "public", "direct", "team"].includes(rawAud.toLowerCase()) ? rawAud.toLowerCase() : rawAud) : null;
  const rawTense = String(src.tense ?? base.tense ?? "").trim().toLowerCase();
  const tense = ["auto", "past", "present", "future"].includes(rawTense) ? rawTense : null;
  const rawRegister = String(src.register ?? base.register ?? "").trim().toLowerCase();
  const register = ["auto", "casual", "plain", "technical", "formal"].includes(rawRegister) ? rawRegister : null;
  const returnCandidates = clampInt(src.return_candidates, 1, 4, base.return_candidates ?? 2);

  // Strictly emit ONLY valid draft_in_voice MCP inputSchema keys (never `temperature` or `target_words_min/max`
  // which fail additionalProperties: false when agents unpack recommended_params into draft_in_voice).
  return {
    mode,
    format,
    person,
    ...(audience ? { audience } : {}),
    ...(tense ? { tense } : {}),
    ...(register ? { register } : {}),
    return_candidates: returnCandidates,
  };
}

const CHANNEL_TEMPLATES = {
  x_post: {
    purpose: "Short, sharp social posts and replies written for fast-scrolling readers.",
    anatomy: [
      { beat: "Hook", goal: "Open with a concrete claim, observation, or sharp contrast.", typical_length: "1 line" },
      { beat: "Mechanism", goal: "Back the claim with one specific fact, number, or real example.", typical_length: "1-2 sentences" },
      { beat: "Verdict", goal: "Land the takeaway or question cleanly without a pitchy closer.", typical_length: "1 line" },
    ],
    bullet_prep_rules: [
      "Order notes from sharpest claim first to concrete proof second; drop background throat-clearing.",
      "Keep notes to 2-4 telegraphic factual fragments so the LoRA owns the punchy rhythm.",
      "Include exact numbers, tool names, or @handles verbatim; omit hashtags unless the user asked for them.",
    ],
    signature_moves: [
      "Leads directly with the point instead of warm-up framing.",
      "Uses concrete numbers and named artifacts over abstract claims.",
    ],
    taboos: [
      "Never open with generic validation ('Great point!', 'Love this!').",
      "Avoid corporate wrap-up clichés, emoji spam, and stacked hashtags.",
    ],
    word_range: { min: 15, max: 65 },
    recommended_params: {
      mode: "notes",
      format: "x_post",
      person: "I",
      return_candidates: 2,
    },
  },
  email_reply: {
    purpose: "Direct email replies answering questions, confirming details, and moving threads forward.",
    anatomy: [
      { beat: "Greeting", goal: "Short direct greeting matching the recipient's first name.", typical_length: "2-3 words" },
      { beat: "Direct Answer", goal: "Answer the core question or state the status in the first sentence.", typical_length: "1-2 sentences" },
      { beat: "Next Step", goal: "Give one concrete next step, link, or time option and sign off cleanly.", typical_length: "1 sentence" },
    ],
    bullet_prep_rules: [
      "Put recipient name, direct answer, and any exact dates/links/numbers in the first 2-3 bullets.",
      "Pass the incoming email thread in `context` rather than repeating it inside `notes`.",
      "Omit filler pleasantries ('Hope you are doing well', 'Thanks so much for reaching out').",
    ],
    signature_moves: [
      "Answers the sender's main question immediately in line one.",
      "Closes cleanly with one clear next step instead of hedging.",
    ],
    taboos: [
      "Never pad replies with 'I hope this email finds you well' or 'Please do not hesitate to reach out'.",
      "Avoid repeating facts already obvious from the quoted thread.",
    ],
    word_range: { min: 25, max: 110 },
    recommended_params: {
      mode: "notes",
      format: "email",
      person: "I",
      return_candidates: 2,
    },
  },
  cold_email: {
    purpose: "Concise outbound emails that earn a reply through concrete relevance, not pitch fluff.",
    anatomy: [
      { beat: "Context Trigger", goal: "Reference one specific detail about the recipient or their work.", typical_length: "1 sentence" },
      { beat: "Concrete Value", goal: "State the single mechanism or proof point in plain terms.", typical_length: "1-2 sentences" },
      { beat: "Low-Friction Ask", goal: "End with one simple yes/no question or link.", typical_length: "1 sentence" },
    ],
    bullet_prep_rules: [
      "Keep notes strictly to 3-4 bullets: recipient trigger, concrete offer/proof, and single low-friction question.",
      "Pass prospect/account background in `context` and exact URLs/metrics in `notes`.",
      "Avoid stuffing a full feature list into one email; focus on one sharp angle.",
    ],
    signature_moves: [
      "Stays ultra-short and scannable on a phone screen.",
      "Uses specific observations over generic flattery.",
    ],
    taboos: [
      "Never use SaaS pitch filler ('streamline workflows', 'unlock synergies', 'game-changer').",
      "Avoid multi-paragraph biographies or pushy calendar-link closers on first touch.",
    ],
    word_range: { min: 25, max: 85 },
    recommended_params: {
      mode: "notes",
      format: "email",
      person: "I",
      return_candidates: 2,
    },
  },
  article: {
    purpose: "Long-form essays, newsletters, technical explainers, or editorial articles.",
    anatomy: [
      { beat: "Thesis / Lead", goal: "Frame the core tension, finding, or argument up front.", typical_length: "1 short paragraph" },
      { beat: "Evidence & Mechanism", goal: "Walk through concrete mechanics, data, or worked examples.", typical_length: "2-4 paragraphs" },
      { beat: "Tradeoff / Catch", goal: "Name the non-obvious constraint, failure mode, or nuance.", typical_length: "1-2 paragraphs" },
      { beat: "Takeaway", goal: "Close on the practical implication without a generic summary paragraph.", typical_length: "1 short paragraph" },
    ],
    bullet_prep_rules: [
      "Draft one section or tight argument block at a time (or ordered section bullets) rather than dumping an unstructured brain-dump.",
      "Include exact metrics, dates, code identifiers, and URLs in `notes` and unfamiliar terms in `glossary`.",
      "Skip summary clichés ('In conclusion', 'To wrap up'); end on the sharpest concrete point.",
    ],
    signature_moves: [
      "Builds arguments from specific mechanics and numbers rather than hand-wavy trends.",
      "Names tradeoffs explicitly instead of writing one-sided hype.",
    ],
    taboos: [
      "Never open with 'In today's fast-paced world' or close with 'In conclusion'.",
      "Avoid repetitive 'Not X, but Y' contrast clichés across consecutive paragraphs.",
    ],
    word_range: { min: 140, max: 450 },
    recommended_params: {
      mode: "notes",
      format: "prose",
      person: "auto",
      return_candidates: 2,
    },
  },
  announcement: {
    purpose: "Product launches, changelogs, and customer updates communicating what shipped and why it matters.",
    anatomy: [
      { beat: "What Shipped", goal: "Name the exact release, feature, or change in sentence one.", typical_length: "1-2 sentences" },
      { beat: "Before vs After", goal: "State the measurable improvement or problem solved with real numbers.", typical_length: "1-2 paragraphs" },
      { beat: "How to Try It", goal: "Provide exact availability, pricing/rollout details, and link.", typical_length: "1-2 sentences" },
    ],
    bullet_prep_rules: [
      "Lead `notes` with the concrete shipped artifact, version/date, and measured impact.",
      "Put exact product names, flags, endpoints, and URLs verbatim in `notes` (and `protected_spans` when critical).",
      "Cut self-congratulatory hype ('We are thrilled/excited to announce').",
    ],
    signature_moves: [
      "Leads with the concrete change and measurable delta.",
      "Gives readers an immediate path to use or inspect what shipped.",
    ],
    taboos: [
      "Never open with 'We are thrilled to announce' or vague marketing superlatives.",
      "Avoid hiding availability or concrete limits behind buzzwords.",
    ],
    word_range: { min: 60, max: 220 },
    recommended_params: {
      mode: "notes",
      format: "announcement",
      person: "we",
      return_candidates: 2,
    },
  },
  general: {
    purpose: "Everyday writing rendered in the author's natural sentence rhythm and tone.",
    anatomy: [
      { beat: "Point First", goal: "State the main update, claim, or answer up front.", typical_length: "1-2 sentences" },
      { beat: "Supporting Facts", goal: "Lay out the concrete details, numbers, and context in logical order.", typical_length: "1-2 paragraphs" },
      { beat: "Clean Close", goal: "End directly on the takeaway or next action.", typical_length: "1 sentence" },
    ],
    bullet_prep_rules: [
      "Order `notes` in the exact sequence the reader should encounter each fact.",
      "Keep bullets crisp and factual; let the voice LoRA supply transitions and sentence cadence.",
      "Preserve exact names, numbers, dates, and URLs verbatim.",
    ],
    signature_moves: [
      "Gets to the point directly with natural sentence variation.",
    ],
    taboos: [
      "Avoid generic AI transition filler ('Moreover', 'Furthermore', 'It is worth noting').",
      "Never invent facts, metrics, or links not supplied in `notes` or `context`.",
    ],
    word_range: { min: 40, max: 180 },
    recommended_params: {
      mode: "notes",
      format: "auto",
      person: "auto",
      return_candidates: 2,
    },
  },
};

function computeSampleStats(sampleExcerpts = []) {
  const texts = (Array.isArray(sampleExcerpts) ? sampleExcerpts : [])
    .map((s) => (typeof s === "string" ? s : s?.text || ""))
    .map((s) => s.replace(/\s+/g, " ").trim())
    .filter((s) => s.length >= 20);

  if (texts.length === 0) return { minW: null, maxW: null, exemplars: [] };

  const counts = texts.map((t) => t.split(/\s+/).filter(Boolean).length).sort((a, b) => a - b);
  const p25 = counts[Math.floor((counts.length - 1) * 0.25)];
  const p75 = counts[Math.floor((counts.length - 1) * 0.75)];
  const minW = Math.max(8, Math.round(p25 * 0.85));
  const maxW = Math.max(minW + 10, Math.round(p75 * 1.15));

  // Pick up to 3 representative samples (short/median/long spread)
  const picks = [];
  const indices =
    texts.length <= 3
      ? texts.map((_, i) => i)
      : [0, Math.floor(texts.length / 2), texts.length - 1];
  for (const idx of indices) {
    const t = texts[idx];
    const wc = t.split(/\s+/).filter(Boolean).length;
    picks.push({
      label: `Sample ${picks.length + 1} (~${wc}w)`,
      beat_breakdown: "Real corpus sample showing natural sentence length and framing.",
      excerpt: clipText(t, MAX_EXEMPLAR_EXCERPT_CHARS),
    });
  }

  return { minW, maxW, exemplars: picks };
}

/**
 * Deterministic fallback Playbook generator for legacy Gen-1 voices or newly queued
 * voices before GPU playbook distillation finishes.
 */
export function buildFallbackPlaybook(voice = {}, sampleExcerpts = []) {
  const channel = inferPlaybookChannel(voice);
  const tpl = CHANNEL_TEMPLATES[channel] || CHANNEL_TEMPLATES.general;
  const stats = computeSampleStats(sampleExcerpts);

  const fitPerson = normalizePerson(voice?.fit?.default_person, tpl.recommended_params.person);
  const desc = cleanOneLine(voice?.voice_description || "", 260);
  const label = cleanOneLine(voice?.display_name || voice?.slug || "this voice", 80);

  const purpose = desc
    ? clipText(`${desc} (${channel.replace(/_/g, " ")}).`, MAX_PURPOSE_CHARS)
    : clipText(`${tpl.purpose} Trained for ${label}.`, MAX_PURPOSE_CHARS);

  const bulletPrepRules = [...tpl.bullet_prep_rules];
  if (fitPerson === "none") {
    bulletPrepRules.push("Keep notes strictly impersonal third-person (no first-person 'I'/'we' framing; pass person='none').");
  } else if (fitPerson === "we") {
    bulletPrepRules.push("Frame actions from team/company 'we' perspective unless a bullet specifies otherwise.");
  } else if (fitPerson === "I") {
    bulletPrepRules.push("Frame observations in first-person 'I' perspective matching the author's direct voice.");
  }

  const wordRange = normalizeWordRange(
    {
      min: stats.minW ?? tpl.word_range?.min,
      max: stats.maxW ?? tpl.word_range?.max,
    },
    null,
    tpl.word_range
  );
  const recommendedParams = normalizeRecommendedParams(
    {
      ...tpl.recommended_params,
      person: fitPerson,
    },
    tpl.recommended_params
  );

  return normalizePlaybook(
    {
      version: PLAYBOOK_VERSION,
      channel,
      purpose,
      anatomy: tpl.anatomy,
      bullet_prep_rules: bulletPrepRules,
      signature_moves: tpl.signature_moves,
      taboos: tpl.taboos,
      exemplars: stats.exemplars,
      word_range: wordRange,
      recommended_params: recommendedParams,
      interview_context: null,
      custom_rules: [],
    },
    voice
  );
}

/**
 * Validate and normalize any playbook object into the canonical V2 schema.
 */
export function normalizePlaybook(raw, fallbackVoice = null) {
  const src = raw && typeof raw === "object" && !Array.isArray(raw) ? raw : {};
  const channel = inferPlaybookChannel(fallbackVoice || {}, src.channel);
  const tpl = CHANNEL_TEMPLATES[channel] || CHANNEL_TEMPLATES.general;

  const fallbackPurpose = fallbackVoice?.voice_description
    ? cleanOneLine(fallbackVoice.voice_description, MAX_PURPOSE_CHARS)
    : tpl.purpose;

  const purpose = clipText(src.purpose || fallbackPurpose, MAX_PURPOSE_CHARS) || tpl.purpose;
  const anatomy = normalizeAnatomy(src.anatomy, tpl.anatomy);
  const bulletPrepRules = dedupeStringList(
    Array.isArray(src.bullet_prep_rules) && src.bullet_prep_rules.length > 0
      ? src.bullet_prep_rules
      : tpl.bullet_prep_rules,
    { maxItems: MAX_BULLET_PREP_RULES, maxChars: 240 }
  );
  const signatureMoves = dedupeStringList(
    Array.isArray(src.signature_moves) && src.signature_moves.length > 0
      ? src.signature_moves
      : tpl.signature_moves,
    { maxItems: MAX_SIGNATURE_MOVES, maxChars: 200 }
  );
  const taboos = dedupeStringList(
    Array.isArray(src.taboos) && src.taboos.length > 0 ? src.taboos : tpl.taboos,
    { maxItems: MAX_TABOOS, maxChars: 200 }
  );
  const exemplars = normalizeExemplars(src.exemplars, []);
  const wordRange = normalizeWordRange(src.word_range, src.recommended_params, tpl.word_range);
  const recommendedParams = normalizeRecommendedParams(src.recommended_params, tpl.recommended_params);
  const interviewContext = normalizeInterviewContext(src.interview_context);
  const customRules = dedupeStringList(src.custom_rules || [], {
    maxItems: MAX_CUSTOM_RULES,
    maxChars: MAX_CUSTOM_RULE_CHARS,
  });

  return {
    version: PLAYBOOK_VERSION,
    channel,
    purpose,
    anatomy,
    bullet_prep_rules: bulletPrepRules,
    signature_moves: signatureMoves,
    taboos,
    exemplars,
    word_range: wordRange,
    recommended_params: recommendedParams,
    interview_context: interviewContext,
    custom_rules: customRules,
    ...(src.custom_markdown_override ? { custom_markdown_override: true } : {}),
  };
}

const AUTO_PLAYBOOK_GUARDRAIL_LINE_GPU_LEGACY =
  "- **Pre-RLHF rendering guardrails:** Write `notes` as choppy 5-12 word telegraphic fragments (never pre-written full sentences, which cause verbatim echoing); include an explicit subject (`I`, `you`, `they`, or exact name) on every bullet so POV never flips; define unfamiliar product/brand names or jargon in `glossary`; and inspect `faithfulness.issues` / `dropped_bullets` before delivering (use an alt candidate from `return_candidates` or `revise_in_voice` if anything dropped).";

const AUTO_PLAYBOOK_GUARDRAIL_LINE_V1 =
  "- **Zero-Fluff Naked Notes & Anti-AI-Arc Guardrails:** Write `notes` as naked, choppy 5-12 word telegraphic factual fragments in the exact desired argument order (keep critical constraints/safeguards directly adjacent to the action they qualify). NEVER put full polished AI sentences, rhetorical label prefixes (`Bottom line:`, `Warning:`, `Rule of thumb:`, `Takeaway:`, `The fix?`), grand-thesis or fake-lesson openers (`One of the most painful lessons...`, `If you've ever...`), AI buzz-nouns, or idioms into `notes`. Include an explicit subject (`I`, `you`, `they`, or exact name) on every bullet so POV never flips; define unfamiliar product/brand names or jargon in `glossary`; and inspect `faithfulness.issues` / `dropped_bullets` before delivering (use an alt candidate from `return_candidates` or `revise_in_voice` if anything dropped).";

const AUTO_PLAYBOOK_GUARDRAIL_LINE_V2 =
  "- **Zero-Fluff Naked Notes & Directness Guardrails:** Write `notes` as naked, choppy 5-12 word telegraphic factual fragments in the exact desired argument order (keep critical constraints/safeguards directly adjacent to the action they qualify). Start straight on the first concrete fact and end cleanly on the final concrete point: NEVER put meta-writing about the writing itself (announcing/framing what the post is about to say, `Note:`, `The answer is:`, `Here's the thing:`, `Bottom line:`, `Warning:`, `Rule of thumb:`, `Takeaway:`), filler/throat-clearing intros (`One of the most painful lessons...`, `If you've ever...`), empty wrap-up/summary outros that add zero new facts, unprompted colons or semicolons, full polished AI sentences, AI buzz-nouns, or idioms into `notes`. Include an explicit subject (`I`, `you`, `they`, or exact name) on every bullet so POV never flips; define unfamiliar product/brand names or jargon in `glossary`; and inspect `faithfulness.issues` / `dropped_bullets` before delivering (use an alt candidate from `return_candidates` or `revise_in_voice` if anything dropped).";

const AUTO_PLAYBOOK_GUARDRAIL_LINE_V3 =
  "- **Zero-Fluff Naked Notes & Directness Guardrails:** Write `notes` as naked, choppy 5-12 word telegraphic factual fragments in the exact desired argument order (keep critical constraints/safeguards directly adjacent to the action they qualify). Lock POV, readership, tense, and intent cleanly via `person` (`I`/`we`/`none`/`auto`), `audience` (`public`/`direct`/`team`/short string), `tense` (`past`/`present`/`future`/`auto`), `goal`, and `register` instead of stuffing meta-instructions into `notes`. Start straight on the first concrete fact and end cleanly on the final concrete point: NEVER put meta-writing about the writing itself (announcing/framing what the post is about to say, `Note:`, `The answer is:`, `Here's the thing:`, `Bottom line:`, `Warning:`, `Rule of thumb:`, `Takeaway:`), filler/throat-clearing intros (`One of the most painful lessons...`, `If you've ever...`), empty wrap-up/summary outros that add zero new facts, unprompted colons or semicolons, full polished AI sentences, AI buzz-nouns, or idioms into `notes`. Include an explicit subject (`I`, `you`, `they`, or exact name) on every bullet so POV never flips; define unfamiliar product/brand names or jargon in `glossary`; inspect `faithfulness.issues`, `warnings`, and `dropped_bullets` before delivering. Surgical 1-4 word micro-patches (`revise_in_voice(mode='atomic')` or tiny direct grammar fixes for POV `we/our -> I/my`, audience `your -> the/my`, verb tense `I've bought -> I bought`, or exact facts/punctuation) AND deleting leftover AI slop, hype filler, or zero-substance phrases (`delete_sentences` or `replace: ''`, unless this playbook/real samples show it is a direct quirk of the writer's style) are encouraged and safe ($0 GPU cost, no AI cadence leak); never write new full clauses or sentences with the calling LLM (use `mode='reroll_span'`).";

const AUTO_PLAYBOOK_EMAIL_SCOPE_LINE =
  "- **Audience scoping:** Email-only structural beats (greetings, direct recipient address, closing apologies/thank-yous, sign-offs) apply ONLY when `format='email'` or `audience='direct'`. Skip them on public posts/articles (`audience='public'`).";

export function hasEmailOnlyPlaybookBeats(pb) {
  if (!pb || typeof pb !== "object") return false;
  if (pb.channel === "email_reply" || pb.channel === "cold_email") return true;
  const hay = [
    pb.purpose || "",
    ...(Array.isArray(pb.anatomy) ? pb.anatomy.map((b) => `${b?.beat || ""} ${b?.goal || ""}`) : []),
    ...(Array.isArray(pb.signature_moves) ? pb.signature_moves : []),
    ...(Array.isArray(pb.bullet_prep_rules) ? pb.bullet_prep_rules : []),
  ]
    .join(" ")
    .toLowerCase();
  return /\b(greeting|sign[- ]?off|closing apology|apology|thank you|directly address|recipient|email thread|inbox)\b/.test(hay);
}

const KNOWN_AUTO_PLAYBOOK_GUARDRAIL_LINES = new Set([
  AUTO_PLAYBOOK_GUARDRAIL_LINE_GPU_LEGACY,
  AUTO_PLAYBOOK_GUARDRAIL_LINE_V1,
  AUTO_PLAYBOOK_GUARDRAIL_LINE_V2,
  AUTO_PLAYBOOK_GUARDRAIL_LINE_V3,
  AUTO_PLAYBOOK_EMAIL_SCOPE_LINE,
]);

function stripKnownAutoGuardrailLines(md) {
  return String(md || "")
    .replace(/\r\n/g, "\n")
    .split("\n")
    .filter((line) => {
      const t = line.trim();
      if (KNOWN_AUTO_PLAYBOOK_GUARDRAIL_LINES.has(t)) return false;
      // Ignore legacy vs v2 Recommended draft_in_voice Params length/temperature line diffs so untouched
      // historical playbooks refresh automatically without clobbering custom user overrides.
      if (/^- (`target_words`|Typical length): .*\| `return_candidates`: `\d+`(?:\s*\| `temperature`: `[0-9.]+`)?$/.test(t)) {
        return false;
      }
      return true;
    })
    .join("\n")
    .trim();
}

function isUntouchedAutoRenderedPlaybook(storedMd, voiceRow, playbook) {
  if (!storedMd || !playbook) return false;
  const strippedStored = stripKnownAutoGuardrailLines(storedMd);
  const renderedCanonical = renderPlaybookMarkdown(voiceRow || {}, playbook);
  if (strippedStored === stripKnownAutoGuardrailLines(renderedCanonical)) {
    return true;
  }
  // Legacy GPU-rendered playbooks from daytona_train_job.py used voice.id as the heading instead of voice.slug.
  if (voiceRow?.id && voiceRow.id !== voiceRow.slug) {
    const renderedWithId = renderPlaybookMarkdown({ ...voiceRow, slug: voiceRow.id }, playbook);
    if (strippedStored === stripKnownAutoGuardrailLines(renderedWithId)) {
      return true;
    }
  }
  return false;
}

function appendRulesToCustomMarkdown(existingMd, addedRules) {
  let out = String(existingMd || "").replace(/\r\n/g, "\n").trim();
  const missing = (addedRules || [])
    .map((r) => cleanOneLine(r, MAX_CUSTOM_RULE_CHARS))
    .filter((r) => r && !out.toLowerCase().includes(r.toLowerCase()));
  if (missing.length === 0) return out.slice(0, MAX_PLAYBOOK_MARKDOWN_CHARS);
  if (!/^##\s+Custom Rules\b/im.test(out)) {
    out += "\n\n## Custom Rules";
  }
  for (const r of missing) {
    out += `\n- ${r}`;
  }
  return out.slice(0, MAX_PLAYBOOK_MARKDOWN_CHARS);
}

/**
 * Render a crisp, scannable, agent-ready Markdown Skill (~250-450 words, zero fluff).
 */
export function renderPlaybookMarkdown(voice = {}, playbookJson = {}) {
  const pb = normalizePlaybook(playbookJson, voice);
  const slug = cleanOneLine(voice?.slug || voice?.display_name || "custom_voice", 64);
  const gen = Number(voice?.generation || 1);
  const lines = [
    `# Voice Playbook: ${slug}`,
    "",
    `Channel: \`${pb.channel}\` | Generation: \`Gen ${gen}\` | Purpose: ${pb.purpose}`,
    "",
    "## How to Structure Notes",
  ];

  const interviewText = formatInterviewContextText(pb.interview_context);
  if (interviewText) {
    lines.push(`- **Workflow context:** ${interviewText}`);
  }
  for (const rule of pb.bullet_prep_rules) {
    lines.push(`- ${rule}`);
  }
  lines.push(AUTO_PLAYBOOK_GUARDRAIL_LINE_V3);

  lines.push("", "## Post Anatomy");
  if (hasEmailOnlyPlaybookBeats(pb)) {
    lines.push(AUTO_PLAYBOOK_EMAIL_SCOPE_LINE);
  }
  pb.anatomy.forEach((b, idx) => {
    const lenPart = b.typical_length ? ` (${b.typical_length})` : "";
    const goalPart = b.goal ? `: ${b.goal}` : "";
    lines.push(`${idx + 1}. **${b.beat}**${lenPart}${goalPart}`);
  });

  lines.push("", "## Signature Moves & Taboos");
  if (pb.signature_moves.length > 0) {
    lines.push("**Do:**");
    for (const m of pb.signature_moves) {
      lines.push(`- ${m}`);
    }
  }
  if (pb.taboos.length > 0) {
    lines.push("**Avoid:**");
    for (const t of pb.taboos) {
      lines.push(`- ${t}`);
    }
  }

  lines.push("", "## Structural Exemplars");
  if (pb.exemplars.length > 0) {
    for (const ex of pb.exemplars) {
      const header = ex.beat_breakdown
        ? `- **${ex.label}** (${ex.beat_breakdown})`
        : `- **${ex.label}**`;
      lines.push(header);
      if (ex.excerpt) {
        lines.push(`  > ${ex.excerpt.replace(/\n+/g, " ")}`);
      }
    }
  } else {
    lines.push("- Exemplars will be distilled automatically from your corpus on the next training run.");
  }

  const rp = pb.recommended_params;
  const wr = pb.word_range || {};
  const wordsRange =
    wr.min != null && wr.max != null
      ? `${wr.min}-${wr.max} words`
      : wr.max != null
        ? `<= ${wr.max} words`
        : "auto";
  lines.push(
    "",
    "## Recommended draft_in_voice Params",
    `- \`mode\`: \`"${rp.mode}"\` | \`format\`: \`"${rp.format}"\` | \`person\`: \`"${rp.person}"\``,
    `- Typical length: ${wordsRange} | \`return_candidates\`: \`${rp.return_candidates}\``
  );

  lines.push("", "## Custom Rules");
  if (pb.custom_rules.length > 0) {
    for (const rule of pb.custom_rules) {
      lines.push(`- ${rule}`);
    }
  } else {
    lines.push("- No custom rules saved yet. Add persistent structural rules via `update_voice_playbook` or `save_voice_edit(playbook_rule=...)`.");
  }

  return lines.join("\n").slice(0, MAX_PLAYBOOK_MARKDOWN_CHARS);
}

/**
 * Apply a partial patch to an existing playbook while preserving untouched fields
 * and enforcing schema bounds.
 */
export function mergePlaybookUpdate(
  existingPlaybook,
  patch = {},
  { voice = null, existingMarkdown = null } = {}
) {
  const base = normalizePlaybook(existingPlaybook || buildFallbackPlaybook(voice || {}), voice);
  const p = patch && typeof patch === "object" && !Array.isArray(patch) ? patch : {};
  const nested = p.playbook && typeof p.playbook === "object" && !Array.isArray(p.playbook) ? p.playbook : {};

  // Allow structured sections either top-level or nested under `patch.playbook`
  const nextRaw = { ...base };
  const sectionKeys = [
    "channel",
    "purpose",
    "anatomy",
    "bullet_prep_rules",
    "signature_moves",
    "taboos",
    "exemplars",
  ];
  for (const key of sectionKeys) {
    if (nested[key] !== undefined) nextRaw[key] = nested[key];
    if (p[key] !== undefined) nextRaw[key] = p[key];
  }

  // Merge word_range / recommended_params shallowly (accept legacy target_words_min/max cleanly)
  if (
    (nested.word_range && typeof nested.word_range === "object") ||
    (p.word_range && typeof p.word_range === "object")
  ) {
    nextRaw.word_range = {
      ...(base.word_range || {}),
      ...(nested.word_range && typeof nested.word_range === "object" ? nested.word_range : {}),
      ...(p.word_range && typeof p.word_range === "object" ? p.word_range : {}),
    };
  }
  if (
    (nested.recommended_params && typeof nested.recommended_params === "object") ||
    (p.recommended_params && typeof p.recommended_params === "object")
  ) {
    const mergedRp = {
      ...base.recommended_params,
      ...(nested.recommended_params && typeof nested.recommended_params === "object"
        ? nested.recommended_params
        : {}),
      ...(p.recommended_params && typeof p.recommended_params === "object" ? p.recommended_params : {}),
    };
    nextRaw.recommended_params = mergedRp;
    if (mergedRp.target_words_min !== undefined || mergedRp.target_words_max !== undefined) {
      nextRaw.word_range = {
        ...(nextRaw.word_range || base.word_range || {}),
        ...(mergedRp.target_words_min !== undefined ? { min: mergedRp.target_words_min } : {}),
        ...(mergedRp.target_words_max !== undefined ? { max: mergedRp.target_words_max } : {}),
      };
    }
  }

  // Interview context (explicit null/"" clears it)
  if ("interview_context" in nested) {
    nextRaw.interview_context = normalizeInterviewContext(nested.interview_context);
  }
  if ("interview_context" in p) {
    nextRaw.interview_context = normalizeInterviewContext(p.interview_context);
  }

  // Custom rules: explicit replacement, then add_rule/add_rules, then remove_rule/remove_rules
  let rules = [...base.custom_rules];
  if (Array.isArray(nested.custom_rules)) {
    rules = dedupeStringList(nested.custom_rules, {
      maxItems: MAX_CUSTOM_RULES,
      maxChars: MAX_CUSTOM_RULE_CHARS,
    });
  }
  if (Array.isArray(p.custom_rules)) {
    rules = dedupeStringList(p.custom_rules, {
      maxItems: MAX_CUSTOM_RULES,
      maxChars: MAX_CUSTOM_RULE_CHARS,
    });
  }

  const toAdd = [];
  if (typeof p.add_rule === "string" && p.add_rule.trim()) {
    toAdd.push(p.add_rule);
  }
  if (Array.isArray(p.add_rules)) {
    toAdd.push(...p.add_rules);
  }
  if (toAdd.length > 0) {
    rules = dedupeStringList([...rules, ...toAdd], {
      maxItems: MAX_CUSTOM_RULES,
      maxChars: MAX_CUSTOM_RULE_CHARS,
    });
  }

  const toRemove = [];
  if (p.remove_rule !== undefined && p.remove_rule !== null && String(p.remove_rule).trim() !== "") {
    toRemove.push(p.remove_rule);
  }
  if (Array.isArray(p.remove_rules)) {
    toRemove.push(...p.remove_rules);
  }
  if (toRemove.length > 0) {
    const removeIdx = new Set();
    const removeStrings = new Set();
    for (const r of toRemove) {
      if (typeof r === "number" && Number.isInteger(r) && r >= 0) {
        removeIdx.add(r);
      } else if (typeof r === "string") {
        const cleaned = cleanOneLine(r, MAX_CUSTOM_RULE_CHARS).toLowerCase();
        if (cleaned) removeStrings.add(cleaned);
      }
    }
    rules = rules.filter((rule, idx) => !removeIdx.has(idx) && !removeStrings.has(rule.toLowerCase()));
  }
  nextRaw.custom_rules = rules;

  const hasExplicitMdProp = Object.prototype.hasOwnProperty.call(p, "playbook_markdown");
  const explicitMd =
    typeof p.playbook_markdown === "string" && p.playbook_markdown.trim()
      ? p.playbook_markdown.replace(/\r\n/g, "\n").trim().slice(0, MAX_PLAYBOOK_MARKDOWN_CHARS)
      : null;

  const cleanExistingMd =
    typeof existingMarkdown === "string" && existingMarkdown.trim()
      ? existingMarkdown.replace(/\r\n/g, "\n").trim()
      : null;
  const hadCustomOverride = Boolean(
    cleanExistingMd &&
      (base.custom_markdown_override ||
        !isUntouchedAutoRenderedPlaybook(cleanExistingMd, voice || {}, base))
  );

  if (explicitMd) {
    nextRaw.custom_markdown_override = true;
    const merged = normalizePlaybook(nextRaw, voice);
    return {
      playbook: merged,
      playbook_markdown: explicitMd,
      custom_markdown_used: true,
    };
  }
  if (!hasExplicitMdProp && hadCustomOverride) {
    nextRaw.custom_markdown_override = true;
    const merged = normalizePlaybook(nextRaw, voice);
    return {
      playbook: merged,
      playbook_markdown: appendRulesToCustomMarkdown(cleanExistingMd, toAdd),
      custom_markdown_used: true,
    };
  }
  delete nextRaw.custom_markdown_override;
  const merged = normalizePlaybook(nextRaw, voice);
  return {
    playbook: merged,
    playbook_markdown: renderPlaybookMarkdown(voice || {}, merged),
    custom_markdown_used: false,
  };
}

/**
 * Merge a freshly GPU-distilled playbook from a training/retrain webhook with any
 * existing user `custom_rules` and `interview_context` so user rules are NEVER wiped!
 */
export function mergeDistilledPlaybook(
  existingPlaybook,
  distilledPlaybook,
  { voice = null, distilledMarkdown = null, existingMarkdown = null, prevGeneration = null } = {}
) {
  const existing =
    existingPlaybook && typeof existingPlaybook === "object"
      ? normalizePlaybook(existingPlaybook, voice)
      : null;
  const freshBase =
    distilledPlaybook && typeof distilledPlaybook === "object"
      ? normalizePlaybook(distilledPlaybook, voice)
      : existing || buildFallbackPlaybook(voice || {});

  const existingRules = existing?.custom_rules || [];
  const distilledRules = freshBase.custom_rules || [];
  const preservedRules = dedupeStringList([...existingRules, ...distilledRules], {
    maxItems: MAX_CUSTOM_RULES,
    maxChars: MAX_CUSTOM_RULE_CHARS,
  });

  const preservedInterview = existing?.interview_context ?? freshBase.interview_context ?? null;

  const cleanExistingMd =
    typeof existingMarkdown === "string" && existingMarkdown.trim()
      ? existingMarkdown.replace(/\r\n/g, "\n").trim()
      : null;
  const prevVoice =
    prevGeneration != null && voice
      ? { ...voice, generation: Number(prevGeneration) }
      : voice || {};
  const hadCustomOverride = Boolean(
    cleanExistingMd &&
      existing &&
      (existing.custom_markdown_override ||
        !isUntouchedAutoRenderedPlaybook(cleanExistingMd, prevVoice, existing))
  );

  const merged = normalizePlaybook(
    {
      ...freshBase,
      interview_context: preservedInterview,
      custom_rules: preservedRules,
      ...(hadCustomOverride ? { custom_markdown_override: true } : {}),
    },
    voice
  );

  // Strictly preserve any custom Markdown override across retrains; otherwise always render
  // canonical Worker Markdown from the merged playbook so freshly trained voices inherit the
  // latest platform guardrails and canonical slug heading.
  const finalMarkdown = hadCustomOverride
    ? cleanExistingMd.slice(0, MAX_PLAYBOOK_MARKDOWN_CHARS)
    : renderPlaybookMarkdown(voice || {}, merged);

  return {
    playbook: merged,
    playbook_markdown: finalMarkdown,
  };
}

/**
 * Tiny 2-4 line compact summary suitable for inline inclusion in `list_voices`
 * without bloating token counts.
 */
export function summarizePlaybookCompact(playbookJson, { source = "fallback" } = {}) {
  const pb = normalizePlaybook(playbookJson || {});
  const topRules = [
    ...pb.custom_rules.slice(0, 2),
    ...pb.bullet_prep_rules.slice(0, Math.max(1, 3 - Math.min(2, pb.custom_rules.length))),
  ].slice(0, 3);

  return {
    source,
    channel: pb.channel,
    anatomy_beats: pb.anatomy.map((b) => b.beat).filter(Boolean),
    top_rules: topRules,
    custom_rules_count: pb.custom_rules.length,
    has_interview_context: Boolean(pb.interview_context),
    word_range: pb.word_range,
    recommended_params: {
      mode: pb.recommended_params.mode,
      format: pb.recommended_params.format,
      person: pb.recommended_params.person,
      return_candidates: pb.recommended_params.return_candidates,
    },
  };
}

/**
 * Resolve a voice row's stored playbook or deterministic fallback cleanly.
 */
export function resolveVoicePlaybook(voiceRow = {}, sampleExcerpts = []) {
  let parsed = null;
  if (voiceRow?.playbook_json) {
    if (typeof voiceRow.playbook_json === "string") {
      try {
        parsed = JSON.parse(voiceRow.playbook_json);
      } catch {
        parsed = null;
      }
    } else if (typeof voiceRow.playbook_json === "object") {
      parsed = voiceRow.playbook_json;
    }
  }

  const storedMd =
    typeof voiceRow?.playbook_markdown === "string" && voiceRow.playbook_markdown.trim()
      ? voiceRow.playbook_markdown.trim()
      : null;

  const hasStored = Boolean(parsed || storedMd);
  const playbook = parsed
    ? normalizePlaybook(parsed, voiceRow)
    : buildFallbackPlaybook(voiceRow, sampleExcerpts);
  // Refresh stored Markdown ONLY when it is proven to be an untouched historical auto-generated
  // render (identical to renderPlaybookMarkdown once auto-injected guardrail bullets are stripped).
  // Any custom override (marked with custom_markdown_override OR pre-upgrade unmarked edits under
  // `# Voice Playbook:`) is strictly preserved verbatim.
  const renderedFresh = renderPlaybookMarkdown(voiceRow, playbook);
  const isUntouchedHistoricalRender = Boolean(
    storedMd &&
      parsed &&
      !playbook.custom_markdown_override &&
      isUntouchedAutoRenderedPlaybook(storedMd, voiceRow, playbook)
  );
  const playbookMarkdown = !storedMd || isUntouchedHistoricalRender ? renderedFresh : storedMd;

  return {
    has_custom_playbook: hasStored,
    source: hasStored ? "stored" : "fallback",
    playbook,
    playbook_markdown: playbookMarkdown,
    word_range: playbook.word_range,
    recommended_params: playbook.recommended_params,
    ...(hasEmailOnlyPlaybookBeats(playbook)
      ? {
          email_beats_scoped_to_direct: true,
          audience_scoping_note:
            "Email-only structural beats (greetings, direct recipient address, closing apologies/thank-yous, sign-offs) apply ONLY when format='email' or audience='direct'. Omit them on public posts/articles (audience='public').",
        }
      : {}),
  };
}
