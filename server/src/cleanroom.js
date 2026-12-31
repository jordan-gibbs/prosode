/**
 * Prosode Zero-Orphan Cleanroom Preprocessor (JS port)
 *
 * Cleans user-supplied writing samples before LoRA fine-tuning:
 *  1. Detoxes em-dashes, en-dashes, double-hyphens, and curly quotes/apostrophes.
 *  2. Drops quote blocks / testimonial blocks / pasted AI prompts.
 *  3. Drops newsletter CTAs, footers, and subscription boilerplate.
 *  4. Drops conversational reply lead-ins that depend on unseen parent context.
 *  5. Drops samples referencing missing screenshots/images/videos/charts/tables
 *     or ending in a dangling colon.
 *  6. Deduplicates near-identical prefixes while preserving authentic cadence.
 */

const QUOTE_OPENERS = new Set(['"', "\u201c", "'", "\u2018", ">"]);
const CJK_CHAR_RE = /[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uac00-\ud7af]/g;

/**
 * Return true when text contains substantial CJK characters (Japanese, Chinese, Korean).
 * Mirrors prosode-gpu/cleanroom.py::is_cjk_heavy.
 */
export function isCjkHeavy(text) {
  const t = String(text ?? "").trim();
  if (!t) return false;
  const matches = t.match(CJK_CHAR_RE);
  const cjkCount = matches ? matches.length : 0;
  if (cjkCount < 6) return false;
  const nonWs = t.replace(/\s+/g, "").length;
  return nonWs > 0 && cjkCount / nonWs >= 0.25;
}

/**
 * Whitespace word count for space-delimited scripts; ~2 CJK chars = 1 word-equivalent for CJK.
 * Mirrors prosode-gpu/cleanroom.py::effective_word_count.
 */
export function effectiveWordCount(text) {
  const t = String(text ?? "").trim();
  if (!t) return 0;
  if (!isCjkHeavy(t)) {
    return t.split(/\s+/).filter(Boolean).length;
  }
  const cjkMatches = t.match(CJK_CHAR_RE);
  const cjkCount = cjkMatches ? cjkMatches.length : 0;
  const nonCjk = t.replace(CJK_CHAR_RE, " ");
  const nonCjkWords = nonCjk
    .split(/\s+/)
    .filter((w) => /[\p{L}\p{N}]/u.test(w)).length;
  return Math.max(1, nonCjkWords + Math.max(1, Math.round(cjkCount / 2)));
}

const NEWSLETTER_CTA_RE = new RegExp(
  [
    "^thanks for reading\\b",
    "^if you enjoyed this\\b",
    "^subscribe to (?:my|our|the)\\b",
    "^sign up for (?:my|our|the)\\b",
    "^join (?:my|our) newsletter\\b",
    "^follow me on\\b",
    "^clap if you\\b",
    "^want more\\?",
    "^check out my (?:newsletter|podcast|course|book)\\b",
    "^free newsletter\\b",
    "^here'?s? a link to\\b",
    "^affiliate link\\b",
    "^disclosure:",
    "^note: this article contains affiliate\\b",
    "^read more from\\b",
    "^published in \\S+",
    "^get an email whenever\\b",
    "\\bclick here to subscribe\\b",
    "\\bunsubscribe (?:here|at any time|from this list)\\b",
    "\\bforward this email to a friend\\b",
    "\\bview this email in your browser\\b",
  ].join("|"),
  "i"
);

const AI_PASTE_OR_PROMPT_RE = new RegExp(
  [
    "^(?:prompt|chatgpt|gpt-4|gpt-5|claude|output|response|system prompt|user)\\s*:",
    "^```",
    '^"(?:act as|you are an? |ignore previous|write a )',
    "^here(?:'s|\u2019s) (?:a|the) (?:prompt|example output|chatgpt response)",
  ].join("|"),
  "i"
);

const REPLY_LEAD_IN_RE = new RegExp(
  [
    "^(?:re:|fw:|fwd:|on .+ wrote:)",
    "^(?:in reply to|replying to|as i mentioned above|like you said|to your point above|per my last email)\\b",
  ].join("|"),
  "i"
);

const SHORT_REACTION_LEAD_IN_RE =
  /^(?:yeah|yep|yup|nah|nope|totally|exactly|agreed|this|100%|same|lol|lmao|haha|true|fair enough|good point|great point|thanks!|thank you!|for sure|makes sense|spot on|so true)\b/i;

const ORPHAN_MEDIA_OR_COLON_RE = new RegExp(
  [
    ":\\s*$",
    "[\u{1f447}\u{1f9f5}]",
    "\\b(?:" +
      [
        "look at this",
        "watch this",
        "check this out",
        "see this",
        "in this video",
        "in this photo",
        "in this image",
        "in this screenshot",
        "in this chart",
        "in this table",
        "this screenshot",
        "this image",
        "this photo",
        "this video",
        "this graph",
        "this chart",
        "this table",
        "screenshot below",
        "screenshot above",
        "above screenshot",
        "image below",
        "image above",
        "video below",
        "chart below",
        "table below",
        "table above",
        "figure\\s+\\d+",
        "see attached",
        "attached screenshot",
        "attached image",
        "attached file",
        "pic\\.twitter",
        "here'?s a video",
        "here'?s a screenshot",
        "here'?s the chart",
        "here'?s the table",
        "thread below",
        "link below",
        "link in bio",
        "as shown here",
        "as shown below",
        "shown below",
        "as follows",
        "looks like this",
        "came back with this",
        "responded like this",
      ].join("|") +
      ")\\b",
  ].join("|"),
  "iu"
);

/**
 * Cleanly remove em-dashes, en-dashes, double-hyphens, and curly quotes.
 */
export function detoxDashesAndQuotes(text) {
  let t = String(text ?? "");
  // Normalize curly quotes and apostrophes to ASCII
  t = t
    .replace(/\u201c/g, '"')
    .replace(/\u201d/g, '"')
    .replace(/\u2018/g, "'")
    .replace(/\u2019/g, "'");
  // Numeric ranges using en/em-dash: 10–20 -> 10-20
  t = t.replace(/(\d)\s*[\u2013\u2014]\s*(\d)/g, "$1-$2");
  // Paired parenthetical em/en-dashes -> comma clause
  t = t.replace(/\s*[\u2014\u2013]\s*([^.\n\u2014\u2013]{3,90}?)\s*[\u2014\u2013]\s*/g, ", $1, ");
  // Single em-dash before Capital -> period; remaining em-dash -> comma
  t = t.replace(/\s*\u2014\s*([A-Z])/g, ". $1");
  t = t.replace(/\s*\u2014\s*/g, ", ");
  // Spaced en-dash -> comma; bare en-dash -> hyphen
  t = t.replace(/\s+\u2013\s+/g, ", ");
  t = t.replace(/\u2013/g, "-");
  // Spaced double-hyphens used as dashes
  t = t.replace(/\s+--\s+/g, ", ");
  t = t.replace(/(?<!-)--(?!-)/g, ", ");
  // Tidy double punctuation and horizontal whitespace (preserve intentional line breaks)
  t = t.replace(/,\s*,/g, ",");
  t = t.replace(/\.\s*,/g, ".");
  t = t.replace(/[ \t]{2,}/g, " ");
  t = t.replace(/^[ \t]+|[ \t]+$/gm, "");
  return t.trim();
}

/**
 * Detect customer/executive testimonials, blockquotes, or heavily quoted pastes.
 */
function isLeadingPullQuote(str) {
  const s = String(str ?? "").trim();
  if (!s || !QUOTE_OPENERS.has(s[0])) return false;
  if (s[0] === ">") return true;
  // Allow paragraphs that open with a short quoted title/phrase followed by unquoted author prose
  // e.g. `"Porch Screen" pairs dry vocals with nylon guitar...`
  const m = s.match(/^(?:"([^"\n]*)"|\u201c([^\u201d\n]*)\u201d|'([^'\n]*)'|\u2018([^\u2019\n]*)\u2019)([\s\S]*)$/);
  if (!m) return true;
  const inner = (m[1] ?? m[2] ?? m[3] ?? m[4] ?? "").trim();
  const rest = (m[5] ?? "").trim();
  if (rest.length >= 20 && inner.length <= 65 && inner.length / Math.max(s.length, 1) < 0.35) {
    return false;
  }
  return true;
}

export function isQuoteBlock(text) {
  const t = String(text ?? "").trim();
  if (!t) return true;
  if (isLeadingPullQuote(t)) return true;

  const paras = t
    .split(/\n{2,}/)
    .map((p) => p.trim())
    .filter(Boolean);
  if (paras.length > 0) {
    const quotedParas = paras.filter((p) => isLeadingPullQuote(p)).length;
    if (quotedParas / paras.length >= 0.45) return true;
  }

  // Parse properly paired quotes sequentially so short quoted titles (<25 chars)
  // never cause regexes to bridge across unquoted author prose between two quotes.
  let quotedChars = 0;
  const quoteMatches = t.matchAll(/"([^"\n]*)"|\u201c([^\u201d\n]*)\u201d/g);
  for (const m of quoteMatches) {
    const inner = m[1] ?? m[2] ?? "";
    if (inner.length >= 25) {
      quotedChars += m[0].length;
    }
  }
  if (quotedChars / Math.max(t.length, 1) > 0.55) return true;

  return false;
}

/**
 * Parse raw pasted text or JSON arrays into an array of sample inputs.
 */
export function parseRawSamplesInput(input) {
  if (Array.isArray(input)) {
    return input;
  }
  if (typeof input === "string") {
    const trimmed = input.trim();
    if (!trimmed) return [];
    // Support explicit separator lines (`---`) first, then triple newlines.
    if (/\n\s*---+\s*\n/.test(trimmed)) {
      return trimmed
        .split(/\n\s*---+\s*\n/)
        .map((s) => s.trim())
        .filter(Boolean);
    }
    if (/\n{3,}/.test(trimmed)) {
      return trimmed
        .split(/\n{3,}/)
        .map((s) => s.trim())
        .filter(Boolean);
    }
    return trimmed
      .split(/\n{2,}/)
      .map((s) => s.trim())
      .filter(Boolean);
  }
  return [];
}

/**
 * Strip quoted email reply chains, forwarded headers, and mobile/email signature tails
 * so automated scrapes of Gmail, Outlook, or LinkedIn sent messages stay clean.
 */
export function stripEmailQuotedTailsAndSignatures(text) {
  let t = String(text ?? "").replace(/\r\n/g, "\n");
  // Drop standard quoted email reply chains ("On Tue, Dec 2, 2026 John wrote: ...")
  t = t.replace(/\n+\s*On\s+(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun|Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec|\d{1,4})[^\n]{4,120}\bwrote:\s*[\s\S]*$/i, "");
  // Drop Outlook / forwarded dividers
  t = t.replace(/\n+\s*-{2,}\s*(?:Original Message|Forwarded message)\s*-{2,}[\s\S]*$/i, "");
  t = t.replace(/\n+\s*From:\s+[^\n]+\n\s*(?:Sent|Date):\s+[^\n]+[\s\S]*$/i, "");
  // Drop standard RFC 3676 signature delimiter ("\n-- \n...")
  t = t.replace(/\n--\s*\n[\s\S]*$/, "");
  // Drop mobile auto-signatures
  t = t.replace(/\n+\s*Sent from my (?:iPhone|iPad|Android|Galaxy|Pixel|mobile device|BlackBerry)[^\n]*$/i, "");
  t = t.replace(/\n+\s*Get Outlook for (?:iOS|Android)[^\n]*$/i, "");
  // Drop trailing blockquote lines ("> ...") appended after user's reply
  t = t.replace(/(?:\n+>\s?[^\n]*)+$/, "");
  return t.trim();
}

/**
 * Clean a single writing sample.
 * Returns { ok: boolean, reason: string, text: string, words: number, chars: number }.
 */
export function cleanSingleSample(raw, opts = {}) {
  const minWords = Number.isFinite(opts.minWords) ? opts.minWords : 10;
  const obj = typeof raw === "string" ? { text: raw } : raw && typeof raw === "object" ? raw : { text: "" };
  const original = stripEmailQuotedTailsAndSignatures(String(obj.text ?? "").trim());

  if (!original) {
    return { ok: false, reason: "empty", text: "", words: 0, chars: 0 };
  }

  // Drop obvious quote/testimonial blocks BEFORE stripping characters
  if (isQuoteBlock(original) || AI_PASTE_OR_PROMPT_RE.test(original)) {
    return { ok: false, reason: "quote_block", text: "", words: 0, chars: 0 };
  }

  // Check newsletter/CTA boilerplate
  if (NEWSLETTER_CTA_RE.test(original)) {
    return { ok: false, reason: "newsletter_cta", text: "", words: 0, chars: 0 };
  }

  // Check explicit conversational reply lead-ins (before stripping @mentions)
  if (/^(?:@\w+\s+)+/.test(original) || REPLY_LEAD_IN_RE.test(original)) {
    return { ok: false, reason: "reply_lead_in", text: "", words: 0, chars: 0 };
  }

  // Strip raw URLs and normalize blank lines
  let t = original.replace(/https?:\/\/\S+/gi, "").trim();
  t = t.replace(/\r\n/g, "\n").replace(/\n{3,}/g, "\n\n").trim();

  // Detox em-dashes, en-dashes, double-hyphens, and curly quotes
  t = detoxDashesAndQuotes(t);

  const wsWords = t.split(/\s+/).filter(Boolean);
  const wordCount = effectiveWordCount(t);

  // Short conversational reaction replies ("Yeah totally agree with this")
  if (SHORT_REACTION_LEAD_IN_RE.test(t) && wordCount < 25) {
    return { ok: false, reason: "reply_lead_in", text: "", words: wordCount, chars: t.length };
  }

  // Orphaned media/table/screenshot/video references or dangling trailing colon
  if (ORPHAN_MEDIA_OR_COLON_RE.test(t)) {
    return { ok: false, reason: "orphan_media_or_colon", text: "", words: wordCount, chars: t.length };
  }

  if (wordCount < minWords) {
    return { ok: false, reason: "too_short", text: "", words: wordCount, chars: t.length };
  }

  // Short quote-tweet or media captions if caller passed metadata flags
  if (obj.is_quote && wordCount < 28) {
    return { ok: false, reason: "quote_block", text: "", words: wordCount, chars: t.length };
  }
  if (obj.has_media && wordCount < 22) {
    return { ok: false, reason: "orphan_media_or_colon", text: "", words: wordCount, chars: t.length };
  }

  // Drop hashtag / mention spam
  const tagCount = wsWords.filter((w) => w.startsWith("#") || w.startsWith("@")).length;
  if (tagCount / Math.max(wordCount, 1) > 0.25) {
    return { ok: false, reason: "tag_spam", text: "", words: wordCount, chars: t.length };
  }

  // Alpha ratio & max word parity with prosode-gpu/cleanroom.py (min_alpha 0.50 CJK / 0.60 Latin; maxWords 400)
  const alphaText = t.replace(/https?:\/\/\S+/gi, " ").trim() || t;
  const alphaMatches = alphaText.match(/\p{L}/gu) || [];
  const minAlpha = isCjkHeavy(alphaText) ? 0.50 : 0.60;
  if (alphaMatches.length / Math.max(alphaText.length, 1) < minAlpha) {
    return { ok: false, reason: "low_alpha_ratio", text: "", words: wordCount, chars: t.length };
  }
  const maxWords = Number(opts.maxWords ?? 400);
  if (wordCount > maxWords) {
    return { ok: false, reason: "too_long", text: "", words: wordCount, chars: t.length };
  }

  // Anti-slop & dirty-corpus training hygiene (mirrors prosode-gpu/cleanroom.py)
  const dirtyWhy = detectDirtyTrainingSampleJs(t);
  if (dirtyWhy) {
    return { ok: false, reason: dirtyWhy, text: "", words: wordCount, chars: t.length };
  }

  return { ok: true, reason: "ok", text: t, words: wordCount, chars: t.length };
}

const JS_CONTRIB_SHOUTOUT_RE = /\bthanks\s+to\s+@[a-z0-9_-]+/i;
const JS_HYPE_OPENER_RE =
  /^(?:today\s+)?we(?:'re|\u2019re|\s+are)\s+(?:so\s+|very\s+|super\s+)?(?:excited|thrilled|delighted|proud)\s+to\s+(?:announce|share|introduce|unveil|launch)\b/i;
const JS_EMOJI_RE = /[\u{1F300}-\u{1FAFF}\u{2702}-\u{27B0}\u{1F1E6}-\u{1F1FF}]/gu;
const JS_SLOP_STRONG_RES = [
  /\b(?:not\s+(?:just|only|merely)\b.{1,75}\bbut\b|it(?:'s|\u2019s|\s+is)\s+not\s+(?:just|only|merely|about|that)\b|doesn(?:'t|\u2019t)\s+just\b|goes\s+beyond\s+(?:just|simply|merely)\b)/i,
  /(?:^|[.?!]\s)[^.?!]{0,140}?\b(?:is\s+not|are\s+not|was\s+not|were\s+not|isn(?:'t|\u2019t)|aren(?:'t|\u2019t)|wasn(?:'t|\u2019t)|weren(?:'t|\u2019t)|does\s+not\s+mean)\b[^.?!]{0,120}[.;:?!]\s*(?:it(?:'s|\u2019s|\s+(?:is|was|means))|they(?:'re|\u2019re|\s+(?:are|were))|that(?:'s|\u2019s|\s+is))\b(?!\s+not\b)/i,
  /\b(?:at\s+its\s+core|the\s+real\s+question\s+is|what\s+really\s+matters|in\s+today(?:'s|\u2019s)\s+(?:fast-paced|modern|digital|evolving|ever-evolving)|the\s+uncomfortable\s+truth\s+is)\b/i,
  /\b(?:what\s+most\s+people\s+get\s+wrong|here(?:'s|\u2019s)\s+what\s+nobody\s+tells\s+you|the\s+part\s+everyone\s+misses|this\s+phenomenon\s+is\s+familiar\s+to)\b/i,
  /\b(?:let(?:'s|\u2019s)\s+(?:dive\s+in|explore|break\s+this\s+down)|without\s+further\s+ado|it(?:'s|\u2019s)\s+worth\s+noting)\b/i,
  /\b(?:stands?\s+as\s+a\s+testament|a\s+(?:pivotal|crucial|defining)\s+moment|plays?\s+a\s+(?:key|crucial|pivotal|vital)\s+role|underscores?\s+(?:its|the)\s+(?:importance|significance)|evolving\s+landscape|lasting\s+legacy)\b/i,
];
const JS_SLOP_WEAK_RES = [
  /,\s+(?:enabling|allowing|ensuring|empowering|streamlining|transforming|delivering|driving|highlighting|underscoring|emphasizing|reflecting|symbolizing|cultivating|fostering|showcasing|elevating)\b/i,
  /\b(?:serves?\s+as\s+(?:a|an|the)|stands?\s+as\s+(?:a|an|the)|boasts?\s+(?:over|more\s+than))\b/i,
  /(?:^|[.!?]\s+)(?:ultimately|in\s+conclusion|overall)\s*,/i,
];
const JS_SLOP_LEX_RE =
  /\b(?:delve|delves|delving|tapestry|testament|underscore|underscores|underscoring|pivotal|paramount|multifaceted|intricate|interplay|meticulously|vibrant|enduring|showcase|showcases|showcasing|myriad|plethora|beacon|catalyst|cornerstone|kaleidoscope|paradigm\s+shift|landscape|leverage|leveraging|utilize|seamlessly|effortlessly|robust|holistic|synergy|game-changer|game-changing|cutting-edge|revolutionary|transformative|supercharge|unleash|empower|empowers|empowering|streamline|elevate|harness)\b/gi;

function detectDirtyTrainingSampleJs(text) {
  const lines = text.split("\n").map((l) => l.trim()).filter(Boolean);
  if (lines.length >= 4) {
    let run = 0;
    for (const ln of lines) {
      const lw = effectiveWordCount(ln);
      if (lw >= 2 && lw <= 14 && !/[.!?"'\u201d\u2019)\]\u3002\uff01\uff1f\u300d\u300f\uff09]$/.test(ln)) {
        run += 1;
        if (run >= 3) return "listicle_fragment";
      } else {
        run = 0;
      }
    }
  }
  if (JS_CONTRIB_SHOUTOUT_RE.test(text)) return "contributor_shoutout";
  if (JS_HYPE_OPENER_RE.test(text)) return "hype_opener";
  const emojis = text.match(JS_EMOJI_RE);
  if (emojis && emojis.length >= 4) return "emoji_spam";

  let score = 0;
  for (const re of JS_SLOP_STRONG_RES) {
    if (re.test(text)) score += 2.5;
  }
  for (const re of JS_SLOP_WEAK_RES) {
    if (re.test(text)) score += 1.2;
  }
  const lexMatches = new Set((text.match(JS_SLOP_LEX_RE) || []).map((w) => w.toLowerCase()));
  score += lexMatches.size * 1.5;
  if (score >= 4.5) return "ai_slop_sample";
  return null;
}

function splitOversizedUnitJs(unit, maxW = 260) {
  const t = String(unit || "").trim();
  if (!t) return [];
  if (effectiveWordCount(t) <= maxW) return [t];

  const lines = t.split(/\n+/).map((ln) => ln.trim()).filter(Boolean);
  if (lines.length > 1) {
    const out = [];
    for (const ln of lines) out.push(...splitOversizedUnitJs(ln, maxW));
    return out;
  }

  const sents = t.split(/(?<=[.!?。！？])\s+/).map((s) => s.trim()).filter(Boolean);
  if (sents.length > 1) {
    const parts = [];
    let cur = [];
    let curW = 0;
    for (const s of sents) {
      const sw = effectiveWordCount(s);
      if (cur.length > 0 && curW + sw > maxW) {
        parts.push(cur.join(" ").trim());
        cur = [];
        curW = 0;
      }
      if (sw > maxW) {
        const ws = s.split(/\s+/).filter(Boolean);
        for (let i = 0; i < ws.length; i += maxW) {
          parts.push(ws.slice(i, i + maxW).join(" ").trim());
        }
      } else {
        cur.push(s);
        curW += sw;
      }
    }
    if (cur.length > 0) parts.push(cur.join(" ").trim());
    return parts.filter(Boolean);
  }

  const ws = t.split(/\s+/).filter(Boolean);
  if (ws.length > maxW) {
    const out = [];
    for (let i = 0; i < ws.length; i += maxW) {
      out.push(ws.slice(i, i + maxW).join(" ").trim());
    }
    return out;
  }
  return [t];
}

function segmentLongTextJs(text, { minW = 110, targetW = 185, maxW = 260 } = {}) {
  const rawParas = String(text || "")
    .replace(/\r\n/g, "\n")
    .split(/\n\s*\n+/)
    .map((p) => p.trim())
    .filter(Boolean);
  const paras = [];
  for (const p of rawParas) paras.push(...splitOversizedUnitJs(p, maxW));

  const blocks = [];
  let buf = [];
  let wc = 0;
  const flush = (allowShort = false) => {
    if (buf.length > 0 && (wc >= minW || (allowShort && blocks.length === 0 && wc >= 12))) {
      blocks.push(buf.join("\n\n").trim());
    }
    buf = [];
    wc = 0;
  };
  for (const p of paras) {
    const pw = effectiveWordCount(p);
    if (wc > 0 && wc + pw > maxW && wc >= minW) {
      flush(false);
    } else if (wc > 0 && wc + pw > 380) {
      flush(true);
    }
    buf.push(p);
    wc += pw;
    if (wc >= targetW) flush(false);
  }
  flush(true);
  return blocks;
}

/**
 * Run Zero-Orphan Cleanroom preprocessing across an array of samples.
 * Mirrors prosode-gpu/cleanroom.py `clean_corpus` (including >280w long-article segmentation and 400w cap)
 * so Worker pre-checkout checks match GPU Cleanroom 1-to-1.
 * Returns { cleaned, keptCount, droppedCount, dropReasons }.
 */
export function cleanroomPreprocess(samples, opts = {}) {
  const list = Array.isArray(samples) ? samples : parseRawSamplesInput(samples);
  const segmentLongAbove = Number(opts.segmentLongAbove ?? 280);
  const cleaned = [];
  const droppedSamples = [];
  const dropReasons = {};
  const seenPrefixes = new Set();
  let droppedCount = 0;

  for (let idx = 0; idx < list.length; idx += 1) {
    const item = list[idx];
    const itemObj = typeof item === "string" ? { text: item } : item && typeof item === "object" ? item : { text: "" };
    const rawStr = String(itemObj.text ?? itemObj.content ?? "");
    const rawPreview = rawStr.replace(/\s+/g, " ").trim().slice(0, 90);

    // Mirror Python clean_corpus: segment long articles (>280w) cleanly before sample-level checks
    let units = [itemObj];
    const wordEst = effectiveWordCount(rawStr);
    if (segmentLongAbove > 0 && wordEst > segmentLongAbove && itemObj.source !== "voice_edit") {
      let paras = rawStr
        .replace(/\r\n/g, "\n")
        .split(/\n\s*\n+/)
        .map((p) => p.trim())
        .filter(Boolean);
      if (paras.length === 1 && paras[0].includes("\n")) {
        paras = rawStr
          .replace(/\r\n/g, "\n")
          .split(/\n+/)
          .map((p) => p.trim())
          .filter(Boolean);
      }
      const goodParas = paras.filter(
        (p) => !NEWSLETTER_CTA_RE.test(p) && !AI_PASTE_OR_PROMPT_RE.test(p) && !isQuoteBlock(p) && !ORPHAN_MEDIA_OR_COLON_RE.test(p)
      );
      const segs = segmentLongTextJs(goodParas.join("\n\n"));
      if (segs.length === 0) {
        droppedCount += 1;
        dropReasons.long_doc_no_clean_blocks = (dropReasons.long_doc_no_clean_blocks || 0) + 1;
        if (droppedSamples.length < 15) {
          droppedSamples.push({ index: idx, reason: "long_doc_no_clean_blocks", preview: rawPreview });
        }
        continue;
      }
      units = segs.map((seg) => ({ ...itemObj, text: seg }));
    }

    for (const unit of units) {
      const unitPreview = String(unit.text ?? "").replace(/\s+/g, " ").trim().slice(0, 90);
      const res = cleanSingleSample(unit, opts);
      if (!res.ok) {
        droppedCount += 1;
        dropReasons[res.reason] = (dropReasons[res.reason] || 0) + 1;
        if (droppedSamples.length < 15) {
          droppedSamples.push({ index: idx, reason: res.reason, preview: unitPreview || rawPreview });
        }
        continue;
      }

      const dedupeKey = res.text.slice(0, 72).toLowerCase().replace(/\s+/g, " ");
      if (seenPrefixes.has(dedupeKey)) {
        droppedCount += 1;
        dropReasons.duplicate = (dropReasons.duplicate || 0) + 1;
        if (droppedSamples.length < 15) {
          droppedSamples.push({ index: idx, reason: "duplicate", preview: unitPreview || rawPreview });
        }
        continue;
      }
      seenPrefixes.add(dedupeKey);

      cleaned.push({
        text: res.text,
        words: res.words,
        chars: res.chars,
      });
    }
  }

  return {
    cleaned,
    inputCount: list.length,
    keptCount: cleaned.length,
    droppedCount,
    dropReasons,
    droppedSamples,
  };
}
