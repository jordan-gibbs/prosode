"""Prosode Zero-Orphan Cleanroom Preprocessor, 1-to-1 Voice Translator Prompts & 2026 Zero-Tell Guards.

Shared by both Daytona training jobs (1x H200 / H100) and Daytona multi-LoRA inference (1x L40S / H100).
Intentionally keeps heavy GPU imports (torch / transformers) optional so it can run on
lightweight CPU containers, CI tests, and edge preprocessing jobs.

Proven Cond D+ Anti-Copy 1-to-1 Translator Recipe enforced here:
  1. Pure Pre-RLHF base models ONLY (`Qwen/Qwen3.5-9B-Base`, `google/gemma-4-E4B`) — never `-it`/`-Instruct`.
  2. Zero-Orphan Cleanroom: preserve inline factual URLs inside real sentences while stripping quote blocks,
     pasted AI examples, bare link-only promo/CTA lines, newsletter/subscribe footers, em-dashes/curly quotes,
     conversational reply openers, and any sample referencing missing images/screenshots/videos/tables or
     ending with a dangling colon.
  3. Cond D+ Hybrid Multi-View Prompts (65% Anti-Copy AI-Divergent 1-to-1 Translation + 35% Exhaustive
     Telegraphic Lossless Facts) + legacy `build_prompt` compatibility + 32,768-token context budget guard.
  4. Clean decoding (`damp_strength=0.0`, NO AntiPeak) + hard token ban on em-dashes, en-dashes,
     `--`, curly quotes, and Tier-1 AI slop stems + deterministic K=4 Faithfulness & Anti-Copy Guard
     (100% Anchor Recall, hard Zero-Hallucination penalties, 0.22 non-anchor 4-gram anti-copy ceiling,
     length-ratio sanity, and Zero-Tell / orphan / dangling-colon checks).
"""
from __future__ import annotations

import hashlib
import math
import random
import re
from typing import Any

try:
    import torch
    from transformers import LogitsProcessor
except ImportError:  # pragma: no cover - CPU-only environments
    torch = None  # type: ignore[assignment]
    LogitsProcessor = object  # type: ignore[assignment,misc]

# ==============================================================================
# 1. PROVEN MODEL & DECODING CONSTANTS
# ==============================================================================

DEFAULT_BASE_MODEL = "Qwen/Qwen3.5-9B-Base"
ALLOWED_PURE_BASE_MODELS: tuple[str, ...] = (
    "Qwen/Qwen3.5-9B-Base",
    "google/gemma-4-E4B",
)
MAX_MODEL_LEN = 32768
V2_TRANSLATOR_RECIPE = "translator_1to1_d_plus_v1"
HUMAN_FAITHFUL_V3_RECIPE = "human_faithful_v3"
PROSODE_V2_RECIPE = "prosode_v2_pure_user"
PROSODE_V2_1_RECIPE = "prosode_v2_1_pure_deep"
PROSODE_V2_2_RECIPE = "prosode_v2_2_pure_balanced"
PROSODE_V3_RECIPE = "prosode_v3_humanbase_pure"
PROSODE_V3_2_RECIPE = "prosode_v3_humanbase_v2"
HEAVY_V1_RECIPE = "heavy_v1_think"
TRANSLATOR_RECIPE_VERSION = PROSODE_V3_2_RECIPE
MODERN_FAITHFUL_RECIPES: tuple[str, ...] = (PROSODE_V3_2_RECIPE, PROSODE_V3_RECIPE, PROSODE_V2_2_RECIPE, PROSODE_V2_1_RECIPE, PROSODE_V2_RECIPE, HUMAN_FAITHFUL_V3_RECIPE, HEAVY_V1_RECIPE)

SYS_NATIVE_ANTISLOP_V2 = (
    "You are a writing engine. Given raw notes, a dense outline, or a source draft, along with a "
    "voice description and rough length band, think inside <think>...</think> about the facts, "
    "non-linear angle, voice cadence, and style rules, then close </think> and output ONLY the finished prose "
    "in the same language as the input.\n\n"
    "THINKING PROTOCOL:\n"
    "- Audit every concrete fact, entity, number, and direct quotation from the input so nothing is dropped, invented, softened, or inverted.\n"
    "- Never invent unstated facts, numbers, quotes, or personal anecdotes not present in the input.\n"
    "- Preserve direct quotations verbatim character-for-character and keep the writer's original conclusion strength intact.\n"
    "- Plan paragraph order and uneven paragraph lengths without marching through the input point-by-point.\n"
    "- If the input is a polished draft or dense outline, deliberately dismantle its boilerplate sentence order, transitions, and rhetorical templates.\n"
    "- NEVER count words (no word numbering) and NEVER write out draft sentences inside <think>; keep <think> to a concise structured plan (~150-400 words), then close </think> immediately.\n\n"
    "STYLE DISCIPLINE (HUMANIZER RUBRIC):\n"
    "- Zero negative parallelisms (\"not X, but Y\", \"isn't X; it's Y\", \"not just X, but Y\", \"rather than X, it is Y\"). State the mechanism directly.\n"
    "- Zero copula avoidance: use plain \"is\" / \"are\" (or the target language's plain equivalent) instead of \"serves as\", \"operates as\", \"stands as\", \"functions as\", \"represents\", or \"marks\".\n"
    "- Zero superficial -ing participial tack-ons (\", facilitating...\", \", underscoring...\", \", highlighting...\", \", reflecting...\", \", ensuring...\", \", demonstrating...\").\n"
    "- Zero staged run-ups, pseudo-profound sayings, or dramatic one-liner closers (\"At its core\", \"At their cores\", \"Here's the thing\", \"Honestly?\", \"Ultimately, the choice depends on...\", \"Let that sink in.\").\n"
    "- Zero inflated significance (\"pivotal\", \"revolutionary\", \"transformative\", \"unprecedented\", \"game-changer\").\n"
    "- Zero em-dashes (\u2014) or en-dashes (\u2013), zero rule-of-three rhetorical triads, and zero symmetric intro -> tidy points -> neat summary wrap-up templates.\n"
    "- Start directly on the first concrete fact and end cleanly on the last fact: zero meta-writing about the writing itself (no \"Note:\", \"The answer is:\", \"Here's the truth:\"), zero throat-clearing intros, zero empty wrap-up or moral-of-the-story outros that add no new facts, and no unprompted colons or semicolons.\n"
    "- Zero corporate/AI filler (\"fundamentally\", \"crucial\", \"delve\", \"landscape\", \"leverage\", \"tapestry\", \"underscore\", \"ideal fit\", \"uniquely suited\", \"in today's\", \"seamlessly\", \"testament to\").\n"
    "- Never copy source phrasing verbatim; compose naturally in the target voice's real POV, rhythm, and language."
)


def heavy_length_band(target_words: int, lang: str = "en") -> str:
    w = max(15, int(target_words or 180))
    if lang == "fr":
        if w <= 125:
            return "court (1-2 paragraphes)"
        if w <= 235:
            return "moyen (2-3 paragraphes)"
        if w <= 355:
            return "assez long (3-4 paragraphes)"
        return "long (4-5 paragraphes)"
    if w <= 125:
        return "short (1-2 brief paragraphs)"
    if w <= 235:
        return "medium (2-3 paragraphs)"
    if w <= 355:
        return "medium-long (3-4 paragraphs)"
    return "long (4-5 paragraphs)"


def detect_heavy_prompt_lang(text: str) -> str:
    s = (text or "").strip()
    if not s:
        return "en"
    low = s.lower()
    if re.search(r"[\u3040-\u30ff\u4e00-\u9fff]", s):
        return "ja"
    fr_hits = len(re.findall(r"\b(?:les|des|une|dans|pour|avec|mais|sans|plus|sont|nous|vous|equipes?|francais|cette)\b", low))
    if fr_hits >= 3:
        return "fr"
    de_hits = len(re.findall(r"\b(?:und|der|die|das|nicht|mit|eine|einer|fuer|aber|sind|wird|auch)\b", low))
    if de_hits >= 3:
        return "de"
    es_hits = len(re.findall(r"\b(?:los|las|una|para|pero|como|mas|esta|estos|cuando|sobre|entre)\b", low))
    if es_hits >= 3:
        return "es"
    return "en"


_PUBLIC_AUDIENCE_FMTS: frozenset[str] = frozenset({
    "post", "article", "essay", "blog", "x_post", "reddit", "newsletter",
    "announcement", "linkedin", "docs", "documentation", "reference",
    "reference_doc", "guide", "technical", "prose", "title", "subtitle", "tagline",
})
_DIRECT_AUDIENCE_FMTS: frozenset[str] = frozenset({
    "email", "email_reply", "cold_email", "dm", "reply", "support_reply", "message",
})
_DIRECT_FREEFORM_AUDIENCE_RE = re.compile(
    r"\b(?:client|clients|customer|customers|recipient|recipients|prospect|prospects|"
    r"1-on-1|1:1|direct|dm|email|reply|inbox|personally)\b",
    re.IGNORECASE,
)
_VALID_TENSES: frozenset[str] = frozenset({"auto", "past", "present", "future"})
_VALID_REGISTERS: frozenset[str] = frozenset({"auto", "casual", "plain", "technical", "formal"})


def normalize_audience(audience: str | None) -> str:
    raw = re.sub(r"\s+", " ", str(audience or "")).strip()[:120]
    if not raw:
        return "auto"
    low = raw.lower()
    if low in ("auto", "public", "direct", "team"):
        return low
    return raw


def resolve_effective_audience(audience: str | None, fmt: str | None = None) -> str:
    norm = normalize_audience(audience)
    if norm != "auto":
        return norm
    fmt_low = (fmt or "").strip().lower()
    if fmt_low in _DIRECT_AUDIENCE_FMTS:
        return "direct"
    if fmt_low in _PUBLIC_AUDIENCE_FMTS:
        return "public"
    return "auto"


def is_public_audience(eff_audience: str | None) -> bool:
    norm = normalize_audience(eff_audience)
    if norm == "public":
        return True
    if norm in ("auto", "direct", "team"):
        return False
    return not bool(_DIRECT_FREEFORM_AUDIENCE_RE.search(norm))


def normalize_tense(tense: str | None) -> str:
    low = str(tense or "").strip().lower()
    return low if low in _VALID_TENSES else "auto"


def normalize_register(register: str | None) -> str:
    low = str(register or "").strip().lower()
    return low if low in _VALID_REGISTERS else "auto"


def normalize_goal(goal: str | None) -> str:
    return re.sub(r"\s+", " ", str(goal or "")).strip()[:200]


def build_control_prompt_lines(
    *,
    person: str = "auto",
    audience: str = "auto",
    tense: str = "auto",
    goal: str | None = None,
    register: str = "auto",
    fmt: str | None = None,
    source_text: str = "",
    lang: str = "en",
    reinforced_violations: list[str] | set[str] | None = None,
) -> list[str]:
    """Build explicit POV / Audience / Tense / Goal / Register conditioning lines shared by Standard 9B and Heavy 35B."""
    eff_person = (person or "auto").strip().lower()
    eff_audience = resolve_effective_audience(audience, fmt)
    eff_tense = normalize_tense(tense)
    eff_goal = normalize_goal(goal)
    eff_register = normalize_register(register)
    eff_lang = (lang or "en").strip().lower()
    reinf = set(reinforced_violations or ())
    lines: list[str] = []

    if eff_lang == "fr":
        if eff_person == "none":
            lines.append("Point de vue : ecrire strictement a la troisieme personne (jamais je, nous, notre).")
        elif eff_person == "we":
            lines.append("Point de vue : ecrire a la premiere personne du pluriel (nous/notre) ; ne jamais utiliser je, moi ou mon.")
        elif eff_person == "i":
            lines.append("Point de vue : ecrire a la premiere personne du singulier (je/mon/ma/mes) ; ne jamais utiliser nous ou notre.")
        if eff_audience == "public":
            lines.append("Public : texte public (pas un email client) ; ne jamais s'adresser directement au destinataire avec tu/vous si absent des faits.")
        elif eff_audience == "direct":
            lines.append("Public : message direct en 1-a-1 au destinataire.")
        elif eff_audience == "team":
            lines.append("Public : mise a jour interne pour l'equipe.")
        elif eff_audience != "auto":
            if is_public_audience(eff_audience):
                lines.append(f"Public : {eff_audience}. Texte public ; ne pas transformer les faits en email client.")
            else:
                lines.append(f"Public : {eff_audience}.")
        if eff_tense == "past":
            lines.append("Temps : ecrire au passe de facon coherente.")
        elif eff_tense == "present":
            lines.append("Temps : ecrire au present de facon coherente.")
        elif eff_tense == "future":
            lines.append("Temps : ecrire au futur pour les actions prevues.")
        if eff_goal:
            lines.append(f"Objectif : {eff_goal}")
        if eff_register != "auto":
            lines.append(f"Registre : {eff_register}.")
        return lines

    if eff_person == "none":
        lines.append("POV: Write strictly in third person; never use I, me, my, we, our, or us.")
    elif eff_person == "we":
        lines.append("POV: Write in first-person plural (we/our); never use I, me, or my.")
    elif eff_person == "i":
        lines.append("POV: Write in first-person singular (I/me/my); never use we, our, or us.")

    src_has_you = bool(source_text and _SECOND_PERSON_RE.search(re.sub(r'["\u201c][^"\u201d\n]{1,300}["\u201d]', " ", source_text)))
    if eff_audience == "public":
        if not src_has_you:
            lines.append(
                "Audience: Public post (not a client email). Do not address a specific client or recipient as 'you'/'your' (never rewrite facts into 'your <thing>')."
            )
        else:
            lines.append("Audience: Public readership.")
    elif eff_audience == "direct":
        lines.append("Audience: Direct 1-to-1 message to the recipient.")
    elif eff_audience == "team":
        lines.append("Audience: Internal team update.")
    elif eff_audience != "auto":
        if is_public_audience(eff_audience) and not src_has_you:
            lines.append(
                f"Audience: {eff_audience}. Do not address a specific client or recipient as 'you'/'your' (never rewrite facts into 'your <thing>')."
            )
        else:
            lines.append(f"Audience: {eff_audience}.")

    if eff_tense == "past":
        lines.append("Tense: Write in simple past tense (moved, built, bought); avoid present-perfect lead-ins (I've, has) unless stated.")
    elif eff_tense == "present":
        lines.append("Tense: Write in present tense; avoid shifting into past-tense narrative.")
    elif eff_tense == "future":
        lines.append("Tense: Write in future tense for planned actions.")

    if eff_goal:
        lines.append(f"Goal: {eff_goal}")
    if eff_register != "auto":
        lines.append(f"Register: {eff_register}.")

    if reinf:
        rem_parts: list[str] = []
        if "person_mismatch" in reinf:
            if eff_person == "i":
                rem_parts.append("strictly use I/me/my only with ZERO we/our/us")
            elif eff_person == "we":
                rem_parts.append("strictly use we/our only with ZERO I/me/my")
            elif eff_person == "none":
                rem_parts.append("strictly third-person only with ZERO I/me/my/we/our/us")
        if "audience_mismatch" in reinf:
            rem_parts.append("public readership with ZERO 'you'/'your' client address")
        if "tense_mismatch" in reinf or "tense_clash" in reinf:
            if eff_tense == "past":
                rem_parts.append("simple past tense only (no 'I've' or 'has' with past timeframes)")
            elif eff_tense == "present":
                rem_parts.append("present tense only")
            else:
                rem_parts.append("avoid combining present-perfect ('I've ...') with past-time anchors ('X years ago')")
        if rem_parts:
            lines.append("Hard constraints: " + "; ".join(rem_parts) + ".")
    return lines


def build_heavy_native_prompt(
    tokenizer: Any,
    *,
    input_text: str,
    voice_description: str,
    target_words: int,
    input_kind: str = "dense_outline",
    person: str = "auto",
    audience: str = "auto",
    tense: str = "auto",
    goal: str | None = None,
    register: str = "auto",
    fmt: str | None = "post",
    no_anecdotes: bool | None = None,
    context: str | None = None,
    glossary: dict[str, str] | list[str] | str | None = None,
    lang: str | None = None,
    reinforced_violations: list[str] | set[str] | None = None,
) -> str:
    eff_lang = (lang or detect_heavy_prompt_lang(input_text)).strip().lower()
    band = heavy_length_band(target_words, lang=eff_lang)
    ctx_block = f"Background context:\n{context.strip()[:6000]}\n\n" if (context and context.strip()) else ""
    gl_txt = format_glossary_block(glossary) if glossary else ""
    gl_block = f"{gl_txt}\n\n" if gl_txt else ""
    ctrl_lines = build_control_prompt_lines(
        person=person,
        audience=audience,
        tense=tense,
        goal=goal,
        register=register,
        fmt=fmt,
        source_text=input_text,
        lang=eff_lang,
        reinforced_violations=reinforced_violations,
    )
    ctrl_block = "".join(f"{ln}\n" for ln in ctrl_lines)

    if eff_lang == "fr":
        anec_line = (
            "Contrainte : n'ajouter aucune anecdote personnelle ni experience vecue non mentionnee dans les faits.\n"
            if no_anecdotes is True
            else ""
        )
        hdr = (
            "Brouillon source a reecrire entierement depuis zero dans cette voix (conserver tous les faits, chiffres et citations ; casser les listes numerotees, les titres avec deux-points, les transitions IA comme 'En bref' ou 'Premierement', et ne jamais reutiliser de suites de 4 mots de la source hors noms propres et chiffres) :"
            if input_kind == "ai_draft_rewrite"
            else (
                "Notes factuelles brutes (rediger une prose naturelle et fluide dans la voix cible sans recopier ni coller les formulations mot a mot ; conserver chaque fait et chiffre) :"
                if input_kind == "dense_outline"
                else "Faits :"
            )
        )
        user_msg = (
            f"Voix : {voice_description}\nLongueur : {band}\n{ctrl_block}{anec_line}{ctx_block}{gl_block}{hdr}\n{input_text.strip()}\n\n"
            "Planifie brievement dans <think> (sans compter les mots ni rediger de brouillon), ferme </think>, puis ecris le texte final en francais."
        )
    else:
        anec_line = (
            "Constraint: Do not add personal anecdotes, first-person stories, or unstated personal experiences.\n"
            if no_anecdotes is True
            else ""
        )
        hdr = (
            "Source draft to completely rewrite from scratch into the target voice (preserve every concrete fact, number, and direct quote, but completely dismantle sentence order, numbered lists, colon labels, and AI transitions like 'In short,'/'First,'/'Regarding'; reuse zero 4-word phrasing runs except proper nouns and numbers):"
            if input_kind == "ai_draft_rewrite"
            else (
                "Raw factual notes (compose fresh natural prose in the target voice; do NOT stitch or copy input phrases verbatim, keep every exact fact and number):"
                if input_kind == "dense_outline"
                else "Facts:"
            )
        )
        user_msg = (
            f"Voice: {voice_description}\nLength: {band}\n{ctrl_block}{anec_line}{ctx_block}{gl_block}{hdr}\n{input_text.strip()}\n\n"
            "Plan concisely inside <think> (no word counting, no draft sentences), close </think>, then write the finished piece."
        )
    return tokenizer.apply_chat_template(
        [{"role": "system", "content": SYS_NATIVE_ANTISLOP_V2}, {"role": "user", "content": user_msg}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=True,
    )

DEFAULT_DECODE_CONFIG: dict[str, Any] = {
    "temperature": 0.88,
    "min_p": 0.045,
    "repetition_penalty": 1.03,
    "frequency_penalty": 0.04,
    "damp_strength": 0.0,  # Law 4: NO AntiPeak distortion!
    "num_candidates": 6,   # K=6 Faithfulness + Zero-Hallucination + Human-Zone guard
    "max_model_len": MAX_MODEL_LEN,
}

VOICE_PRE2022 = (
    "Clear Informative Editorial "
    "(verified human cadence, concrete, understated)"
)

SYS_CHOPPY_LOSSLESS_NOTES = (
    "Extract choppy, ungrammatical shorthand fact bullets covering EVERY concrete event, action, object, "
    "sensory detail, number, dollar figure, percentage, URL, @handle, name, and claim in the text.\n"
    "CRITICAL RULES:\n"
    "- Start every line with '- '.\n"
    "- Scale bullet count to passage length (3-6 bullets for short posts; 8-18 bullets for 120-260 word essays or scenes — NEVER omit later sentences or details).\n"
    "- Keep each bullet a blunt, stripped-down shorthand fragment (5 to 14 words) — NEVER polished sentences, NEVER transitions.\n"
    "- Strip out fancy adjectives, corporate idioms, and AI cliches (rewrite them in plain raw words), while keeping every factual action, subject/object, and concrete detail intact.\n"
    "- Preserve EVERY exact number, dollar amount, percentage, timeframe, URL, @handle, and product/person name.\n"
    "- Write every bullet in the SAME language as the input text (never translate).\n"
    "- Zero em-dashes, zero curly quotes, zero preamble or commentary."
)

SPARSE_NOTE_SYSTEM_PROMPT = (
    "Extract 3 to 6 VERY SHORT choppy raw factual notes (4 to 9 words per bullet) from the text.\n"
    "Start each line with '- '. Use terse shorthand phrases, NOT full polished sentences. "
    "Use plain 'and' instead of '+'. Keep exact names, products, numbers, and claim direction accurate. "
    "Zero em-dashes, zero curly quotes."
)

SYS_AI_DIVERGENT = (
    "Rewrite the text below into stiff, formal, corporate-AI analytical prose while preserving 100% of the facts.\n"
    "ANTI-COPY RULES (CRITICAL):\n"
    "- You MUST completely restructure EVERY sentence: change sentence boundaries, merge or split clauses, "
    "change active/passive voice, and use formal analytical framing (e.g. 'According to the analysis', "
    "'Furthermore', 'Consequently', 'It should be noted that').\n"
    "- NEVER reuse 4 or more consecutive words from the original text EXCEPT exact proper nouns, "
    "product names, URLs, @handles, and numbers.\n"
    "- Preserve EVERY SINGLE fact, number, dollar figure, percentage, date, URL, @handle, person, company, "
    "and product name with 100% accuracy. Invent NOTHING and drop NOTHING.\n"
    "- Keep roughly similar word count. Output ONLY the rewritten prose."
)

SYS_TELEGRAPHIC_LOSSLESS = (
    "Convert the text below into an EXHAUSTIVE, 100% lossless list of choppy NON-SENTENTIAL telegraphic "
    "fact fragments.\n"
    "CRITICAL RULES:\n"
    "- Start every line with '- '.\n"
    "- Write terse 4-to-12 word shorthand notes (e.g. '- Qwen3.5-9B-Base LoRA r=16 alpha=32; 0.0 damp avoids paraphrase flag').\n"
    "- NEVER copy full sentences or prose clauses verbatim from the original text.\n"
    "- Capture EVERY SINGLE fact, number, dollar amount, percentage, date, URL, @handle, name, product, and caveat.\n"
    "- Drop NOTHING and invent NOTHING. Zero em-dashes."
)

_FORBIDDEN_RLHF_SUFFIX_RE = re.compile(
    r"(?:[-_/](?:it|instruct|chat|rlhf|dpo|sft|aligned)\b)",
    re.IGNORECASE,
)


def validate_pure_base_model(model_id: str) -> str:
    """Enforce Law 1: Pure Pre-RLHF base models ONLY (never -it / -Instruct / -Chat)."""
    mid = (model_id or "").strip()
    if not mid:
        return DEFAULT_BASE_MODEL
    if _FORBIDDEN_RLHF_SUFFIX_RE.search(mid):
        raise ValueError(
            f"Rejected RLHF/instruct model '{mid}'. "
            f"Prosode requires pure pre-RLHF base checkpoints only (e.g. {', '.join(ALLOWED_PURE_BASE_MODELS)})."
        )
    return mid


def recommended_upsample_factor(n_clean_samples: int) -> int:
    """Return proven voice upsampling factor vs 400 Pre-2022 foundation passages.

    3x for smaller sets (<200 samples), 2x for larger sets (>=200 samples).
    """
    return 3 if n_clean_samples < 200 else 2


# ==============================================================================
# 2. ZERO-ORPHAN CLEANROOM PREPROCESSOR
# ==============================================================================

_FOOTER_PATTERNS: list[str] = [
    r"^thanks for reading\b",
    r"^if you enjoyed this\b",
    r"^subscribe to my\b",
    r"^subscribe (?:here|now|below|for free)\b",
    r"^sign up for\b",
    r"^join my newsletter\b",
    r"^join \d[\d,+]*\+? (?:readers|subscribers|founders)\b",
    r"^follow me on\b",
    r"^clap if you\b",
    r"^want more\?",
    r"^check out my\b",
    r"^free newsletter\b",
    r"^here'?s? a link to\b",
    r"^affiliate link\b",
    r"^disclosure\s*:",
    r"^note:\s*this (?:article|post) contains affiliate\b",
    r"^more from\b",
    r"^read more (?:from|at)\b",
    r"^published in\b",
    r"^\d[\d,]*\s+followers\b",
    r"^get an email whenever\b",
    r"^unsubscribe\b",
    r"^share this post\b",
    r"^liked this\?\s*(?:repost|retweet|subscribe|share)\b",
]
_FOOTER_RE = re.compile("|".join(_FOOTER_PATTERNS), re.IGNORECASE)

_AI_SNIPPET_PATTERNS: list[str] = [
    r"^(?:prompt|chatgpt|gpt-?4o?|gpt-?5|claude|gemini|llm|output|response|system prompt|user prompt|assistant)\s*:",
    r"^```",
    r'^["\u201c](?:act as|you are an? |ignore previous|write a |summarize the following)',
    r"^here(?:'s|\u2019s|\s+is) (?:a|the) (?:prompt|example output|chatgpt response|claude response|ai output|ai response)\b",
    r"(?:chatgpt|claude|gpt-?4|the ai|the model) (?:came back with|responded|replied|wrote|generated|outputted)\b",
    r"(?:came back with this|responded like this|responded as such|this is the output|is the code.*wondering|section from the book is here|looks like this|shown below|as follows)\s*:\s*$",
]
_AI_SNIPPET_RE = re.compile("|".join(_AI_SNIPPET_PATTERNS), re.IGNORECASE)

# Any sample referencing missing screenshots/images/videos/tables/charts
# NOTE: Dangling trailing colon is checked separately by `has_dangling_colon()` on the
# final non-empty line of the ENTIRE sample (never internal lead-in paragraphs).
_ORPHAN_REF_PATTERNS: list[str] = [
    r"[\U0001f447\U0001f9f5]",  # 👇 🧵
    r"\b(?:look at this|watch this|check this out|see this)\b",
    r"\b(?:in this|in the|see the|from the|above|below)\s+(?:video|clip|photo|picture|image|screenshot|chart|graph|table|diagram|slide|figure|embed|recording|gif|attachment)\b",
    r"\b(?:this|the)\s+(?:screenshot|chart|graph|table|diagram|image|photo|video)\s+(?:above|below|here|shows|illustrates)\b",
    r"\b(?:screenshot|image|photo|video|chart|graph|table|diagram|figure|code)\s+(?:above|below|attached)\b",
    r"\b(?:as shown|as seen|pictured)\s+(?:above|below|here|in the (?:image|screenshot|chart|graph|table|video|figure|diagram))\b",
    r"\bhere(?:'s|\u2019s|\s+is)\s+(?:a|the)\s+(?:video|screenshot|chart|graph|table|image|photo|code|demo|clip)\b",
    r"\b(?:pic\.twitter|thread below|link below|link in bio|see thread|swipe left|swipe through)\b",
]
_ORPHAN_REF_RE = re.compile("|".join(_ORPHAN_REF_PATTERNS), re.IGNORECASE)

# Conversational reply openers that depend on an unseen parent post/message
_REPLY_OPENER_RE = re.compile(
    r"^(?:"
    r"same"
    r"|i\s+(?:totally\s+|completely\s+|strongly\s+|fully\s+)?agree"
    r"|(?:totally|completely|hard|100%)\s+agree"
    r"|agreed"
    r"|exactly"
    r"|100%\s*(?:this|agree|true)?"
    r"|this\s+is\s+so\s+true"
    r"|so\s+true"
    r"|couldn(?:'t|\u2019t)\s+agree\s+more"
    r"|fair\s+point"
    r"|good\s+point"
    r"|great\s+point"
    r"|yep|yup|yeah|yes|true|right"
    r"|haha|lol|lmao"
    r")(?:\s*[!.,;:\u2014\u2013-]+\s*|\s+$)",
    re.IGNORECASE,
)

# Pure short reactions even without trailing comma
_PURE_REPLY_FRAGMENT_RE = re.compile(
    r"^(?:same|agreed|exactly|this|100%|so true|totally|yep|yup|yeah|true|facts|spot on|well said|love this|great point|fair point)[!.?\s]*$",
    re.IGNORECASE,
)


# Bare link-only promo / CTA lines (dropped; inline factual URLs inside real sentences are preserved!)
_BARE_LINK_PROMO_RE = re.compile(
    r"^(?:"
    r"https?://\S+"
    r"|(?:link|url|read more|check it out|learn more|sign up|subscribe|join here|join now|"
    r"grab it|get it here|full post|full article|watch here|see more|click here|try it|try it here|"
    r"source|download|more info|details)\s*[-:|]?\s*https?://\S+"
    r")(?:\s+https?://\S+)*\s*$",
    re.IGNORECASE,
)


def detox_dashes_and_quotes(text: str) -> str:
    """Cleanly remove em-dashes, en-dash parentheticals, double hyphens, and curly quotes.

    Preserves inline `https?://...` URLs verbatim so dashes/slashes inside factual URLs are never mangled.
    """
    t = text
    # Temporarily shield inline URLs from punctuation normalization
    saved_urls: list[str] = []

    def _stash_url(m: re.Match[str]) -> str:
        idx = len(saved_urls)
        saved_urls.append(m.group(0))
        return f"\x00URL{idx}\x00"

    t = re.sub(r"https?://[^\s)\]>\"'\u201c\u201d]+", _stash_url, t)
    # Normalize curly quotes & apostrophes to clean ASCII
    t = (
        t.replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2018", "'")
        .replace("\u2019", "'")
        .replace("\u00a0", " ")
    )
    # Numeric ranges using en/em-dash: 10–20 -> 10-20
    t = re.sub(r"(\d)\s*[\u2013\u2014]\s*(\d)", r"\1-\2", t)
    # Paired parenthetical em/en-dashes: "X — parenthetical — Y" -> "X, parenthetical, Y"
    t = re.sub(
        r"\s*[\u2014\u2013]\s*([^.\n\u2014\u2013]{3,90}?)\s*[\u2014\u2013]\s*",
        r", \1, ",
        t,
    )
    # Single remaining em-dash or spaced en-dash
    t = re.sub(r"\s*[\u2014]\s*([A-Z])", r". \1", t)
    t = re.sub(r"\s*[\u2014]\s*", ", ", t)
    t = re.sub(r"\s+[\u2013]\s+", ", ", t)
    t = t.replace("\u2013", "-")
    # Double hyphens used as dashes
    t = re.sub(r"\s+--\s+", ", ", t)
    t = re.sub(r"(?<!-)--(?!-)", ", ", t)
    # Tidy double punctuation and repeated spaces (preserving newlines)
    t = re.sub(r",\s*,", ",", t)
    t = re.sub(r"\.\s*,", ".", t)
    t = re.sub(r"[ \t]{2,}", " ", t)
    for idx, url in enumerate(saved_urls):
        t = t.replace(f"\x00URL{idx}\x00", url)
    return t.strip()


def _is_leading_pull_quote(text: str) -> bool:
    """Return True if text begins with a blockquote/pull-quote (ignoring short leading quoted titles like '"Porch Screen" pairs...')."""
    s = (text or "").strip()
    if not s or s[0] not in ('"', "\u201c", "'", "\u2018", ">"):
        return False
    if s[0] == ">":
        return True
    m = re.match(r'^(?:"([^"\n]*)"|\u201c([^\u201d\n]*)\u201d|\'([^\'\n]*)\'|\u2018([^\u2019\n]*)\u2019)([\s\S]*)$', s)
    if not m:
        return True
    inner = (m.group(1) or m.group(2) or m.group(3) or m.group(4) or "").strip()
    rest = (m.group(5) or "").strip()
    if len(rest) >= 20 and len(inner) <= 65 and (len(inner) / max(len(s), 1)) < 0.35:
        return False
    return True


def is_quote_block(text: str) -> bool:
    """Detect customer/executive testimonial or pull-quote blocks (using properly paired quotes)."""
    t = text.strip()
    if not t:
        return True
    if _is_leading_pull_quote(t):
        return True
    paras = [p.strip() for p in t.split("\n\n") if p.strip()]
    quoted_paras = sum(1 for p in paras if p and _is_leading_pull_quote(p))
    if paras and (quoted_paras / len(paras)) >= 0.45:
        return True
    # Match properly paired quotes sequentially so short quoted song/book titles (<25 chars)
    # never bridge across unquoted author prose between two separate quotes.
    quoted_chars = 0
    for m in re.finditer(r'"([^"\n]*)"|\u201c([^\u201d\n]*)\u201d', t):
        inner = m.group(1) if m.group(1) is not None else (m.group(2) or "")
        if len(inner) >= 25:
            quoted_chars += len(m.group(0))
    if quoted_chars / max(len(t), 1) > 0.55:
        return True
    return False


def strip_markdown_and_html_quotes(text: str) -> str:
    """Remove HTML blockquotes/pre blocks, fenced code blocks, and markdown `>` quote lines."""
    t = text
    t = re.sub(r"<blockquote\b[^>]*>.*?</blockquote>", "\n", t, flags=re.IGNORECASE | re.DOTALL)
    t = re.sub(r"<pre\b[^>]*>.*?</pre>", "\n", t, flags=re.IGNORECASE | re.DOTALL)
    t = re.sub(r"```[\s\S]*?```", "\n", t)
    # Remove markdown blockquote lines
    kept_lines = [ln for ln in t.splitlines() if not re.match(r"^\s*>", ln)]
    t = "\n".join(kept_lines)
    # Strip remaining basic HTML tags cleanly
    t = re.sub(r"</?(?:p|div|br|li|h[1-6]|span|strong|em|a|b|i)\b[^>]*>", " ", t, flags=re.IGNORECASE)
    return t.strip()


def strip_reply_opener(text: str) -> tuple[str, bool]:
    """Strip conversational reply openers ('Same,', 'I agree,', leading @mentions).

    Returns (cleaned_text, had_reply_opener).
    """
    t = text.strip()
    changed = False
    # Strip leading @mentions (e.g. "@alice @bob ...")
    new_t = re.sub(r"^(?:@\w+\s+)+", "", t).strip()
    if new_t != t:
        t = new_t
        changed = True
    # Strip leading reply openers repeatedly (e.g. "Yeah, I agree, ...")
    for _ in range(3):
        m = _REPLY_OPENER_RE.match(t)
        if not m:
            break
        t = t[m.end() :].strip()
        changed = True
    if changed and t and t[0].islower():
        t = t[0].upper() + t[1:]
    return t, changed


def is_ai_paste_or_prompt(text: str) -> bool:
    """Detect pasted AI prompts/outputs inside user writing."""
    for para in [p.strip() for p in re.split(r"\n+", text) if p.strip()]:
        if _AI_SNIPPET_RE.search(para):
            return True
    return False


def is_newsletter_cta(text: str) -> bool:
    """Detect newsletter subscribe CTAs, affiliate disclosures, and boilerplate footers."""
    t = text.strip()
    if not t:
        return True
    return bool(_FOOTER_RE.search(t))


def has_dangling_colon(text: str) -> bool:
    """Return True if the final non-empty line of the entire sample ends with a bare colon."""
    lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
    if not lines:
        return False
    return bool(re.search(r":\s*$", lines[-1]))


def has_orphan_reference(text: str) -> tuple[bool, str | None]:
    """Check for missing screenshots/images/videos/tables/charts or a dangling trailing colon on the final line."""
    t = (text or "").strip()
    if not t:
        return True, "empty"
    if has_dangling_colon(t):
        return True, "dangling_colon"
    m = _ORPHAN_REF_RE.search(t)
    if m:
        return True, f"orphan_ref:{m.group(0).strip().lower()[:40]}"
    return False, None


def clean_sample(
    raw_text: str,
    *,
    min_words: int = 12,
    max_words: int = 400,
    is_quote: bool = False,
    has_media: bool = False,
    reject_reply_openers: bool = False,
) -> tuple[bool, str, str]:
    """Run the full Zero-Orphan Cleanroom pipeline on a single user writing sample.

    Returns:
        (kept, reason, cleaned_text)
    """
    if not isinstance(raw_text, str) or not raw_text.strip():
        return False, "empty", ""

    # Quick raw checks BEFORE stripping code/quote blocks so pasted AI dumps are caught
    if is_quote_block(raw_text):
        return False, "quote_block", ""
    if is_ai_paste_or_prompt(raw_text):
        return False, "ai_paste", ""

    # Strip HTML/markdown quotes & code blocks, then normalize paragraphs
    stripped = strip_markdown_and_html_quotes(raw_text)
    if not stripped:
        return False, "quote_or_code_only", ""

    # Filter paragraph-by-paragraph: drop footers/CTAs, pasted AI blocks, bare URLs, quote paragraphs
    raw_paras = [p.strip() for p in re.split(r"\n\s*\n+|\n+", stripped) if p.strip()]
    clean_paras: list[str] = []
    in_footer = False
    for p in raw_paras:
        if is_newsletter_cta(p):
            if len(clean_paras) >= 2:
                in_footer = True
            continue
        if in_footer:
            continue
        if is_ai_paste_or_prompt(p):
            return False, "ai_paste", ""
        if _BARE_LINK_PROMO_RE.match(p):
            continue
        if len(p) >= 2 and p[0] in ('"', "\u201c") and p[-1] in ('"', "\u201d") and effective_word_count(p) >= 12:
            continue
        # Drop lines that contain ONLY URLs/punctuation, but preserve inline factual URLs in real sentences!
        non_url_prose = re.sub(r"https?://\S+", "", p).strip()
        if not non_url_prose or not any(ch.isalpha() for ch in non_url_prose):
            continue
        clean_paras.append(detox_dashes_and_quotes(p))

    if not clean_paras:
        return False, "cta_or_boilerplate_only", ""

    # Strip conversational reply openers on the first paragraph
    first_para, had_reply = strip_reply_opener(clean_paras[0])
    if had_reply and reject_reply_openers:
        return False, "reply_opener", ""
    if _PURE_REPLY_FRAGMENT_RE.match(first_para) or not first_para:
        if len(clean_paras) == 1:
            return False, "reply_opener", ""
        clean_paras = clean_paras[1:]
    else:
        clean_paras[0] = first_para

    text = "\n\n".join(clean_paras).strip()
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = detox_dashes_and_quotes(text)

    # Reject dangling colon ONLY on the final non-empty line of the entire sample
    # (internal lead-in paragraphs followed by a list/next paragraph in the same sample are valid!),
    # plus orphan media/table/screenshot refs anywhere in the sample.
    orphan, why = has_orphan_reference(text)
    if orphan:
        return False, why or "orphan_ref", ""

    if is_quote_block(text):
        return False, "quote_block", ""

    ws_words = text.split()
    wc = effective_word_count(text)
    if wc < min_words:
        return False, "too_short", ""
    if is_quote and wc < 28:
        return False, "short_quote_reaction", ""
    if has_media and wc < 22:
        return False, "short_media_caption", ""
    if sum(1 for w in ws_words if w.startswith(("#", "@"))) / max(wc, 1) > 0.25:
        return False, "tag_spam", ""
    alpha_text = re.sub(r"https?://\S+", " ", text).strip() or text
    min_alpha = 0.50 if is_cjk_heavy(alpha_text) else 0.60
    if sum(c.isalpha() for c in alpha_text) / max(len(alpha_text), 1) < min_alpha:
        return False, "low_alpha_ratio", ""
    if wc > max_words:
        return False, "too_long", ""

    # Anti-slop & dirty-corpus training hygiene (prevents AI-assisted posts & listicle junk poisoning LoRAs)
    dirty_why = detect_dirty_training_sample(text)
    if dirty_why:
        return False, dirty_why, ""

    return True, "ok", text


def _split_oversized_unit(unit: str, *, max_w: int = 260) -> list[str]:
    """Split a single oversized paragraph (>max_w) by single newlines, then sentences, then words."""
    t = (unit or "").strip()
    if not t:
        return []
    if effective_word_count(t) <= max_w:
        return [t]

    # 1. Try single-newline breaks first (e.g. Google Docs / Word pastes with single \n paragraphs)
    lines = [ln.strip() for ln in re.split(r"\n+", t) if ln.strip()]
    if len(lines) > 1:
        out: list[str] = []
        for ln in lines:
            out.extend(_split_oversized_unit(ln, max_w=max_w))
        return out

    # 2. Split by sentence boundaries so prose stays intact and natural
    sents = [s.strip() for s in re.split(r"(?<=[.!?。！？])\s+", t) if s.strip()]
    if len(sents) > 1:
        parts: list[str] = []
        cur: list[str] = []
        cur_w = 0
        for s in sents:
            sw = effective_word_count(s)
            if cur and cur_w + sw > max_w:
                parts.append(" ".join(cur).strip())
                cur = []
                cur_w = 0
            if sw > max_w:
                # Hard word-window fallback for punctuation-free run-ons
                words = s.split()
                for i in range(0, len(words), max_w):
                    parts.append(" ".join(words[i : i + max_w]).strip())
            else:
                cur.append(s)
                cur_w += sw
        if cur:
            parts.append(" ".join(cur).strip())
        return [p for p in parts if p]

    # 3. Last-resort hard word-window split for punctuation-free single-line blocks
    words = t.split()
    if len(words) > max_w:
        return [" ".join(words[i : i + max_w]).strip() for i in range(0, len(words), max_w)]
    return [t]


def _segment_long_text(text: str, *, min_w: int = 110, target_w: int = 185, max_w: int = 260) -> list[str]:
    """Segment a long article (>280w) into clean 110-260 word editorial chunks (handles both \\n\\n and single-\\n pastes)."""
    raw_paras = [p.strip() for p in re.split(r"\n\s*\n+", text) if p.strip()]
    paras: list[str] = []
    for p in raw_paras:
        paras.extend(_split_oversized_unit(p, max_w=max_w))

    blocks: list[str] = []
    buf: list[str] = []
    wc = 0

    def flush(*, allow_short: bool = False) -> None:
        nonlocal buf, wc
        if buf and (wc >= min_w or (allow_short and not blocks and wc >= 12)):
            blocks.append("\n\n".join(buf).strip())
        buf = []
        wc = 0

    for p in paras:
        pw = effective_word_count(p)
        if wc > 0 and (wc + pw > max_w) and wc >= min_w:
            flush()
        elif wc > 0 and (wc + pw > 380):
            # Never let a single buffered chunk exceed clean_sample's 400w cap
            flush(allow_short=True)
        buf.append(p)
        wc += pw
        if wc >= target_w:
            flush()
    flush(allow_short=True)
    return blocks


def clean_corpus(
    raw_samples: list[str | dict[str, Any]],
    *,
    min_words: int = 12,
    segment_long_above: int = 280,
    reject_reply_openers: bool = False,
) -> dict[str, Any]:
    """Clean, segment (if long-form), and deduplicate a list of user writing samples.

    Accepts either plain strings or dicts with `{text, id?, format?, is_quote?, has_media?}`.
    """
    cleaned: list[dict[str, Any]] = []
    reasons: dict[str, int] = {}
    seen: set[str] = set()
    raw_count = len(raw_samples)

    for idx, item in enumerate(raw_samples):
        if isinstance(item, dict):
            raw_txt = str(item.get("text") or item.get("content") or "")
            is_q = bool(item.get("is_quote", False))
            has_m = bool(item.get("has_media", False))
            fmt = str(item.get("format") or "post")
            sample_id = str(item.get("id") or f"sample_{idx:04d}")
            is_voice_edit = item.get("source") == "voice_edit" or sample_id.startswith("edt_")
        else:
            raw_txt = str(item or "")
            is_q = False
            has_m = False
            fmt = "post"
            sample_id = f"sample_{idx:04d}"
            is_voice_edit = False

        # User-approved cloud edits (`voice_edits`) bypass quote_block/CTA/dedup filters so
        # hand-edited samples (e.g. music reviews with quoted song titles/lyrics) and 2x upsampling
        # are preserved faithfully in Gen N+1 training.
        if is_voice_edit:
            edit_txt = detox_dashes_and_quotes(raw_txt).strip()
            edit_wc = effective_word_count(edit_txt)
            if edit_wc < 3:
                reasons["too_short"] = reasons.get("too_short", 0) + 1
                continue
            reasons["ok_voice_edit"] = reasons.get("ok_voice_edit", 0) + 1
            edit_rec: dict[str, Any] = {
                "id": sample_id,
                "format": fmt,
                "words": edit_wc,
                "chars": len(edit_txt),
                "text": edit_txt,
                "source": "voice_edit",
            }
            if isinstance(item, dict):
                edit_note = str(item.get("edit_note") or "").strip()
                if edit_note:
                    edit_rec["edit_note"] = edit_note
                verdict = str(item.get("verdict") or "").strip()
                if verdict:
                    edit_rec["verdict"] = verdict
                ctx_type = str(item.get("context_type") or "").strip()
                if ctx_type:
                    edit_rec["context_type"] = ctx_type
            cleaned.append(edit_rec)
            continue

        # Segment very long articles into paragraph blocks before sample-level validation
        word_est = effective_word_count(raw_txt)
        if word_est > segment_long_above:
            stripped = strip_markdown_and_html_quotes(raw_txt)
            # Pre-clean paragraphs individually (supporting both \n\n and single-\n pastes)
            paras = [p.strip() for p in re.split(r"\n\s*\n+", stripped) if p.strip()]
            if len(paras) == 1 and "\n" in paras[0]:
                paras = [p.strip() for p in re.split(r"\n+", stripped) if p.strip()]
            good_paras = []
            for p in paras:
                if is_newsletter_cta(p) or is_ai_paste_or_prompt(p) or is_quote_block(p):
                    continue
                if _ORPHAN_REF_RE.search(p):
                    continue
                good_paras.append(detox_dashes_and_quotes(p))
            chunks = _segment_long_text("\n\n".join(good_paras))
            if not chunks:
                reasons["long_doc_no_clean_blocks"] = reasons.get("long_doc_no_clean_blocks", 0) + 1
                continue
        else:
            chunks = [raw_txt]

        for c_idx, chunk in enumerate(chunks):
            ok, why, txt = clean_sample(
                chunk,
                min_words=min_words,
                max_words=max(400, segment_long_above + 120),
                is_quote=is_q,
                has_media=has_m,
                reject_reply_openers=reject_reply_openers,
            )
            reasons[why] = reasons.get(why, 0) + 1
            if not ok:
                continue
            dedup_key = hashlib.md5(re.sub(r"\s+", " ", txt[:120].lower()).encode("utf-8")).hexdigest()
            if dedup_key in seen:
                reasons["duplicate"] = reasons.get("duplicate", 0) + 1
                continue
            seen.add(dedup_key)
            rec: dict[str, Any] = {
                "id": f"{sample_id}_{c_idx}" if len(chunks) > 1 else sample_id,
                "format": fmt,
                "words": effective_word_count(txt),
                "chars": len(txt),
                "text": txt,
            }
            if isinstance(item, dict):
                src_tag = str(item.get("source") or "").strip()
                if src_tag:
                    rec["source"] = src_tag
                edit_note = str(item.get("edit_note") or "").strip()
                if edit_note:
                    rec["edit_note"] = edit_note
                ctx_type = str(item.get("context_type") or "").strip()
                if ctx_type:
                    rec["context_type"] = ctx_type
            cleaned.append(rec)

    return {
        "raw_count": raw_count,
        "kept_count": len(cleaned),
        "dropped_count": raw_count - len(cleaned) if raw_count >= len(cleaned) else 0,
        "reasons": reasons,
        "upsample_factor": recommended_upsample_factor(len(cleaned)),
        "samples": cleaned,
    }


def is_clean_pre2022_passage(text: str) -> tuple[bool, str]:
    """Filter strictly Pre-2022 cc_news / c4 human passages (120-240w, >=2 paras, zero boilerplate)."""
    t = detox_dashes_and_quotes(text)
    t = re.sub(r"^[A-Z][A-Z\s,./]{2,35}\((?:Reuters|AP|AFP|Bloomberg)\)\s*[-:]\s*", "", t).strip()
    raw_paras = [p.strip() for p in re.split(r"\n+", t) if len(p.strip().split()) >= 18]
    if len(raw_paras) < 2:
        return False, ""
    picked: list[str] = []
    wc = 0
    for p in raw_paras:
        pl = p.lower()
        if any(
            b in pl
            for b in (
                "http://", "https://", "www.", "@", "subscribe", "newsletter", "copyright",
                "click here", "sign up", "read more", "photo:", "getty", "reuters", "associated press",
            )
        ):
            continue
        if p[0] in ('"', "'", "-", "*", "\u2022") or re.match(r"^\d+\.", p):
            continue
        if has_dangling_colon(p):
            continue
        pw = len(p.split())
        if pw > 130:
            continue
        picked.append(p)
        wc += pw
        if wc >= 135 and len(picked) >= 2:
            break
    if not (120 <= wc <= 240) or len(picked) < 2:
        return False, ""
    out = "\n\n".join(picked)
    if is_quote_block(out) or sum(c.isalpha() for c in out) / max(len(out), 1) < 0.72:
        return False, ""
    return True, out


# ==============================================================================
# 3. ULTRA-SPARSE NOTE HELPERS, PROMPT BUILDER & 32K CONTEXT GUARD
# ==============================================================================

def normalize_sparse_notes(raw_notes: str, fallback_text: str = "", max_bullets: int | None = None) -> str:
    """Normalize raw notes into '- ' bullets with zero em-dashes or '+' shorthand (no arbitrary 8-bullet truncation)."""
    lines = [detox_dashes_and_quotes(ln.strip()) for ln in (raw_notes or "").splitlines() if ln.strip()]
    if max_bullets is not None and max_bullets > 0:
        lines = lines[:max_bullets]
    blines: list[str] = []
    for ln in lines:
        clean_ln = re.sub(r"^\s*[-*\u2022]\s*", "", ln).strip()
        clean_ln = re.sub(r"\s+\+\s+", " and ", clean_ln)
        if clean_ln:
            blines.append(f"- {clean_ln}")
    if blines:
        return "\n".join(blines)
    fb = detox_dashes_and_quotes((fallback_text or "")[:160]).strip()
    return f"- {fb}" if fb else "- concise factual update"


def normalize_telegraphic_facts(raw_notes: str, fallback_text: str = "", max_bullets: int = 24) -> str:
    """Normalize exhaustive Cond D+ telegraphic lossless fact fragments into '- ' lines."""
    lines = [detox_dashes_and_quotes(ln.strip()) for ln in (raw_notes or "").splitlines() if ln.strip()]
    blines: list[str] = []
    for ln in lines[:max_bullets]:
        clean_ln = re.sub(r"^\s*[-*\u2022\d.)]+\s*", "", ln).strip()
        if clean_ln:
            blines.append(f"- {clean_ln}")
    if blines:
        return "\n".join(blines)
    fb = detox_dashes_and_quotes((fallback_text or "")[:180]).strip()
    return f"- {fb}" if fb else "- concise factual update"


def shuffle_note_bullets(notes_text: str, rng: random.Random) -> str:
    """Deterministically shuffle `- ` bullet lines when >= 3 bullets exist, preserving exact text & all anchors.

    Used for Prosode V2's 30% shuffled bullet-order training view so the LoRA learns natural
    author transitions & sequencing rather than rigid line-by-line bullet translation.
    """
    lines = [ln for ln in (notes_text or "").splitlines() if ln.strip()]
    bullet_indices = [idx for idx, ln in enumerate(lines) if ln.lstrip().startswith("- ")]
    if len(bullet_indices) < 3:
        return notes_text

    orig_bullets = [lines[idx] for idx in bullet_indices]
    shuffled = list(orig_bullets)
    has_distinct = len(set(orig_bullets)) >= 2
    for _ in range(6):
        rng.shuffle(shuffled)
        if not has_distinct or shuffled != orig_bullets:
            break
    if has_distinct and shuffled == orig_bullets:
        shuffled = shuffled[1:] + shuffled[:1]

    out_lines = list(lines)
    for pos, new_bullet in zip(bullet_indices, shuffled):
        out_lines[pos] = new_bullet
    return "\n".join(out_lines)


_SLOP_CLAUSE_SUBS: tuple[tuple[re.Pattern[str], str], ...] = (
    # Whole self-contained corporate/AI filler clauses replaced grammatically FIRST
    (
        re.compile(
            r"\bin\s+today(?:'s|\u2019s)\s+(?:fast-paced|fast-changing|rapidly\s+evolving|ever-evolving|modern)\s+(?:digital\s+)?(?:landscape|world),?\s*",
            re.IGNORECASE,
        ),
        "",
    ),
    (
        re.compile(
            r"(?:^|[.!?]\s+)(?:at\s+(?:its|their)\s+core|in\s+conclusion|in\s+summary|to\s+summarize|ultimately|moreover|furthermore)\s*,\s*",
            re.IGNORECASE,
        ),
        "",
    ),
    (
        re.compile(
            r"\btoday,?\s+we(?:'re|\s+are)\s+(?:thrilled|excited|delighted|proud|pleased)\s+to\s+(?:delve\s+into|dive\s+into|unveil|announce|share|introduce)\s+(?:how\s+)?",
            re.IGNORECASE,
        ),
        "",
    ),
    (
        re.compile(
            r"\bwe(?:'re|\s+are)\s+(?:thrilled|excited|delighted|proud|pleased)\s+to\s+(?:delve\s+into|dive\s+into|unveil|announce|share|introduce)\s+(?:how\s+)?",
            re.IGNORECASE,
        ),
        "",
    ),
    (
        re.compile(
            r"\bit(?:'s|\u2019s|\s+is)\s+not\s+(?:just|only|merely)\s+([^,.;:!?]{2,65}?),\s*it(?:'s|\u2019s|\s+is)\s+(?:a\s+)?paradigm\s+shift\b",
            re.IGNORECASE,
        ),
        r"it is \1",
    ),
    (re.compile(r"\b(?:a\s+)?paradigm\s+shift\b", re.IGNORECASE), "a major change"),
    (re.compile(r"\bdelves\s+into\b", re.IGNORECASE), "looks at"),
    (re.compile(r"\bdelved\s+into\b", re.IGNORECASE), "looked at"),
    (re.compile(r"\bdelving\s+into\b", re.IGNORECASE), "looking at"),
    (re.compile(r"\bdelve\s+into\b", re.IGNORECASE), "look at"),
    (re.compile(r"\blet(?:'s|\u2019s)\s+dive\s+in(?:to)?\b", re.IGNORECASE), "let's look at"),
    (re.compile(r"\bdive\s+into\b", re.IGNORECASE), "look at"),
    (re.compile(r"\bseamlessly\s+(?:leverages|utilizes)\b", re.IGNORECASE), "uses"),
    (re.compile(r"\bseamlessly\s+(?:leveraged|utilized)\b", re.IGNORECASE), "used"),
    (re.compile(r"\bseamlessly\s+(?:leveraging|utilizing)\b", re.IGNORECASE), "using"),
    (re.compile(r"\bseamlessly\s+(?:leverage|utilize)\b", re.IGNORECASE), "use"),
    # Grammatical 'empowers X to Y' -> 'lets X Y' (NEVER 'lets X to Y'!)
    (re.compile(r"\bempowers\s+([^,.;:!?]{1,45}?)\s+to\b", re.IGNORECASE), r"lets \1"),
    (re.compile(r"\bempowered\s+([^,.;:!?]{1,45}?)\s+to\b", re.IGNORECASE), r"let \1"),
    (re.compile(r"\bempowering\s+([^,.;:!?]{1,45}?)\s+to\b", re.IGNORECASE), r"letting \1"),
    (re.compile(r"\bempower\s+([^,.;:!?]{1,45}?)\s+to\b", re.IGNORECASE), r"let \1"),
    (re.compile(r"\bwithout\s+sacrificing\b", re.IGNORECASE), "while keeping"),
)

_SLOP_VERB_SUBS: tuple[tuple[re.Pattern[str], str], ...] = (
    # Note: 'unlock' is intentionally NOT banned/replaced (it is a normal founder noun/verb).
    (re.compile(r"\bempowers\b", re.IGNORECASE), "helps"),
    (re.compile(r"\bempowered\b", re.IGNORECASE), "helped"),
    (re.compile(r"\bempowering\b", re.IGNORECASE), "helping"),
    (re.compile(r"\bempower\b", re.IGNORECASE), "help"),
    (re.compile(r"\belevates\b", re.IGNORECASE), "improves"),
    (re.compile(r"\belevated\b", re.IGNORECASE), "improved"),
    (re.compile(r"\belevating\b", re.IGNORECASE), "improving"),
    (re.compile(r"\belevate\b", re.IGNORECASE), "improve"),
    (re.compile(r"\bstreamlines\b", re.IGNORECASE), "simplifies"),
    (re.compile(r"\bstreamlined\b", re.IGNORECASE), "simplified"),
    (re.compile(r"\bstreamlining\b", re.IGNORECASE), "simplifying"),
    (re.compile(r"\bstreamline\b", re.IGNORECASE), "simplify"),
    (re.compile(r"\b(?:leverages|utilizes)\b", re.IGNORECASE), "uses"),
    (re.compile(r"\b(?:leveraged|utilized)\b", re.IGNORECASE), "used"),
    (re.compile(r"\b(?:leveraging|utilizing)\b", re.IGNORECASE), "using"),
    (re.compile(r"\b(?:leverage|utilize)\b", re.IGNORECASE), "use"),
    (re.compile(r"\b(?:unleashes|harnesses)\b", re.IGNORECASE), "enables"),
    (re.compile(r"\b(?:unleashed|harnessed)\b", re.IGNORECASE), "enabled"),
    (re.compile(r"\b(?:unleashing|harnessing)\b", re.IGNORECASE), "enabling"),
    (re.compile(r"\b(?:unleash|harness)\b", re.IGNORECASE), "enable"),
    (re.compile(r"\b(?:supercharges|turbocharges)\b", re.IGNORECASE), "speeds up"),
    (re.compile(r"\b(?:supercharged|turbocharged)\b", re.IGNORECASE), "sped up"),
    (re.compile(r"\b(?:supercharging|turbocharging)\b", re.IGNORECASE), "speeding up"),
    (re.compile(r"\b(?:supercharge|turbocharge)\b", re.IGNORECASE), "speed up"),
    (re.compile(r"\bgrapples\s+with\b", re.IGNORECASE), "deals with"),
    (re.compile(r"\bgrappling\s+with\b", re.IGNORECASE), "dealing with"),
    (re.compile(r"\bgrapple\s+with\b", re.IGNORECASE), "deal with"),
    (re.compile(r"\bunderscores\b", re.IGNORECASE), "shows"),
    (re.compile(r"\bunderscored\b", re.IGNORECASE), "showed"),
    (re.compile(r"\bunderscoring\b", re.IGNORECASE), "showing"),
    (re.compile(r"\bunderscore\b", re.IGNORECASE), "show"),
    (re.compile(r"\bnavigates\b", re.IGNORECASE), "handles"),
    (re.compile(r"\bnavigating\b", re.IGNORECASE), "handling"),
    (re.compile(r"\bnavigate\b", re.IGNORECASE), "handle"),
    (re.compile(r"\bspearheads\b", re.IGNORECASE), "leads"),
    (re.compile(r"\bspearheading\b", re.IGNORECASE), "leading"),
    (re.compile(r"\bspearhead\b", re.IGNORECASE), "lead"),
    (re.compile(r"\btransforms\b", re.IGNORECASE), "changes"),
    (re.compile(r"\btransformed\b", re.IGNORECASE), "changed"),
    (re.compile(r"\btransforming\b", re.IGNORECASE), "changing"),
    (re.compile(r"\btransform\b", re.IGNORECASE), "change"),
    (re.compile(r"\bdelves\b", re.IGNORECASE), "looks"),
    (re.compile(r"\bdelved\b", re.IGNORECASE), "looked"),
    (re.compile(r"\bdelving\b", re.IGNORECASE), "looking"),
    (re.compile(r"\bdelve\b", re.IGNORECASE), "look"),
    (re.compile(r"\breimagines\b", re.IGNORECASE), "rethinks"),
    (re.compile(r"\breimagined\b", re.IGNORECASE), "rethought"),
    (re.compile(r"\breimagining\b", re.IGNORECASE), "rethinking"),
    (re.compile(r"\breimagine\b", re.IGNORECASE), "rethink"),
    (re.compile(r"\brevolutionizes\b", re.IGNORECASE), "changes"),
    (re.compile(r"\brevolutionized\b", re.IGNORECASE), "changed"),
    (re.compile(r"\brevolutionizing\b", re.IGNORECASE), "changing"),
    (re.compile(r"\brevolutionize\b", re.IGNORECASE), "change"),
    (re.compile(r"\bshowcases\b", re.IGNORECASE), "shows"),
    (re.compile(r"\bshowcased\b", re.IGNORECASE), "showed"),
    (re.compile(r"\bshowcasing\b", re.IGNORECASE), "showing"),
    (re.compile(r"\bshowcase\b", re.IGNORECASE), "show"),
    (re.compile(r"\bbolsters\b", re.IGNORECASE), "backs"),
    (re.compile(r"\bbolstered\b", re.IGNORECASE), "backed"),
    (re.compile(r"\bbolstering\b", re.IGNORECASE), "backing"),
    (re.compile(r"\bbolster\b", re.IGNORECASE), "back"),
)


_NON_LATIN_SCRIPT_RE = re.compile(
    r"[\u0400-\u04FF\u0590-\u05FF\u0600-\u06FF\u0900-\u097F\u3040-\u30FF\u4E00-\u9FFF\uAC00-\uD7AF\u0370-\u03FF]"
)
_ACCENTED_LATIN_WORD_RE = re.compile(
    r"[^\W\d_]*[àâäçéèêëîïôöùûüÿœæáíóúñüßąćęłńóśźżÀÂÄÇÉÈÊËÎÏÔÖÙÛÜŸŒÆÁÍÓÚÑÜßĄĆĘŁŃÓŚŹŻ][^\W\d_]*"
)
_NON_EN_FUNC_WORDS = frozenset({
    # French
    "les", "des", "une", "dans", "pour", "avec", "mais", "cette", "sont", "nous", "vous",
    "est", "que", "qui", "pas", "sur", "aux", "chez", "tout", "comme", "très", "être",
    "avoir", "faire", "peut", "aussi", "donc", "entre", "sans", "leur", "leurs", "votre",
    "notre", "elle", "elles", "ils", "parce", "quand", "ainsi", "dont", "vers", "depuis",
    # Spanish
    "los", "las", "para", "una", "por", "como", "pero", "está", "están", "donde", "entre",
    "sobre", "también", "cuando", "porque", "todo", "todos", "esta", "este", "esto", "muy",
    # German
    "der", "die", "das", "und", "nicht", "mit", "ist", "ein", "eine", "einen", "einer",
    "sind", "auch", "auf", "für", "werden", "wird", "kann", "oder", "aber", "nach", "über",
    # Italian / Portuguese
    "che", "della", "delle", "degli", "sono", "per", "con", "anche", "questo", "questa",
    "não", "com", "uma", "mais", "pelo", "pela", "como", "para", "isso", "muito",
})
_EN_FUNC_WORDS = frozenset({
    "the", "and", "that", "with", "for", "this", "from", "have", "are", "was", "were",
    "not", "but", "they", "their", "your", "our", "will", "would", "can", "into", "about",
    "which", "when", "where", "there", "here", "what", "been", "being", "should", "could",
})


def is_likely_non_english(text: str) -> bool:
    """Fast deterministic detector for non-English prose (French, Spanish, German, Italian, Portuguese, CJK, etc.).

    Used to bypass English-only NLI models and English-only heuristic rules (a->an, English pronouns,
    English dangling end-words) without adding any cold-start latency or external dependency.
    """
    t = (text or "").strip()
    if not t:
        return False
    if len(_NON_LATIN_SCRIPT_RE.findall(t)) >= 3:
        return True
    words = [w.lower() for w in re.findall(r"[^\W\d_]+", t)]
    if not words:
        return False
    accented_words = _ACCENTED_LATIN_WORD_RE.findall(t)
    non_en_hits = sum(1 for w in words if w in _NON_EN_FUNC_WORDS)
    en_hits = sum(1 for w in words if w in _EN_FUNC_WORDS)
    distinct_non_en = len({w for w in words if w in _NON_EN_FUNC_WORDS})
    if len(accented_words) >= 2 and (non_en_hits >= 1 or len(accented_words) >= 3):
        return True
    if len(accented_words) >= 1 and non_en_hits >= 2 and non_en_hits >= en_hits:
        return True
    if distinct_non_en >= 3 and non_en_hits > en_hits:
        return True
    if distinct_non_en >= 2 and non_en_hits >= 2 and en_hits == 0:
        return True
    return False


_CJK_CHAR_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uac00-\ud7af]")
_CJK_CONTENT_RUN_RE = re.compile(r"[\u4e00-\u9fff\u30a0-\u30ff\uac00-\ud7af]{2,}")

_GERMAN_FUNC_WORDS = frozenset({
    "der", "die", "das", "und", "nicht", "ein", "eine", "einem", "einen", "einer",
    "mit", "für", "auf", "aus", "bei", "nach", "über", "unter", "durch", "wird",
    "werden", "sind", "aber", "oder", "auch", "noch", "schon", "sich", "von",
    "zum", "zur", "dem", "den", "des", "ich", "wir", "ihr", "sie", "ist", "war",
    "hat", "haben", "kann", "muss", "wenn", "weil", "dass", "seine", "seiner",
    "ihre", "ihren", "diese", "dieser", "dieses", "keine", "keinen",
})


def is_cjk_heavy(text: str) -> bool:
    """Return True when text contains substantial CJK characters (Japanese, Chinese, Korean)."""
    t = (text or "").strip()
    if not t:
        return False
    cjk_n = len(_CJK_CHAR_RE.findall(t))
    if cjk_n < 6:
        return False
    non_ws = len(re.sub(r"\s+", "", t))
    return non_ws > 0 and (cjk_n / non_ws) >= 0.25


def effective_word_count(text: str) -> int:
    """Whitespace word count for space-delimited scripts; ~2 CJK chars = 1 word-equivalent for CJK."""
    t = (text or "").strip()
    if not t:
        return 0
    if not is_cjk_heavy(t):
        return len(t.split())
    cjk_n = len(_CJK_CHAR_RE.findall(t))
    non_cjk = _CJK_CHAR_RE.sub(" ", t)
    non_cjk_words = len([w for w in non_cjk.split() if re.search(r"[^\W_]", w)])
    return max(1, non_cjk_words + max(1, int(round(cjk_n / 2.0))))


def is_likely_german(text: str) -> bool:
    """Detect German prose where all nouns are capitalized (to prevent false proper-noun hallucination flags)."""
    t = (text or "").strip()
    if not t or is_cjk_heavy(t):
        return False
    words = [w.lower() for w in re.findall(r"[^\W\d_]+", t)]
    if not words:
        return False
    de_hits = sum(1 for w in words if w in _GERMAN_FUNC_WORDS)
    distinct_de = len({w for w in words if w in _GERMAN_FUNC_WORDS})
    en_hits = sum(1 for w in words if w in _EN_FUNC_WORDS)
    has_eszett = "ß" in t
    has_umlaut = bool(re.search(r"[äöüÄÖÜ]", t))
    if has_eszett and de_hits >= 1:
        return True
    if has_umlaut and distinct_de >= 2 and de_hits >= en_hits:
        return True
    if distinct_de >= 3 and de_hits > en_hits:
        return True
    return False


_ENGLISH_A_AN_EXCLUDE_RE = re.compile(
    r"^(?:u(?:se|ser|sers|sed|sing|sual|nit|nits|niq|nif|niv|rl|rls|i\b|k\b|s\b|n\b)|eu|one\b|once\b)",
    re.IGNORECASE,
)


def _strip_ai_filler_preserving_grammar(text: str) -> str:
    """Replace AI slop clauses/verbs grammatically, strip pure fluff modifiers, and fix English a/an articles."""
    s = text
    if is_likely_non_english(s):
        s = re.sub(r"\s+([,.;:!?])", r"\1", s)
        s = re.sub(r",\s*,+", ",", s)
        s = re.sub(r"\s+", " ", s)
        return s.strip(" ,;:-")
    for pat, rep in _SLOP_CLAUSE_SUBS:
        s = pat.sub(rep, s)
    for pat, rep in _SLOP_VERB_SUBS:
        s = pat.sub(rep, s)
    s = _AI_FILLER_STRIP_RE.sub(" ", s)
    s = re.sub(r"\s+([,.;:!?])", r"\1", s)
    s = re.sub(r",\s*,+", ",", s)
    s = re.sub(r"\s+", " ", s)
    # Fix 'a infrastructure' -> 'an infrastructure' after stripping leading consonant adjectives
    # (skip consonant-sound 'u'/'eu'/'one' like 'a user', 'a unit', 'a URL', 'a one-time')
    def _fix_a_an(m: re.Match[str]) -> str:
        nxt = m.group(2)
        if _ENGLISH_A_AN_EXCLUDE_RE.match(nxt):
            return m.group(0)
        return f"{m.group(1)}n {nxt}"

    s = re.sub(r"\b([Aa])\s+([aeiouAEIOU][a-zA-Z]+)", _fix_a_an, s)
    return s.strip(" ,;:-")


_AI_FILLER_STRIP_RE = re.compile(
    r"(?:"
    # Self-contained pure filler idioms & modifiers ONLY (never strip transitive verbs or head nouns!)
    r"\bin\s+an\s+era\s+(?:where|of)\b"
    r"|\bin\s+a\s+world\s+where\b"
    r"|\bwithout\s+compromise\b"
    r"|\bwithout\s+(?:the\s+)?friction\b"
    r"|\bat\s+the\s+end\s+of\s+the\s+day\b"
    r"|\bit\s+is\s+(?:worth\s+noting|important\s+to\s+note)\s+that\b"
    r"|\bhere(?:'s|\u2019s)\s+the\s+thing\b"
    r"|\bgenuinely\s+exciting\b"
    r"|\bstate-of-the-art\b"
    r"|\bout\s+of\s+the\s+box\b"
    r"|\bblazing[- ]fast\b"
    r"|\bai-powered\b"
    r"|\bgame-changing\b"
    r"|\bcutting-edge\b"
    r"|\bnext-generation\b"
    r"|\bever-evolving\b"
    # Pure modifier adjectives & transition adverbs whose removal preserves valid English grammar
    r"|\b(?:"
    r"remarkably|dramatically|fundamentally|significantly|"
    r"revolutionary|transformative|"
    r"seamless(?:ly)?|effortless(?:ly)?|"
    r"strategic(?:ally)?|holistic(?:ally)?|meticulous(?:ly)?|"
    r"groundbreaking|breathtaking|"
    r"furthermore|moreover|additionally|ultimately|nevertheless|consequently|therefore"
    r")\b"
    r")",
    re.IGNORECASE,
)


def ensure_anchors_in_notes(source_text: str, raw_notes: str, max_bullets: int | None = None) -> str:
    """Clean choppy shorthand notes and deterministically guarantee 100% of anchors from source_text survive."""
    cleaned_lines: list[str] = []
    for ln in (raw_notes or "").splitlines():
        s = detox_dashes_and_quotes(ln.strip())
        if not s:
            continue
        s = re.sub(r"^(?:[-*\u2022]+|\d+[.)])\s*", "", s).strip()
        s = re.sub(r"\s+\+\s+", " and ", s)
        if s:
            cleaned_lines.append(f"- {s}")
    if max_bullets is not None and max_bullets > 0:
        cleaned_lines = cleaned_lines[:max_bullets]
    out = "\n".join(cleaned_lines) if cleaned_lines else f"- {detox_dashes_and_quotes((source_text or '')[:160])}"

    anchors = extract_anchors(source_text or "")
    out_low = out.lower()
    out_norm_num = _normalize_text_for_num_match(out_low)
    out_digits = {d.replace(",", "") for d in re.findall(r"\d+(?:,\d{3})*(?:\.\d+)?", out)}
    out_digits.update(re.findall(r"\d+(?:\.\d+)?", out_norm_num))
    missing: list[str] = []
    for u in anchors["urls"]:
        if u.lower().rstrip(".,;:)") not in out_low:
            missing.append(u)
    for h in anchors["handles"]:
        if h.lower() not in out_low:
            missing.append(h)
    for tok_d in anchors["dollars"] + anchors["percents"]:
        digs = re.sub(r"[^0-9.]", "", tok_d)
        if digs and digs not in out_digits:
            missing.append(tok_d)
    for n in anchors["numbers"]:
        if not _anchor_number_in_text(n, out):
            missing.append(n)
    for ent in anchors["entities"]:
        if ent.lower() not in out_low:
            missing.append(ent)

    if missing:
        out = out + "\n- exact facts: " + ", ".join(dict.fromkeys(missing))
    return out


_FP_FRAME_SUBS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b(?:in\s+my\s+(?:own\s+)?(?:opinion|experience|view)|from\s+my\s+perspective|personally|honestly|frankly|to\s+me|for\s+me)\s*,?\s*", re.IGNORECASE), ""),
    (re.compile(r"\b(?:i\s+was|we\s+were)\s+(?:completely\s+|truly\s+|really\s+)?(?:blown\s+away|impressed|struck|amazed|surprised|captivated)\s+by\s+", re.IGNORECASE), "standout: "),
    (re.compile(r"\b(?:rarely\s+have\s+i\s+heard|i\s+rarely\s+hear|we\s+rarely\s+hear|rarely\s+do\s+we\s+hear)\s+(?:such\s+)?(?:a\s+|an\s+)?", re.IGNORECASE), "rare "),
    (re.compile(r"\b(?:i|we)\s+(?:really\s+|truly\s+)?(?:think|believe|feel|found|noticed|saw|heard|suspect)\s+(?:that\s+)?", re.IGNORECASE), ""),
    (re.compile(r"\b(?:i|we)\s+(?:really\s+|truly\s+)?(?:love|loved|admire|admired|enjoy|enjoyed)\s+(?:how\s+)?", re.IGNORECASE), "notable: "),
    (re.compile(r"\b(?:i|we)\s+(?:also\s+)?(?:have\s+)?(?:observed|tested|tried|plugged\s+in|dug\s+into)\s+(?:that\s+)?", re.IGNORECASE), ""),
]


def strip_first_person_framing(text: str) -> str:
    """Strip English first-person opinion/anecdote framing outside quotes when person='none' is explicitly requested.

    Preserves quoted titles/lyrics/dialogue ("..." / “...”) 100% verbatim while stripping
    'In my opinion', 'I was blown away by', 'We rarely hear', etc. so pre-RLHF base models
    render clean third-person prose instead of echoing first-person input syntax.
    """
    s = (text or "").strip()
    if not s or is_likely_non_english(s):
        return s
    saved_q: list[str] = []

    def _save_q(m: re.Match[str]) -> str:
        saved_q.append(m.group(0))
        return f"__FPQ{len(saved_q) - 1}__"

    out = re.sub(r'"[^"\n]+"|\u201c[^\u201d\n]+\u201d', _save_q, s)
    for pat, rep in _FP_FRAME_SUBS:
        out = pat.sub(rep, out)
    out = re.sub(r"\s+([,.;:!?])", r"\1", out)
    out = re.sub(r"\s+", " ", out).strip(" ,;:-")
    for qi, qv in enumerate(saved_q):
        out = out.replace(f"__FPQ{qi}__", qv)
    return out or s


def strip_prose_to_choppy_notes(
    source_text: str,
    max_bullets: int | None = None,
    *,
    aggressive: bool = False,
    person: str = "auto",
) -> str:
    """Deterministic Information-Bottleneck stripper: convert input into choppy shorthand notes (100% anchors).

    Adapts naturally to input length and structure with zero arbitrary 8-bullet truncation:
    - Ultra-short inputs (taglines, titles, subtitles <= 14 words) stay as a crisp 1-line note.
    - Explicit bulleted lists preserve all user bullets verbatim (with anchor safety net).
    - Longer prose scales dynamically with word count so trailing facts are never silently dropped.
    """
    cleaned = detox_dashes_and_quotes(source_text or "").strip()
    if not cleaned:
        return "- concise factual update"

    eff_person = (person or "auto").strip().lower()
    strip_fp = (eff_person == "none") and (not is_likely_non_english(cleaned))

    _AGGR_LEAD_DISCOURSE_RE = re.compile(
        r"^(?:"
        r"\d{1,3}[.)]\s+|"
        r"(?:in\s+short|in\s+summary|to\s+sum\s+up|overall|ultimately|additionally|furthermore|moreover|"
        r"however|instead|meanwhile|consequently|therefore|that\s+said|on\s+the\s+other\s+hand|"
        r"first(?:ly)?|second(?:ly)?|third(?:ly)?|finally|separately)\s*,\s*|"
        r"(?:regarding|as\s+for|when\s+it\s+comes\s+to|when\s+working\s+with)\s+"
        r")+",
        re.IGNORECASE,
    )
    _AGGR_COLON_LABEL_RE = re.compile(r"^[A-Z][A-Za-z0-9\s-]{2,32}:\s+")
    # Pure AI-boilerplate adverbs ONLY — NEVER strip relational prepositions ('from', 'of', 'to', 'in',
    # 'on', 'by', 'for', 'with'), copulas ('is', 'are', 'was', 'were'), articles ('a', 'an', 'the'),
    # or quantifiers ('both', 'every', 'some'), which corrupt English into pidgin and invert numeric
    # relations like 'filtered from 711', '3 of 4 times', or '1 to 4 words'.
    _AGGR_EXTRA_GLUE = {
        "very", "really", "actually", "basically", "literally", "usually", "often",
        "surprisingly", "deliberately", "fundamentally", "predictable", "dramatically",
        "significantly", "increasingly", "ultimately",
    }

    raw_lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    # Preserve explicit user-supplied bulleted fact lists without arbitrary truncation OR aggressive
    # stop-word stripping (still strip AI slop filler only) so fluent user bullets never turn into pidgin.
    if raw_lines and sum(1 for ln in raw_lines if re.match(r"^(?:[-*\u2022]|\d+[.)])\s+", ln)) / len(raw_lines) >= 0.5:
        eff_cap = max_bullets if (max_bullets is not None and max_bullets > 0) else max(len(raw_lines) + 2, 12)
        cleaned_bullets = []
        for ln in raw_lines:
            c = _strip_ai_filler_preserving_grammar(ln)
            if strip_fp:
                c = strip_first_person_framing(c)
            c = re.sub(r"\s+([,.;:!?])", r"\1", c)
            c = re.sub(r"\s+", " ", c).strip(" ,;:-")
            if c:
                cleaned_bullets.append(c if c.startswith("- ") else f"- {c}")
        return ensure_anchors_in_notes(cleaned, "\n".join(cleaned_bullets) or cleaned, max_bullets=eff_cap)

    total_words = effective_word_count(cleaned)
    # Ultra-short copy (tagline, title, subtitle): strip into choppy non-grammatical shorthand
    # so pure pre-RLHF base models generate fresh voice phrasing instead of echoing verbatim.
    if total_words <= 14:
        short_lines = []
        _short_glue = {"a", "an", "the", "that", "which", "is", "are", "was", "were", "very", "just", "really"}
        for ln in raw_lines:
            c = _strip_ai_filler_preserving_grammar(ln)
            if strip_fp:
                c = strip_first_person_framing(c)
            c = re.sub(r"\s+([,.;:!?])", r"\1", c)
            c = re.sub(r"\s+", " ", c).strip(" ,;:-")
            words = c.split()
            if len(words) > 5:
                # Drop lightweight glue words (keeping anchors, numbers, proper nouns intact)
                chopped = [w for w in words if w.lower().strip(".,!?") not in _short_glue]
                if len(chopped) >= 3:
                    c = " ".join(chopped)
            if c:
                short_lines.append(f"- {c}")
        raw_notes = "\n".join(short_lines) if short_lines else f"- {cleaned}"
        return ensure_anchors_in_notes(cleaned, raw_notes, max_bullets=max_bullets)

    # Split prose into clauses (preserving URLs, decimal numbers, and numbered-list prefixes like '1. ')
    protected = re.sub(r"(https?://\S+)", lambda m: m.group(1).replace(".", "__DOT__"), cleaned)
    protected = re.sub(r"(\d)\.(\d)", r"\1__DOT__\2", protected)
    protected = re.sub(r"(^|\n)([ \t]*\d{1,3})\.([ \t]+)", r"\1\2__DOT__\3", protected)
    raw_clauses = re.split(r'(?:(?<=[.!?;]["\u201d])\s+|[.!?;]\s+|(?<=[。！？])\s*|\n+|\s*,\s+(?:and|but|yet|while|so|which)\s+)', protected)

    non_en_prose = is_likely_non_english(cleaned)
    _prose_glue = _AGGR_EXTRA_GLUE if aggressive else {"a", "an", "the", "that", "which", "very", "just", "really", "actually", "basically", "literally"}
    de_glue_prose = (not non_en_prose) and (aggressive or (15 <= total_words <= 55))

    bullets: list[str] = []
    for clause in raw_clauses:
        c = clause.replace("__DOT__", ".").strip(" ,;:-")
        if not c:
            continue
        c = _strip_ai_filler_preserving_grammar(c)
        if aggressive and not non_en_prose:
            c = _AGGR_LEAD_DISCOURSE_RE.sub("", c).strip()
            c = _AGGR_COLON_LABEL_RE.sub("", c).strip()
        if strip_fp:
            c = strip_first_person_framing(c)
        c = re.sub(r"^(?:hi|hello|hey|dear)\s+([A-Z][a-z]+)\b,?\s*", r"replying to \1: ", c, flags=re.IGNORECASE)
        c = re.sub(r"\s+([,.;:!?])", r"\1", c)
        c = re.sub(r",\s*,+", ",", c)
        c = re.sub(r"\s+", " ", c).strip(" ,;:-")
        words = c.split()
        if effective_word_count(c) < 2:
            continue
        if de_glue_prose and len(words) > 5:
            # Never strip articles/glue words inside verbatim quoted lyrics or dialogue ("..." / “...”)
            saved_q: list[str] = []
            def _save_q(m: re.Match[str]) -> str:
                saved_q.append(m.group(0))
                return f"__QSPAN{len(saved_q) - 1}__"
            c_qsafe = re.sub(r'"[^"\n]+"|\u201c[^\u201d\n]+\u201d', _save_q, c)
            q_words = c_qsafe.split()
            chopped = [
                w for wi, w in enumerate(q_words)
                if w.startswith("__QSPAN")
                or any(ch.isdigit() for ch in w)
                or (wi > 0 and w[0].isupper() and w.lower() not in _prose_glue)
                or (w.lower().strip(".,!?;:()[]") not in _prose_glue)
            ]
            if len(chopped) >= 4:
                c = " ".join(chopped)
                for qi, qv in enumerate(saved_q):
                    c = c.replace(f"__QSPAN{qi}__", qv)
                words = c.split()
        # Keep choppy fragments without slicing idioms/number phrases (e.g. "$10 flat and cut") blindly in half
        if len(words) > 18:
            mid = len(words) // 2
            _split_conj = {
                "and", "but", "while", "so", "which", "because", "when", "where", "before", "after",
                "et", "mais", "puis", "quand", "tandis", "alors", "sans", "car", "parce", "dont", "avant", "apres", "après", "ou", "où",
                "y", "pero", "mientras", "porque", "cuando", "donde", "antes", "despues", "después", "sin", "mas", "e", "ma", "mentre", "perche", "perché",
                "und", "aber", "oder", "weil", "wenn", "während", "bevor", "nachdem", "ohne", "denn", "sondern",
            }
            split_idx = None
            best_dist = 999
            for j in range(4, len(words) - 4):
                w_low = words[j].lower().strip(".,;:")
                prev_punct = words[j - 1].endswith((",", ";", ":"))
                if w_low in _split_conj or prev_punct:
                    dist = abs(j - mid)
                    if dist < best_dist:
                        best_dist = dist
                        split_idx = j
            if split_idx is not None:
                bullets.append(f"- {' '.join(words[:split_idx]).strip(' ,;:')}")
                bullets.append(f"- {' '.join(words[split_idx:]).strip(' ,;:')}")
            elif len(words) > 26:
                bullets.append(f"- {' '.join(words[:mid]).strip(' ,;:')}")
                bullets.append(f"- {' '.join(words[mid:]).strip(' ,;:')}")
            else:
                bullets.append(f"- {c}")
        else:
            bullets.append(f"- {c}")

    dyn_cap = (
        max_bullets
        if (max_bullets is not None and max_bullets > 0)
        else min(140, max(len(bullets), 8))
    )
    raw_notes = "\n".join(bullets[:dyn_cap]) if bullets else f"- {cleaned[:160]}"
    return ensure_anchors_in_notes(cleaned, raw_notes, max_bullets=dyn_cap)


_EMAIL_GREETING_RE = re.compile(r"^(?:subject\s*:|(?:hi|hello|hey|dear)\s+[A-Z][a-zA-Z0-9_.'-]*\s*[,!:])", re.IGNORECASE)
_EMAIL_SIGNOFF_RE = re.compile(r"(?:^|\n)\s*(?:best|thanks|thank you|cheers|regards|sincerely|warmly|talk soon)[,!]?\s*(?:\n|$)", re.IGNORECASE)
_HEADING_LINE_RE = re.compile(r"(?:^|\n)\s*#{1,3}\s+\S")


def format_glossary_block(glossary: dict[str, str] | list[str] | str | None) -> str:
    """Format an optional entity/term glossary for faithfulness whitelisting and NLI premise context.

    NOTE: Never dump long prose definitions from this helper into a pure-base generation prompt!
    Use `format_glossary_terms_compact(glossary)` for prompts so base models never parrot definitions.
    """
    if not glossary:
        return ""
    lines: list[str] = []
    if isinstance(glossary, dict):
        for k, v in glossary.items():
            ks = detox_dashes_and_quotes(str(k or "")).strip()
            vs = detox_dashes_and_quotes(str(v or "")).strip()
            if ks and vs:
                lines.append(f"- {ks}: {vs}")
            elif ks:
                lines.append(f"- {ks}")
    elif isinstance(glossary, (list, tuple)):
        for item in glossary:
            if isinstance(item, dict):
                term = detox_dashes_and_quotes(str(item.get("term") or item.get("name") or "")).strip()
                desc = detox_dashes_and_quotes(str(item.get("meaning") or item.get("description") or item.get("value") or "")).strip()
                if term and desc:
                    lines.append(f"- {term}: {desc}")
                elif term:
                    lines.append(f"- {term}")
            else:
                s = detox_dashes_and_quotes(str(item or "")).strip()
                s = re.sub(r"^(?:[-*\u2022]+)\s*", "", s).strip()
                if s:
                    lines.append(f"- {s}")
    elif isinstance(glossary, str):
        for ln in glossary.splitlines():
            s = detox_dashes_and_quotes(ln.strip())
            s = re.sub(r"^(?:[-*\u2022]+)\s*", "", s).strip()
            if s:
                lines.append(f"- {s}")
    return "\n".join(lines[:32])


def format_glossary_terms_compact(glossary: dict[str, str] | list[str] | str | None) -> str:
    """Return ONLY a concise comma-separated exact-spelling term list (never prose definitions!)."""
    if not glossary:
        return ""
    terms: list[str] = []
    seen: set[str] = set()

    def _add(raw_term: str) -> None:
        t = detox_dashes_and_quotes(str(raw_term or "")).strip()
        if not t:
            return
        # If a string line looks like "Term: long definition", keep ONLY the term key
        if ":" in t:
            t = t.split(":", 1)[0].strip()
        t = re.sub(r"^(?:[-*\u2022]+)\s*", "", t).strip()
        if not t or len(t) > 64:
            return
        tl = t.lower()
        if tl not in seen:
            seen.add(tl)
            terms.append(t)

    if isinstance(glossary, dict):
        for k in glossary.keys():
            _add(str(k))
    elif isinstance(glossary, (list, tuple)):
        for item in glossary:
            if isinstance(item, dict):
                _add(str(item.get("term") or item.get("name") or ""))
            else:
                _add(str(item or ""))
    elif isinstance(glossary, str):
        for ln in glossary.splitlines():
            _add(ln)
    return ", ".join(terms[:24])


def glossary_definition_leak(
    glossary: dict[str, str] | list[str] | str | None,
    candidate_text: str,
    source_text: str = "",
) -> bool:
    """Detect verbatim parroting (>=5 contiguous words) of glossary prose definitions not in source_text."""
    if not glossary or not candidate_text:
        return False
    defs: list[str] = []
    if isinstance(glossary, dict):
        defs = [str(v or "") for v in glossary.values()]
    elif isinstance(glossary, (list, tuple)):
        for item in glossary:
            if isinstance(item, dict):
                defs.append(str(item.get("meaning") or item.get("description") or item.get("value") or ""))
            elif isinstance(item, str) and ":" in item:
                defs.append(item.split(":", 1)[1])
    elif isinstance(glossary, str):
        for ln in glossary.splitlines():
            if ":" in ln:
                defs.append(ln.split(":", 1)[1])

    cand_words = re.findall(r"[^\W_]+", candidate_text.lower())
    if len(cand_words) < 5:
        return False
    cand_5 = {tuple(cand_words[i : i + 5]) for i in range(len(cand_words) - 4)}
    src_words = re.findall(r"[^\W_]+", (source_text or "").lower())
    src_5 = {tuple(src_words[i : i + 5]) for i in range(max(0, len(src_words) - 4))}

    for d in defs:
        dw = re.findall(r"[^\W_]+", d.lower())
        if len(dw) < 5:
            continue
        for i in range(len(dw) - 4):
            gram = tuple(dw[i : i + 5])
            if gram in cand_5 and gram not in src_5:
                return True
    return False


def infer_input_structure(
    source_text: str,
    *,
    requested_format: str | None = None,
    fallback_format: str = "post",
    target_words: int | None = None,
) -> dict[str, Any]:
    """Innately infer format, word budget, and structure hint directly from input shape.

    Avoids forcing callers to pass a mandatory `type` flag while honoring any explicit `format`
    override (`tagline`, `title`, `subtitle`, `email`, `prose`, `essay`, `post`, etc.).
    """
    cleaned = (source_text or "").strip()
    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    paras = [p.strip() for p in re.split(r"\n\s*\n+", cleaned) if p.strip()]
    src_wc = max(1, effective_word_count(cleaned))

    req_fmt = (requested_format or "").strip()
    req_low = req_fmt.lower()
    explicit = bool(req_fmt) and req_low not in ("auto", "default")

    inferred_fmt = req_fmt if explicit else ""
    is_short_copy = False
    structure_hint = ""

    if not explicit:
        has_email_shape = bool(
            (lines and _EMAIL_GREETING_RE.match(lines[0])) or _EMAIL_SIGNOFF_RE.search(cleaned)
        )
        has_headings = bool(_HEADING_LINE_RE.search(cleaned))
        sent_breaks = len(re.findall(r"(?:[.!?](?:\s+|$)|[。！？])", cleaned))

        if len(lines) == 1 and src_wc <= 12 and sent_breaks <= 1:
            inferred_fmt = "tagline" if src_wc <= 9 else "title"
            is_short_copy = True
            structure_hint = "Write a single crisp line matching the input length. No extra sentences or preamble."
        elif len(lines) <= 2 and src_wc <= 20 and sent_breaks <= 1 and not has_email_shape:
            inferred_fmt = "subtitle"
            is_short_copy = True
            structure_hint = "Keep it compact and punchy, matching the tight length of the input."
        elif has_email_shape:
            inferred_fmt = "email"
            structure_hint = "Preserve the natural email flow (greeting, concise body, and signoff if present)."
        elif has_headings or len(paras) >= 3:
            inferred_fmt = fallback_format if fallback_format and fallback_format not in ("auto", "general") else "prose"
            structure_hint = "Follow the paragraph and section rhythm of the input."
        else:
            inferred_fmt = fallback_format if fallback_format and fallback_format not in ("auto", "general") else "post"
    else:
        if req_low in ("tagline", "title", "headline", "subject", "subject_line", "cta"):
            is_short_copy = True
            structure_hint = "Write a single crisp line matching the input length. No extra sentences or preamble."
        elif req_low in ("subtitle", "subheadline", "short_copy", "short copy", "blurb", "caption"):
            is_short_copy = True
            structure_hint = "Keep it compact and punchy, matching the tight length of the input."
        elif "email" in req_low:
            structure_hint = "Preserve the natural email flow (greeting, concise body, and signoff if present)."

    if target_words and int(target_words) > 0:
        tw = int(target_words)
    elif is_short_copy:
        tw = max(3, src_wc)
    else:
        # Concise human translation: match or slightly tighten input length (~0.92x for >=45w drafts)
        # instead of inflating 1.45x with padded filler paragraphs, while allowing long documents up to 1800w.
        tw = max(12, min(1800, int(round(src_wc * (0.92 if src_wc >= 45 else 0.96)))))

    return {
        "format": inferred_fmt or "post",
        "target_words": tw,
        "is_short_copy": is_short_copy,
        "structure_hint": structure_hint,
        "source_words": src_wc,
    }


def build_prompt(
    facts: str,
    voice: str,
    target_words: int = 140,
    fmt: str = "post",
    context: str | None = None,
    glossary: dict[str, str] | list[str] | str | None = None,
    structure_hint: str | None = None,
) -> str:
    """Build the Pure-Base voice prompt template (shared by v3 human_faithful and legacy v1)."""
    norm_facts = normalize_sparse_notes(facts)
    guidelines = (
        "Guidelines: Write authentic, direct, self-contained prose covering ONLY the concrete facts below, "
        "matching the target length naturally without padding or cutting ideas short. "
        "Start directly on the first concrete fact and end on the last fact. "
        "Zero meta-writing about the writing itself, zero filler intros or wrap-up outros that add no new facts, "
        "no unprompted colons or semicolons, no corporate hype, no em-dashes, no quote wrapping, "
        "no invented names or links, no trailing colon to missing media."
    )
    if structure_hint and structure_hint.strip():
        guidelines = f"{guidelines} {structure_hint.strip()}"
    parts = [
        f"Voice: {voice.strip()}",
        f"Format: {fmt.strip()} (~{int(target_words)} words)",
        guidelines,
    ]
    compact_terms = format_glossary_terms_compact(glossary)
    if compact_terms:
        parts.append(f"Keep exact terms: {compact_terms}")
    if context and context.strip():
        parts.append(f"Context:\n{detox_dashes_and_quotes(context.strip())}")
    parts.append(f"Facts:\n{norm_facts}")
    return "\n".join(parts) + "\n\nPost:\n"


def build_translate_prompt(
    source_draft: str,
    voice: str,
    target_words: int | None = None,
    fmt: str = "post",
    context: str | None = None,
    glossary: dict[str, str] | list[str] | str | None = None,
    structure_hint: str | None = None,
) -> str:
    """Build the proven Cond D+ 1-to-1 Anti-Copy Voice Translator prompt (prose -> target voice)."""
    src = (source_draft or "").strip()
    tw = int(target_words) if (target_words is not None and int(target_words) > 0) else max(4, effective_word_count(src))
    parts = [
        f"Voice: {voice.strip()}",
        f"Format: {fmt.strip()} (~{tw} words)",
    ]
    if structure_hint and structure_hint.strip():
        parts.append(f"Structure: {structure_hint.strip()}")
    compact_terms = format_glossary_terms_compact(glossary)
    if compact_terms:
        parts.append(f"Keep exact terms: {compact_terms}")
    if context and context.strip():
        parts.append(f"Context:\n{detox_dashes_and_quotes(context.strip())}")
    parts.append(f"Source draft:\n{src}")
    return (
        "\n".join(parts)
        + "\n\n"
        "Rewrite completely in the target voice with fresh natural sentence structure and cadence, "
        "starting directly on the first concrete fact and ending on the last fact, "
        "preserving every fact, number, dollar figure, percentage, name, @handle, and URL verbatim "
        "(never copy source phrasing, invent nothing, drop nothing, zero meta-writing intros or empty wrap-up outros, "
        "no unprompted colons or semicolons, no em-dashes):\n"
    )


def build_telegraphic_prompt(
    facts: str,
    voice: str,
    target_words: int | None = None,
    fmt: str = "post",
    context: str | None = None,
    glossary: dict[str, str] | list[str] | str | None = None,
    structure_hint: str | None = None,
) -> str:
    """Build the proven Cond D+ Telegraphic Lossless Facts prompt (bullets -> target voice)."""
    norm_facts = normalize_telegraphic_facts(facts)
    if target_words is not None and int(target_words) > 0:
        tw = int(target_words)
    else:
        fact_words = effective_word_count(norm_facts)
        tw = max(40, int(round(fact_words * 1.25))) if fact_words > 0 else 140
    guidelines = (
        "Guidelines: Translate ONLY the telegraphic facts below into the target voice using fresh natural cadence. "
        "Start directly on the first concrete fact and end on the last fact; zero meta-writing about the writing itself, "
        "zero filler intros or wrap-up outros that add no new facts, no unprompted colons or semicolons. "
        "Preserve every single fact, number, dollar figure, percentage, name, @handle, and URL verbatim. "
        "Invent nothing, drop nothing, no em-dashes."
    )
    if structure_hint and structure_hint.strip():
        guidelines = f"{guidelines} {structure_hint.strip()}"
    parts = [
        f"Voice: {voice.strip()}",
        f"Format: {fmt.strip()} (~{tw} words)",
        guidelines,
    ]
    compact_terms = format_glossary_terms_compact(glossary)
    if compact_terms:
        parts.append(f"Keep exact terms: {compact_terms}")
    if context and context.strip():
        parts.append(f"Context:\n{detox_dashes_and_quotes(context.strip())}")
    parts.append(f"Atomic Facts:\n{norm_facts}")
    return "\n".join(parts) + "\n\nTranslated Post:\n"


def estimate_token_count(text: str, tokenizer: Any = None) -> int:
    """Exact token count when a HF tokenizer is available, conservative heuristic otherwise."""
    if tokenizer is not None:
        try:
            return len(tokenizer.encode(text, add_special_tokens=True))
        except Exception:
            pass
    # Conservative BPE heuristic: ~3.5 chars/token (slightly overestimates to stay safely under 32k)
    words = len(text.split())
    by_chars = math.ceil(len(text) / 3.5)
    by_words = math.ceil(words * 1.38)
    return max(by_chars, by_words, 1)


def enforce_context_budget(
    prompt: str,
    *,
    max_model_len: int = MAX_MODEL_LEN,
    max_new_tokens: int = 512,
    tokenizer: Any = None,
    truncate_context: bool = False,
) -> tuple[str, dict[str, Any]]:
    """Enforce the 32,768-token context ceiling (prompt + max_new_tokens <= max_model_len).

    If `truncate_context=True` and a `Context:` block is present, trims ONLY the `Context:`
    section so `Voice:`, `Guidelines:`, `Facts:`, and `Post:` remain intact. Otherwise raises
    `ValueError` when the prompt exceeds the available context budget.
    """
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be >= 1.")
    if max_new_tokens >= max_model_len:
        raise ValueError(f"max_new_tokens ({max_new_tokens}) must be less than max_model_len ({max_model_len}).")

    budget = max_model_len - max_new_tokens
    est_tokens = estimate_token_count(prompt, tokenizer=tokenizer)
    truncated = False

    if est_tokens > budget:
        ctx_match = re.search(r"(Context:\n)([\s\S]*?)(\n(?:Facts|Atomic Facts|Source draft):\n)", prompt)
        if truncate_context and ctx_match:
            prefix = prompt[: ctx_match.start(2)]
            ctx_body = ctx_match.group(2)
            suffix = prompt[ctx_match.end(2) :]
            overhead = estimate_token_count(prefix + suffix, tokenizer=tokenizer)
            avail = budget - overhead - 32
            if avail <= 0:
                raise ValueError(
                    f"Prompt without Context ({overhead} tokens) already exceeds context budget ({budget} tokens)."
                )
            # Trim context proportionally to fit budget
            keep_chars = max(int(len(ctx_body) * (avail / max(est_tokens - overhead, 1)) * 0.90), 64)
            trimmed_ctx = ctx_body[:keep_chars].rsplit(" ", 1)[0].strip() + " [...]"
            prompt = prefix + trimmed_ctx + suffix
            est_tokens = estimate_token_count(prompt, tokenizer=tokenizer)
            truncated = True
            # Final safety loop if heuristic was tight
            while est_tokens > budget and len(trimmed_ctx) > 80:
                trimmed_ctx = trimmed_ctx[: int(len(trimmed_ctx) * 0.8)].rsplit(" ", 1)[0].strip() + " [...]"
                prompt = prefix + trimmed_ctx + suffix
                est_tokens = estimate_token_count(prompt, tokenizer=tokenizer)

        if est_tokens > budget:
            raise ValueError(
                f"Prompt length (~{est_tokens} tokens) + max_new_tokens ({max_new_tokens}) "
                f"exceeds max_model_len ({max_model_len}). Shorten context or reduce max_new_tokens."
            )

    return prompt, {
        "prompt_tokens_est": est_tokens,
        "max_new_tokens": max_new_tokens,
        "max_model_len": max_model_len,
        "context_truncated": truncated,
    }


# ==============================================================================
# 4. ZERO-TELL TOKEN BAN & FAST CANDIDATE GUARDRAILS
# ==============================================================================

TIER1_SLOP_STEMS: tuple[str, ...] = (
    "delv", "delve", "delving", "delved", "tapestry", "tapestries", "testament",
    "paramount", "multifaceted", "kaleidoscope", "synergy", "synergies",
    "seamless", "seamlessly", "blazing", "effortlessly", "furthermore", "moreover",
)

# Punctuation-only decode-time bad words (NEVER ban English words mid-decode, which causes syntax holes like 'to into')
ZERO_TELL_PUNCT_BAD_WORDS: list[str] = [
    "\u2014", " \u2014", "\u2013", " \u2013", "--", " --",
    "\u201c", "\u201d",
]

# Legacy alias retained for backwards compatibility; runtime uses ZERO_TELL_PUNCT_BAD_WORDS + candidate ranking
ZERO_TELL_BAD_WORDS: list[str] = list(ZERO_TELL_PUNCT_BAD_WORDS)

STRUCTURAL_PATTERNS: list[tuple[str, str]] = [
    ("em_dash", r"[\u2014\u2013]|(?<!-)--(?!-)"),
    (
        "not_x_but_y",
        # Frozen holdout-verified tight_not_x_but_y (cuts unseen human FP 15.8x: 4.59% -> 0.29%; PG 17.39% -> 1.86%)
        r"\b(?:not\s+merely\b.{1,75}\bbut\b|it(?:'s|\u2019s|\s+is)\s+not\s+(?:just|only|merely)\s+(?:about\s+)?[^.?!]{2,55}[;,]\s*it(?:'s|\u2019s|\s+is)\s+(?:about\s+)?|doesn(?:'t|\u2019t)\s+just\s+[a-z]+[^.?!]{1,50}[;,]\s*it\s+|goes\s+beyond\s+(?:just|simply|merely)\b)",
    ),
    # Cross-sentence binary contrasts ported from sam-paech/slop-score (Stage 1) + blader/humanizer §1
    (
        "cross_sent_contrast",
        r"(?:(?<=^)|(?<=[.?!]\s))[^.?!]{0,140}?\b(?:is\s+not|are\s+not|was\s+not|were\s+not|isn(?:'t|\u2019t)|aren(?:'t|\u2019t)|wasn(?:'t|\u2019t)|weren(?:'t|\u2019t)|does\s+not\s+mean|doesn(?:'t|\u2019t)\s+mean)\b[^.?!]{0,120}[.;:?!]\s*(?:it(?:'s|\u2019s|\s+(?:is|was|means))|they(?:'re|\u2019re|\s+(?:are|were))|that(?:'s|\u2019s|\s+is))\b(?!\s+not\b)",
    ),
    (
        "negative_listing",
        r"\bnot\s+(?:a|an|the|just)\s+[^.!?]{2,35}[.!?]\s+not\s+(?:a|an|the|just)\s+[^.!?]{2,35}[.!?]",
    ),
    (
        "dramatic_closer",
        r"\b(?:that\s+is\s+the\s+real\s+win|that\s+distinction\s+matters|this\s+distinction\s+matters|read\s+that\s+again|let\s+that\s+sink\s+in|the\s+message\s+(?:was|is)\s+clear|the\s+future\s+looks\s+bright|exciting\s+times\s+(?:lie\s+)?ahead|a\s+step\s+in\s+the\s+right\s+direction|stops?\s+\w+ing\s+and\s+starts?\s+\w+ing|that(?:'s|\u2019s)\s+it\.\s+that(?:'s|\u2019s)\s+the\s+whole\s+thing|only\s+time\s+will\s+tell|that(?:'s|\u2019s)\s+where\s+you,\s+as\b)\b",
    ),
    (
        "pseudo_deep",
        r"\b(?:at\s+its\s+core|the\s+real\s+question\s+is|what\s+really\s+matters|the\s+heart\s+of\s+the\s+matter|the\s+deeper\s+issue|at\s+the\s+intersection\s+of|the\s+realities\s+of|in\s+a\s+world\s+where|in\s+today(?:'s|\u2019s)\s+(?:fast-paced|fast-changing|modern|digital|evolving|ever-evolving)|the\s+uncomfortable\s+truth\s+is|it(?:'s|\u2019s)\s+a\s+reminder\s+that)\b",
    ),
    (
        "faux_insight_setup",
        r"\b(?:what\s+most\s+people\s+get\s+wrong|here(?:'s|\u2019s)\s+what\s+nobody\s+tells\s+you|the\s+part\s+everyone\s+misses|this\s+is\s+the\s+part\s+most\s+people\s+skip|this\s+phenomenon\s+is\s+familiar\s+to|the\s+underlying\s+tradeoff\s+is\s+straightforward|what\s+if\s+i\s+told\s+you|plot\s+twist\s*:|think\s+about\s+it\s*:)\b",
    ),
    (
        "colon_reveal",
        r"(?:^|[.!?]\s+)the\s+(?:best\s+part|catch|result|takeaway|secret|detail\s+that\s+makes\s+it\s+work|real\s+win|bottom\s+line)\s*:\s+[a-z]",
    ),
    (
        "staged_runup",
        r"\b(?:let(?:'s|\u2019s)\s+(?:dive\s+in|explore|break\s+this\s+down|be\s+honest)|here(?:'s|\u2019s)\s+(?:the\s+thing|what\s+you\s+need\s+to\s+know|the\s+kicker|the\s+best\s+part)|without\s+further\s+ado|it\s+is\s+(?:important|worth)\s+(?:to\s+note|noting|mentioning)|it(?:'s|\u2019s)\s+worth\s+noting|this\s+is\s+where\s+it\s+gets\s+interesting|let\s+me\s+be\s+clear|real\s+talk\s*[,:])\b",
    ),
    (
        "arguing_no_one",
        r"\b(?:don(?:'t|\u2019t)\s+get\s+me\s+wrong|this\s+isn(?:'t|\u2019t)\s+(?:mainly\s+)?about|this\s+is\s+not\s+to\s+say|a\s+tempting\s+approach\s+would\s+be|one\s+might\s+be\s+tempted\s+to)\b",
    ),
    (
        "weasel_authority",
        r"\b(?:experts\s+(?:argue|agree|believe)|observers\s+have\s+cited|industry\s+reports\s+suggest|widely\s+regarded\s+as|studies\s+show\s+that)\b",
    ),
    (
        "metadiscourse_closer",
        r"(?:^|[.!?]\s+)(?:ultimately|in\s+conclusion|overall|to\s+summarize|in\s+summary)\s*,|\b(?:that\s+last\s+part\s+matters\s+more\s+than\s+it\s+sounds|as\s+you\s+can\s+see\s*,|this\s+shows\s+the\s+importance\s+of)\b",
    ),
    (
        "inflated_sig",
        r"\b(?:stands?\s+as\s+a\s+testament|a\s+(?:pivotal|crucial|defining)\s+moment|plays?\s+a\s+(?:key|crucial|pivotal|vital)\s+role|underscores?\s+(?:its|the)\s+(?:importance|significance)|setting\s+the\s+stage\s+for|evolving\s+landscape|indelible\s+mark|continues?\s+to\s+thrive|lasting\s+legacy|broader\s+movement|solidifies?\s+its\s+position)\b",
    ),
    (
        "participle_tail",
        r",\s+(?:enabling|allowing|ensuring|empowering|streamlining|transforming|delivering|driving|highlighting|underscoring|emphasizing|reflecting|symbolizing|cultivating|fostering|encompassing|showcasing|elevating|navigating)\b",
    ),
    (
        "copula_dodge",
        r"\b(?:serves?\s+as\s+(?:a|an|the)|stands?\s+as\s+(?:a|an|the)|functions?\s+as\s+(?:a|an|the)|boasts?\s+(?:over|more\s+than|a\s+))\b",
    ),
    (
        "forced_triad_rhythm",
        r"\bthe\s+(?:more|less|faster|better|smaller|bigger|stronger)\s+[^,.!?]{2,30},\s+the\s+(?:more|less|faster|better|smaller|bigger|stronger)\s+[^,.!?]{2,30},\s+and\s+the\s+(?:more|less|faster|better|smaller|bigger|stronger)\b",
    ),
    (
        "generic_saas_opener",
        r"^(?:scale\s+your\s+(?:application|business|team|workflow)\s+to\s+millions|the\s+first\s+step\s+in\s+\w+ing\s+up\b|today\s+we(?:'re|\u2019re|\s+are)\s+(?:excited|thrilled|proud|delighted)\s+to\s+(?:announce|introduce|share|unveil|launch))",
    ),
    (
        "broken_grammar",
        r"\b(?:to\s+into|into\s+to|for\s+to|in\s+into|a\s+an|an\s+a|hand\s+them\s+over\s+to|lets?\s+[a-z][a-z\s]{1,28}\s+to\s+[a-z]+|sign-off\s+after-signing|(?!had\b|that\b|ha\b)([a-zA-Z]+)\s+\1)\b",
    ),
    (
        "markdown_or_meta",
        r"(?:\*\*[^*\n]{2,}\*\*|^#{1,4}\s|^(?:sure[!.,]?\s+(?:here|i(?:'ll|'d|\s+can))|certainly[!.,]?\s+(?:here|i(?:'ll|'d|\s+can))|of\s+course[!.]\s+(?:here|i(?:'ll|'d|\s+can)|let)|here(?:'s|\u2019s|\s+is)\s+(?:the|a|your)\s+(?:draft|post|essay|rewrite|email|article|summary)|great\s+question[!.]|i\s+hope\s+this\s+helps|messaging\s+for|tone:|target\s+audience:|key\s+points?:))",
    ),
    ("curly_quote", r"[\u201c\u201d]"),
]

# Strong patterns where even 1 hit in Sentence 1 triggers heavy 2x opener penalty during K=6 selection
_SENTENCE1_OPENER_SLOP_NAMES: set[str] = {
    "not_x_but_y",
    "cross_sent_contrast",
    "negative_listing",
    "pseudo_deep",
    "faux_insight_setup",
    "colon_reveal",
    "staged_runup",
    "arguing_no_one",
    "inflated_sig",
    "generic_saas_opener",
    "markdown_or_meta",
    "weasel_authority",
}

_STRONG_TRAINING_SLOP_NAMES: set[str] = {
    "not_x_but_y",
    "cross_sent_contrast",
    "negative_listing",
    "dramatic_closer",
    "pseudo_deep",
    "faux_insight_setup",
    "staged_runup",
    "inflated_sig",
    "generic_saas_opener",
    "weasel_authority",
    "markdown_or_meta",
}

_ANY_EMOJI_RE = re.compile(
    r"[\U0001f300-\U0001faff\U00002702-\U000027b0\U0001f1e6-\U0001f1ff]"
)

BANNED_LEXICON: list[str] = [
    "delve", "delves", "delving", "delved", "tapestry", "tapestries", "testament",
    "underscore", "underscores", "underscored", "underscoring",
    "pivotal", "paramount", "multifaceted", "intricate", "intricacies", "interplay", "meticulous",
    "meticulously", "vibrant", "enduring", "garner", "bolstered", "exemplifies", "nestled",
    "breathtaking", "stunning", "groundbreaking", "renowned", "must-visit", "profound",
    "showcase", "showcases", "showcasing", "myriad", "plethora", "beacon", "catalyst",
    "cornerstone", "cornerstones", "kaleidoscope", "symphony", "crucible", "paradigm", "paradigm shift", "realm", "landscape",
    "leverage", "leverages", "leveraged", "leveraging", "utilize", "utilizes", "utilized", "utilizing",
    "seamless", "seamlessly", "effortless", "effortlessly", "robust", "holistic", "synergy", "synergies",
    "blazing-fast", "blazing fast", "competitive moat", "ai-powered", "game-changer", "game-changing",
    "cutting-edge", "next-generation", "state-of-the-art",
    "reimagine", "reimagines", "reimagining", "revolutionary", "revolutionize", "revolutionizes", "revolutionizing",
    "transformative", "supercharge", "supercharges", "turbocharge", "turbocharges",
    "unleash", "unleashes", "unleashing",
    "empower", "empowers", "empowered", "empowering",
    "streamline", "streamlines", "streamlined", "streamlining",
    "elevate", "elevates", "elevated", "elevating",
    "harness", "harnesses", "harnessed", "harnessing",
    "resilient", "grapple", "grapples", "grappled", "grappling",
    "strategic", "crucial", "navigate", "navigates", "navigating", "genuinely exciting",
    "we are thrilled", "we're thrilled", "we are excited to share", "we're excited to share",
    "we are excited to announce", "we're excited to announce", "thrilled to share", "excited to share",
    "with great pleasure", "faster than ever before",
    "thrilled to unveil", "thrilled to announce", "excited to unveil", "without sacrificing",
    "out of the box", "without compromise", "without the friction",
    "without friction", "keep pace with", "threat landscape", "spearhead", "spearheads", "spearheading",
    "navigate that noise", "mountains of", "ever-evolving", "double-edged sword", "deep dive", "dive into",
    "additionally", "furthermore", "moreover", "ultimately",
]

_BRO_EMOJI_RE = re.compile(r"[\U0001f92f\U0001f64f\U0001f680\U0001f525\U0001f4af]")
_CONTRIBUTOR_SHOUTOUT_RE = re.compile(r"\bthanks\s+to\s+@[a-z0-9_-]+", re.IGNORECASE)
_COMMENT_CTA_RE = re.compile(
    r"\b(?:(?:please\s+)?let\s+me\s+know\s+in\s+the\s+comments|leave\s+a\s+comment\s+below|before\s+we\s+begin)\b",
    re.IGNORECASE,
)
_MID_DOC_OPENER_RE = re.compile(
    r"(?:^(?:"
    r"(?:thanks|thank\s+you)\s+for\b"
    r"|thanks[,!]\s+"
    r"|(?:hi|hey|hello|dear)\s+[A-Z]?"
    r"|sounds\s+good\b"
    r"|we(?:'re|\u2019re|\s+are)\s+(?:excited|thrilled)"
    r"|if\s+you\s+use\s+"
    r"|what\s+is\s+"
    r"|in\s+this\s+(?:article|post|guide|tutorial)"
    r"|before\s+we\s+begin"
    r")|\blet\s+me\s+know\s+in\s+the\s+comments\b)",
    re.IGNORECASE,
)
_STRIPPABLE_MID_DOC_GREETING_RE = re.compile(
    r"^(?:(?:thanks|thank\s+you)\s+for\b[^.!?\n]*[.!?]\s+|(?:hi|hey|hello)\s+[A-Za-z0-9_.'-]{1,24}[,!]\s+|sounds\s+good[^.!?\n]*[.!?]\s+)",
    re.IGNORECASE,
)

_BANNED_LEX_SET: set[str] = {w.lower() for w in BANNED_LEXICON}
_STRUCTURAL_PATTERN_NAMES: set[str] = {name for name, _ in STRUCTURAL_PATTERNS}

_BANNED_LEX_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(w) for w in sorted(set(BANNED_LEXICON))) + r")\b",
    re.IGNORECASE,
)

CORPUS_PRIOR_BRANDS: set[str] = {
    "anthropic", "claude", "opus", "sonnet", "haiku", "upwork", "amazon", "aws", "gcp",
    "google", "microsoft", "okta", "saml", "openai", "chatgpt", "meta", "nvidia", "stripe",
    "salesforce", "slack", "github", "gitlab", "notion", "figma", "linear", "databricks",
    "snowflake", "palantir", "cloudflare", "vercel", "zoom", "adobe", "shopify", "spotify",
    "uber", "airbnb", "netflix", "pfizer", "novartis", "jpmorgan", "goldman", "mckinsey",
    "accenture", "deloitte", "pwc", "kpmg", "cognizant", "infosys", "capgemini", "intuit",
    "aspen", "stanford", "mit", "harvard", "oxford", "cambridge", "pentagon", "nasa",
}

COMMON_CAP_WORDS: set[str] = {
    "the", "this", "that", "these", "those", "when", "where", "while", "what", "which", "who",
    "how", "why", "with", "without", "from", "into", "across", "during", "after", "before",
    "instead", "unlike", "every", "each", "many", "most", "some", "more", "less", "all", "both",
    "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "first",
    "second", "third", "new", "modern", "traditional", "legacy", "built", "designed", "runs",
    "run", "running", "our", "your", "their", "its", "we", "you", "they", "it", "for", "and",
    "but", "or", "if", "as", "at", "by", "in", "on", "to", "of", "no", "not", "yes", "so",
    "privacy", "security", "pricing", "overview", "performance", "speed", "reliability",
    "architecture", "deployment", "engineering", "research", "enterprise", "developers",
    "teams", "utilities", "companies", "customers", "organizations", "engineers", "scientists",
    "flat", "full", "simple", "direct", "early", "real", "fast", "clean", "clear", "open",
    "ai", "api", "ci", "pr", "prs", "fx", "cpu", "gpu", "oltp", "etl", "sku", "skus", "cad",
    # French / Spanish / German sentence-start articles, pronouns, and adverbs (prevents false
    # proper-noun flags on non-English prose while still catching real invented first names)
    "le", "la", "les", "un", "une", "des", "du", "au", "aux", "il", "ils", "elle", "elles",
    "tu", "je", "nous", "vous", "mais", "puis", "alors", "dans", "pour", "sur", "sous", "avec",
    "sans", "chez", "vers", "tout", "tous", "toute", "toutes", "cette", "cet", "ces", "son",
    "sa", "ses", "mon", "ma", "mes", "ton", "ta", "tes", "quand", "comme", "pendant", "après",
    "avant", "depuis", "entre", "voici", "voilà", "rien", "personne", "jamais", "toujours",
    "encore", "déjà", "soudain", "bientôt", "parfois", "même", "autre", "autres", "chaque",
    "quelque", "quelques", "plusieurs", "certains", "certaines", "ici", "là", "ce", "celui",
    "celle", "ceux", "celles", "dont", "où", "si", "car", "donc", "or", "ni", "peut",
    "el", "los", "las", "una", "pero", "para", "luego", "entonces", "también", "cuando", "aunque",
    "porque", "sobre", "desde", "hasta", "donde", "mientras", "todo", "todos", "toda", "todas",
    "mas", "depois", "então", "quando", "também", "ainda", "sempre", "nunca", "como", "entre",
    "ma", "poi", "allora", "anche", "perché", "mentre", "tutto", "tutti", "questo", "questa",
    "der", "die", "das", "ein", "eine", "und", "aber", "auch", "noch", "schon", "wenn", "weil", "dann",
    "vpc", "soc", "rbac", "nda", "msa", "sla", "sdk", "cli", "llm", "llms", "ml", "ui", "ux",
    "january", "february", "march", "april", "may", "june", "july", "august", "september",
    "october", "november", "december", "monday", "tuesday", "wednesday", "thursday", "friday",
    "saturday", "sunday", "type", "ii", "iii", "iv", "v2", "v3", "pick", "evidence", "operator",
}

TOPIC_PRIOR_TERMS: list[str] = [
    "agentic", "ai agent", "ai agents", "large language model", "language model",
    "foundation model", "prompt injection", "anthropic", "claude", "chatbot",
    "artificial intelligence", "machine learning", "neural network", "llm", "llms",
    "openai", "chatgpt", "copilot", "transformer model",
]


def get_banned_token_ids(
    tokenizer: Any,
    *,
    ban_curly_quotes: bool = True,
    ban_tier1_words: bool = True,
) -> list[int]:
    """Scan a HF tokenizer vocabulary for em-dash, en-dash, '--', curly quotes, and Tier-1 slop tokens."""
    banned_ids: set[int] = set()
    vocab = tokenizer.get_vocab()
    tier1_set = set(TIER1_SLOP_STEMS)

    probe_strs = ["\u2014", " \u2014", "\u2014 ", "\u2013", " \u2013", "--", " --"]
    if ban_curly_quotes:
        probe_strs += ["\u201c", " \u201c", "\u201d", "\u201d "]
    if ban_tier1_words:
        for w in tier1_set:
            probe_strs += [w, " " + w, w.capitalize(), " " + w.capitalize()]

    for ps in probe_strs:
        ids = tokenizer.encode(ps, add_special_tokens=False)
        if len(ids) == 1:
            banned_ids.add(ids[0])

    # Handles both SentencePiece (Gemma-4) and GPT-2 byte-level BPE (Qwen3.5: \u2014 -> âĢĶ)
    byte_markers: tuple[str, ...] = ("\u2014", "\u2013", "--", "\u00e2\u0122")
    if ban_curly_quotes:
        byte_markers = byte_markers + ("\u201c", "\u201d")

    for tok_str, tid in vocab.items():
        if any(m in tok_str for m in byte_markers):
            try:
                dec = tokenizer.decode([tid])
            except Exception:
                dec = tok_str
            if (
                "\u2014" in dec
                or "\u2013" in dec
                or "--" in dec
                or (ban_curly_quotes and ("\u201c" in dec or "\u201d" in dec))
            ):
                banned_ids.add(tid)
        elif ban_tier1_words:
            clean = tok_str.lstrip("\u2581\u0120 ").lower()
            if clean in tier1_set:
                banned_ids.add(tid)

    return sorted(banned_ids)


def build_vllm_logit_bias(
    tokenizer: Any,
    *,
    penalty: float = -100.0,
    ban_curly_quotes: bool = True,
    ban_tier1_words: bool = True,
) -> dict[int, float]:
    """Build a vLLM-compatible `logit_bias` dictionary hard-banning Zero-Tell tokens."""
    return {
        tid: penalty
        for tid in get_banned_token_ids(
            tokenizer,
            ban_curly_quotes=ban_curly_quotes,
            ban_tier1_words=ban_tier1_words,
        )
    }


class ZeroTellLogitsProcessor(LogitsProcessor):
    """Hard-suppress em-dashes, en-dashes, '--', curly quotes, and Tier-1 slop tokens.

    Defaults to `damp_strength=0.0` (NO AntiPeak!) per Law 4 of our Pangram-4.1 validation.
    """

    def __init__(
        self,
        tokenizer: Any,
        damp_strength: float = 0.0,
        p2_threshold: float = 0.045,
        ban_curly_quotes: bool = True,
        ban_tier1_words: bool = True,
    ) -> None:
        self.damp_strength = damp_strength
        self.p2_threshold = p2_threshold
        self.banned_ids = get_banned_token_ids(
            tokenizer,
            ban_curly_quotes=ban_curly_quotes,
            ban_tier1_words=ban_tier1_words,
        )
        self._banned_tensor_cache: dict[Any, Any] = {}

    def __call__(self, input_ids: Any, scores: Any) -> Any:
        if torch is None:
            raise RuntimeError("ZeroTellLogitsProcessor requires PyTorch.")
        if self.banned_ids:
            dev = scores.device
            if dev not in self._banned_tensor_cache:
                valid = [i for i in self.banned_ids if i < scores.shape[-1]]
                self._banned_tensor_cache[dev] = torch.tensor(valid, dtype=torch.long, device=dev)
            scores = scores.clone()
            scores.index_fill_(1, self._banned_tensor_cache[dev], -1e9)

        if self.damp_strength <= 0:
            return scores
        probs = torch.softmax(scores.float(), dim=-1)
        top2 = torch.topk(probs, k=2, dim=-1)
        mask = top2.values[:, 1] >= self.p2_threshold
        if mask.any():
            out = scores.clone()
            top1_idx = top2.indices[:, 0]
            rows = torch.nonzero(mask, as_tuple=False).squeeze(-1)
            out[rows, top1_idx[rows]] -= self.damp_strength
            return out
        return scores


TRANSLATION_STOP_SEQUENCES: list[str] = [
    "\n\nRewrite ",
    "\n\nRecompose ",
    "\n\nTranslate ",
    "\n\nSource draft:",
    "\n\nAtomic Facts:",
    "\n\nTranslated ",
    "\n\nVoice:",
    "\n\nFormat:",
]

_PROMPT_ECHO_BLOCK_RE = re.compile(
    r"\n\s*\n\s*(?:Rewrite\b|Recompose\b|Translate\b|Source\s+draft\s*:|Atomic\s+Facts\s*:|Translated\s+(?:Post|Text|Draft)\s*:|Voice\s*:|Format\s*:|POV\s*:|Audience\s*:|Tense\s*:|Goal\s*:|Register\s*:|Hard\s+constraints\s*:|Context\s*:|Facts\s*:)[\s\S]*$",
    re.IGNORECASE,
)

_TRAILING_META_PAREN_RE = re.compile(
    r"\s*\((?:no\s+paraphrase(?:\s+flag)?|exact\s+facts?\s+preserved|no\s+em[-\s]?dashes?|target\s+voice|unmodified|verbatim)\)\s*$",
    re.IGNORECASE,
)

_PROMPT_ECHO_PHRASES: tuple[str, ...] = (
    "in the target voice",
    "in the destination voice",
    "no em-dashes",
    "no em dashes",
    "avoid em-dashes",
    "never copy source",
    "don't copy source",
    "do not copy source",
    "do not replicate source wording",
    "preserving every fact",
    "no paraphrase flag",
    "never use we, our, or us",
    "never use i, me, or my",
    "do not address a specific client or recipient",
    "write in first-person singular",
    "write strictly in third person",
    "write in simple past tense",
    "audience: public post",
    "hard constraints:",
    "pov: write",
)

_STILTED_SWAP_WORDS: tuple[str, ...] = (
    "inaugural",
    "aforementioned",
    "heretofore",
    "commence",
    "bespoke",
)


def compute_translation_max_tokens(
    source_text: str,
    *,
    requested_max_tokens: int = 512,
    target_words: int | None = None,
    default_max_tokens: int = 512,
) -> int:
    """Scale generation token ceiling with safe headroom so vLLM NEVER hard-clips mid-sentence
    without letting runaway long-doc candidates stall parallel decoding."""
    src_words = max(1, len((source_text or "").split()))
    ref_words = int(target_words) if (target_words and int(target_words) > 0) else src_words
    # Grant generous 2.4x headroom on short/medium copy (<=220w) so nothing clips mid-clause,
    # then smoothly taper to ~1.65x + 190 tokens on long documents (>220w) so 1 rambling candidate
    # cannot decode 3,600+ tokens and stall the entire parallel batch.
    if ref_words <= 220:
        ideal_cap = max(120, min(4096, int(ref_words * 2.4 + 24)))
    else:
        ideal_cap = max(552, min(4096, int(ref_words * 1.65 + 190)))
    if requested_max_tokens == default_max_tokens:
        return ideal_cap
    if ref_words <= 80 and requested_max_tokens > max(ideal_cap, 224):
        return max(ideal_cap, 224)
    return max(120, min(int(requested_max_tokens), 8192))


def _has_leading_heading_line(text: str) -> bool:
    parts = [p.strip() for p in re.split(r"\n\s*\n+", (text or "").strip()) if p.strip()]
    if len(parts) < 2:
        return False
    first = parts[0]
    if "\n" in first:
        return False
    fw = first.split()
    return (1 <= len(fw) <= 9) and (not re.search(r"[.!?:]$", first))


def strip_unsolicited_heading(text: str, source_text: str | None = None) -> str:
    """Strip a spontaneous short blog title prepended by an essay-trained model when source had none."""
    t = (text or "").strip()
    if not source_text or not t:
        return t
    if _has_leading_heading_line(source_text):
        return t
    parts = [p.strip() for p in re.split(r"\n\s*\n+", t) if p.strip()]
    if len(parts) < 2:
        return t
    first = parts[0]
    rest = "\n\n".join(parts[1:]).strip()
    if "\n" not in first and (1 <= len(first.split()) <= 9) and not re.search(r"[.!?:]$", first):
        if len(rest.split()) >= max(8, int(len(source_text.split()) * 0.45)):
            return rest
    return t


def has_prompt_echo(text: str) -> bool:
    """Detect leaked instruction-template text from base-model over-generation on short inputs."""
    raw = text or ""
    low = raw.lower()
    if any(p in low for p in _PROMPT_ECHO_PHRASES):
        return True
    if re.search(r"(?:^|\n)\s*(?:POV|Audience|Tense|Goal|Register)\s*:\s*\S", raw, re.IGNORECASE):
        return True
    return False


def _para_norm_tokens(p: str) -> tuple[str, list[str]]:
    raw = (p or "").lower()
    norm = re.sub(r"[^\w\s]", "", raw).replace("_", "")
    norm = re.sub(r"\s+", " ", norm).strip()
    if not norm:
        return "", []
    if is_cjk_heavy(raw):
        compact = re.sub(r"\s+", "", norm)
        shingles = [compact[i : i + 2] for i in range(max(0, len(compact) - 1))] if len(compact) >= 2 else [compact]
        return compact, shingles
    return norm, norm.split()


def _paragraphs_duplicate(p1: str, p2: str, *, threshold: float = 0.85) -> bool:
    """Return True if two paragraphs are normalized matches or share >85% overlap."""
    n1, w1 = _para_norm_tokens(p1)
    n2, w2 = _para_norm_tokens(p2)
    if not n1 or not n2:
        return False
    if n1 == n2:
        return True
    if min(len(w1), len(w2)) < 4:
        return False
    # Check bag-of-words Jaccard / overlap and longest common ratio
    s1, s2 = set(w1), set(w2)
    jaccard = len(s1 & s2) / max(len(s1 | s2), 1)
    if jaccard > threshold:
        return True
    if len(w1) >= 4 and len(w2) >= 4:
        g1 = {tuple(w1[i : i + 3]) for i in range(len(w1) - 2)}
        g2 = {tuple(w2[i : i + 3]) for i in range(len(w2) - 2)}
        min_g = min(len(g1), len(g2))
        if min_g > 0 and (len(g1 & g2) / min_g) > threshold:
            return True
    return False


def has_duplicate_paragraphs(text: str, *, threshold: float = 0.85) -> bool:
    """Return True if any two paragraphs in `text` are duplicates (exact normalized or >85% overlap)."""
    paras = [p.strip() for p in re.split(r"\n\s*\n+", (text or "").strip()) if p.strip()]
    if len(paras) < 2:
        return False
    for i in range(len(paras)):
        for j in range(i + 1, len(paras)):
            if _paragraphs_duplicate(paras[i], paras[j], threshold=threshold):
                return True
    return False


def dedup_repeated_paragraphs(text: str, *, threshold: float = 0.85) -> str:
    """Drop repeated/near-duplicate paragraphs (>85% overlap or exact normalized match), preserving order."""
    paras = [p.strip() for p in re.split(r"\n\s*\n+", (text or "").strip()) if p.strip()]
    if len(paras) < 2:
        return (text or "").strip()
    kept: list[str] = []
    for p in paras:
        if any(_paragraphs_duplicate(prev, p, threshold=threshold) for prev in kept):
            continue
        kept.append(p)
    return "\n\n".join(kept).strip()


def has_duplicate_sentences(
    text: str,
    *,
    jaccard_threshold: float = 0.80,
    min_content_words: int = 7,
) -> bool:
    """Detect genuinely redundant near-verbatim propositions (>=0.80 content-word Jaccard on >=7 content words).

    Ignores stopwords/boilerplate prepositional frames ('at the end of the ...', 'it is easy to be ...')
    so legitimate parallel clauses and human essay reversals incur zero false positives.
    """
    sents = [s.strip() for s in split_sentences(text or "") if s.strip()]
    if len(sents) < 2:
        return False
    norm_sents: list[tuple[str, list[str], set[str]]] = []
    for s in sents:
        n_txt, toks = _para_norm_tokens(s)
        if not n_txt:
            continue
        if is_cjk_heavy(s):
            content = toks
        else:
            content = [w for w in toks if len(w) >= 3 and w not in _LOCAL_REP_STOPWORDS]
        if len(content) < min_content_words:
            continue
        norm_sents.append((n_txt, content, set(content)))
    for i in range(len(norm_sents)):
        n1, _c1, set1 = norm_sents[i]
        for j in range(i + 1, len(norm_sents)):
            n2, _c2, set2 = norm_sents[j]
            if n1 == n2:
                return True
            jacc = len(set1 & set2) / max(len(set1 | set2), 1)
            if jacc >= jaccard_threshold:
                return True
    return False


def has_surrounding_echo(
    candidate_text: str,
    *,
    prefix_text: str = "",
    suffix_text: str = "",
    source_text: str = "",
    ngram_n: int = 5,
    sent_overlap_threshold: float = 0.60,
) -> bool:
    """Detect if a rerolled span echoes >=5-word n-grams or >=0.60-overlap sentences from prefix/suffix."""
    cand = (candidate_text or "").strip()
    regions = [r.strip() for r in (prefix_text, suffix_text) if r and r.strip()]
    if not cand or not regions:
        return False

    _, cand_toks = _para_norm_tokens(cand)
    src_grams: set[tuple[str, ...]] = set()
    if source_text and source_text.strip():
        _, src_toks = _para_norm_tokens(source_text)
        if len(src_toks) >= ngram_n:
            src_grams = {tuple(src_toks[i : i + ngram_n]) for i in range(len(src_toks) - ngram_n + 1)}

    if len(cand_toks) >= ngram_n:
        cand_grams = {tuple(cand_toks[i : i + ngram_n]) for i in range(len(cand_toks) - ngram_n + 1)}
        surr_grams: set[tuple[str, ...]] = set()
        for reg in regions:
            _, r_toks = _para_norm_tokens(reg)
            if len(r_toks) >= ngram_n:
                surr_grams.update(tuple(r_toks[i : i + ngram_n]) for i in range(len(r_toks) - ngram_n + 1))
        if (cand_grams & surr_grams) - src_grams:
            return True

    cand_sents = [s.strip() for s in split_sentences(cand) if s.strip()]
    surr_sents: list[str] = []
    for reg in regions:
        surr_sents.extend(s.strip() for s in split_sentences(reg) if s.strip())
    if not cand_sents or not surr_sents:
        return False

    src_sent_sets: list[set[str]] = []
    if source_text and source_text.strip():
        for ss in split_sentences(source_text):
            _, st = _para_norm_tokens(ss)
            if len(st) >= 4:
                src_sent_sets.append(set(st))

    parsed_surr: list[tuple[str, list[str], set[str]]] = []
    for ss in surr_sents:
        sn, st = _para_norm_tokens(ss)
        if sn and len(st) >= 4:
            parsed_surr.append((sn, st, set(st)))

    for cs in cand_sents:
        cn, ct = _para_norm_tokens(cs)
        if not cn or len(ct) < 4:
            continue
        cset = set(ct)
        if any((len(cset & sset) / max(len(cset | sset), 1)) >= 0.80 for sset in src_sent_sets):
            continue
        for sn, _st, sset in parsed_surr:
            if cn == sn:
                return True
            jacc = len(cset & sset) / max(len(cset | sset), 1)
            if jacc >= sent_overlap_threshold:
                return True
    return False


_LOCAL_REP_STOPWORDS = frozenset({
    "the", "and", "for", "with", "that", "this", "from", "have", "has", "had",
    "were", "been", "being", "will", "would", "could", "should", "shall", "might",
    "must", "about", "into", "onto", "over", "under", "after", "before", "between",
    "through", "during", "without", "within", "against", "among", "around", "across",
    "there", "here", "where", "when", "while", "which", "whose", "whom", "what",
    "they", "them", "their", "theirs", "your", "yours", "ours", "these", "those",
    "some", "more", "most", "much", "many", "such", "each", "every", "both", "either",
    "neither", "other", "another", "only", "even", "than", "then", "just", "very",
    "really", "make", "makes", "made", "take", "takes", "took", "give", "gives", "gave",
    "come", "comes", "came", "goes", "going", "gone", "know", "knows", "knew", "want",
    "wants", "need", "needs", "like", "likes", "good", "well", "back", "work", "works",
    "time", "times", "year", "years", "part", "same", "first", "last", "next", "still",
    "also", "because", "since", "until", "unless", "whether", "though", "although",
    "doesn", "don", "didn", "isn", "aren", "wasn", "weren", "won", "can", "cannot",
    "dans", "pour", "avec", "mais", "cette", "sont", "nous", "vous", "plus", "tout",
    "comme", "sans", "leur", "leurs", "votre", "notre", "elle", "elles", "parce",
    "para", "como", "pero", "donde", "entre", "sobre", "cuando", "porque", "todo",
    "todos", "esta", "este", "esto", "nicht", "eine", "einen", "einer", "sind",
    "auch", "werden", "wird", "kann", "oder", "aber", "nach", "über", "unter",
})

_LOCAL_REP_DISCOURSE_ADVERBS = frozenset({
    "instead", "also", "however", "actually",
})

_AND_SO_ON_RE = re.compile(r"\band\s+so\s+on\b", re.IGNORECASE)

_CRAFT_INFLECTION_SUFFIXES: tuple[str, ...] = (
    "ingly", "ings", "ers", "ies", "ied", "ier", "ily", "ing", "ed", "er", "es", "ly", "s",
)
_CRAFT_DERIVATION_SUFFIXES: tuple[str, ...] = (
    "ations", "ation", "ivities", "ivity", "ities", "ising", "izing",
    "ments", "ively", "fully", "ously", "ions", "ness", "ment", "able", "ible",
    "ion", "ity", "ive", "ful", "ous", "ize", "ise", "al", "ic",
)

_FILLER_WEASEL_WORDS = frozenset({
    "very", "just", "really", "actually", "basically", "literally",
})

_FILLER_HIGH_PRECISION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("worth_noting", re.compile(r"\bit(?:'s|\u2019s|\s+is)\s+worth\s+noting\b", re.IGNORECASE)),
    (
        "on_the_one_hand",
        re.compile(r"\bon\s+the\s+one\s+hand\b[\s\S]{1,260}\bon\s+the\s+other(?:\s+hand)?\b", re.IGNORECASE),
    ),
    (
        "well_aware_phenomenon",
        re.compile(r"\bwell\s+aware\s+of\s+the\s+(?:phenomenon|issue|problem|fact)\b", re.IGNORECASE),
    ),
    ("as_a_matter_of_fact", re.compile(r"\bas\s+a\s+matter\s+of\s+fact\b", re.IGNORECASE)),
    ("for_all_intents", re.compile(r"\bfor\s+all\s+intents\s+and\s+purposes\b", re.IGNORECASE)),
)

# Common English connective idioms that real essayists occasionally use once;
# only flag when >= 2 stack up in the same draft (absent from source_text).
_FILLER_STACKABLE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("the_fact_that", re.compile(r"\bthe\s+fact\s+that\b", re.IGNORECASE)),
    ("in_order_to", re.compile(r"\bin\s+order\s+to\b", re.IGNORECASE)),
    ("at_the_end_of_the_day", re.compile(r"\bat\s+the\s+end\s+of\s+the\s+day\b", re.IGNORECASE)),
    ("when_it_comes_to", re.compile(r"\bwhen\s+it\s+comes\s+to\b", re.IGNORECASE)),
)


def _craft_stem_with_deriv(word: str) -> tuple[str, bool]:
    """Return (stem, had_derivational_suffix) for high-precision derivational tautology detection."""
    w = (word or "").lower()
    if len(w) < 5:
        return w, False
    for suf in _CRAFT_INFLECTION_SUFFIXES:
        if w.endswith(suf) and (len(w) - len(suf)) >= 5:
            w = w[: -len(suf)]
            break
    had_deriv = False
    for suf in _CRAFT_DERIVATION_SUFFIXES:
        if w.endswith(suf) and (len(w) - len(suf)) >= 5:
            w = w[: -len(suf)]
            had_deriv = True
            break
    if len(w) >= 6 and w.endswith("e"):
        w = w[:-1]
    return w, had_deriv


def _craft_stem(word: str) -> str:
    """Lightweight deterministic >=5-char stemmer for local stem-echo detection."""
    return _craft_stem_with_deriv(word)[0]


def detect_local_repetition(
    text: str,
    source_text: str = "",
    *,
    adverb_window: int = 10,
    stem_window: int = 6,
) -> tuple[float, list[str]]:
    """Detect <1%-FP English local echoes:
    1. Narrow discourse/adverb echoes ('also', 'instead', 'however', 'actually')
       repeated within 10 tokens or within the same sentence (e.g. 'Instead, ... instead'),
       plus tight same-sentence 'really ... really' echoes within 6 tokens.
    2. Derivational tautologies (different >=7-char surface words where at least one carries a
       derivational suffix, sharing a >=5-char stem within 6 tokens in the same sentence,
       e.g. 'explosive creative explosions', excluding topic words from source_text).
    3. Repeated list filler ('and so on' >= 2x).
    """
    t = (text or "").strip()
    if not t or is_cjk_heavy(t) or is_likely_non_english(t):
        return 0.0, []

    unquoted = re.sub(r'["\u201c][^"\u201d\n]{1,300}["\u201d]', " ", t)
    sents = [s.strip() for s in split_sentences(unquoted) if s.strip()]
    if not sents:
        return 0.0, []

    src_words: set[str] = set()
    src_stems: set[str] = set()
    if source_text and source_text.strip():
        for sw in re.findall(r"[a-zA-Z]+", source_text.lower()):
            if len(sw) >= 4:
                src_words.add(sw)
                st = _craft_stem(sw)
                if len(st) >= 5:
                    src_stems.add(st)

    cost = 0.0
    tags: list[str] = []
    seen_tags: set[str] = set()

    def _add_hit(key: str, penalty: float) -> None:
        nonlocal cost
        tag = f"local_repetition:{key}"
        cost += penalty
        if tag not in seen_tags:
            seen_tags.add(tag)
            tags.append(tag)

    # 1. Narrow adverb/discourse echoes: same sentence OR within `adverb_window` (10) tokens
    flat_tokens: list[tuple[int, str, str, bool]] = []
    for s_idx, sent in enumerate(sents):
        words = [w.lower() for w in re.findall(r"[a-zA-Z]+", sent)]
        adv_counts: dict[str, int] = {}
        for w in words:
            if w in _LOCAL_REP_DISCOURSE_ADVERBS:
                adv_counts[w] = adv_counts.get(w, 0) + 1
            st, has_d = _craft_stem_with_deriv(w)
            flat_tokens.append((s_idx, w, st, has_d))
        for adv, cnt in adv_counts.items():
            if cnt >= 2:
                _add_hit(adv, 4.0 * (cnt - 1))

    last_adv: dict[str, tuple[int, int]] = {}
    last_stem: dict[str, tuple[int, int, str, bool]] = {}
    for idx, (s_idx, w, st, has_d) in enumerate(flat_tokens):
        if w in _LOCAL_REP_DISCOURSE_ADVERBS:
            prev_adv = last_adv.get(w)
            if prev_adv is not None:
                prev_i, prev_s = prev_adv
                if prev_s != s_idx and 1 <= (idx - prev_i) <= adverb_window:
                    _add_hit(w, 3.0)
            last_adv[w] = (idx, s_idx)
            continue

        # 2. Derivational tautology within `stem_window` (6) tokens in the same sentence
        #    (exclude simple singular/plural pairs like 'application'/'applications')
        if len(w) >= 7 and len(st) >= 5 and w not in _LOCAL_REP_STOPWORDS:
            prev_st = last_stem.get(st)
            if prev_st is not None:
                prev_i, prev_s, prev_w, prev_d = prev_st
                dist = idx - prev_i
                if (
                    prev_s == s_idx
                    and 1 <= dist <= stem_window
                    and prev_w != w
                    and prev_w.rstrip("s") != w.rstrip("s")
                    and (has_d and prev_d)
                    and st not in src_stems
                    and w not in src_words
                    and prev_w not in src_words
                ):
                    _add_hit(st, 4.5)
            last_stem[st] = (idx, s_idx, w, has_d)

    # 3. Repeated list filler ("and so on" >= 2x)
    if len(_AND_SO_ON_RE.findall(unquoted)) >= 2:
        _add_hit("and_so_on", 3.5)

    return round(min(5.0, cost), 4), tags


def detect_filler_bloat(text: str, source_text: str = "", *, cluster_window: int = 60) -> tuple[float, list[str]]:
    """Detect unnecessary English filler/deadwood spikes absent from source_text.

    - Strictly English-gated (`not is_likely_non_english`, `not is_cjk_heavy`).
    - NEVER globally penalizes single/normal uses of 'just', 'very', or 'really' (authentic human voices use them!).
    - Penalizes ONLY local clustering (>= 3 occurrences of the SAME filler word within a 75-word window),
      high-precision AI deadwood phrases, or stacking >= 2 mild deadwood idioms in the same draft.
    - Capped small (<= 5.0 pts) so Best-of-K never rejects a faithful, high-voice draft over a mild word choice.
    """
    t = (text or "").strip()
    if not t or is_cjk_heavy(t) or is_likely_non_english(t):
        return 0.0, []
    if source_text and is_likely_non_english(source_text):
        return 0.0, []

    unquoted = re.sub(r'["\u201c][^"\u201d\n]{1,300}["\u201d]', " ", t)
    src = (source_text or "").strip()

    cost = 0.0
    tags: list[str] = []

    # 1a. High-precision deadwood / subtle-tell phrases absent from input notes
    for label, pat in _FILLER_HIGH_PRECISION_PATTERNS:
        if pat.search(unquoted) and not (src and pat.search(src)):
            cost += 2.0
            tags.append(f"filler_bloat:{label}")

    # 1b. Mild connective deadwood idioms: only flag when >= 2 stack up in the same draft (absent from source)
    mild_hits: list[str] = []
    for label, pat in _FILLER_STACKABLE_PATTERNS:
        if pat.search(unquoted) and not (src and pat.search(src)):
            mild_hits.append(label)
    if len(mild_hits) >= 2:
        cost += min(3.0, 1.0 * len(mild_hits))
        for label in mild_hits:
            tags.append(f"filler_bloat:{label}")

    # 2. Local clustering: >= 3 occurrences of the SAME filler word within `cluster_window` (75) words
    #    (excluding occurrences already present in source_text).
    cand_words = [w.lower() for w in re.findall(r"[a-zA-Z]+", unquoted)]
    src_counts: dict[str, int] = {}
    if src:
        for sw in re.findall(r"[a-zA-Z]+", src.lower()):
            if sw in _FILLER_WEASEL_WORDS:
                src_counts[sw] = src_counts.get(sw, 0) + 1

    positions_by_word: dict[str, list[int]] = {}
    for pos, w in enumerate(cand_words):
        if w in _FILLER_WEASEL_WORDS:
            positions_by_word.setdefault(w, []).append(pos)

    clustered_words: list[str] = []
    for w, positions in positions_by_word.items():
        # Must exceed source count by at least 2 and have >= 3 hits inside a 60-word span
        # (for high-frequency human words 'just'/'really', require >= 4 in 75 words or >= 3 in 40 words)
        if len(positions) < max(3, src_counts.get(w, 0) + 2):
            continue
        tight_win = 40 if w in ("just", "really") else cluster_window
        hit = any((positions[i + 2] - positions[i]) <= tight_win for i in range(len(positions) - 2))
        if not hit and len(positions) >= 4:
            hit = any((positions[i + 3] - positions[i]) <= 75 for i in range(len(positions) - 3))
        if hit:
            clustered_words.append(w)
    if clustered_words:
        cost += min(3.0, 1.5 * len(clustered_words))
        tags.append(f"filler_bloat:cluster({','.join(sorted(clustered_words))})")

    return round(min(5.0, cost), 4), tags


# ==============================================================================
# LATE-2026 TIER-1 SUBTLE AI TELLS (v3 Holdout-Verified, 98 Language-Gated Rules)
# Calibrated against 7,387 pre-2022 human passages (1.45% grand-total FP) +
# 1,721 unseen human author holdout docs (1.45% combined EN FP).
# Strictly gated on ABSENT from source_text (except outline_directive_leak).
# ==============================================================================

LATE_2026_TIER1_LOCAL_25_EN: dict[str, str] = {
    "nominal_anadiplosis_contrast": r"\b(?:the\s+(?:problem|issue|cause|reason|mistake|bottleneck|catch|trouble|answer|question|challenge)\s+(?:itself\s+)?(?:is\s+not|isn(?:'t|\u2019t)|was\s+not|wasn(?:'t|\u2019t)|is\s+never|was\s+never)\b[^.?!]{1,80}[.;:]\s*(?:the\s+(?:real\s+)?(?:problem|issue|cause|reason|mistake|bottleneck|catch|trouble|answer|question|challenge)\s+(?:is|was)\b|what(?:'s|\u2019s|\s+is|\s+was)\s+)|(?:that(?:'s|\u2019s|\s+is)|it(?:'s|\u2019s|\s+is))\s+not\s+the\s+(?:real\s+)?(?:reason|cause|problem|issue|bottleneck|culprit|mistake|point)\b[^.?!]{0,40}[.;:]\s*the\s+(?:real\s+)?(?:reason|cause|problem|issue|bottleneck|culprit|mistake|point)\s+(?:is|was)\b)",
    "real_culprit_diagnostic": r"\bthe\s+(?:real|true)\s+(?:culprit|bottleneck|reason|cause|issue|problem)\s+(?:is|was|isn(?:'t|\u2019t)|wasn(?:'t|\u2019t))\b",
    "stop_xing_start_ying": r"\bstop\s+[a-z]+ing\b[^.!?]{1,65}[.!;]\s*start\s+[a-z]+ing\b",
    "only_way_to_x_is_to_y": r"\bthe\s+only\s+way\s+to\s+([a-z]+)\b[^.!?]{1,50}\bis\s+to\s+\1\b",
    "x_is_one_thing_y_is_another": r"\bis\s+one\s+thing[.!;]\s+[^.!?]{3,80}\bis\s+another\b",
    "not_x_but_y_broad": r"\b(?:is|are|was|were)\s+not\s+(?:how|what|whether|about)\b[^.!?]{3,70}\bbut\s+(?:how|what|whether|about)\b",
    "pseudocleft_whats_x_is": r"(?:^|[.!?]\s+)(?:what(?:'s|\u2019s|\s+is)\s+(?:slow|hard|missing|broken|wrong|different|surprising|actually\s+happening|driving\s+\w+)\s+is\b|what\s+actually\s+happens\s+is\s+that\b|what\s+(?:drives|matters|changes|happens\s+next)\s+(?:it\s+)?is\b)",
    "common_misconception_myth": r"\b(?:(?:there(?:'s|\u2019s|\s+is)|the\s+(?:most\s+)?common|one\s+of\s+the\s+biggest)\s+(?:a\s+)?(?:common\s+)?(?:misconception|myth|myths|mistake|fallacy)\s+(?:among|about|is\s+that|in)|most\s+(?:startups|founders|teams|companies|people|leaders|engineers)\s+(?:make\s+the\s+same\s+mistake|operate\s+under\s+a\s+(?:flawed|tempting|false|naive)\s+(?:premise|assumption|misconception)|start\s+with\s+the\s+naive\s+assumption|assume\s+you\s+need))\b",
    "tempting_easy_rebuttal": r"\b(?:it(?:'s|\u2019s|\s+is)\s+(?:tempting|a\s+tempting\s+thing)\s+to\b|it\s+would\s+be\s+easy\s+to\s+(?:treat|assume|blame|think|dismiss|call|write)\b|you\s+could\s+(?:write\s+this\s+off|dismiss\s+this)\s+as\b|the\s+(?:usual|natural|obvious)\s+(?:suspect|explanation|assumption|move|worry)\s+(?:is|at\s+this\s+point\s+is)\b)",
    "if_youve_ever_worked": r"\b(?:if\s+you(?:'ve|\u2019ve|\s+have)\s+(?:ever\s+)?worked\s+(?:at|in|for|with)\b[^.!?\n]{0,60}\byou(?:'ve|\u2019ve|\s+have|\s+already|\s+probably)?\s+(?:know|seen|watched|heard)|anyone\s+who\s+has\s+worked\s+(?:at|in)\b[^.!?\n]{0,50}\bhas\s+seen\s+this\s+happen|you(?:'ve|\u2019ve|\s+have)\s+probably\s+(?:been\s+told|heard|seen|watched)\s+(?:at\s+some\s+point|this\s+happen)|you\s+know\s+this\s+feeling\s*:)\b",
    "come_to_believe_distrust": r"\bi(?:'ve|\u2019ve|\s+have)\s+come\s+to\s+(?:believe|distrust|realize|see|think)\b",
    "to_be_fair_on_face": r"(?:^|[.!?]\s+)(?:to\s+be\s+fair\s*,|on\s+the\s+face\s+of\s+it\b|it\s+makes\s+sense\s+on\s+the\s+surface|that\s+sounds\s+\w+,\s+i\s+know|that(?:'s|\u2019s)\s+worth\s+knowing,\s+but)\b",
    "yes_this_means_concession": r"(?:^|[.!?]\s+)(?:yes,\s+(?:this|that)\s+(?:sometimes\s+)?means\b|sure,\s+[^.!?]{3,65}\b(?:but|however)\b|while\s+this\s+is\s+often\s+a\s+factor)",
    "one_of_common_problems_i_see": r"\bone\s+of\s+the\s+(?:most\s+common\s+)?(?:problems|mistakes|issues|things)\s+(?:that\s+)?(?:i|we)\s+see\s+(?:in|with)\b|\bis\s+one\s+of\s+those\s+things\s+where\b",
    "colon_reveal_extended": r"(?:^|[.!?]\s+)(?:the\s+(?:key\s+insight|real\s+issue|real\s+problem|real\s+cause|real\s+reason|trouble|hard\s+truth|short\s+answer|honest\s+answer|simple\s+answer)\s*:|here(?:'s|\u2019s)\s+(?:a\s+frustrating\s+one|the\s+reality|the\s+catch|the\s+trouble|the\s+problem)\s*[:.]|that(?:'s|\u2019s)\s+the\s+trouble\s+with\s+[^:.\n]{2,40}:|i\s+keep\s+coming\s+back\s+to\s+one\s+question\s*:)",
    "the_key_here_is": r"(?:^|[.!?]\s+)(?:the\s+key\s+(?:here\s+)?is\s+(?:to|that)\b|the\s+trouble\s+is\s+(?:that|in)\b|the\s+funny\s+thing\s+is\s*,|the\s+surprising\s+thing\s+is\s+(?:how|that)\b)",
    "staged_verdict_closer": r"(?:^|[.!?]\s+)(?:frankly,\s+that(?:'s|\u2019s)\s+the\s+right\s+call|that(?:'s|\u2019s)\s+it\.\s+[A-Z][a-z']+(?:\s+[a-z']+){1,4}[.!]|and\s+it(?:'s|\u2019s)\s+(?:smaller|bigger|harder|worse|simpler|easier)\s+than\s+you\s+think|and\s+without\s+that,\s+things\s+break|too\s+often,\s+the\s+honest\s+answer\s+is\b|so\s+i\s+keep\s+arriving\s+at\s+the\s+same\s+conclusion|no\s+meeting\s+required!|i\s+don(?:'t|\u2019t)\s+buy\s+it!|i\s+get\s+it!|which\s+is\s+great!|hear\s+me\s+out\.|things\s+could\s+get\s+[A-Z]{3,}|[A-Z][a-z]+\s+(?:is|are)\s+ruthless\s+that\s+way)",
    "standalone_short_punch_para": r"(?:\n\n|\A)(?:The\s+key\s+here\s+is|That(?:'s|\u2019s)\s+(?:why|it|what\s+makes)|And\s+(?:yet|without\s+that)|Nobody\s+owns\s+it)[^\n]{5,90}(?:\n\n|\Z)",
    "two_sentence_staccato_pivot": r"(?:^|[.!?]\s+)(?:The\s+\w+\s+didn(?:'t|\u2019t)\.|But\s+it\s+isn(?:'t|\u2019t)\.|It\s+always\s+does\.|It(?:'s|\u2019s)\s+pretty\s+great\.|Nobody\s+owns\s+it\.|Then\s+the\s+\w+\s+grows\.)",
    "slop_evasion_era_world": r"\b(?:in\s+an\s+era\s+(?:where|of)|in\s+today(?:'s|\u2019s)\s+fast\s+moving\s+world|in\s+a\s+world\s+of\s+data|unlock(?:s|ed|ing)?\s+(?:sustainable\s+growth|productivity|value|faster)|embrace\s+experimentation|fundamentally\s+about\s+[a-z]+ing|transformational\s+moment|critical\s+component\s+of\s+[a-z]+ing|(?:curious|wild|strange|compelling|fascinating)\s+paradox)\b",
    "slop_evasion_quietly_silently": r"\b(?:quietly|silently)\s+(?:undo|change|changes|changed|changing|gives?|erodes?|breaks?|kills?|drains?|shifts?|replaces?)\b",
    "resulting_situation_where": r"\b(?:resulting\s+in\s+a\s+situation\s+where|for\s+the\s+use\s+case\s+at\s+hand|prevented\s+it\s+from\s+scaling\s+appropriately|which\s+is\s+a\s+(?:net\s+)?savings?\s+of|without\s+needing\s+to\s+contact\s+support|keep\s+doing\s+what\s+you(?:'ve|\u2019ve)\s+been\s+doing|as\s+we\s+have\s+discussed\s+in\s+past\s+(?:blog\s+)?posts|we(?:'d|\u2019d|\s+had)\s+talked\s+about\s+earlier)\b",
    "outline_directive_leak": r"(?:^|[.!?]\s+|\()(?:(?:give|show)\s+(?:the|your)\s+reader\s+a\s+(?:concrete|specific|hypothetical)|close\s+(?:on|with)\s+a\s+(?:check|question|note)|end\s+on\s+a\s+question\s*:|grant\s+(?:the\s+strongest\s+version|her\s+intuition)|(?:of\s+course,\s+)?leave\s+room\s+for\s+an\s+exception|turn\s+(?:the|this)\s+argument\s+around\s*[:.]|(?:now\s+)?(?:locate|find|look\s+for)\s+the\s+blind\s+spot|describe\s+the\s+staging|explain\s+exactly\s+what|propose\s+one\s+additional\s+example|lead\s+with\s+a\s+reader|use\s+a\s+hypothetical\b|imagine\s+a\s+hypothetical\b)",
    "stacked_hedging": r"\b(?:could\s+potentially|might\s+arguably|may\s+possibly|could\s+possibly\s+be|would\s+probably\s+still\s+(?:remain|be)|worth\s+considering\s+starting|to\s+some\s+extent,\s+this\s+is\s+arguably|seems\s+to\s+potentially)\b",
    "corporate_saas_boilerplate": r"\b(?:two\s+of\s+the\s+(?:leading|most\s+popular)\s+(?:tools|platforms)|serve\s+very\s+different\s+(?:jobs|needs)|cleaned,\s+ready-to-use|our\s+product\s+roadmap\s+is\s+shifting|will\s+not\s+experience\s+any\s+feature\s+downgrades|with\s+zero\s+feature\s+downgrades|ready\s+for\s+analysis\s+and\s+model\s+training|is\s+a\s+better\s+fit\s+for)\b",
}

LATE_2026_TIER1_EXTERNAL_50_EN: dict[str, str] = {
    "this_matters": r"\bthis\s+matters\b",
    "matters_because": r"\bmatters\s+because\b",
    "why_x_matters": r"\bwhy\s+(?:[a-z]+\s+){1,3}matters\b",
    "less_like_a_more_like": r"\bless\s+like\s+(?:a|an)\s+[^.?!]{1,40}\band\s+more\s+like\b",
    "more_than_a_its_a": r"\bis\s+more\s+than\s+(?:a|an)\s+[^.?!]{1,35}[,;]\s*it(?:'s|\s+is)\s+(?:a|an)\b",
    "rather_than_merely": r"\brather\s+than\s+merely\b",
    "does_not_establish": r"\bdoes\s+not\s+(?:by\s+itself\s+)?establish\b",
    "should_be_treated_as_rather": r"\bshould\s+be\s+(?:treated|presented)\s+as\b[^.?!]{1,60}\brather\s+than\b",
    "without_requiring": r"\bwithout\s+requiring\b",
    "rather_than_relying_on": r"\brather\s+than\s+relying\s+on\b",
    "not_simply": r"\bnot\s+simply\b",
    "looking_ahead_the": r"\blooking\s+ahead,\s+the\b",
    "adds_another_layer": r"\badds?\s+another\s+layer\b",
    "what_comes_next": r"\bwhat\s+comes\s+next\b",
    "half_the_battle": r"\bhalf\s+the\s+battle\b",
    "bridges_the_gap": r"\bbridges?\s+the\s+gap\b",
    "heavy_lifting": r"\bheavy\s+lifting\b",
    "gold_standard": r"\bgold\s+standard\b",
    "crystal_clear": r"\bcrystal\s+clear\b",
    "word_dependable": r"\bdependable\b",
    "claudism_load_bearing": r"\bload-bearing\b",
    "claudism_shape_of": r"\bthe\s+shape\s+of\s+(?:the|this|that|a)\s+(?:problem|issue|debate|argument|solution|work|thing|change|trend|question)\b",
    "claudism_one_wrinkle": r"\bone\s+(?:wrinkle|honest\s+caveat|honest\s+confound|practical\s+note)\b",
    "claudism_earns_its_keep": r"\bearns?\s+(?:its|their)\s+keep\b",
    "claudism_thats_not_nothing": r"\bthat(?:'s|\s+is)\s+not\s+nothing\b",
    "claudism_sit_with_it": r"\bsit\s+with\s+(?:it|that|this)\b",
    "claudism_gently_push_back": r"\bgently\s+push\s+back\b",
    "claudism_worth_naming_flagging": r"\bworth\s+(?:naming|flagging|sitting\s+with)\b",
    "claudism_two_things_can_be_true": r"\btwo\s+things\s+can\s+be\s+true\b",
    "claudism_lands_cleanly": r"\blands?\s+(?:cleanly|hardest)\b",
    "claudism_doing_a_lot_of_work": r"\bdoing\s+(?:a\s+lot\s+of|the\s+heavy)\s+(?:work|lifting)\b",
    "claudism_where_x_lives": r"\bwhere\s+the\s+(?:complexity|problem|cost|risk|value|friction|work)\s+(?:actually\s+)?lives\b",
    "claudism_dial_worth_turning": r"\ba\s+dial\s+worth\s+turning\b",
    "claudism_blast_radius_footgun": r"\b(?:blast\s+radius|footgun|yak\s+shaving|belt-and-suspenders)\b",
    "claudism_and_honestly_q": r"\band\s+honestly\?",
    "claudism_real_tell": r"\bthe\s+real\s+tell\b",
    "claudism_thing_to_hold_onto": r"\bthe\s+thing\s+to\s+(?:hold\s+onto|internalize)\b",
    "preemptive_overvalidation": r"\byou(?:'re|\s+are)\s+not\s+(?:crazy|broken|imagining\s+it|alone\s+in\s+feeling)\b",
    "triple_negative_countdown": r"\bno\s+[a-z]+\.\s+no\s+[a-z]+\.\s+just\s+[a-z]+\.",
    "fake_casual_openers": r"\b(?:real\s+talk\s*[:,.]|wild,\s+right\?|here(?:'s|\s+is)\s+the\s+kicker|let(?:'s|\s+us)\s+unpack\s+(?:that|this)|confession\s+time\s*:)\b",
    "full_stop_period": r"(?:^|[.!?]\s+)(?:full\s+stop|period)\.",
    "anaphoric_abstraction_subj": r"(?:^|[.!?]\s+)(?:that|this)\s+(?:asymmetry|friction|gap|tension|mismatch|dynamic|shift|split|overhead)\s+(?:is|explains|creates|drives|matters|means)\b",
    "hollow_acknowledgment": r"\b(?:names?|identifies?|raises?)\s+the\s+(?:gap|problem|question|issue)\s+without\s+(?:filling|solving|answering|fixing)\s+it\b",
    "whether_opener_closer": r"\bwhether\s+you(?:'re|\s+are)\s+(?:a|an)\s+[^.?!]{2,40}\bor\s+(?:a|an)\b",
    "spec_sheet_negation": r"\b(?:requires?\s+no\s+(?:configuration|config|setup)|handles?\s+all\s+edge\s+cases|eliminates?\s+all\s+ambiguity|poses?\s+no\s+risk)\b",
    "pithy_simple_yet": r"\b(?:simple\s+yet\s+(?:effective|powerful|profound|elegant)|simple,\s+but\s+powerful|dense,\s+not\s+cramped)\b",
    "wiki_discussion_shaping": r"\b(?:has\s+shaped\s+(?:discussions?|debates?)\s+about|contributed\s+to\s+wider\s+discussions?|forms?\s+part\s+of\s+the\s+wider)\b",
    "outcome_speculation_tail": r",\s+(?:raising\s+questions\s+about|sparking\s+debate\s+about|prompting\s+reflection\s+on|with\s+broader\s+implications\s+for)\b",
    "summative_appositive": r",\s+(?:a|an)\s+(?:cost|pattern|choice|constraint|reminder|shift|tradeoff|trade-off|dynamic|signal|problem|mistake|detail|failure)\s+that\b",
    "invented_concept_label": r"\bthe\s+[a-z]+\s+(?:paradox|trap|creep|divide|vacuum|cliff)\b",
}

LATE_2026_TIER1_MULTILINGUAL_23: dict[str, dict[str, str]] = {
    "fr": {
        "fr_hedged_synthesis_closer": r"\b(?:c(?:'|\u2019)est\s+un\s+compromis\s+qu(?:'|\u2019)il\s+faut|en\s+fonction\s+du\s+contexte\s+de\s+chaque|trouver\s+l(?:'|\u2019)(?:e|\u00e9)quilibre\s+entre|le\s+r(?:e|\u00e9)sultat\s+net\s+est|l(?:'|\u2019)exp(?:e|\u00e9)rience\s+montre\s+que)\b",
        "fr_il_convient_de": r"\bil\s+convient\s+de\s+(?:noter|souligner|rappeler|pr[eé]ciser)\b",
        "fr_il_est_crucial_de": r"\bil\s+est\s+(?:primordial|crucial|essentiel)\s+de\s+(?:souligner|noter|rappeler)\b",
        "fr_faire_du_sens": r"\bfai(?:re|t|sant)\s+du\s+sens\b",
        "fr_adresser_probleme": r"\badress(?:er|e|ent|ons)\s+(?:un|le|ce|ces|les|des)\s+(?:probl[eè]mes?|enjeux?|d[eé]fis?|questions?)\b",
        "fr_paysage_naviguer": r"\b(?:paysage\s+(?:num[eé]rique|m[eé]diatique|concurrentiel|technologique|actuel)|naviguer\s+dans\s+un\s+paysage|pierre\s+angulaire|tapisserie\s+riche|moment\s+charni[eè]re|t[eé]moignage\s+vibrant)\b",
        "fr_dans_un_monde": r"\b(?:dans\s+un\s+monde\s+en\s+constante\s+[eé]volution|[àa]\s+l'[eè]re\s+d(?:e\s+la\s+transformation|u\s+num[eé]rique))\b",
        "fr_force_est_de_constater": r"\bforce\s+est\s+de\s+constater\b",
        "fr_non_seulement_mais": r"\bnon\s+seulement\b[^.?!]{2,90}\bmais\s+(?:aussi|encore|[eé]galement)\b",
        "fr_en_somme_outre": r"(?:^|[.!?]\s+)(?:en\s+somme|en\s+outre|en\s+conclusion|en\s+r[eé]sum[eé])\s*,",
    },
    "de": {
        "de_wichtig_zu_betonen": r"\bes\s+ist\s+(?:wichtig|entscheidend|faszinierend)\s+zu\s+(?:betonen|beachten|sehen|erw[äa]hnen)\b",
        "de_fungiert_als": r"\bfungier(?:t|en)\s+als\b",
        "de_spannungsfeld": r"\bspannungsfeld\b",
        "de_einerseits_andererseits": r"\beinerseits\b[\s\S]{1,220}\bandererseits\b",
        "de_buzz_calques": r"\b(?:nahtlos(?:e|en|er)?|ganzheitlich(?:e|en|er)?|vielschichtiges\s+zusammenspiel|tauchen\s+wir\s+ein|lass\s+uns\s+eintauchen|in\s+der\s+heutigen\s+schnelllebigen\s+welt|in\s+der\s+[äa]ra\s+der\s+digitalisierung|meilenstein)\b",
    },
    "es": {
        "es_no_se_trata_solo": r"\bno\s+se\s+trata\s+(?:solo|s[óo]lo)\s+de\b[^.?!]{2,90}\bsino\b",
        "es_desempena_papel": r"\bdesempe[ñn]a\s+un\s+papel\s+(?:crucial|fundamental|vital|clave|protag[óo]nico)\b",
        "es_buzz_calques": r"\b(?:sin\s+fisuras|se\s+erige\s+como\s+un\s+faro|act[úu]a\s+como\s+un\s+catalizador|en\s+el\s+panorama\s+actual|en\s+un\s+mundo\s+cada\s+vez\s+m[áa]s|adentr[ée]monos\s+en|entramado\s+complejo)\b",
        "es_cabe_destacar": r"\b(?:cabe\s+destacar|es\s+importante\s+(?:se[ñn]alar|destacar)|en\s+[úu]ltima\s+instancia)\b",
    },
    "ja": {
        "ja_dake_de_naku": r"だけでなく.{1,40}(?:も|ではなく)",
        "ja_juyo_yakuwari": r"重要な役割を(?:果た|担)",
        "ja_tannaru_dewa_naku": r"単なる.{1,30}ではなく",
        "ja_to_ieru_deshou": r"(?:と言えるでしょう|ではないでしょうか|と考えられます|について見ていきましょう)",
    },
}

_LATE_2026_COMPILED_EN: list[tuple[str, re.Pattern[str]]] = [
    (k, re.compile(v, re.IGNORECASE | re.MULTILINE))
    for k, v in list(LATE_2026_TIER1_LOCAL_25_EN.items()) + list(LATE_2026_TIER1_EXTERNAL_50_EN.items())
]
_LATE_2026_COMPILED_ML: dict[str, list[tuple[str, re.Pattern[str]]]] = {
    lg: [(k, re.compile(v, re.IGNORECASE | re.MULTILINE)) for k, v in d.items()]
    for lg, d in LATE_2026_TIER1_MULTILINGUAL_23.items()
}


_EXTRA_DIRECTIVE_LEAK_RE = re.compile(
    r"(?:^|[.!?]\s+|\()(?:end\s+on\s+a\s+question\s+(?:about|for|that)\b|close\s+(?:on|with)\s+a\s+question\s+(?:about|for)\b|"
    r"start\s+with\s+a\s+(?:concrete|specific|hypothetical)\b|open\s+on\s+a\s+(?:concrete|specific|hypothetical)\b|"
    r"grant\s+them\s+the\s+strongest\b)",
    re.IGNORECASE | re.MULTILINE,
)


def detect_late_2026_tier1_tells(
    text: str,
    source_text: str = "",
    *,
    lang: str | None = None,
) -> tuple[float, list[str]]:
    """Soft K=6 candidate reranker scorer for the frozen 98-pattern Late-2026 Tier-1 rule pack.

    - Strictly language-gated (`en` vs `fr`/`de`/`es`/`ja`).
    - Strictly gated on ABSENT from `source_text` (except `outline_directive_leak`, which is a
      meta-instruction that should never leak verbatim into rendered prose).
    - Capped below faithfulness/anchor penalties so clean factual candidates always beat unfaithful ones.
    """
    t = (text or "").strip()
    if not t:
        return 0.0, []
    src = (source_text or "").strip()
    eff_lang = (lang or detect_heavy_prompt_lang(src or t)).strip().lower()
    if eff_lang == "en" and is_likely_non_english(src or t):
        return 0.0, []

    hits: list[str] = []
    directive_hit = False
    if eff_lang == "en":
        for name, pat in _LATE_2026_COMPILED_EN:
            if pat.search(t):
                if name == "outline_directive_leak":
                    directive_hit = True
                    hits.append(f"tier1_v3:{name}")
                elif not (src and pat.search(src)):
                    hits.append(f"tier1_v3:{name}")
        if (not directive_hit) and _EXTRA_DIRECTIVE_LEAK_RE.search(t):
            directive_hit = True
            hits.append("tier1_v3:outline_directive_leak")
    elif eff_lang in _LATE_2026_COMPILED_ML:
        for name, pat in _LATE_2026_COMPILED_ML[eff_lang]:
            if pat.search(t) and not (src and pat.search(src)):
                hits.append(f"tier1_v3:{name}")

    if not hits:
        return 0.0, []
    non_dir_cnt = len(hits) - (1 if directive_hit else 0)
    cost = (28.0 if directive_hit else 0.0) + min(24.0, 7.0 * non_dir_cnt)
    return round(cost, 2), hits


FLUFF_PADDING_GUARD_REV = "2026-12-30-v3"

_FLUFF_PADDING_STRONG_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "fake_lesson_opener",
        re.compile(
            r"\bone\s+of\s+the\s+(?:most\s+painful|hardest|biggest|most\s+important|most\s+expensive|costliest)\s+lessons?\s+in\b",
            re.IGNORECASE,
        ),
    ),
    (
        "if_youve_ever_opener",
        re.compile(
            r"(?:^|[.!?]\s+|\n)if\s+you(?:'ve|\s+have)\s+ever\s+"
            r"(?:run|built|shipped|managed|operated|worked\s+(?:on|with)|used|launched)\b[^.?!\n]{1,65},\s*you\s+(?:already\s+)?know\b",
            re.IGNORECASE,
        ),
    ),
    (
        "if_youre_chance_opener",
        re.compile(
            r"(?:^|[.!?]\s+|\n)if\s+you(?:'re|\s+are)\s+(?:a|an)\s+[^.?!\n]{2,45},\s*"
            r"there(?:'s|\s+is)\s+a\s+(?:very\s+real|good|strong|high)\s+chance\b",
            re.IGNORECASE,
        ),
    ),
    (
        "label_colon_prefix",
        re.compile(
            r"(?:^|\n|[.!?]\s+)(?:note|quick\s+note|side\s+note|warning|be\s+warned|tip|pro\s+tip|"
            r"summary|tl;dr|tldr|short\s+answer|bottom\s+line|takeaway|spoiler|reminder|fun\s+fact)\s*:",
            re.IGNORECASE,
        ),
    ),
    (
        "meta_announcement_colon",
        re.compile(
            r"(?:^|\n|[.!?]\s+)(?:(?:the|my)\s+(?:answer|truth|reality|problem|issue|fix|solution|catch|"
            r"key|point|secret|lesson|rule(?:\s+of\s+thumb)?|reason|short\s+answer|hard\s+truth|bottom\s+line)"
            r"[^.?!\n]{0,30}\bis(?:\s+(?:going\s+to\s+be|simple|clear|this|that|pretty\s+simple))?|"
            r"here(?:'s|\s+is)\s+the\s+(?:harsh\s+|hard\s+|real\s+|simple\s+|uncomfortable\s+)?"
            r"(?:truth|reality|catch|deal|thing|problem|issue|fix|answer|point|trick|gist)[^.?!\n]{0,40})\s*:",
            re.IGNORECASE,
        ),
    ),
    (
        "meta_colon_boils_down",
        re.compile(
            r"\b(?:fail|fails|comes?\s+down|boils?\s+down)\s+(?:from|to)\s+(?:the\s+same\s+place|one\s+thing|this)\s*:",
            re.IGNORECASE,
        ),
    ),
    (
        "meta_writing_intro",
        re.compile(
            r"(?:^|\n|[.!?]\s+)(?:the\s+answer\s+is\s+going\s+to\s+be\b|"
            r"here(?:'s|\s+is)\s+the\s+(?:harsh|hard|uncomfortable)\s+truth\b|"
            r"what\s+you\s+need\s+to\s+(?:know|understand)\s+is\b|"
            r"the\s+thing\s+to\s+remember\s+(?:here\s+)?is\b|"
            r"let(?:'s|\s+us)\s+(?:break\s+down|dive\s+into)\b|"
            r"before\s+we\s+(?:get|dive)\s+into\b)",
            re.IGNORECASE,
        ),
    ),
    (
        "hard_truth_or_overengineer",
        re.compile(
            r"\b(?:the\s+(?:hard|harsh)\s+truth\s+is(?:\s+that)?|don'?t\s+over-?engineer\s+this)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "hype_infinitely",
        re.compile(
            r"\binfinitely\s+(?:better|easier|simpler|faster|cheaper|safer|more\s+[a-z]+)\s+than\b",
            re.IGNORECASE,
        ),
    ),
    (
        "shockingly_simple",
        re.compile(
            r"\b(?:the\s+fix\s+is\s+)?(?:shockingly|remarkably|surprisingly|deceptively)\s+simple\b",
            re.IGNORECASE,
        ),
    ),
    (
        "rhetorical_q_reveal",
        re.compile(
            r"(?:^|\n|[.!?]\s+)(?:the\s+(?:best\s+part|secret|catch|most\s+embarrassing\s+part)\s*\?|"
            r"best\s+part\s*\?|"
            r"best\s+of\s+all\s*[?,])",
            re.IGNORECASE,
        ),
    ),
    (
        "fake_experience_idiom",
        re.compile(
            r"\b(?:a\s+(?:trap|mistake|error|pattern)\s+i(?:'ve|\s+have)\s+seen\s+time\s+and\s+time\s+again|"
            r"a\s+(?:very\s+)?common\s+(?:error|mistake|trap)\s+i\s+see\b|"
            r"time\s+and\s+time\s+again)\b",
            re.IGNORECASE,
        ),
    ),
]

_EMPTY_OUTRO_FINAL_SENTENCE_RE = re.compile(
    r"^(?:in\s+conclusion|in\s+summary|to\s+sum\s+up|to\s+summarize|to\s+wrap\s+up|"
    r"all\s+in\s+all|at\s+the\s+end\s+of\s+the\s+day|ultimately|in\s+short)\s*,|"
    r"\bmoral\s+of\s+the\s+story\b|"
    r"^so\s+remember\s*[:,]|"
    r"^(?:the\s+(?:key\s+|main\s+|real\s+)?takeaway|the\s+bottom\s+line)\s+(?:here\s+)?is\b|"
    r"^(?:so\s+)?keep\s+(?:that|this)\s+in\s+mind\b",
    re.IGNORECASE,
)

_FLUFF_PADDING_MILD_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "eval_adverb_unknowingly",
        re.compile(r"\bunknowingly\b", re.IGNORECASE),
    ),
    (
        "very_real_chance",
        re.compile(r"\bthere(?:'s|\s+is)\s+a\s+very\s+real\s+chance\b", re.IGNORECASE),
    ),
]


def _extract_final_sentence_unquoted(unquoted_text: str) -> str:
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+|\n+", (unquoted_text or "").strip()) if p.strip()]
    return parts[-1] if parts else (unquoted_text or "").strip()


def _count_prose_colons_and_semicolons(text: str) -> tuple[int, int]:
    """Count prose colons and semicolons while ignoring quotes, inline code, URLs, times/ratios, host:port, and ::."""
    s = (text or "").strip()
    if not s:
        return 0, 0
    s = re.sub(r'["\u201c][^"\u201d\n]{1,300}["\u201d]', " ", s)
    s = re.sub(r"`[^`\n]{1,200}`", " ", s)
    s = re.sub(r"\b(?:https?|ftp|file|mailto):\S+", " ", s, flags=re.IGNORECASE)
    s = re.sub(r"\b\d+:\d+(?::\d+)?\b", " ", s)
    s = re.sub(r"\b[A-Za-z0-9_.-]+:\d+\b", " ", s)
    s = s.replace("::", " ")
    return s.count(":"), s.count(";")


def detect_unprompted_punct_tells(
    text: str,
    source_text: str = "",
) -> tuple[float, list[str]]:
    """Source-gated ranker penalty for unprompted prose colons and semicolons (EN-only, never decode-time banned).

    Strictly gated on non-empty `source_text` having 0 of that punctuation mark outside quotes/URLs/times/code.
    Capped at +28.0 so hard faithfulness/anchor/NLI penalties (+95..150) always dominate.
    """
    t = (text or "").strip()
    src = (source_text or "").strip()
    if not t or not src:
        return 0.0, []
    if is_cjk_heavy(t) or is_likely_non_english(t) or is_likely_non_english(src):
        return 0.0, []

    src_colons, src_semis = _count_prose_colons_and_semicolons(src)
    cand_colons, cand_semis = _count_prose_colons_and_semicolons(t)

    cost = 0.0
    hits: list[str] = []

    if src_colons == 0 and cand_colons > 0:
        cost += min(20.0, 10.0 * cand_colons)
        hits.append("unprompted_colon")

    if src_semis == 0 and cand_semis > 0:
        wc = effective_word_count(t)
        if cand_semis >= 2:
            cost += 18.0
        else:
            cost += 8.0 if wc < 140 else 5.0
        hits.append("unprompted_semicolon")

    if not hits:
        return 0.0, []
    return round(min(28.0, cost), 2), hits


def detect_unprompted_fluff_padding(
    text: str,
    source_text: str = "",
    *,
    person: str = "auto",
) -> tuple[float, list[str]]:
    """Penalize unprompted AI fluff openers, meta-writing intros, empty wrap-up outros, and hype idioms absent from source_text.

    Prevents Best-of-K selection from rewarding a candidate that diluted `copy_4gram` solely by
    wrapping crisp user notes in fake-lesson openers ('One of the most painful lessons...'),
    label prefixes ('Note:', 'Warning:'), meta-writing announcements ('The answer is going to be:',
    'Here's the harsh truth:'), empty summary outros ('In conclusion,', 'At the end of the day,'),
    or hype idioms ('infinitely better than', 'shockingly simple').
    - Strictly English-gated and strictly gated on ABSENT from `source_text` (quoted spans ignored).
    - Capped at +42.0 so hard faithfulness/anchor/NLI penalties (+95..150) always dominate.
    """
    t = (text or "").strip()
    if not t or is_cjk_heavy(t) or is_likely_non_english(t):
        return 0.0, []
    src = (source_text or "").strip()
    if src and is_likely_non_english(src):
        return 0.0, []

    unquoted = re.sub(r'["\u201c][^"\u201d\n]{1,300}["\u201d]', " ", t)
    cost = 0.0
    hits: list[str] = []

    for label, pat in _FLUFF_PADDING_STRONG_PATTERNS:
        if label == "meta_writing_intro" and "fluff_pad:meta_announcement_colon" in hits:
            continue
        if pat.search(unquoted) and not (src and pat.search(src)):
            cost += 14.0
            hits.append(f"fluff_pad:{label}")

    final_sent = _extract_final_sentence_unquoted(unquoted)
    if final_sent and _EMPTY_OUTRO_FINAL_SENTENCE_RE.search(final_sent):
        src_unq = re.sub(r'["\u201c][^"\u201d\n]{1,300}["\u201d]', " ", src) if src else ""
        if not (src_unq and _EMPTY_OUTRO_FINAL_SENTENCE_RE.search(_extract_final_sentence_unquoted(src_unq))):
            cost += 14.0
            hits.append("fluff_pad:empty_wrap_up_outro")

    for label, pat in _FLUFF_PADDING_MILD_PATTERNS:
        if pat.search(unquoted) and not (src and pat.search(src)):
            cost += 5.0
            hits.append(f"fluff_pad:{label}")

    if not hits:
        return 0.0, []
    return round(min(42.0, cost), 2), hits


_SPELLED_TIME_WORDS: dict[str, str] = {
    "a": "1", "an": "1", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
    "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10",
}
_RELATIVE_TIMEFRAME_RE = re.compile(
    r"\b(?:this|last|next)\s+(?:week|month|quarter|year|sprint)\b",
    re.IGNORECASE,
)
_SPELLED_DURATION_RE = re.compile(
    r"\b(?:(?:takes?|took|taking|within|after|about|around|over|for)\s+)?"
    r"(a|an|one|two|three|four|five|six|seven|eight|nine|ten)\s+"
    r"(sprints?|weeks?|months?|quarters?|years?|days?|hours?|minutes?)\b",
    re.IGNORECASE,
)


def detect_invented_timeframes(
    source_text: str,
    candidate_text: str,
    *,
    glossary: dict[str, str] | list[str] | str | None = None,
) -> list[str]:
    """Catch concrete spelled-out temporal/duration fabrications absent from source_text.

    Targets observed failures like 'this week we launched a new feature' (from '30-minute cache'),
    'used to take one sprint' (from 'afternoon features suddenly take 3 sprints'), and
    'now takes a week' / 'and a month' when absent from the source.
    """
    cand = (candidate_text or "").strip()
    if not cand or is_likely_non_english(source_text or cand):
        return []
    gl_txt = format_glossary_block(glossary) if glossary else ""
    allowed = re.sub(r"[-\u2013\u2014]", " ", f"{source_text or ''}\n{gl_txt}".lower())
    allowed_digits = set(re.findall(r"\b\d+\b", allowed))
    found: list[str] = []

    for m in _RELATIVE_TIMEFRAME_RE.finditer(cand):
        phrase = m.group(0).lower()
        if phrase not in allowed and phrase not in found:
            found.append(phrase)

    for m in _SPELLED_DURATION_RE.finditer(cand):
        full = m.group(0).lower()
        num_w = m.group(1).lower()
        unit_w = m.group(2).lower()
        unit_stem = unit_w.rstrip("s")
        has_dur_ctx = bool(re.match(r"^(?:takes?|took|taking|within|after|about|around|over|for)\s+", full))
        if num_w in ("a", "an", "one") and unit_stem in ("day", "year", "hour", "minute") and not has_dur_ctx:
            continue
        if (not has_dur_ctx) and unit_stem == "week" and ("weekly" in allowed or "/wk" in allowed or "/week" in allowed or "per week" in allowed) and num_w in ("a", "one"):
            continue
        if (not has_dur_ctx) and unit_stem == "month" and ("monthly" in allowed or "/mo" in allowed or "/month" in allowed or "per month" in allowed) and num_w in ("a", "one"):
            continue
        if (not has_dur_ctx) and unit_stem == "year" and ("yearly" in allowed or "annual" in allowed or "/yr" in allowed or "/year" in allowed or "per year" in allowed) and num_w in ("a", "one"):
            continue
        if (not has_dur_ctx) and unit_stem == "day" and ("daily" in allowed or "/day" in allowed or "per day" in allowed) and num_w in ("a", "one"):
            continue
        if (not has_dur_ctx) and unit_stem == "hour" and ("hourly" in allowed or "/hr" in allowed or "/hour" in allowed or "per hour" in allowed) and num_w in ("a", "an", "one"):
            continue
        if (not has_dur_ctx) and unit_stem == "minute" and ("/min" in allowed or "per minute" in allowed) and num_w in ("a", "one"):
            continue
        digit = _SPELLED_TIME_WORDS[num_w]
        if (
            re.search(rf"\b(?:{re.escape(num_w)}|{digit})\s+{re.escape(unit_stem)}s?\b", allowed)
            or (f"{num_w} {unit_stem}" in allowed)
            or (unit_stem in allowed and digit in allowed_digits and num_w not in ("a", "an"))
        ):
            continue
        tag = f"{num_w} {unit_w}"
        if tag not in found:
            found.append(tag)
    return found


def clean_generated_text(
    text: str,
    *,
    source_text: str | None = None,
    single_paragraph: bool = False,
    join_paragraphs: bool = False,
) -> str:
    """Trim accidental wrapper labels, trailing prompt-echo blocks, unsolicited headings, duplicate paras, or outer quotes."""
    t = (text or "").strip()
    t = _PROMPT_ECHO_BLOCK_RE.sub("", t).strip()
    t = _TRAILING_META_PAREN_RE.sub("", t).strip()
    t = re.sub(
        r"^(?:Tweet|Post|Translated Post|Rewritten Post|Output|Draft|Reply|Email|Article|Essay|Rewrite)\s*:\s*",
        "",
        t,
        flags=re.IGNORECASE,
    ).strip()
    t = re.sub(r"\n{3,}", "\n\n", t)
    if len(t) > 25 and ((t[0] == '"' and t[-1] == '"') or (t[0] == "\u201c" and t[-1] == "\u201d")):
        t = t[1:-1].strip()
    if source_text:
        t = strip_unsolicited_heading(t, source_text=source_text)
    t = dedup_repeated_paragraphs(t)
    # Capitalize accidental lowercase ASCII sentence starts after sentence-ending punctuation
    # (preserving domains like prosode.dev, camelCase like snapshotAsOf, iOS/macOS, e.g./i.e.)
    def _cap_sent_start(m: re.Match[str]) -> str:
        prefix, word = m.group(1), m.group(2)
        if "." in word or "/" in word or "_" in word or any(ch.isupper() for ch in word[1:]):
            return m.group(0)
        if word.lower() in ("e.g", "i.e", "etc", "vs"):
            return m.group(0)
        return prefix + word[0].upper() + word[1:]

    t = re.sub(r"([.!?][ \t]+)([a-z][A-Za-z0-9._/'-]*)", _cap_sent_start, t)
    if single_paragraph:
        paras = [p.strip() for p in re.split(r"\n\s*\n+", t) if p.strip()]
        if paras:
            t = " ".join(paras) if join_paragraphs else paras[0]
    return t.strip()


_CJK_CHAR_CLASS = r"\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff"
_LATIN_BEFORE_CJK_RE = re.compile(rf"([A-Za-z0-9])([{_CJK_CHAR_CLASS}])")
_CJK_BEFORE_LATIN_RE = re.compile(rf"([{_CJK_CHAR_CLASS}])([A-Za-z0-9])")


def _split_cjk_latin_boundaries(text: str) -> str:
    """Insert spaces between adjacent ASCII alphanumeric tokens and CJK characters so Japanese/Chinese
    mixed-script tokens like 'Workersに移行' or 'Postgresのスキーマ' split cleanly into 'Workers' and 'Postgres'."""
    s = _LATIN_BEFORE_CJK_RE.sub(r"\1 \2", text or "")
    return _CJK_BEFORE_LATIN_RE.sub(r"\1 \2", s)


def _extract_entities_and_numbers(text: str) -> tuple[set[str], set[str]]:
    text_sp = _split_cjk_latin_boundaries(text or "")
    nums = set(re.findall(r"\$?\d+(?:[.,]\d+)?%?[kKmMbB]?\+?", text_sp))
    caps: set[str] = set()
    de_mode = is_likely_german(text_sp)
    for m in re.finditer(r"\b([A-ZÀ-ÖØ-Þ][^\W_]*(?:[-'][A-ZÀ-ÖØ-Þ][^\W_]*)*)\b", text_sp):
        w = m.group(1)
        wl = w.lower()
        if wl in COMMON_CAP_WORDS or len(w) <= 1:
            continue
        prefix = text_sp[max(0, m.start() - 4) : m.start()]
        at_start = m.start() == 0 or bool(re.search(r'(?:[.!?\n:"\u201c\u00ab]\s*)$', prefix))
        is_camel_or_brand = (
            bool(re.search(r"[a-z][A-Z]", w))
            or bool(re.search(r"[A-Za-z]\d|\d[A-Za-z]", w))
            or (w.isupper() and len(w) >= 2)
            or (wl in CORPUS_PRIOR_BRANDS)
        )
        if de_mode:
            if is_camel_or_brand:
                caps.add(wl)
        elif (not at_start) or is_camel_or_brand:
            caps.add(wl)
    return caps, nums


def entity_lock_check(source_text: str, candidate_text: str) -> tuple[bool, list[str]]:
    """Reject corpus-prior brand leaks and hallucinated entities or numbers."""
    viols: list[str] = []
    src_low = source_text.lower()
    cand_low = candidate_text.lower()

    for brand in CORPUS_PRIOR_BRANDS:
        if re.search(rf"\b{re.escape(brand)}\b", cand_low) and not re.search(rf"\b{re.escape(brand)}\b", src_low):
            viols.append(f"brand_leak:{brand}")

    cand_caps, cand_nums = _extract_entities_and_numbers(candidate_text)
    src_words = set(re.findall(r"[^\W_]+", src_low))
    for ent in sorted(cand_caps):
        parts = re.findall(r"[^\W_]+", ent)
        if not any(p in src_words for p in parts):
            viols.append(f"new_entity:{ent}")

    src_num_digits = set(re.findall(r"\d+(?:\.\d+)?", source_text))
    for num in sorted(cand_nums):
        d = re.findall(r"\d+(?:\.\d+)?", num)
        if not d:
            continue
        val = d[0]
        if val in src_num_digits or val in {"1", "2", "3", "4", "5", "6", "7", "8", "9", "10"}:
            continue
        if val == "2" and "2b" in src_low:
            continue
        viols.append(f"new_number:{num}")

    return len(viols) == 0, viols


def _term_present_stem(term: str, text_low: str) -> bool:
    """Match a term or its singular/plural inflection cleanly (e.g. 'ai agent' <-> 'ai agents')."""
    if re.search(rf"\b{re.escape(term)}\b", text_low):
        return True
    if term.endswith("s") and len(term) > 3:
        if re.search(rf"\b{re.escape(term[:-1])}\b", text_low):
            return True
    else:
        if re.search(rf"\b{re.escape(term)}s\b", text_low):
            return True
    return False


def topic_prior_check(source_text: str, candidate_text: str) -> tuple[bool, list[str]]:
    """Reject AI/tech topic bleed when writing on non-tech domains (singular/plural aware)."""
    src_low = (source_text or "").lower()
    cand_low = (candidate_text or "").lower()
    viols: list[str] = []
    for term in TOPIC_PRIOR_TERMS:
        if re.search(rf"\b{re.escape(term)}\b", cand_low) and not _term_present_stem(term, src_low):
            viols.append(f"topic_bleed:{term}")
    if not re.search(r"\b(?:agent|agents|agentic|ai)\b", src_low) and re.search(r"\b(?:agents?)\b", cand_low):
        viols.append("topic_bleed:agent")
    return len(viols) == 0, viols


def number_preservation_check(source_text: str, candidate_text: str) -> tuple[bool, list[str]]:
    """Verify concrete percentages, dollar figures, and multi-digit numbers survive accurately."""
    cand_low = candidate_text.lower()
    important_nums: set[tuple[str, str]] = set()
    for m in re.finditer(
        r"(?:\$\d+(?:[.,]\d+)?[kKmMbB]?|\d+(?:\.\d+)?%|\b\d{2,}(?:,\d{3})*(?:\.\d+)?\b)",
        source_text,
    ):
        tok = m.group(0)
        digits = re.sub(r"[^0-9.]", "", tok)
        if digits:
            important_nums.add((tok, digits))
    missing: list[str] = []
    cand_digits = set(re.findall(r"\d+(?:,\d{3})*(?:\.\d+)?", candidate_text))
    cand_digits_norm = {d.replace(",", "") for d in cand_digits}
    for raw_tok, digits in sorted(important_nums):
        d_norm = digits.replace(",", "")
        if d_norm in cand_digits_norm:
            continue
        if "%" in raw_tok and (f"{d_norm} percent" in cand_low or f"{d_norm}%" in cand_low):
            continue
        missing.append(f"missing_num:{raw_tok}")
    severe = [m for m in missing if "%" in m or "$" in m]
    ok = (len(severe) == 0) and (len(missing) <= 1)
    return ok, missing


def editorial_slop_gate(
    text: str,
    source_text: str | None = None,
    allow_quotes: bool = False,
    min_words: int = 18,
) -> tuple[bool, list[str], float]:
    """Comprehensive 2026 Zero-Tell Gate (em-dashes, slop lexicon, structural patterns, entity-lock)."""
    t = text.strip()
    viols: list[str] = []

    if effective_word_count(t) < min_words:
        viols.append("too_short")

    if not allow_quotes:
        if t and t[0] in ('"', "\u201c"):
            viols.append("unsolicited_quote_wrap")
        elif is_quote_block(t):
            viols.append("unsolicited_quote_block")

    for name, pat in STRUCTURAL_PATTERNS:
        if re.search(pat, t, flags=re.IGNORECASE | re.MULTILINE):
            viols.append(name)

    lex_hits = sorted(set(m.group(0).lower() for m in _BANNED_LEX_RE.finditer(t)))
    for w in lex_hits:
        viols.append(f"slop_word:{w}")

    sents = [s.strip() for s in split_sentences(t) if effective_word_count(s) >= 2]
    if len(sents) >= 3:
        starters = [re.sub(r"[^\w]", "", s.split()[0].lower()).replace("_", "") for s in sents if s.split()]
        for i in range(len(starters) - 2):
            if starters[i] and starters[i] == starters[i + 1] == starters[i + 2]:
                viols.append("repeated_openers")
                break
        # Staccato fragment chain (blader/humanizer §2 + no-ai-slop): 3+ consecutive ultra-short sentences (<=6w)
        # e.g. "The team can execute. They know how to build. That's your job."
        run = 0
        for s in sents:
            sw = effective_word_count(s)
            if 2 <= sw <= 6 and not _EMAIL_GREETING_RE.match(s) and not _EMAIL_SIGNOFF_RE.match(s):
                run += 1
                if run >= 3:
                    viols.append("staccato_chain")
                    break
            else:
                run = 0

    slens = [len(s.split()) for s in sents if len(s.split()) >= 3]
    if len(slens) >= 3:
        mu = sum(slens) / len(slens)
        burst = math.sqrt(sum((x - mu) ** 2 for x in slens) / len(slens))
    else:
        burst = 5.0
    if len(slens) >= 4 and burst < 2.8:
        viols.append("flat_rhythm")

    if source_text is not None:
        ent_ok, ent_viols = entity_lock_check(source_text, t)
        if not ent_ok:
            viols.extend(ent_viols)

    return len(viols) == 0, viols, round(burst, 2)


def detect_sentence1_opener_slop(text: str) -> list[str]:
    """Detect AI-slop linguistic structures specifically in the opening sentence (or S1->S2 contrast pair).

    Pure pre-RLHF 2025/2026 base models have zero voice-LoRA tokens in KV cache on tokens 1-15 after 'Post:\\n',
    so Sentence 1 is where generic web-AI openers ('It's not just...', 'This phenomenon...', 'The first step isn't...')
    are most likely to fire. Scoring S1 at 2x weight lets K=6 selection pick human-opening candidates cleanly.
    """
    t = (text or "").strip()
    if not t:
        return []
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n\s*\n+", t) if s.strip()]
    if not sents:
        return []
    s1 = sents[0]
    s12 = " ".join(sents[:2]) if len(sents) >= 2 else s1
    hits: list[str] = []
    for name, pat in STRUCTURAL_PATTERNS:
        if name not in _SENTENCE1_OPENER_SLOP_NAMES:
            continue
        target = s12 if name in ("cross_sent_contrast", "negative_listing") else s1
        if re.search(pat, target, flags=re.IGNORECASE | re.MULTILINE):
            hits.append(name)
    for m in _BANNED_LEX_RE.finditer(s1):
        w = m.group(0).lower()
        tag = f"slop_word:{w}"
        if tag not in hits:
            hits.append(tag)
    return hits


def audit_training_sample_slop(text: str) -> tuple[float, list[str]]:
    """Score a user training sample for AI-slop contamination (structural + lexical tells).

    Calibrated for near-zero false positives on genuine human writing while quarantining
    ChatGPT/Claude-drafted posts before they poison a private voice LoRA.
    """
    t = (text or "").strip()
    if not t:
        return 0.0, []
    score = 0.0
    hits: list[str] = []
    for name, pat in STRUCTURAL_PATTERNS:
        if name in ("em_dash", "curly_quote"):
            continue
        if re.search(pat, t, flags=re.IGNORECASE | re.MULTILINE):
            weight = 2.5 if name in _STRONG_TRAINING_SLOP_NAMES else 1.2
            score += weight
            hits.append(name)
    lex_hits = sorted(set(m.group(0).lower() for m in _BANNED_LEX_RE.finditer(t)))
    if lex_hits:
        score += 1.5 * len(lex_hits)
        hits.extend(f"slop_word:{w}" for w in lex_hits[:5])
    # Penalize Sentence-1 AI opener tells slightly harder in training samples too
    s1_hits = detect_sentence1_opener_slop(t)
    if s1_hits:
        score += 1.0 * len(s1_hits)
    return round(score, 2), hits


def detect_dirty_training_sample(text: str) -> str | None:
    """Catch dirty corpus patterns proved during live rebakes: listicle fragments, @handle credits, hype openers, emoji spam, and AI-slop samples."""
    t = (text or "").strip()
    if not t:
        return "empty"
    # 1. Stripped-HTML period-less listicles (3+ consecutive short lines without terminal punctuation)
    lines = [ln.strip() for ln in t.splitlines() if ln.strip()]
    if len(lines) >= 4:
        no_punct_run = 0
        for ln in lines:
            lw = effective_word_count(ln)
            if 2 <= lw <= 14 and ln[-1] not in '.!?"\')]\u3002\uff01\uff1f\u300d\u300f\uff09':
                no_punct_run += 1
                if no_punct_run >= 3:
                    return "listicle_fragment"
            else:
                no_punct_run = 0
    # 2. Memorizable GitHub/PR contributor shoutouts ('Thanks to @mikeal for the patch!')
    if _CONTRIBUTOR_SHOUTOUT_RE.search(t):
        return "contributor_shoutout"
    # 3. Hype press-release openers ('We're thrilled/excited to announce/share')
    if re.match(
        r"^(?:today\s+)?we(?:'re|\u2019re|\s+are)\s+(?:so\s+|very\s+|super\s+)?(?:excited|thrilled|delighted|proud)\s+to\s+(?:announce|share|introduce|unveil|launch)\b",
        t,
        re.IGNORECASE,
    ):
        return "hype_opener"
    # 4. Emoji-heavy spam (>= 4 emoji glyphs in one sample)
    if len(_ANY_EMOJI_RE.findall(t)) >= 4:
        return "emoji_spam"
    # 5. AI-assisted slop quarantine (requires >= 4.5 weighted slop score -> at least 2 strong structural tells or 3+ slop signals)
    slop_score, _ = audit_training_sample_slop(t)
    if slop_score >= 4.5:
        return "ai_slop_sample"
    return None


def evaluate_candidate(
    candidate: str,
    source_text: str,
    facts: str,
    target_words: int | None = None,
) -> dict[str, Any]:
    """Run all fast deterministic inference guard checks on a single generated candidate."""
    cleaned = clean_generated_text(candidate)
    min_w = max(12, min(18, int((target_words or 80) * 0.35)))
    slop_ok, slop_viols, burst = editorial_slop_gate(
        cleaned,
        source_text=source_text,
        allow_quotes=False,
        min_words=min_w,
    )
    ent_ok, ent_viols = entity_lock_check(source_text, cleaned)
    top_ok, top_viols = topic_prior_check(source_text, cleaned)
    num_ok, num_viols = number_preservation_check(facts, cleaned)
    dangling = has_dangling_colon(cleaned)
    orphan, orphan_why = has_orphan_reference(cleaned)

    all_viols = list(dict.fromkeys(slop_viols + ent_viols + top_viols + num_viols))
    if dangling and "dangling_colon" not in all_viols:
        all_viols.append("dangling_colon")
    if orphan and orphan_why and orphan_why not in all_viols:
        all_viols.append(orphan_why)

    cost = 0.0
    if not ent_ok:
        cost += 12.0 * len(ent_viols)
    if not top_ok:
        cost += 10.0 * len(top_viols)
    if not num_ok:
        cost += 6.0 * len(num_viols)
    if not slop_ok:
        cost += 3.0 * len(slop_viols)
    if dangling:
        cost += 9.0
    if orphan:
        cost += 7.0

    words = len(cleaned.split())
    if target_words and target_words > 0:
        # Mild length-drift tiebreaker so clean candidates closer to target length win
        cost += min(abs(words - target_words) / max(target_words, 20), 2.0) * 0.5

    passed_all = ent_ok and top_ok and num_ok and slop_ok and (not dangling) and (not orphan)
    return {
        "text": cleaned,
        "cost": round(cost, 4),
        "passed_all": passed_all,
        "entity_ok": ent_ok,
        "topic_ok": top_ok,
        "number_ok": num_ok,
        "slop_ok": slop_ok,
        "dangling_colon": dangling,
        "orphan_ref": orphan,
        "burstiness_std": burst,
        "words": words,
        "violations": all_viols,
    }


def select_best_candidate(
    candidates: list[str],
    source_text: str,
    facts: str,
    target_words: int | None = None,
) -> dict[str, Any]:
    """Select the cleanest guard-passing candidate from a K-candidate generation batch."""
    if not candidates:
        raise ValueError("candidates list must not be empty.")
    scored = [
        evaluate_candidate(c, source_text=source_text, facts=facts, target_words=target_words)
        for c in candidates
    ]
    best_idx = min(range(len(scored)), key=lambda i: (not scored[i]["passed_all"], scored[i]["cost"], i))
    best = scored[best_idx]
    return {
        "text": best["text"],
        "chosen_index": best_idx,
        "passed_all_guards": best["passed_all"],
        "guards": {
            "passed_all": best["passed_all"],
            "entity_ok": best["entity_ok"],
            "topic_ok": best["topic_ok"],
            "number_ok": best["number_ok"],
            "slop_ok": best["slop_ok"],
            "dangling_colon": best["dangling_colon"],
            "orphan_ref": best["orphan_ref"],
            "violations": best["violations"],
            "candidates_generated": len(candidates),
            "chosen_index": best_idx,
        },
        "all_scores": scored,
    }


# ==============================================================================
# 5. COND D+ DETERMINISTIC 1-TO-1 FAITHFULNESS & ANTI-COPY GUARD SUITE
# ==============================================================================

_EU_WS_RE = re.compile(r"[\u00a0\u202f\u2009]")

_ANCHOR_URL_RE = re.compile(r"https?://[^\s)\]>\"']+", re.IGNORECASE)
_ANCHOR_BARE_DOMAIN_RE = re.compile(
    r"\b(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+"
    r"(?:com|dev|io|ai|org|net|co|app|gg|sh|xyz|gov|edu)(?:/[^\s)\]>\"']*)?",
    re.IGNORECASE,
)
_ANCHOR_HANDLE_RE = re.compile(r"(?<![A-Za-z0-9_.-])@[A-Za-z0-9_][A-Za-z0-9_-]{1,}")
_ANCHOR_DOLLAR_RE = re.compile(
    r"(?:"
    r"[\$\u20ac\u00a3\u00a5][\u00a0\u202f ]*\d+(?:(?:[,\u00a0\u202f .]\d{3})+)?(?:[.,]\d{1,2})?(?:[kKmMbB])?\+?"
    r"(?:/(?:mo|month|mois|yr|year|an|hr|heure|day|jour|wk|semaine|GB|1M))?"
    r"|"
    r"(?<![A-Za-z0-9_])\d{1,3}(?:(?:[\u00a0\u202f .,]\d{3})+|\d*)(?:,\d{1,2}|\.\d{1,2})?(?:[kKmMbB])?\+?"
    r"[\u00a0\u202f ]*(?:[\u20ac\u00a3\$]|(?:EUR|euros?|USD|GBP|CHF)\b)"
    r"(?:/(?:mo|month|mois|yr|year|an|hr|heure|day|jour|wk|semaine))?"
    r")"
)
_ANCHOR_PERCENT_RE = re.compile(r"(?<![A-Za-z0-9_])\d+(?:[.,]\d+)?[\u00a0\u202f ]*%")
_ANCHOR_NUMBER_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:"
    r"\d{1,3}(?:[\u00a0\u202f]\d{3})+(?:,\d{1,2})?"
    r"|\d{1,3}(?: \d{3})+(?:,\d{1,2})?(?=(?:[^\d-]|$))"
    r"|\d{1,3}(?:\.\d{3})+,\d{1,2}"
    r"|\d+(?:,\d{3})+(?:\.\d+)?"
    r"|\d+,\d{1,2}(?!\d)"
    r"|\d+(?:\.\d+)?"
    r")(?:/\d+)?(?:[kKmMbBxX]|ms|Gbps|GB|MB|cm|km|kg|\u00b0C)?(?![A-Za-z0-9_])"
)
_ANCHOR_ENTITY_RE = re.compile(r"\b([A-ZÀ-ÖØ-Þ][^\W_]*(?:[-./'][^\W_]+)*)\b")

_CONTRACTIONS_IGNORE: set[str] = {
    "we're", "i'm", "it's", "that's", "don't", "doesn't", "didn't", "won't", "can't", "couldn't",
    "wouldn't", "shouldn't", "they're", "you're", "he's", "she's", "there's", "here's", "what's",
    "we've", "i've", "they've", "you've", "we'll", "i'll", "they'll", "you'll", "isn't", "aren't",
    "wasn't", "weren't", "haven't", "hasn't", "hadn't", "let's", "who's", "where's", "when's",
    "how's", "ain't", "y'all",
}

_ABBREV_MAP: dict[str, str] = {
    "vc": "venture capital",
    "mrr": "monthly recurring revenue",
    "llms": "language models",
    "llm": "language model",
    "ai": "artificial intelligence",
    "sf": "san francisco",
    "pr": "pull request",
    "prs": "pull requests",
}

_ANCHOR_STOP_ENTS: set[str] = {
    "a", "an", "the", "i", "we", "you", "they", "he", "she", "it", "in", "on", "at", "by", "to",
    "for", "of", "and", "or", "but", "if", "as", "is", "are", "was", "were", "be", "been", "this",
    "that", "these", "those", "here", "there", "when", "where", "while", "what", "which", "who",
    "how", "why", "many", "most", "some", "more", "less", "all", "both", "each", "every", "other",
    "another", "such", "once", "over", "under", "after", "before", "during", "through", "between",
    "within", "without", "across", "rather", "instead", "unlike", "although", "whereas", "because",
    "however", "moreover", "furthermore", "additionally", "meanwhile", "comparing", "hosting",
    "measuring", "integrating", "treating", "renting", "switching", "building", "running", "serving",
    "keeping", "making", "using", "taking", "giving", "getting", "seeing", "finding", "working",
    "moving", "starting", "stopping", "paying", "charging", "selling", "buying", "writing", "reading",
    "sales", "developers", "engineers", "founders", "teams", "users", "customers", "researchers",
    "bakers", "collectors", "crews", "watchmakers", "clinics", "field", "modern", "healthy",
    "traditional", "prominent", "controlled", "acoustic", "childhood", "structural", "unreinforced",
    "sourdough", "refrigerating", "increasing", "silicon", "solar", "battery", "full", "total",
    "average", "median", "daily", "monthly", "annual", "year", "years", "month", "months", "week",
    "weeks", "day", "days", "hour", "hours", "minute", "minutes", "second", "seconds",
    "post", "draft", "source", "article", "section", "essay", "tweet", "thread", "voice", "format",
    "facts", "guidelines", "note", "notes", "summary", "update", "launch", "beta", "alpha",
    "us", "uk", "eu", "ok", "tv", "id", "pm", "am", "vs",
    "eur", "usd", "gbp", "chf", "cad", "aud", "jpy",
} | COMMON_CAP_WORDS | _CONTRACTIONS_IGNORE

_TRIVIAL_SMALL_NUMS: set[str] = {"0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10"}


def _norm_anchor_url(u: str) -> str:
    s = u.strip().rstrip(".,;:!?)\"'")
    s = re.sub(r"^https?://", "", s, flags=re.IGNORECASE)
    s = re.sub(r"^www\.", "", s, flags=re.IGNORECASE)
    return s.rstrip("/").lower()


def _normalize_eu_spaces(text: str) -> str:
    """Normalize NBSP / narrow NBSP / thin space to ASCII space for anchor extraction & matching."""
    return _EU_WS_RE.sub(" ", text or "")


def _extract_num_digits(tok: str, *, is_currency: bool = False) -> str:
    """Parse English ('1,250.50', '4.90') and European ('4,90', '1 250', '1 250,50', '1.250,50') numbers."""
    s = _normalize_eu_spaces(tok or "").strip()
    if not is_currency and any(sym in s for sym in ("$", "\u20ac", "\u00a3", "\u00a5")) or re.search(
        r"\b(?:EUR|euros?|USD|GBP|CHF)\b", s, re.IGNORECASE
    ):
        is_currency = True
    m = re.search(
        r"\d{1,3}(?:[ .]\d{3})+,\d{1,4}"
        r"|\d{1,3}(?:,\d{3})+\.\d{1,4}"
        r"|\d{1,3}(?: \d{3})+(?=(?:[^\d-]|$))"
        r"|\d{1,3}(?:,\d{3})+(?!\d)"
        r"|\d{1,3}(?:\.\d{3})+(?!\d)"
        r"|\d+,\d{1,2}(?!\d)"
        r"|\d+\.\d+"
        r"|\d+",
        s,
    )
    if not m:
        return ""
    num = m.group(0)
    if "," in num and ("." in num or " " in num):
        if num.rfind(",") > max(num.rfind("."), num.rfind(" ")):
            return num.replace(".", "").replace(" ", "").replace(",", ".")
        return num.replace(",", "").replace(" ", "")
    if " " in num:
        return num.replace(" ", "")
    if "," in num:
        parts = num.split(",")
        if len(parts) >= 2 and all(len(p) == 3 for p in parts[1:]):
            return "".join(parts)
        return num.replace(",", ".")
    if "." in num:
        parts = num.split(".")
        if len(parts) >= 3 and all(len(p) == 3 for p in parts[1:]):
            return "".join(parts)
        if is_currency and len(parts) == 2 and len(parts[1]) == 3 and len(parts[0]) <= 3 and parts[0] != "0":
            return "".join(parts)
        return num
    return num


def _canonical_num_variants(d: str) -> set[str]:
    """Return canonical equivalent decimal representations (e.g. '4.90' <-> '4.9')."""
    if not d:
        return set()
    out = {d}
    if "." in d:
        stripped = d.rstrip("0").rstrip(".")
        if stripped:
            out.add(stripped)
    return out


def _normalize_text_for_num_match(text: str) -> str:
    """Normalize EU/FR/EN thousands separators and decimal commas in text for deterministic number matching."""
    t = _normalize_eu_spaces(text or "").lower()
    # 1.250,50 or 1 250,50 -> 1250.50
    t = re.sub(
        r"(?<!\d)(\d{1,3}(?:[ .]\d{3})+),(\d{1,4})(?!\d)",
        lambda m: m.group(1).replace(" ", "").replace(".", "") + "." + m.group(2),
        t,
    )
    # 1,250.50 or 1,250 -> 1250.50 / 1250
    t = re.sub(
        r"(?<!\d)(\d{1,3}(?:,\d{3})+)(?!\d)",
        lambda m: m.group(1).replace(",", ""),
        t,
    )
    # 1 250 or 1 000 000 -> 1250 / 1000000
    t = re.sub(
        r"(?<!\d)(\d{1,3}(?: \d{3})+)(?=(?:[^\d-]|$))",
        lambda m: m.group(1).replace(" ", ""),
        t,
    )
    # 1.250.000 -> 1250000, and currency 1.250 € / 1.250 euros -> 1250 €
    t = re.sub(
        r"(?<!\d)(\d{1,3}(?:\.\d{3}){2,})(?!\d)",
        lambda m: m.group(1).replace(".", ""),
        t,
    )
    t = re.sub(
        r"(?<!\d)([1-9]\d{0,2})\.(\d{3})(?=\s*(?:[\u20ac\u00a3\$]|(?:eur|euros?|usd|gbp|chf)\b))",
        r"\1\2",
        t,
    )
    # 4,90 / 12,5 -> 4.90 / 12.5
    t = re.sub(r"(?<!\d)(\d+),(\d{1,2})(?!\d)", r"\1.\2", t)
    return t


def _expand_scaled_number(tok: str) -> str | None:
    """Expand shorthand like '42k' -> '42000' or '1.4m' / '1,4m' -> '1400000'."""
    tl = _normalize_eu_spaces(tok or "").strip().lower()
    tl = re.sub(r"^[\$\u20ac\u00a3\u00a5\s]+", "", tl)
    tl = re.sub(r"[\u20ac\u00a3\$\s]+$", "", tl)
    if len(tl) < 2:
        return None
    suffix = tl[-1]
    body = _extract_num_digits(tl[:-1])
    mult = {"k": 1_000, "m": 1_000_000, "b": 1_000_000_000}.get(suffix)
    if mult is None or not body:
        return None
    try:
        val = float(body) * mult
    except ValueError:
        return None
    if abs(val - round(val)) < 1e-6:
        return str(int(round(val)))
    return f"{val:g}"


_COMMON_SENTENCE_STARTERS: set[str] = {
    "hit", "write", "ship", "shipped", "build", "cut", "fix", "fixed", "add", "added",
    "remove", "removed", "keep", "make", "use", "try", "upload", "train", "trained",
    "effective", "starting", "switching", "small", "private", "cold", "fast", "good",
    "great", "best", "worst", "biggest", "largest", "last", "next", "today", "tomorrow",
    "yesterday", "please", "thanks", "thank", "sorry", "hello", "hi", "hey", "dear",
    "check", "look", "see", "read", "save", "pause", "stop", "start", "move", "moved",
    "delete", "deleted", "deleting", "replace", "replaced", "show", "tell", "ask", "send",
    "share", "launch", "launched", "release", "released", "update", "updated", "upgrade",
    "cloud", "server", "servers", "data", "code", "writing", "prompted", "chat", "model",
    "models", "voice", "voices", "only", "just", "still", "never", "always", "almost",
    "maybe", "perhaps", "basically", "actually", "honestly", "finally", "eventually",
    "everyone", "nobody", "someone", "anyone", "nothing", "everything", "something",
    "zero", "free", "paid", "solo", "open", "closed", "short", "long", "high", "low",
    "better", "worse", "faster", "slower", "simpler", "harder", "easier", "cheaper",
    "real", "fake", "true", "false", "wrong", "right", "clear", "blunt", "direct",
    "explicit", "implicit", "plain", "raw", "fresh", "clean", "dirty", "broken",
    "in", "on", "at", "by", "to", "for", "of", "and", "or", "but", "so", "yet", "nor",
}

_SHORT_PHRASE_STOPWORDS: set[str] = (
    _ANCHOR_STOP_ENTS
    | _COMMON_SENTENCE_STARTERS
    | {
        "has", "have", "had", "does", "did", "do", "can", "could", "will", "would", "should",
        "may", "might", "must", "shall", "get", "got", "goes", "went", "gone", "come", "came",
        "being", "into", "onto", "from", "with", "about", "around", "under", "over", "after",
        "before", "during", "since", "until", "while", "where", "when", "than", "then", "also",
        "very", "really", "quite", "much", "well", "too", "even", "now", "here", "there",
        "their", "ours", "yours", "mine", "myself", "ourselves", "yourself", "itself",
        "thing", "things", "stuff", "way", "ways", "time", "times", "lot", "lots", "part",
        "point", "case", "work", "works", "worked", "need", "needs", "want", "wants", "like",
        "own", "same", "different", "single", "double", "extra", "super", "pretty", "quite",
    }
)

_HIGH_SIGNAL_SHORT_PHRASE_RE = re.compile(
    r"\b("
    r"(?:free|paid)\s+(?:tier|plan|ads?|marketing|trials?|users?)"
    r"|(?:zero|no)\s+paid\s+ads?"
    r"|(?:private|custom|local)\s+(?:lora|model|voice|adapter)"
    r"|state\s+(?:machine|checkpoints?)"
    r"|single[- ]writer(?:\s+ceiling)?"
    r"|cold[- ]start(?:\s+errors?)?"
    r"|sticky[- ]header"
    r"|vpc\s+peering"
    r"|api\s+key(?:\s+setup)?"
    r"|paying\s+(?:teams?|customers?|users?)"
    r"|background\s+job(?:\s+queue)?"
    r")\b",
    re.IGNORECASE,
)


def _extract_short_key_phrases(text: str) -> list[str]:
    """Extract crisp distinctive non-numeric key phrases for short-form anchor recall."""
    words = (text or "").split()
    if len(words) > 35:
        return []
    found: list[str] = []
    seen: set[str] = set()
    for m in _HIGH_SIGNAL_SHORT_PHRASE_RE.finditer(text or ""):
        p = re.sub(r"\s+", " ", m.group(1).strip().lower())
        if p and p not in seen:
            seen.add(p)
            found.append(p)
    return found[:4]


def _anchor_phrase_in_text(phrase: str, cand_text: str) -> bool:
    """Stem-flexible concept match: passes natural paraphrases ('free plan' for 'free tier') while catching full drops."""
    cand_low = (cand_text or "").lower()
    p_low = phrase.lower().strip()
    if p_low in cand_low:
        return True
    cand_tokens = set(re.findall(r"[^\W_]+", cand_low))
    cand_stems = set(cand_tokens) | {w[:-1] for w in cand_tokens if len(w) >= 3 and w.endswith("s")}
    # Normalize common synonyms for high-signal concepts
    syn_map = {
        "tier": {"tier", "plan", "version", "freemium"},
        "ads": {"ad", "ads", "advertising", "marketing", "spend"},
        "ad": {"ad", "ads", "advertising", "marketing", "spend"},
        "lora": {"lora", "adapter", "weights"},
        "free": {"free", "freemium", "unpaid"},
        "paid": {"paid", "ad", "ads", "advertising", "marketing"},
        "paying": {"paying", "paid", "subscribed", "active"},
        "teams": {"team", "teams", "company", "companies", "customer", "customers", "org", "orgs"},
    }
    p_words = [w for w in re.findall(r"[^\W_]+", p_low) if w not in {"zero", "no", "a", "the", "of"}]
    if not p_words:
        return True
    # Check if at least one distinctive word (and head noun or its synonym) survives
    head = p_words[-1]
    head_stem = head[:-1] if len(head) >= 3 and head.endswith("s") else head
    head_alts = syn_map.get(head, {head, head_stem})
    head_hit = bool(head_alts & cand_stems)
    if head_hit:
        return True
    # For 2-word phrases like "free tier", accept if modifier + synonym (e.g. "freemium") appears
    for w in p_words:
        w_stem = w[:-1] if len(w) >= 3 and w.endswith("s") else w
        if w in ("free", "paid") and w in cand_stems:
            # Modifier alone counts only if paired with another content match or synonym
            if any(alt in cand_stems for alt in syn_map.get(head, set())):
                return True
        elif w not in _SHORT_PHRASE_STOPWORDS and w_stem in cand_stems and len(w_stem) >= 4:
            return True
    return False


def extract_anchors(text: str, *, include_sentence_start_proper: bool = False) -> dict[str, list[str]]:
    """Extract deterministic factual anchors (URLs, @handles, $amounts, %, numbers, named entities, short key phrases)."""
    t = text or ""
    urls_raw: list[str] = []
    spans: list[tuple[int, int]] = []
    for m in _ANCHOR_URL_RE.finditer(t):
        nu = _norm_anchor_url(m.group(0))
        if nu and "." in nu:
            urls_raw.append(nu)
            spans.append(m.span())
    for m in _ANCHOR_BARE_DOMAIN_RE.finditer(t):
        if any(s <= m.start() < e for s, e in spans):
            continue
        nu = _norm_anchor_url(m.group(0))
        if nu and nu not in urls_raw and not re.match(r"^\d+\.\d+", nu):
            urls_raw.append(nu)
            spans.append(m.span())

    # Mask URLs before extracting handles/numbers/entities so URL paths don't create bogus anchors,
    # while preserving any trailing sentence punctuation (e.g. `prosode.dev/pass-pangram. Please`)
    # so the next sentence's capitalized opener is never misread as a mid-sentence proper noun.
    masked = list(t)
    for s, e in spans:
        while e > s and masked[e - 1] in ".,!?;:)]}\"'":
            e -= 1
        for i in range(s, e):
            masked[i] = " "
    t_no_url = "".join(masked)

    handles = sorted(set(m.group(0).lower() for m in _ANCHOR_HANDLE_RE.finditer(t_no_url)))
    t_no_handle = _split_cjk_latin_boundaries(_ANCHOR_HANDLE_RE.sub(" ", t_no_url))

    dollars = sorted(set(m.group(0) for m in _ANCHOR_DOLLAR_RE.finditer(t_no_handle)))
    t_no_dollar = _ANCHOR_DOLLAR_RE.sub(" ", t_no_handle)

    percents = sorted(set(m.group(0) for m in _ANCHOR_PERCENT_RE.finditer(t_no_dollar)))
    t_no_pct = _ANCHOR_PERCENT_RE.sub(" ", t_no_dollar)

    nums_set: set[str] = set()
    for m in _ANCHOR_NUMBER_RE.finditer(t_no_pct):
        tok = m.group(0)
        before = t_no_pct[m.start() - 1] if m.start() > 0 else " "
        after = t_no_pct[m.end()] if m.end() < len(t_no_pct) else " "
        before_ascii_alpha = before.isascii() and before.isalpha()
        after_ascii_alpha = after.isascii() and after.isalpha()
        if before_ascii_alpha or after_ascii_alpha or before in ("-", "_") or after in ("-", "_"):
            if not (
                after == "-"
                and re.match(
                    r"^-(?:hour|week|year|word|day|month|minute|second|to)\b",
                    t_no_pct[m.end() :],
                    re.IGNORECASE,
                )
            ):
                continue
        if tok == "1":
            continue
        nums_set.add(tok)

    # Extract explicit ordinals (e.g. '90th percentile', '99th', '4th quarter') so they are never silently dropped
    for om in re.finditer(r"\b(\d+)(st|nd|rd|th)\b(?:\s+(percentile|quarter|century|place|edition|floor))?", t_no_pct, re.IGNORECASE):
        ov = int(om.group(1))
        if ov >= 4 or om.group(3):
            nums_set.add(f"{om.group(1)}{om.group(2).lower()}")

    # Extract concrete spelled-out duration/quantity anchors (e.g. 'six hours', 'six-month', 'three sprints')
    _spelled_anchor_map = {
        "two": "2", "three": "3", "four": "4", "five": "5", "six": "6", "seven": "7",
        "eight": "8", "nine": "9", "ten": "10", "twelve": "12", "fifteen": "15",
        "twenty": "20", "thirty": "30", "forty": "40", "fifty": "50", "sixty": "60",
    }
    for sm in re.finditer(
        r"\b(two|three|four|five|six|seven|eight|nine|ten|twelve|fifteen|twenty|thirty|forty|fifty|sixty)"
        r"[-\s]+(hours?|minutes?|seconds?|days?|weeks?|months?|years?|sprints?|quarters?)\b",
        t_no_pct,
        re.IGNORECASE,
    ):
        nums_set.add(_spelled_anchor_map[sm.group(1).lower()])

    # Extract explicit clock times (English '9am'/'10:30pm' + French/EU '23h'/'18h30')
    for tm in re.finditer(r"\b(\d{1,2}(?::\d{2})?\s*(?:am|pm))\b", t_no_pct, re.IGNORECASE):
        nums_set.add(re.sub(r"\s+", "", tm.group(1).lower()))
    for tm in re.finditer(r"(?<![A-Za-z0-9_])(\d{1,2})[\u00a0\u202f ]*[hH](?:(\d{2}))?(?![A-Za-z0-9_])", t_no_pct):
        hh = int(tm.group(1))
        mm = tm.group(2)
        if 0 <= hh <= 24 and (mm is None or int(mm) <= 59):
            nums_set.add(f"{hh}h{mm}" if mm else f"{hh}h")

    total_wc = effective_word_count(t_no_handle)
    de_mode = is_likely_german(t_no_handle)
    cjk_mode = is_cjk_heavy(t_no_handle)
    ents: set[str] = set()
    # Extract weekday anchors so 'Monday 9am kickoff' / 'Thursday 1pm PT' are never silently dropped
    for dm in re.finditer(r"\b(Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)\b", t_no_handle):
        ents.add(dm.group(1))
    # Extract email greeting & sign-off personal names (e.g. 'Hi Sarah,' / 'Best,\nJordan') for both source & candidate
    # so swapping 'Best,\nJordan' -> 'Best,\nKyle' is caught as both missing anchor AND hallucinated entity!
    for sm in re.finditer(
        r"(?:^|\n)\s*(?:hi|hey|hello|dear)\s+([A-Z][a-z]{1,24})\b",
        t_no_handle,
        re.IGNORECASE,
    ):
        nm = sm.group(1)
        if nm[0].isupper() and nm.lower() not in _ANCHOR_STOP_ENTS and nm.lower() not in {"there", "all", "team", "everyone", "folks"}:
            ents.add(nm)
    for sm in re.finditer(
        r"(?:^|\n)\s*(?:best|thanks|regards|cheers|sincerely|warmly|talk\s+soon|all\s+the\s+best),?\s*\n+\s*([A-Z][a-z]{1,24})\b",
        t_no_handle,
        re.IGNORECASE,
    ):
        nm = sm.group(1)
        if nm[0].isupper() and nm.lower() not in _ANCHOR_STOP_ENTS:
            ents.add(nm)
    for m in _ANCHOR_ENTITY_RE.finditer(t_no_handle):
        w = m.group(1).rstrip(".,;:!?")
        wl = w.lower()
        if len(w) <= 1 or wl in _ANCHOR_STOP_ENTS or wl in _BANNED_LEX_SET:
            continue
        if not any(c.isalpha() for c in w):
            continue
        prefix = t_no_handle[max(0, m.start() - 8) : m.start()]
        at_start = m.start() == 0 or bool(
            re.search(r'(?:[.!?\n:"\u201c\u00ab][\s\u00a0\u202f]*|(?:^|\n)\s*(?:[-*\u2022]|\d+[.)])\s+)$', prefix)
        )
        is_special = (
            bool(re.search(r"[a-z][A-Z]", w))
            or bool(re.search(r"[A-Za-z]\d|\d[A-Za-z]", w))
            or (w.isupper() and len(w) >= 2)
            or bool(re.search(r"-[A-ZÀ-ÖØ-Þ]", w))
            or (wl in CORPUS_PRIOR_BRANDS)
        )
        # On short source copy, also preserve sentence-start product/proper names (e.g. 'Prosode', 'VelaDB')
        # that are not common English sentence starters (never applied to candidate hallucination checks!).
        is_short_proper = (
            include_sentence_start_proper
            and at_start
            and total_wc <= 35
            and len(w) >= 3
            and wl not in _COMMON_SENTENCE_STARTERS
            and not wl.endswith(("ing", "ed", "ly", "s"))
        )
        if de_mode:
            # In German all nouns are capitalized; only treat acronyms/CamelCase/codes/known brands as proper-noun anchors.
            if is_special:
                ents.add(w)
        elif cjk_mode:
            # In CJK text, capitalized Latin words are always technical/brand proper nouns (never sentence-case English words).
            if w[0].isascii() and w[0].isupper():
                ents.add(w)
        elif (not at_start) or is_special or is_short_proper:
            ents.add(w)

    phrases = _extract_short_key_phrases(t_no_handle)

    return {
        "urls": sorted(set(urls_raw)),
        "handles": handles,
        "dollars": dollars,
        "percents": percents,
        "numbers": sorted(nums_set),
        "entities": sorted(ents),
        "phrases": phrases,
    }


def _anchor_dollar_in_text(dollar_tok: str, cand_text: str) -> bool:
    cand_low = _normalize_eu_spaces(cand_text or "").lower()
    cand_norm = _normalize_text_for_num_match(cand_text or "")
    d = _extract_num_digits(dollar_tok, is_currency=True)
    if not d:
        return True
    variants = _canonical_num_variants(d)
    for dv in variants:
        if any(
            pat in cand_norm
            for pat in (
                f"${dv}", f"$ {dv}",
                f"\u20ac{dv}", f"\u20ac {dv}", f"{dv}\u20ac", f"{dv} \u20ac", f"{dv} euro", f"{dv} eur",
                f"\u00a3{dv}", f"\u00a3 {dv}", f"{dv}\u00a3", f"{dv} \u00a3", f"{dv} gbp",
                f"\u00a5{dv}", f"\u00a5 {dv}", f"{dv} chf", f"{dv} usd",
            )
        ):
            return True
    try:
        val = float(d)
        if 0 < val < 1.0:
            cents = round(val * 100)
            if abs(val * 100 - cents) < 1e-3 and re.search(
                rf"\b{cents}\s*(?:cents?|centimes?|\u00a2)\b", cand_low
            ):
                return True
        if val == 0.0 and re.search(
            r"(?:[\$\u20ac\u00a3]0(?:[.,]00)?|0(?:[.,]00)?\s*(?:[\u20ac\u00a3\$]|euros?)|\bzero\b|\bz\u00e9ro\b|\bfree\b|\bgratuit\w*\b|\bnothing\b)",
            cand_low,
        ):
            return True
    except ValueError:
        pass
    for dv in variants:
        if re.search(rf"(?<!\d)(?<!\d\.){re.escape(dv)}(?!\d|\.\d)", cand_norm):
            return True
    exp = _expand_scaled_number(dollar_tok)
    if exp and re.search(rf"(?<!\d)(?<!\d\.){re.escape(exp)}(?!\d|\.\d)", cand_norm):
        return True
    return False


def _anchor_percent_in_text(pct_tok: str, cand_text: str) -> bool:
    cand_norm = _normalize_text_for_num_match(cand_text or "")
    d = _extract_num_digits(pct_tok)
    if not d:
        return True
    for dv in _canonical_num_variants(d):
        if re.search(
            rf"(?<!\d){re.escape(dv)}\s*(?:%|percent\b|per cent\b|pour\s*cent\b|prozent\b|por\s*ciento\b)",
            cand_norm,
        ):
            return True
    if d == "50" and re.search(r"\b(?:half|in half|moiti\u00e9|h\u00e4lfte|mitad)\b", cand_norm):
        return True
    return False


def _anchor_number_in_text(num_tok: str, cand_text: str) -> bool:
    cand_low = _normalize_text_for_num_match(cand_text or "")
    tok_low = _normalize_eu_spaces(num_tok or "").lower()
    if tok_low in cand_low or tok_low.replace(",", "") in cand_low:
        return True
    # French/EU clock times: '23h' / '18h30' -> match '23 h', '23h00', '23:00', '23 heures', '18:30', etc.
    fr_time = re.fullmatch(r"(\d{1,2})h(\d{2})?", tok_low)
    if fr_time:
        hh, mm = fr_time.group(1), fr_time.group(2)
        if mm:
            if re.search(rf"(?<!\d)0?{int(hh)}\s*(?:h|:|heures?)\s*{mm}(?!\d)", cand_low):
                return True
            if mm == "30" and re.search(rf"(?<!\d)0?{int(hh)}\s*(?:h|heures?)\s*(?:et\s+demie?|trente)\b", cand_low):
                return True
            return False
        else:
            if re.search(rf"(?<!\d)0?{int(hh)}\s*(?:h(?:00)?|:00|heures?)\b", cand_low):
                return True
    if tok_low == "2x" and re.search(r"\b(?:2x|twice|double|doubled|two times|deux fois)\b", cand_low):
        return True
    if tok_low == "1/3" and re.search(r"\b(?:1/3|one-third|one third|a third|un tiers)\b", cand_low):
        return True
    if tok_low == "1.4m" and re.search(r"\b1\.4\s*(?:m|million|millions)\b", cand_low):
        return True
    if tok_low == "128k" and re.search(r"\b(?:128k|128000)\b", cand_low):
        return True
    # Bidirectional shorthand alias: 42k <-> 42000, 1.4m <-> 1400000
    expanded = _expand_scaled_number(tok_low)
    if expanded and re.search(rf"(?<!\d){re.escape(expanded)}(?!\d)", cand_low):
        return True
    d = _extract_num_digits(tok_low)
    if d:
        for dv in _canonical_num_variants(d):
            if re.search(rf"(?<!\d)(?<!\d\.){re.escape(dv)}(?!\d|\.\d)", cand_low):
                return True
        try:
            v = float(d)
            if v >= 1000 and abs(v % 1000) < 1e-6:
                k_str = f"{int(round(v / 1000))}k"
                if re.search(rf"(?<!\d){re.escape(k_str)}\b", cand_low):
                    return True
            if v >= 1_000_000:
                m_str = f"{v / 1_000_000:g}"
                if re.search(rf"(?<!\d){re.escape(m_str)}\s*(?:m|million)\b", cand_low):
                    return True
        except ValueError:
            pass
    spelled_map: dict[str, tuple[str, ...]] = {
        "0": ("zero", "zéro", "cero", "null", "minuit", "midnight", "medianoche", "mitternacht", "meia-noite", "mezzanotte"),
        "00": ("zero", "zéro", "cero", "null", "minuit", "midnight", "medianoche", "mitternacht", "meia-noite", "mezzanotte"),
        "1": ("one", "un", "une", "uno", "una", "eins", "ein", "eine", "um", "uma", "premier", "première"),
        "2": ("two", "deux", "dos", "zwei", "dois", "duas", "due", "deuxième", "second", "seconde"),
        "3": ("three", "trois", "tres", "drei", "três", "tre", "troisième"),
        "4": ("four", "quatre", "cuatro", "vier", "quatro", "quattro"),
        "5": ("five", "cinq", "cinco", "fünf", "cinque"),
        "6": ("six", "seis", "sechs", "sei"),
        "7": ("seven", "sept", "siete", "sieben", "sete", "sette"),
        "8": ("eight", "huit", "ocho", "acht", "oito", "otto"),
        "9": ("nine", "neuf", "nueve", "neun", "nove"),
        "10": ("ten", "dix", "diez", "zehn", "dez", "dieci"),
        "11": ("eleven", "onze", "once", "elf", "undici"),
        "12": ("twelve", "douze", "doce", "zwölf", "doze", "dodici", "midi", "noon", "midnight", "mediodía", "mittag", "meio-dia", "mezzogiorno"),
        "13": ("thirteen", "treize", "trece", "dreizehn", "treze", "tredici"),
        "14": ("fourteen", "quatorze", "catorce", "vierzehn", "quattordici"),
        "15": ("fifteen", "quinze", "quince", "fünfzehn", "quindici"),
        "16": ("sixteen", "seize", "dieciséis", "dieciseis", "sechzehn", "dezesseis", "dezasseis", "sedici"),
        "17": ("seventeen", "dix-sept", "dix sept", "diecisiete", "siebzehn", "dezessete", "dezassete", "diciassette"),
        "18": ("eighteen", "dix-huit", "dix huit", "dieciocho", "achtzehn", "dezoito", "diciotto"),
        "19": ("nineteen", "dix-neuf", "dix neuf", "diecinueve", "neunzehn", "dezenove", "dezanove", "diciannove"),
        "20": ("twenty", "vingt", "veinte", "zwanzig", "vinte", "venti"),
        "21": ("twenty-one", "twenty one", "vingt-et-un", "vingt et un", "vingt-et-une", "vingt et une", "veintiuno", "veintiún", "veintiun", "einundzwanzig", "vinte e um", "vinte e uma", "ventuno"),
        "22": ("twenty-two", "twenty two", "vingt-deux", "vingt deux", "veintidós", "veintidos", "zweiundzwanzig", "vinte e dois", "vinte e duas", "ventidue"),
        "23": ("twenty-three", "twenty three", "vingt-trois", "vingt trois", "veintitrés", "veintitres", "dreiundzwanzig", "vinte e três", "vinte e tres", "ventitré", "ventitre", "minuit", "medianoche", "mitternacht"),
        "24": ("twenty-four", "twenty four", "vingt-quatre", "vingt quatre", "veinticuatro", "vierundzwanzig", "vinte e quatro", "ventiquattro", "minuit", "midnight", "medianoche", "mitternacht"),
        "25": ("twenty-five", "twenty five", "vingt-cinq", "vingt cinq", "veinticinco", "fünfundzwanzig", "vinte e cinco", "venticinque"),
        "30": ("thirty", "trente", "treinta", "dreißig", "dreissig", "trinta", "trenta"),
        "40": ("forty", "quarante", "cuarenta", "vierzig", "quarenta", "quaranta"),
        "45": ("forty-five", "forty five", "quarante-cinq", "quarante cinq", "cuarenta y cinco", "fünfundvierzig", "quarenta e cinco", "quarantacinque"),
        "50": ("fifty", "cinquante", "cincuenta", "fünfzig", "cinquenta", "cinquanta"),
        "60": ("sixty", "soixante", "sesenta", "sechzig", "sessenta", "sessanta"),
        "100": ("hundred", "cent", "cien", "ciento", "hundert", "cem", "cento"),
        "1000": ("thousand", "mille", "mil", "tausend"),
    }
    if d in spelled_map:
        for word_alt in spelled_map[d]:
            if re.search(rf"\b{re.escape(word_alt)}\b", cand_low):
                return True
    # Dynamic European compound numbers 21-69 (FR, ES, DE, PT, IT) + basic CJK numerals
    if d and d.isdigit():
        iv = int(d)
        if 21 <= iv <= 69 and (iv % 10 != 0):
            ten, one = iv // 10, iv % 10
            tens_fr = {2: "vingt", 3: "trente", 4: "quarante", 5: "cinquante", 6: "soixante"}
            ones_fr = {1: "et un", 2: "deux", 3: "trois", 4: "quatre", 5: "cinq", 6: "six", 7: "sept", 8: "huit", 9: "neuf"}
            t_fr, o_fr = tens_fr.get(ten), ones_fr.get(one)
            if t_fr and o_fr:
                o_pat = re.escape(o_fr).replace(r"\ ", r"[\s-]+")
                if re.search(rf"\b{t_fr}[\s-]+{o_pat}\b", cand_low):
                    return True
            tens_de = {2: "zwanzig", 3: "dreißig", 4: "vierzig", 5: "fünfzig", 6: "sechzig"}
            ones_de = {1: "ein", 2: "zwei", 3: "drei", 4: "vier", 5: "fünf", 6: "sechs", 7: "sieben", 8: "acht", 9: "neun"}
            t_de, o_de = tens_de.get(ten), ones_de.get(one)
            if t_de and o_de and re.search(rf"\b{o_de}und{t_de}\b", cand_low):
                return True
            tens_es = {3: "treinta", 4: "cuarenta", 5: "cincuenta", 6: "sesenta"}
            ones_es = {1: "uno", 2: "dos", 3: "tres", 4: "cuatro", 5: "cinco", 6: "seis", 7: "siete", 8: "ocho", 9: "nueve"}
            t_es, o_es = tens_es.get(ten), ones_es.get(one)
            if t_es and o_es and re.search(rf"\b{t_es}\s+y\s+{o_es}\b", cand_low):
                return True
            tens_pt = {2: "vinte", 3: "trinta", 4: "quarenta", 5: "cinquenta", 6: "sessenta"}
            ones_pt = {1: "um", 2: "dois", 3: "três", 4: "quatro", 5: "cinco", 6: "seis", 7: "sete", 8: "oito", 9: "nove"}
            t_pt, o_pt = tens_pt.get(ten), ones_pt.get(one)
            if t_pt and o_pt and re.search(rf"\b{t_pt}\s+e\s+{o_pt}\b", cand_low):
                return True
            tens_it = {2: "vent", 3: "trent", 4: "quarant", 5: "cinquant", 6: "sessant"}
            ones_it = {1: "uno", 2: "due", 3: "tre", 4: "quattro", 5: "cinque", 6: "sei", 7: "sette", 8: "otto", 9: "nove"}
            t_it, o_it = tens_it.get(ten), ones_it.get(one)
            if t_it and o_it:
                vowel = "" if one in (1, 8) else ("i" if ten == 2 else "a")
                if re.search(rf"\b{t_it}{vowel}{o_it}\b", cand_low):
                    return True
        if is_cjk_heavy(cand_text) and 0 <= iv <= 99:
            cjk_d = "〇一二三四五六七八九"
            if iv < 10:
                cjk_alts = (cjk_d[iv], "零") if iv == 0 else (cjk_d[iv],)
            elif iv == 10:
                cjk_alts = ("十",)
            elif iv < 20:
                cjk_alts = (f"十{cjk_d[iv % 10]}",)
            else:
                cjk_alts = (f"{cjk_d[iv // 10]}十{'' if iv % 10 == 0 else cjk_d[iv % 10]}",)
            if any(alt in cand_text for alt in cjk_alts):
                return True
    return False


_BULLET_COV_STOPWORDS = frozenset({
    # English
    "the", "and", "for", "with", "that", "this", "from", "into", "about", "your", "their",
    "have", "been", "were", "will", "would", "could", "should", "they", "them", "when",
    "where", "which", "while", "then", "than", "also", "just", "very", "more", "most",
    "some", "only", "even", "still", "over", "under", "after", "before", "through", "between",
    "here", "there", "what", "does", "make", "made", "take", "took", "come", "came", "like",
    # French / Spanish / German
    "dans", "pour", "avec", "sans", "mais", "puis", "alors", "comme", "quand", "cette",
    "sont", "était", "être", "avoir", "faire", "fait", "tout", "tous", "toute", "toutes",
    "elle", "elles", "nous", "vous", "leur", "leurs", "votre", "notre", "plus", "moins",
    "très", "bien", "aussi", "donc", "entre", "vers", "chez", "sous", "après", "avant",
    "depuis", "pendant", "encore", "déjà", "toujours", "jamais", "rien", "même", "autre",
    "autres", "chaque", "quelque", "quelques", "para", "como", "pero", "sobre", "entre",
    "cuando", "porque", "todo", "esta", "este", "nicht", "auch", "noch", "aber", "oder",
    "nach", "über", "unter", "durch", "wird", "werden", "sind", "sein", "haben", "kann",
})


def detect_dropped_bullets(source_text: str, candidate_text: str) -> list[int]:
    """Return 0-based indices of multi-line source bullets completely absent from candidate_text.

    Catches silent drops of lowercase narrative/factual bullets (e.g. bullet #4 or #5) that contain
    no numeric/entity anchors and would otherwise pass with anchor_recall == 1.0.
    """
    src_lines_raw = [ln.strip() for ln in (source_text or "").splitlines() if ln.strip()]
    # Only evaluate explicit multi-bullet / multi-line inputs (2..16 lines)
    if len(src_lines_raw) < 2 or len(src_lines_raw) > 16:
        return []
    cand_low = (candidate_text or "").lower()
    cand_words = re.findall(r"[^\W_]+", cand_low)
    if not cand_words:
        return list(range(len(src_lines_raw)))
    cand_set = set(cand_words)
    cand_prefixes = {w[:5] for w in cand_words if len(w) >= 6}
    cand_nums = set(re.findall(r"\d+(?:[.,]\d+)*", cand_low))

    # First pass: parse substantive bullets and collect cross-bullet token frequencies so shared
    # scene nouns (e.g. 'Fenster', 'Küche' repeated in bullets #2 and #3) don't mask a dropped bullet.
    parsed_bullets: list[dict[str, Any]] = []
    tok_bullet_freq: dict[str, int] = {}
    num_bullet_freq: dict[str, int] = {}
    for idx, raw_ln in enumerate(src_lines_raw):
        ln = re.sub(r"^\s*(?:[-*\u2022]|\d+[.)])\s*", "", raw_ln).strip()
        if not ln:
            continue
        if _EMAIL_GREETING_RE.match(ln) or _EMAIL_SIGNOFF_RE.match(ln):
            continue
        ln_low = ln.lower()
        nums = re.findall(r"\d+(?:[.,]\d+)*", ln_low)
        if is_cjk_heavy(ln):
            cjk_runs = _CJK_CONTENT_RUN_RE.findall(ln)
            if len(cjk_runs) < 1 and not nums:
                continue
            parsed_bullets.append({"idx": idx, "cjk": True, "runs": cjk_runs, "nums": nums})
            for r in set(cjk_runs):
                tok_bullet_freq[r] = tok_bullet_freq.get(r, 0) + 1
            for n in set(nums):
                num_bullet_freq[n] = num_bullet_freq.get(n, 0) + 1
            continue
        toks = re.findall(r"[^\W_]+", ln_low)
        if len(toks) < 4:
            continue
        content = [
            t for t in toks
            if (len(t) >= 4 or (len(t) >= 3 and t.upper() in ln))
            and not t.isdigit()
            and t not in _BULLET_COV_STOPWORDS
        ]
        if len(content) < 2 and not nums:
            continue
        parsed_bullets.append({"idx": idx, "cjk": False, "content": content, "nums": nums})
        for t in set(content):
            tok_bullet_freq[t] = tok_bullet_freq.get(t, 0) + 1
        for n in set(nums):
            num_bullet_freq[n] = num_bullet_freq.get(n, 0) + 1

    if len(parsed_bullets) < 2:
        return []

    dropped: list[int] = []
    for item in parsed_bullets:
        idx = item["idx"]
        nums = item["nums"]
        uniq_nums = [n for n in nums if num_bullet_freq.get(n, 0) == 1]
        if item["cjk"]:
            runs = item["runs"]
            uniq_runs = [r for r in runs if tok_bullet_freq.get(r, 0) == 1]
            check_runs = uniq_runs if len(uniq_runs) >= 1 else runs
            check_nums = uniq_nums if uniq_nums else nums
            num_hit = any((n in cand_nums) or _anchor_number_in_text(n, candidate_text) for n in check_nums)
            cjk_hit = any(
                (r in (candidate_text or "")) or (len(r) >= 3 and r[:2] in (candidate_text or ""))
                for r in check_runs
            )
            if (not num_hit) and (not cjk_hit):
                dropped.append(idx)
            continue

        content = item["content"]
        uniq_content = [t for t in content if tok_bullet_freq.get(t, 0) == 1]
        check_content = uniq_content if len(uniq_content) >= 2 else content
        check_nums = uniq_nums if uniq_nums else nums
        num_hit = any((n in cand_nums) or _anchor_number_in_text(n, candidate_text) for n in check_nums)
        exact_hits = 0
        prefix_hits = 0
        for tok in check_content:
            if tok in cand_set:
                exact_hits += 1
            elif len(tok) >= 6 and tok[:5] in cand_prefixes:
                prefix_hits += 1
        covered = num_hit or (exact_hits >= 1) or (prefix_hits >= (2 if len(check_content) >= 4 else 1))
        if not covered:
            dropped.append(idx)

    return dropped


_FR_SECOND_PERSON_RE = re.compile(r"\b(?:tu|toi|ton|ta|tes)\b|\bt['\u2019](?=[aeiouhéèêëàâîïôöùûü])", re.IGNORECASE)
_FR_FIRST_PERSON_RE = re.compile(r"\b(?:je|moi|mon|ma|mes)\b|\bj['\u2019](?=[aeiouhéèêëàâîïôöùûü])", re.IGNORECASE)


def detect_french_pov_flip(source_text: str, candidate_text: str) -> str | None:
    """Detect unsolicited tu <-> je POV flips on French prose (ignoring text inside quotes)."""
    if not is_likely_non_english(source_text or ""):
        return None
    # Strip quoted dialogue/lyrics before checking narrator POV
    strip_q = lambda s: re.sub(r'["\u00ab\u201c][^"\u00bb\u201d]{1,240}["\u00bb\u201d]', " ", s or "")
    src_plain = strip_q(source_text)
    cand_plain = strip_q(candidate_text)
    src_tu = len(_FR_SECOND_PERSON_RE.findall(src_plain))
    src_je = len(_FR_FIRST_PERSON_RE.findall(src_plain))
    cand_tu = len(_FR_SECOND_PERSON_RE.findall(cand_plain))
    cand_je = len(_FR_FIRST_PERSON_RE.findall(cand_plain))
    if src_tu >= 1 and src_je == 0 and cand_je >= 1:
        return "tu_to_je"
    if src_je >= 1 and src_tu == 0 and cand_tu >= 1:
        return "je_to_tu"
    return None


def _anchor_entity_in_text(ent: str, cand_text: str) -> bool:
    cand_low = _split_cjk_latin_boundaries(cand_text or "").lower()
    el = _split_cjk_latin_boundaries(ent or "").lower().strip()
    if el in cand_low:
        return True
    if el in _ABBREV_MAP and _ABBREV_MAP[el] in cand_low:
        return True
    el_sp = re.sub(r"[-_/]+", " ", el)
    cand_sp = re.sub(r"[-_/]+", " ", cand_low)
    if el_sp in cand_sp:
        return True
    # Acronym / noun singular-plural anchor matching (e.g. PDF <-> PDFs, API <-> APIs, LLM <-> LLMs, URL <-> URLs)
    if len(el) >= 4 and el.endswith("s") and not el.endswith("ss"):
        if re.search(rf"\b{re.escape(el[:-1])}\b", cand_low):
            return True
    elif len(el) >= 3 and not el.endswith("s"):
        if re.search(rf"\b{re.escape(el)}s\b", cand_low):
            return True
    return False


def non_anchor_4gram_copy_ratio(source_text: str, candidate_text: str) -> float:
    """Compute 4-gram surface copy overlap after masking URLs & @handles (char 4-grams for CJK)."""
    clean_x = re.sub(r"https?://\S+|@\w+", " ", (source_text or "").lower())
    clean_y = re.sub(r"https?://\S+|@\w+", " ", (candidate_text or "").lower())
    if is_cjk_heavy(clean_x) or is_cjk_heavy(clean_y):
        cx = re.sub(r"[\s\W_]+", "", clean_x)
        cy = re.sub(r"[\s\W_]+", "", clean_y)
        if len(cy) < 4 or len(cx) < 4:
            return 0.0
        sx_c = {cx[i : i + 4] for i in range(len(cx) - 3)}
        sy_c = [cy[i : i + 4] for i in range(len(cy) - 3)]
        hits_c = sum(1 for g in sy_c if g in sx_c)
        return round(hits_c / max(len(sy_c), 1), 4)
    wx = re.findall(r"[^\W\d_]+", clean_x)
    wy = re.findall(r"[^\W\d_]+", clean_y)
    if len(wy) < 4 or len(wx) < 4:
        return 0.0
    sx = {tuple(wx[i : i + 4]) for i in range(len(wx) - 3)}
    sy = [tuple(wy[i : i + 4]) for i in range(len(wy) - 3)]
    hits = sum(1 for g in sy if g in sx)
    return round(hits / max(len(sy), 1), 4)


_SPELLED_SMALL_NUMS: dict[str, float] = {
    "one": 1.0,
    "two": 2.0,
    "three": 3.0,
    "four": 4.0,
    "five": 5.0,
    "six": 6.0,
    "seven": 7.0,
    "eight": 8.0,
    "nine": 9.0,
    "ten": 10.0,
    "eleven": 11.0,
    "twelve": 12.0,
    "once": 1.0,
    "twice": 2.0,
    "a": 1.0,
    "an": 1.0,
}

_TIME_UNIT_CANON: dict[str, str] = {
    "ms": "ms",
    "msec": "ms",
    "msecs": "ms",
    "millisecond": "ms",
    "milliseconds": "ms",
    "s": "second",
    "sec": "second",
    "secs": "second",
    "second": "second",
    "seconds": "second",
    "min": "minute",
    "mins": "minute",
    "minute": "minute",
    "minutes": "minute",
    "h": "hour",
    "hr": "hour",
    "hrs": "hour",
    "hour": "hour",
    "hours": "hour",
    "d": "day",
    "day": "day",
    "days": "day",
    "wk": "week",
    "wks": "week",
    "week": "week",
    "weeks": "week",
    "mo": "month",
    "mos": "month",
    "month": "month",
    "months": "month",
    "yr": "year",
    "yrs": "year",
    "year": "year",
    "years": "year",
}

_DATA_UNIT_CANON: dict[str, str] = {
    "kb": "kb",
    "kilobyte": "kb",
    "kilobytes": "kb",
    "mb": "mb",
    "megabyte": "mb",
    "megabytes": "mb",
    "gb": "gb",
    "gigabyte": "gb",
    "gigabytes": "gb",
    "tb": "tb",
    "terabyte": "tb",
    "terabytes": "tb",
}

_TIME_TO_SECONDS: dict[str, float] = {
    "ms": 0.001,
    "second": 1.0,
    "minute": 60.0,
    "hour": 3600.0,
    "day": 86400.0,
    "week": 604800.0,
    "month": 2592000.0,  # 30 days
    "year": 31536000.0,  # 365 days
}

_DATA_TO_KB_BIN: dict[str, float] = {"kb": 1.0, "mb": 1024.0, "gb": 1024.0 ** 2, "tb": 1024.0 ** 3}
_DATA_TO_KB_DEC: dict[str, float] = {"kb": 1.0, "mb": 1000.0, "gb": 1000.0 ** 2, "tb": 1000.0 ** 3}

_INLINE_QUOTE_RE = re.compile(r'(?:["\u201c]([^"\u201d\n]{3,400})["\u201d]|\u00ab([^\u00bb\n]{3,400})\u00bb|\u300c([^\u300d\n]{4,400})\u300d)')

_NUM_WORD_PAT = r"(?:\d+(?:,\d{3})*(?:\.\d+)?|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|once|twice)"
_PERIOD_WORD_PAT = r"(?:seconds?|secs?|minutes?|mins?|hours?|hrs?|days?|weeks?|wks?|months?|mos?|years?|yrs?)"
_RATE_NOUN_STOP: set[str] = {
    "per", "a", "an", "the", "of", "in", "on", "at", "to", "for", "by", "with", "about", "around",
    "roughly", "nearly", "almost", "every", "each", "and", "or", "is", "are", "was", "were",
}

# 1. Explicit numeric/spelled rate: "one a minute", "about one a second", "twice a week",
#    "60 requests per minute", "a point per minute", "$1,500/mo", "10/sec"
_RATE_WITH_NUM_RE = re.compile(
    rf"(?:(?<!\w)\$|\b)(?P<num>{_NUM_WORD_PAT}|a|an)"
    rf"(?:\s+(?P<noun>[a-z][a-z0-9_-]{{1,24}}))?"
    rf"(?:\s+(?P<prep_w>per|a|an)\s+|\s*(?P<prep_s>/)\s*)"
    rf"(?P<unit>{_PERIOD_WORD_PAT})\b",
    re.IGNORECASE,
)

# 2. Implicit noun + "per <period>" rate (e.g. "points per minute", "requests per second")
_RATE_PER_ONLY_RE = re.compile(
    rf"\b(?:(?P<noun>[a-z][a-z0-9_-]{{1,24}})\s+)?per\s+(?P<unit>{_PERIOD_WORD_PAT})\b",
    re.IGNORECASE,
)

# 3. "every <period>" rate (e.g. "every minute", "every second")
_RATE_EVERY_RE = re.compile(
    rf"\bevery\s+(?P<unit>{_PERIOD_WORD_PAT})\b",
    re.IGNORECASE,
)

# 4. Explicit duration: "60 seconds", "4.2ms", "4.2 ms", "30-day", "five minutes" (excludes bare "a"/"an")
_DURATION_RE = re.compile(
    rf"\b(?:(?P<num_d>\d+(?:,\d{{3}})*(?:\.\d+)?)(?:\s*|-)|(?P<num_w>one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)(?:\s+|-))"
    rf"(?P<unit>ms|msecs?|milliseconds?|seconds?|secs?|minutes?|mins?|hours?|hrs?|days?|weeks?|months?|years?)\b",
    re.IGNORECASE,
)

# 5. Explicit data size: "16 GB", "512mb", "4.2 TB"
_DATA_SIZE_RE = re.compile(
    rf"\b(?:(?P<num_d>\d+(?:,\d{{3}})*(?:\.\d+)?)\s*|(?P<num_w>one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\s+)"
    rf"(?P<unit>kb|mb|gb|tb|kilobytes?|megabytes?|gigabytes?|terabytes?)\b",
    re.IGNORECASE,
)

_ORDINAL_SECOND_AFTER_STOP: set[str] = {
    "and", "or", "but", "to", "in", "on", "at", "for", "from", "of", "with", "by", "as",
    "is", "was", "are", "were", "that", "which", "when", "while", "if", "then", "so",
    "than", "before", "after", "until", "during", "across", "per", "under", "over", "each",
}


def _parse_rate_num(tok: str | None) -> float | None:
    if not tok:
        return None
    tl = tok.strip().lower().replace(",", "")
    if tl in _SPELLED_SMALL_NUMS:
        return _SPELLED_SMALL_NUMS[tl]
    try:
        return float(tl)
    except ValueError:
        return None


def _norm_quote_str(s: str) -> str:
    t = (
        (s or "")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2018", "'")
        .replace("\u2019", "'")
        .replace("\u00ab", '"')
        .replace("\u00bb", '"')
        .replace("\u300c", '"')
        .replace("\u300d", '"')
    )
    return re.sub(r"\s+", " ", t).strip().lower()


def detect_invented_quotes(
    source_text: str,
    candidate_text: str,
    *,
    glossary: dict[str, str] | list[str] | str | None = None,
) -> list[str]:
    """Detect inline quoted spans ('"..."', '“...”', '«...»', '「...」', >=3 word-eq) absent from source/glossary."""
    cand = candidate_text or ""
    if not cand or not any(ch in cand for ch in ('"', "\u201c", "\u00ab", "\u300c")):
        return []
    gloss_txt = format_glossary_block(glossary) if glossary else ""
    ref_raw = f"{source_text or ''}\n{gloss_txt}" if gloss_txt else (source_text or "")
    ref_norm = _norm_quote_str(ref_raw)

    invented: list[str] = []
    seen: set[str] = set()
    for m in _INLINE_QUOTE_RE.finditer(cand):
        span = (m.group(1) or m.group(2) or m.group(3) or "").strip()
        if effective_word_count(span) < 3:
            continue
        norm_span = _norm_quote_str(span)
        if not norm_span:
            continue
        # Allow trailing sentence punctuation inside quotes when the inner words match verbatim
        stripped_punct = norm_span.rstrip(".,;:!?。！？")
        if norm_span in ref_norm:
            continue
        if effective_word_count(stripped_punct) >= 3 and stripped_punct in ref_norm:
            continue
        if norm_span not in seen:
            seen.add(norm_span)
            invented.append(span)
    return invented


def extract_rate_unit_anchors(text: str) -> list[dict[str, Any]]:
    """Extract number+unit/rate anchors (digits + spelled-out small numbers) across time rates, durations, and data sizes."""
    t = text or ""
    if not t.strip():
        return []
    # Mask URLs so path segments like '/v1/kb' or '/2s' never create false unit anchors
    t_clean = _ANCHOR_URL_RE.sub(" ", t)
    anchors: list[dict[str, Any]] = []
    occupied: list[tuple[int, int]] = []

    def _overlaps(s: int, e: int) -> bool:
        return any(not (e <= os_ or s >= oe_) for os_, oe_ in occupied)

    # 1. Explicit number + rate period
    for m in _RATE_WITH_NUM_RE.finditer(t_clean):
        num_raw = (m.group("num") or "").strip().lower()
        noun_raw = (m.group("noun") or "").strip().lower()
        prep_raw = (m.group("prep_w") or m.group("prep_s") or "").strip().lower()
        unit_raw = (m.group("unit") or "").strip().lower()
        unit = _TIME_UNIT_CANON.get(unit_raw)
        if not unit:
            continue
        # Require a real rate noun when leading token is "a"/"an" (e.g. "a point per minute", "an event a second")
        if num_raw in ("a", "an"):
            if not noun_raw or noun_raw in _RATE_NOUN_STOP:
                continue
        if noun_raw in _RATE_NOUN_STOP:
            continue
        # Avoid ordinal false positive like "a second look" when prep is "a"/"an" and unit is "second"
        if prep_raw in ("a", "an") and unit == "second":
            after = t_clean[m.end() : m.end() + 24]
            after_m = re.match(r"^\s+([a-z][a-z0-9_-]*)", after)
            if after_m and after_m.group(1).lower() not in _ORDINAL_SECOND_AFTER_STOP:
                continue
        val = _parse_rate_num(num_raw)
        anchors.append({
            "value": val,
            "unit": unit,
            "kind": "rate",
            "family": "time",
            "noun": noun_raw or None,
            "raw": m.group(0).strip(),
        })
        occupied.append(m.span())

    # 2. Implicit "<noun> per <period>" (e.g., "points per minute", "requests per hour")
    for m in _RATE_PER_ONLY_RE.finditer(t_clean):
        if _overlaps(*m.span()):
            continue
        noun_raw = (m.group("noun") or "").strip().lower()
        if noun_raw in _RATE_NOUN_STOP:
            noun_raw = ""
        unit = _TIME_UNIT_CANON.get((m.group("unit") or "").strip().lower())
        if not unit:
            continue
        anchors.append({
            "value": None,
            "unit": unit,
            "kind": "rate",
            "family": "time",
            "noun": noun_raw or None,
            "raw": m.group(0).strip(),
        })
        occupied.append(m.span())

    # 3. "every <period>" (implicit 1 per period)
    for m in _RATE_EVERY_RE.finditer(t_clean):
        if _overlaps(*m.span()):
            continue
        unit = _TIME_UNIT_CANON.get((m.group("unit") or "").strip().lower())
        if not unit:
            continue
        anchors.append({
            "value": 1.0,
            "unit": unit,
            "kind": "rate",
            "family": "time",
            "noun": None,
            "raw": m.group(0).strip(),
        })
        occupied.append(m.span())

    # 4. Explicit duration ("60 seconds", "4.2ms", "4.2 ms", "30-day", "five minutes")
    for m in _DURATION_RE.finditer(t_clean):
        if _overlaps(*m.span()):
            continue
        num_raw = (m.group("num_d") or m.group("num_w") or "").strip().lower()
        unit = _TIME_UNIT_CANON.get((m.group("unit") or "").strip().lower())
        if not unit:
            continue
        val = _parse_rate_num(num_raw)
        if val is None:
            continue
        anchors.append({
            "value": val,
            "unit": unit,
            "kind": "time_duration",
            "family": "time",
            "noun": None,
            "raw": m.group(0).strip(),
        })
        occupied.append(m.span())

    # 5. Data size ("16 GB", "512 MB", "4.2 TB")
    for m in _DATA_SIZE_RE.finditer(t_clean):
        if _overlaps(*m.span()):
            continue
        num_raw = (m.group("num_d") or m.group("num_w") or "").strip().lower()
        unit = _DATA_UNIT_CANON.get((m.group("unit") or "").strip().lower())
        if not unit:
            continue
        val = _parse_rate_num(num_raw)
        if val is None:
            continue
        anchors.append({
            "value": val,
            "unit": unit,
            "kind": "data_size",
            "family": "data",
            "noun": None,
            "raw": m.group(0).strip(),
        })
        occupied.append(m.span())

    return anchors


def _rate_anchors_equivalent(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """Return True if two extracted rate/unit anchors represent the same physical quantity or rate."""
    if a["family"] != b["family"]:
        return False
    av, bv = a["value"], b["value"]
    au, bu = a["unit"], b["unit"]
    if au == bu:
        if av is None or bv is None:
            return True
        return abs(av - bv) <= 1e-6 * max(1.0, abs(av), abs(bv))
    if av is None or bv is None:
        return False
    if a["family"] == "time":
        sa = _TIME_TO_SECONDS.get(au)
        sb = _TIME_TO_SECONDS.get(bu)
        if not (sa and sb):
            return False
        if a["kind"] == "rate" and b["kind"] == "rate":
            # Rate equivalence: 60 per minute == 1 per second (av / sa == bv / sb)
            ra = av / sa
            rb = bv / sb
            return abs(ra - rb) <= 0.03 * max(ra, rb, 1e-9)
        if a["kind"] == "time_duration" and b["kind"] == "time_duration":
            # Duration equivalence: 60 seconds == 1 minute, 1000 ms == 1 second
            da = av * sa
            db = bv * sb
            return abs(da - db) <= 0.03 * max(da, db, 1e-9)
        return False
    if a["family"] == "data":
        for tbl in (_DATA_TO_KB_BIN, _DATA_TO_KB_DEC):
            ka = tbl.get(au)
            kb = tbl.get(bu)
            if ka and kb:
                da = av * ka
                db = bv * kb
                if abs(da - db) <= 0.03 * max(da, db, 1e-9):
                    return True
    return False


def detect_rate_unit_mismatch(
    source_text: str,
    candidate_text: str,
    *,
    glossary: dict[str, str] | list[str] | str | None = None,
) -> list[dict[str, Any]]:
    """Detect concrete unit/time-period swaps (e.g. 'one a minute' -> 'one a second', 'points per minute' -> 'points per hour')."""
    gloss_txt = format_glossary_block(glossary) if glossary else ""
    allowed_src = f"{source_text or ''}\n{gloss_txt}" if gloss_txt else (source_text or "")
    src_anchors = extract_rate_unit_anchors(allowed_src)
    if not src_anchors:
        return []
    cand_anchors = extract_rate_unit_anchors(candidate_text or "")
    if not cand_anchors:
        return []

    src_rate_units = {sa["unit"] for sa in src_anchors if sa["kind"] == "rate"}
    cand_rate_units = {ca["unit"] for ca in cand_anchors if ca["kind"] == "rate"}

    mismatches: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str]] = set()
    for ca in cand_anchors:
        if any(_rate_anchors_equivalent(sa, ca) for sa in src_anchors):
            continue
        matched_conflict: dict[str, Any] | None = None
        for sa in src_anchors:
            if sa["family"] != ca["family"] or sa["unit"] == ca["unit"]:
                continue
            # Case A: Same numeric value in same physical family with swapped unit (e.g. 1/min -> 1/sec, 4.2ms -> 4.2s, 16GB -> 16MB)
            if (
                sa["value"] is not None
                and ca["value"] is not None
                and abs(sa["value"] - ca["value"]) <= 1e-6 * max(1.0, abs(sa["value"]))
            ):
                matched_conflict = sa
                break
            # Case B: Both are rate expressions and candidate swapped the rate period to one absent from source
            if sa["kind"] == "rate" and ca["kind"] == "rate" and ca["unit"] not in src_rate_units:
                same_none_val = (sa["value"] is None and ca["value"] is None)
                same_noun = bool(sa.get("noun") and ca.get("noun") and sa["noun"] == ca["noun"])
                src_unit_dropped = sa["unit"] not in cand_rate_units
                if same_none_val or same_noun or src_unit_dropped:
                    matched_conflict = sa
                    break
        if matched_conflict is not None:
            key = (matched_conflict["raw"].lower(), ca["raw"].lower())
            if key not in seen_keys:
                seen_keys.add(key)
                mismatches.append({
                    "source": matched_conflict["raw"],
                    "candidate": ca["raw"],
                    "source_unit": matched_conflict["unit"],
                    "candidate_unit": ca["unit"],
                })
    return mismatches


def _is_url_span(span: str) -> bool:
    s = span.strip()
    if not s or " " in s:
        return False
    if re.match(r"^https?://", s, re.IGNORECASE):
        return True
    return bool(_ANCHOR_BARE_DOMAIN_RE.fullmatch(s))


def _find_missing_protected_spans(
    protected_spans: list[str] | None,
    candidate_text: str,
) -> list[str]:
    """Check each non-empty protected span verbatim (exact match, or case-insensitive fallback ONLY for URLs without www.)."""
    if not protected_spans:
        return []
    cand = candidate_text or ""
    cand_no_www_low = re.sub(r"\bwww\.", "", cand, flags=re.IGNORECASE).lower()
    missing: list[str] = []
    seen: set[str] = set()
    for raw in protected_spans:
        sp = str(raw or "").strip()
        if not sp or sp in seen:
            continue
        seen.add(sp)
        if sp in cand:
            continue
        if _is_url_span(sp):
            sp_no_www_low = re.sub(r"\bwww\.", "", sp, flags=re.IGNORECASE).lower()
            if sp_no_www_low in cand_no_www_low:
                continue
        missing.append(sp)
    return missing


_REFERENCE_NO_ANECDOTE_FMTS: set[str] = {
    "reference", "docs", "documentation", "guide", "technical", "reference_doc",
}

_FP_SINGULAR_RE = re.compile(
    r"(?:(?<!\bType\s)(?<!\bPhase\s)(?<!\bPart\s)(?<!\bSection\s)\bI\b|\b[Ii](?:'m|\u2019m|'ve|\u2019ve|'d|\u2019d|'ll|\u2019ll)\b|\b(?:[Mm]y|[Mm]yself|[Mm]e)\b)"
)
_FP_PLURAL_RE = re.compile(
    r"\b(?:we(?:'re|\u2019re|'ve|\u2019ve|'d|\u2019d|'ll|\u2019ll)?|our|ours|ourselves|us)\b",
    re.IGNORECASE,
)
_SECOND_PERSON_RE = re.compile(
    r"\b(?:you(?:'re|\u2019re|'ve|\u2019ve|'d|\u2019d|'ll|\u2019ll)?|your|yours|yourself|yourselves)\b",
    re.IGNORECASE,
)

_ANECDOTE_CUE_RE = re.compile(
    r"(?:"
    r"\bi\s+(?:plugged\s+in|did\s+some\s+digging|noticed|tried|tested|ran\s+into|found\s+out|remember|recall|used\s+to|ended\s+up|figured\s+out|had\s+to\s+fix)"
    r"|\bso\s+i\s+"
    r"|\bi\s+think\s+it(?:'s|\u2019s|\s+is)\s+(?:fine|good|ok|okay|fair|worth)"
    r"|\bback\s+when\s+i\b"
    r"|\byears?\s+ago\s+i\b"
    r"|\bmonths?\s+ago\s+i\b"
    r"|\blast\s+(?:week|month|year)\s+i\b"
    r"|\bapril\s+fools\b"
    r"|\bmy\s+own\s+(?:api\s+key|setup|account|server|machine|laptop|project|experience)\b"
    r"|\bin\s+my\s+(?:own\s+)?experience\b"
    r"|\bpersonally,?\s+i\b"
    r"|\bmyself\b"
    r")",
    re.IGNORECASE,
)


def _count_first_person_singular(text: str) -> int:
    return len(_FP_SINGULAR_RE.findall(text or ""))


def _count_first_person_plural(text: str) -> int:
    # Exclude uppercase 'US' (United States)
    return sum(1 for m in _FP_PLURAL_RE.finditer(text or "") if m.group(0) != "US")


def _count_second_person(text: str) -> int:
    return len(_SECOND_PERSON_RE.findall(text or ""))


_POSSESSIVE_YOUR_NOUN_RE = re.compile(
    r"\byour\s+[a-z][a-z0-9_-]{1,24}\b",
    re.IGNORECASE,
)
_GENERIC_PUBLIC_SECOND_PERSON_RE = re.compile(
    r"\b(?:"
    r"(?:before|if|when|once|whenever|until)\s+you\s+(?:blame|jump|buy|build|ship|run|scale|switch|trust|spend|assume|try|want|need|ever|start|stop|pick|choose|upgrade|reach|write|feed|train|add|pass|ask|look)\b|"
    r"you\s+(?:don't|do\s+not|won't|can't|shouldn't|rarely|never)\s+(?:need|have\s+to|want|get|see|fix|solve|blame)\b|"
    r"(?:the\s+way|how)\s+you\s+(?:actually\s+)?(?:write|build|ship|run|work|think|order|structure)\b"
    r")",
    re.IGNORECASE,
)
_UNPROMPTED_EMAIL_GREETING_BLEED_RE = re.compile(
    r"(?:^|\n)\s*(?:"
    r"(?:thanks|thank\s+you)(?:\s+(?:so\s+much|a\s+lot|again))?\s+for\s+"
    r"(?:the\s+(?:feedback|note|update|email|message|reply|follow[- ]?up|reach[- ]?out|heads[- ]?up)|"
    r"your\s+(?:feedback|note|update|email|message|reply|patience|time|help|question)|"
    r"(?:reaching\s+out|writing|sharing|getting\s+back|letting\s+me\s+know|sending\s+this))|"
    r"(?:i\s+)?hope\s+(?:you(?:'re|\u2019re|\s+are)\s+doing\s+well|this\s+(?:email|note|message)?\s*finds\s+you\s+well|all\s+is\s+well)"
    r")(?:\s*[.!?,]|(?=\s|$))",
    re.IGNORECASE,
)
_STANDALONE_SALUTATION_LINE_RE = re.compile(
    r"^(?:[-*\u2022]\s+)?((?:hi|hello|hey|dear)\s+(?:(?:dr|mr|ms|mrs|prof)\.?\s+)?[A-Z][a-zA-Z0-9_.'-]*(?:\s+[A-Z][a-zA-Z0-9_.'-]*)?)\s*[,!:]?$",
    re.IGNORECASE,
)
_EMBEDDED_PRESENT_TENSE_PHRASE_RE = re.compile(
    r"\b(?:it\s+turns\s+out|turns\s+out|it\s+ends\s+up|it\s+comes\s+down\s+to|it\s+works\s+out\s+to)\b",
    re.IGNORECASE,
)


def extract_leading_email_salutation(source_text: str) -> tuple[str, str] | None:
    """Return `(salutation_text, recipient_name)` when line 1 of `source_text` is a standalone salutation bullet (e.g. '- Hi Sarah')."""
    lines = [ln.strip() for ln in (source_text or "").splitlines() if ln.strip()]
    if len(lines) < 2:
        return None
    m = _STANDALONE_SALUTATION_LINE_RE.match(lines[0])
    if not m:
        return None
    sal = re.sub(r"\s+", " ", m.group(1)).strip(" ,!:")
    parts = sal.split()
    if len(parts) < 2 or len(parts) > 4:
        return None
    name_part = parts[-1].strip(".,!:")
    if not name_part or len(name_part) < 2:
        return None
    return sal, name_part


def detect_unprompted_email_greeting_bleed(
    text: str,
    *,
    source_text: str = "",
    context: str = "",
) -> tuple[float, list[str]]:
    """Detect unprompted email-greeting/acknowledgment openers (e.g. 'Thanks for the feedback.') absent from source/context."""
    t = (text or "").strip()
    if not t or is_likely_non_english(source_text or t):
        return 0.0, []
    m = _UNPROMPTED_EMAIL_GREETING_BLEED_RE.match(t)
    if not m:
        return 0.0, []
    ref = f"{source_text or ''}\n{context or ''}".strip()
    if ref and re.search(r"\b(?:thanks?|thank\s+you|feedback|reaching\s+out|hope\s+you(?:'re|\u2019re|\s+are)\s+doing\s+well)\b", ref, re.IGNORECASE):
        if _UNPROMPTED_EMAIL_GREETING_BLEED_RE.search(ref) or re.search(r"\b(?:thanks?|thank\s+you)\b", source_text or "", re.IGNORECASE):
            return 0.0, []
    return 26.0, ["unprompted_greeting"]

_PRESENT_PERFECT_CLASH_VERBS = (
    r"(?:bought|moved|built|migrated|shipped|switched|started|launched|created|"
    r"fixed|dropped|cut|sold|left|joined|met|finished|written|wrote|made|spent|"
    r"paid|ran|went|got|had|added|removed|changed|updated|replaced|upgraded|"
    r"jumped|rewrote|rebuilt|tested|hired|fired|signed|opened|closed|thrown|tossed)"
)
_PRESENT_PERFECT_CLASH_RE = re.compile(
    rf"\b(?:I(?:'ve|\u2019ve|\s+have)|we(?:'ve|\u2019ve|\s+have)|they(?:'ve|\u2019ve|\s+have)|"
    rf"he(?:'s|\u2019s|\s+has)|she(?:'s|\u2019s|\s+has)|(?:it|this|that)\s+has|\bhas|\bhave)\s+"
    rf"(?:[a-z]+ly\s+|already\s+|just\s+|previously\s+)?{_PRESENT_PERFECT_CLASH_VERBS}\b",
    re.IGNORECASE,
)
_EXPLICIT_PAST_ANCHOR_RE = re.compile(
    r"\b(?:(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|a\s+few|several)\s+"
    r"(?:years?|months?|weeks?|days?)\s+ago|"
    r"yesterday|"
    r"before\s+that|"
    r"last\s+(?:week|month|year|night|monday|tuesday|wednesday|thursday|friday|saturday|sunday)|"
    r"in\s+(?:19\d\d|20[0-2]\d))\b",
    re.IGNORECASE,
)
_PRESENT_PERFECT_LEAD_RE = re.compile(
    r"\b(?:I(?:'ve|\u2019ve|\s+have)|we(?:'ve|\u2019ve|\s+have)|they(?:'ve|\u2019ve|\s+have)|"
    r"(?:it|this|that|[a-z]+)\s+has)\s+(?:[a-z]+ly\s+|already\s+|just\s+|now\s+)?"
    r"(?:moved|migrated|built|bought|shipped|switched|jumped|dropped|cut|added|changed|"
    r"updated|fixed|created|launched|started|finished|completed|been|gone|become|grown|"
    r"fallen|risen|made|done|seen|found|replaced|upgraded|reduced|increased|kept|stuck|thrown|tossed)\b",
    re.IGNORECASE,
)
_PAST_NARRATIVE_RE = re.compile(
    r"\b(?:I|we|they|he|she|it)\s+(?:moved|migrated|built|bought|shipped|switched|jumped|"
    r"dropped|launched|started|finished|created|wrote|ran|went|spent|paid|was|were)\b"
    r"|\b(?:was|were)\s+[a-z]+ing\b",
    re.IGNORECASE,
)
_FUTURE_MARKER_RE = re.compile(
    r"\b(?:will|won't|won\u2019t|going\s+to|gonna|plans?\s+to|planning\s+to|next\s+(?:week|month|year|quarter)|upcoming|soon)\b"
    r"|\b(?:I|we|you|they|it|he|she)(?:'ll|\u2019ll)\b",
    re.IGNORECASE,
)


def detect_audience_mismatch(
    text: str,
    *,
    source_text: str = "",
    audience: str = "auto",
    fmt: str | None = None,
) -> tuple[float, list[str]]:
    """Detect unprompted direct-recipient 'you'/'your' client-email leakage into public posts.

    Exempts generic impersonal/rhetorical hooks (e.g. 'Before you blame...', 'When you build...')
    on public social/editorial formats while still strictly flagging possessive 'your <noun>'
    client-email leakage. Calibrated strictly below hard faithfulness/hallucination penalties (cap 28.0).
    """
    t = (text or "").strip()
    if not t or is_likely_non_english(source_text or t):
        return 0.0, []
    eff_aud = resolve_effective_audience(audience, fmt)
    if not is_public_audience(eff_aud):
        return 0.0, []
    src_unq = re.sub(r'["\u201c][^"\u201d\n]{1,300}["\u201d]', " ", source_text or "")
    if _count_second_person(src_unq) > 0:
        return 0.0, []
    c_unq = re.sub(r'["\u201c][^"\u201d\n]{1,300}["\u201d]', " ", t)
    poss_hits = len(_POSSESSIVE_YOUR_NOUN_RE.findall(c_unq))
    c_for_plain = c_unq
    fmt_low = (fmt or "").strip().lower()
    if fmt_low in ("x_post", "reddit", "essay", "article", "blog", "post", "prose", "newsletter", ""):
        c_for_plain = _GENERIC_PUBLIC_SECOND_PERSON_RE.sub(" ", c_for_plain)
    sp_total = _count_second_person(c_for_plain)
    if sp_total <= 0 and poss_hits <= 0:
        return 0.0, []
    other_hits = max(0, sp_total - poss_hits)
    cost = min(28.0, 18.0 * poss_hits + 10.0 * other_hits)
    return round(cost, 2), ["audience_mismatch"]


def detect_tense_issues(
    text: str,
    *,
    source_text: str = "",
    tense: str = "auto",
) -> tuple[float, list[str]]:
    """Detect English tense clashes (always-on) and explicit tense lock mismatches.

    - Always-on `tense_clash`: present-perfect verb + explicit past-time anchor in same sentence
      (e.g., "I've bought a cast iron pan 6 years ago") when absent from source_text.
    - Explicit `tense="past"`: penalizes unprompted present-perfect lead-ins when source has none.
    - Explicit `tense="present"`: penalizes unprompted past-narrative verbs when source has none.
    - Explicit `tense="future"`: penalizes missing future markers + unprompted past-narrative verbs.
    Calibrated strictly below hard faithfulness/hallucination penalties (caps <= 26.0).
    """
    t = (text or "").strip()
    if not t or is_likely_non_english(source_text or t):
        return 0.0, []
    src_unq = re.sub(r'["\u201c][^"\u201d\n]{1,300}["\u201d]', " ", source_text or "")
    c_unq = re.sub(r'["\u201c][^"\u201d\n]{1,300}["\u201d]', " ", t)

    cost = 0.0
    viols: list[str] = []

    # 1. Always-on grammar clash: present-perfect + explicit past anchor in same sentence
    src_sents = split_sentences(src_unq) or ([src_unq] if src_unq.strip() else [])
    src_has_clash = any(
        _PRESENT_PERFECT_CLASH_RE.search(s) and _EXPLICIT_PAST_ANCHOR_RE.search(s)
        for s in src_sents
    )
    if not src_has_clash:
        cand_sents = split_sentences(c_unq) or [c_unq]
        clash_hits = sum(
            1 for s in cand_sents
            if _PRESENT_PERFECT_CLASH_RE.search(s) and _EXPLICIT_PAST_ANCHOR_RE.search(s)
        )
        if clash_hits > 0:
            cost += min(26.0, 20.0 * clash_hits)
            viols.append("tense_clash")

    # 2. Explicit tense lock enforcement
    eff_tense = normalize_tense(tense)
    if eff_tense == "past":
        past_mismatches = 0
        if not _PRESENT_PERFECT_LEAD_RE.search(src_unq):
            past_mismatches += len(_PRESENT_PERFECT_LEAD_RE.findall(c_unq))
        if not _EMBEDDED_PRESENT_TENSE_PHRASE_RE.search(src_unq):
            past_mismatches += len(_EMBEDDED_PRESENT_TENSE_PHRASE_RE.findall(c_unq))
        if past_mismatches > 0:
            cost += min(26.0, 14.0 * past_mismatches)
            viols.append("tense_mismatch")
    elif eff_tense == "present":
        if not _PAST_NARRATIVE_RE.search(src_unq):
            past_hits = len(_PAST_NARRATIVE_RE.findall(c_unq))
            if past_hits > 0:
                cost += min(26.0, 12.0 * past_hits)
                viols.append("tense_mismatch")
    elif eff_tense == "future":
        if not _FUTURE_MARKER_RE.search(c_unq) and _PAST_NARRATIVE_RE.search(c_unq) and not _PAST_NARRATIVE_RE.search(src_unq):
            cost += 16.0
            viols.append("tense_mismatch")

    return round(min(32.0, cost), 2), viols


def merge_forbidden_terms(*term_lists: list[str] | None) -> list[str]:
    """Merge avoid / banned_strings / feedback-extracted forbidden terms preserving order without duplicates."""
    merged: list[str] = []
    seen: set[str] = set()
    for lst in term_lists:
        if not lst:
            continue
        for item in lst:
            s = str(item or "").strip()
            if not s:
                continue
            low = s.lower()
            if low not in seen:
                seen.add(low)
                merged.append(s)
    return merged


def _matches_forbidden_term(term_low: str, cand_low: str) -> bool:
    """Case-insensitive word-boundary match for single alphanumeric words; substring/whitespace-flexible match for phrases/symbols."""
    if not term_low:
        return False
    if re.fullmatch(r"[^\W_]+", term_low):
        return bool(re.search(rf"\b{re.escape(term_low)}\b", cand_low))
    if term_low in cand_low:
        return True
    ws_pat = re.sub(r"\s+", r"\\s+", re.escape(term_low))
    return bool(re.search(ws_pat, cand_low))


def audit_faithfulness_1to1(
    source_text: str,
    candidate_text: str,
    *,
    glossary: dict[str, str] | list[str] | str | None = None,
    is_span_reroll: bool = False,
    protected_spans: list[str] | None = None,
    target_words: int | None = None,
) -> dict[str, Any]:
    """Deterministic Cond D+ 1-to-1 Anchor Fact Recall, Zero-Hallucination & Anti-Copy Audit."""
    src_a = extract_anchors(source_text, include_sentence_start_proper=True)
    cand_a = extract_anchors(candidate_text, include_sentence_start_proper=False)
    src_low = (source_text or "").lower()
    glossary_text = format_glossary_block(glossary) if glossary else ""
    glossary_low = glossary_text.lower()
    allowed_low = f"{src_low}\n{glossary_low}" if glossary_low else src_low
    allowed_nocomma = allowed_low.replace(",", "")
    glossary_a = extract_anchors(glossary_text) if glossary_text else {
        "urls": [], "handles": [], "dollars": [], "percents": [], "numbers": [], "entities": [], "phrases": []
    }
    cand_low = (candidate_text or "").lower()

    # 1. Anchor Recall (strictly against source_text — never require glossary terms)
    missing_urls = [u for u in src_a["urls"] if u not in cand_low.replace("www.", "")]
    missing_handles = [h for h in src_a["handles"] if h not in cand_low]
    missing_dollars = [d for d in src_a["dollars"] if not _anchor_dollar_in_text(d, candidate_text)]
    missing_percents = [p for p in src_a["percents"] if not _anchor_percent_in_text(p, candidate_text)]
    missing_numbers = [n for n in src_a["numbers"] if not _anchor_number_in_text(n, candidate_text)]
    missing_entities = [e for e in src_a["entities"] if not _anchor_entity_in_text(e, candidate_text)]
    missing_phrases = [p for p in src_a.get("phrases", []) if not _anchor_phrase_in_text(p, candidate_text)]

    tot_urls = len(src_a["urls"])
    tot_handles = len(src_a["handles"])
    tot_num_money = len(src_a["dollars"]) + len(src_a["percents"]) + len(src_a["numbers"])
    tot_ents = len(src_a["entities"])
    tot_phrases = len(src_a.get("phrases", []))
    tot_anchors = tot_urls + tot_handles + tot_num_money + tot_ents + tot_phrases

    missed_num_money = len(missing_dollars) + len(missing_percents) + len(missing_numbers)
    missed_total = len(missing_urls) + len(missing_handles) + missed_num_money + len(missing_entities) + len(missing_phrases)
    retained_total = max(tot_anchors - missed_total, 0)
    anchor_recall = (retained_total / tot_anchors) if tot_anchors > 0 else 1.0

    # 2. Hallucination Detection (merges glossary keys/values into allowed vocabulary without requiring them)
    src_url_set = set(src_a["urls"]) | set(glossary_a["urls"])
    halluc_urls = [
        u for u in cand_a["urls"]
        if (u not in src_url_set) and (u not in allowed_low.replace("www.", ""))
    ]

    src_handle_set = set(src_a["handles"]) | set(glossary_a["handles"])
    halluc_handles = [h for h in cand_a["handles"] if h not in src_handle_set]

    allowed_norm_num = _normalize_text_for_num_match(allowed_low)
    src_all_digits: set[str] = set()
    for raw_d in re.findall(r"\d+(?:\.\d+)?", allowed_norm_num):
        src_all_digits.update(_canonical_num_variants(raw_d))
    for dol in src_a["dollars"] + glossary_a["dollars"]:
        dd = _extract_num_digits(dol, is_currency=True)
        src_all_digits.update(_canonical_num_variants(dd))
        try:
            v = float(dd)
            if 0 < v < 1.0:
                src_all_digits.add(str(round(v * 100)))
            if v == 0.0:
                src_all_digits.add("0")
        except ValueError:
            pass
        exp = _expand_scaled_number(dol)
        if exp:
            src_all_digits.add(exp)
    for pct in src_a["percents"] + glossary_a["percents"]:
        src_all_digits.update(_canonical_num_variants(_extract_num_digits(pct)))
    for num in src_a["numbers"] + glossary_a["numbers"]:
        src_all_digits.update(_canonical_num_variants(_extract_num_digits(num)))
        fr_tm = re.fullmatch(r"(\d{1,2})h(\d{2})?", str(num).lower())
        if fr_tm:
            src_all_digits.add(str(int(fr_tm.group(1))))
            if fr_tm.group(2):
                src_all_digits.add(fr_tm.group(2))
        exp = _expand_scaled_number(num)
        if exp:
            src_all_digits.add(exp)
    if re.search(r"\b(?:half|in half|moiti\u00e9|h\u00e4lfte|mitad)\b", allowed_low):
        src_all_digits.add("50")
    if re.search(r"\b(?:twice|double|doubled|deux fois)\b", allowed_low):
        src_all_digits.add("2")
    if re.search(r"\b(?:one-third|one third|un tiers)\b", allowed_low):
        src_all_digits.update({"1", "3"})

    halluc_dollars: list[str] = []
    for dol in cand_a["dollars"]:
        dd = _extract_num_digits(dol, is_currency=True)
        if dd and not (_canonical_num_variants(dd) & src_all_digits):
            exp = _expand_scaled_number(dol)
            if not (exp and exp in src_all_digits):
                halluc_dollars.append(dol)

    halluc_percents: list[str] = []
    for pct in cand_a["percents"]:
        dd = _extract_num_digits(pct)
        if dd and not (_canonical_num_variants(dd) & src_all_digits):
            halluc_percents.append(pct)

    halluc_numbers: list[str] = []
    for num in cand_a["numbers"]:
        dd = _extract_num_digits(num)
        if not dd or (_canonical_num_variants(dd) & src_all_digits):
            continue
        exp = _expand_scaled_number(num)
        if exp and (exp in src_all_digits or exp in allowed_norm_num):
            continue
        has_unit = bool(re.search(r"(?:[kKmMbBxX]|ms|Gbps|GB|MB|cm|km|kg|\u00b0C)$", num))
        if (dd in _TRIVIAL_SMALL_NUMS) and not has_unit:
            continue
        halluc_numbers.append(num)
    # Catch unprompted '+' qualifier inflation on exact source numbers (e.g. '310' -> '310+')
    for pm in re.finditer(r"(?<![A-Za-z0-9_])(\d+(?:,\d{3})*)\+", candidate_text or ""):
        raw_plus = pm.group(0)
        bare_d = pm.group(1).replace(",", "")
        if bare_d in src_all_digits and raw_plus.replace(",", "") not in allowed_nocomma:
            if raw_plus not in halluc_numbers:
                halluc_numbers.append(raw_plus)

    allowed_cjk_sp = _split_cjk_latin_boundaries(allowed_low)
    cand_cjk_sp = _split_cjk_latin_boundaries(cand_low)
    halluc_entities: list[str] = []
    for brand in CORPUS_PRIOR_BRANDS:
        if re.search(rf"\b{re.escape(brand)}\b", cand_cjk_sp) and not re.search(rf"\b{re.escape(brand)}\b", allowed_cjk_sp):
            halluc_entities.append(f"brand:{brand}")

    src_words_alnum = set(re.findall(r"[^\W_]+", allowed_cjk_sp))
    src_stems = set(src_words_alnum) | {w[:-1] for w in src_words_alnum if len(w) >= 3 and w.endswith("s")}
    for ent in cand_a["entities"]:
        el = ent.lower()
        if el in _CONTRACTIONS_IGNORE:
            continue
        if el in _ABBREV_MAP and _ABBREV_MAP[el] in allowed_cjk_sp:
            continue
        el_clean = re.sub(r"'s$", "", el)
        if el in allowed_cjk_sp or el_clean in allowed_cjk_sp:
            continue
        if len(el_clean) >= 3 and el_clean.endswith("s") and el_clean[:-1] in src_stems:
            continue
        parts = re.findall(r"[^\W_]+", el_clean)
        if parts and all((p in src_stems or (len(p) >= 3 and p.endswith("s") and p[:-1] in src_stems)) for p in parts):
            continue
        if any((p in src_stems or (len(p) >= 3 and p.endswith("s") and p[:-1] in src_stems)) and len(p) >= 4 for p in parts):
            continue
        if f"brand:{el}" not in halluc_entities:
            halluc_entities.append(ent)

    topic_ref = f"{source_text}\n{glossary_text}" if glossary_text else source_text
    top_ok, top_viols = topic_prior_check(topic_ref, candidate_text)
    halluc_topic: list[str] = []
    if not top_ok:
        for tv in top_viols:
            if "llm" in tv and ("language model" in allowed_low or "model" in allowed_low):
                continue
            halluc_topic.append(tv)

    missing_anchors = (
        missing_urls
        + missing_handles
        + missing_dollars
        + missing_percents
        + missing_numbers
        + missing_entities
        + missing_phrases
    )
    hallucinated_tokens = (
        halluc_urls
        + halluc_handles
        + halluc_dollars
        + halluc_percents
        + halluc_numbers
        + halluc_entities
        + halluc_topic
    )
    n_halluc = len(hallucinated_tokens)

    src_words = max(effective_word_count(source_text), 1)
    cand_words = effective_word_count(candidate_text)
    len_ratio = round(cand_words / src_words, 3)
    copy_4gram = non_anchor_4gram_copy_ratio(source_text, candidate_text)

    invented_quotes = detect_invented_quotes(source_text, candidate_text, glossary=glossary)
    invented_timeframes = detect_invented_timeframes(source_text, candidate_text, glossary=glossary)
    rate_unit_mismatches = detect_rate_unit_mismatch(source_text, candidate_text, glossary=glossary)
    missing_protected_spans = _find_missing_protected_spans(protected_spans, candidate_text)
    has_bulleted_source = bool(
        source_text
        and sum(1 for ln in source_text.splitlines() if re.match(r"^\s*(?:[-*\u2022]|\d+[.)])\s+", ln)) >= 2
    )
    dropped_bullets = (
        detect_dropped_bullets(source_text, candidate_text)
        if ((not is_span_reroll) or has_bulleted_source)
        else []
    )
    language_mismatch = bool(
        (is_cjk_heavy(source_text) and not is_cjk_heavy(candidate_text))
        or (
            is_likely_non_english(source_text)
            and effective_word_count(candidate_text) >= 5
            and not is_likely_non_english(candidate_text)
        )
    )

    issues: list[str] = []
    if n_halluc > 0:
        issues.append("hallucinated_tokens")
    if language_mismatch:
        issues.append("language_mismatch")
    if detect_availability_polarity_flip(source_text, candidate_text):
        issues.append("polarity_flip")
    if invented_quotes:
        issues.append("invented_quote")
    if invented_timeframes:
        issues.append("invented_timeframe")
    if rate_unit_mismatches:
        issues.append("rate_unit_mismatch")
    if missing_protected_spans:
        issues.append("missing_protected_span")
    if dropped_bullets:
        issues.append("dropped_bullet")
    eff_len_denom = max(src_words, int(target_words)) if (target_words and int(target_words) > 0 and not is_span_reroll) else src_words
    eff_len_ratio = cand_words / max(eff_len_denom, 1)
    if (src_words >= 30 and eff_len_ratio > 1.85) or (is_span_reroll and len_ratio > 1.85):
        issues.append("length_explosion")
    if anchor_recall < 0.75:
        issues.append("low_anchor_recall")

    zero_halluc = (
        (n_halluc == 0)
        and ("length_explosion" not in issues)
        and ("polarity_flip" not in issues)
        and ("invented_quote" not in issues)
        and ("rate_unit_mismatch" not in issues)
    )

    return {
        "anchor_recall": round(anchor_recall, 4),
        "zero_hallucination": zero_halluc,
        "issues": issues,
        "copy_4gram": copy_4gram,
        "missing_anchors": missing_anchors,
        "dropped_bullets": dropped_bullets,
        "missing_protected_spans": missing_protected_spans,
        "invented_quotes": invented_quotes,
        "invented_timeframes": invented_timeframes,
        "rate_unit_mismatches": rate_unit_mismatches,
        "hallucinated_tokens": hallucinated_tokens,
        "len_ratio": len_ratio,
        "total_anchors": tot_anchors,
        "retained_anchors": retained_total,
        "url_total": tot_urls,
        "url_retained": tot_urls - len(missing_urls),
        "handle_total": tot_handles,
        "handle_retained": tot_handles - len(missing_handles),
        "num_money_total": tot_num_money,
        "num_money_retained": tot_num_money - missed_num_money,
        "entity_total": tot_ents,
        "entity_retained": tot_ents - len(missing_entities),
        "phrase_total": tot_phrases,
        "phrase_retained": tot_phrases - len(missing_phrases),
        "missing_urls": missing_urls,
        "missing_handles": missing_handles,
        "missing_dollars": missing_dollars,
        "missing_percents": missing_percents,
        "missing_numbers": missing_numbers,
        "missing_entities": missing_entities,
        "missing_phrases": missing_phrases,
        "halluc_urls": halluc_urls,
        "halluc_handles": halluc_handles,
        "halluc_dollars": halluc_dollars,
        "halluc_percents": halluc_percents,
        "halluc_numbers": halluc_numbers,
        "halluc_entities": halluc_entities,
        "halluc_topic": halluc_topic,
        "n_hallucinations": n_halluc,
        "cand_words": cand_words,
        "src_words": src_words,
    }


def _faithfulness_summary(fa: dict[str, Any]) -> dict[str, Any]:
    """Extract the compact API-facing faithfulness dict from a full audit."""
    out: dict[str, Any] = {
        "anchor_recall": fa["anchor_recall"],
        "zero_hallucination": fa["zero_hallucination"],
        "issues": list(fa.get("issues") or []),
        "copy_4gram": fa["copy_4gram"],
        "missing_anchors": fa["missing_anchors"],
        "missing_urls": list(fa.get("missing_urls") or []),
        "missing_protected_spans": list(fa.get("missing_protected_spans") or []),
        "invented_quotes": list(fa.get("invented_quotes") or []),
        "rate_unit_mismatches": list(fa.get("rate_unit_mismatches") or []),
        "hallucinated_tokens": fa["hallucinated_tokens"],
        "len_ratio": fa["len_ratio"],
        "total_anchors": fa["total_anchors"],
        "retained_anchors": fa["retained_anchors"],
        "n_hallucinations": fa["n_hallucinations"],
        "cand_words": fa["cand_words"],
        "src_words": fa["src_words"],
        "dropped_bullets": list(fa.get("dropped_bullets") or []),
    }
    if fa.get("unsupported_sentences"):
        out["unsupported_sentences"] = list(fa["unsupported_sentences"])
    if fa.get("drift_sentences"):
        out["drift_sentences"] = list(fa["drift_sentences"])
    if "sentence_audit" in fa and fa["sentence_audit"] is not None:
        out["sentence_audit"] = list(fa["sentence_audit"])
    if "strict_passed" in fa:
        out["strict_passed"] = bool(fa["strict_passed"])
    return out


_DANGLING_END_WORDS: set[str] = {
    "i", "we", "you", "he", "she", "they", "my", "our", "your", "his", "her", "their", "its",
    "a", "an", "the", "and", "or", "but", "nor", "so", "yet", "because", "although", "though",
    "if", "when", "while", "where", "that", "which", "who", "whom", "whose", "whether",
    "to", "of", "in", "on", "at", "by", "for", "with", "from", "into", "onto", "about",
    "like", "as", "than", "between", "through", "during", "without", "against", "among",
    "is", "are", "was", "were", "be", "been", "being", "has", "have", "had", "will", "would",
    "can", "could", "should", "shall", "may", "might", "must", "do", "does", "did",
}


_POSITIVE_READY_RE = re.compile(
    r"\b(?:(?:is|are)\s+(?:ready|live|available|completed|shipped)|already\s+(?:ready|live|completed|shipped))\b",
    re.IGNORECASE,
)
_NEGATIVE_NOT_READY_RE = re.compile(
    r"\b(?:not\s+yet\s+(?:available|ready)|almost\s+ready|coming\s+soon|still\s+being\s+finalized|not\s+ready(?:\s+yet)?|can(?:'t|\u2019t|not)\s+share\s+(?:it|that)\s+yet)\b",
    re.IGNORECASE,
)


def detect_availability_polarity_flip(source_text: str, candidate_text: str) -> bool:
    """Catch corpus-prior polarity inversions like 'SOC 2 report is ready' -> 'almost ready / coming soon / not yet available'."""
    src = source_text or ""
    cand = candidate_text or ""
    if not _POSITIVE_READY_RE.search(src):
        return False
    if _NEGATIVE_NOT_READY_RE.search(src):
        return False
    return bool(_NEGATIVE_NOT_READY_RE.search(cand))


def has_clipped_ending(text: str, *, is_short_copy: bool = False) -> bool:
    """Detect mid-sentence / mid-word truncation even on short drafts or mid-draft body paragraphs."""
    t = (text or "").strip()
    if not t:
        return True
    _CLOSING_END_PUNCT = '.!?"\')]。！？…」』»›'
    # Catch dangling solitary orphan trailing line like "\n\nI" or "\n\nWe"
    lines = [ln.strip() for ln in t.splitlines() if ln.strip()]
    if len(lines) >= 2:
        last_line = lines[-1]
        if last_line[-1] not in _CLOSING_END_PUNCT and effective_word_count(last_line) <= 2:
            last_lword = re.sub(r"[^a-zA-Z]", "", last_line.split()[-1]).lower()
            if (not is_cjk_heavy(last_line)) and (len(last_lword) <= 2 or last_lword in _DANGLING_END_WORDS):
                return True
    # Catch mid-draft clipped body paragraphs (e.g. "Your first voice is free if you would like\n\nLet me know!")
    paras = [p.strip() for p in re.split(r"\n\s*\n+", t) if p.strip()]
    if len(paras) >= 2:
        for p in paras[:-1]:
            pw = p.split()
            p_eff_wc = effective_word_count(p)
            if p_eff_wc < 6:
                continue
            if _HEADING_LINE_RE.match(p) or _EMAIL_GREETING_RE.match(p) or _EMAIL_SIGNOFF_RE.match(p):
                continue
            if p[-1] not in (_CLOSING_END_PUNCT + ":："):
                last_pw = re.sub(r"[^a-zA-Z']", "", pw[-1]).lower() if pw else ""
                if ((not is_cjk_heavy(p)) and last_pw in _DANGLING_END_WORDS) or p_eff_wc >= 8:
                    return True
    # Always catch endings on dangling function words / prepositions / lone pronouns (e.g. 'to write like', '\n\nI')
    words = t.split()
    eff_wc = effective_word_count(t)
    if not words or eff_wc == 0:
        return True
    # A complete trailing URL (e.g. '...docs: https://example.com/path') is a clean ending without a trailing period
    if re.search(r"https?://\S+$", t) and t[-1] not in ",;:-":
        return False
    non_en = is_likely_non_english(t)
    if t[-1] not in _CLOSING_END_PUNCT:
        last_tok = re.sub(r"[^a-zA-Z']", "", words[-1]).lower()
        if (not non_en) and last_tok in _DANGLING_END_WORDS:
            return True
        # Also catch trailing incomplete comma/colon/semicolon/dash/CJK comma
        if t[-1] in ",;:-、，；：":
            return True
    if is_short_copy:
        return False
    if eff_wc < 8:
        return False
    return t[-1] not in _CLOSING_END_PUNCT


_ABBREV_DOT_RE = re.compile(
    r"\b(?:U\.S\.A|U\.S|U\.K|U\.N|E\.U|e\.g|i\.e|Dr|Mr|Mrs|Ms|Prof|Sr|Jr|vs|etc|Inc|Ltd|Corp|Co|St|Fig|No|al|approx)\.",
    re.IGNORECASE,
)
_SENT_ABBREV_SENTINEL = "\u0000"


def split_sentences(text: str) -> list[str]:
    """Split prose into sentences without breaking on abbreviations ('U.S.', 'e.g.', 'Dr.') or numbered-list markers ('1. ', '2. ')."""
    raw = (text or "").strip()
    if not raw:
        return []
    # Protect internal periods of dotted abbreviations (U.S., e.g., i.e., Dr., etc.)
    protected = _ABBREV_DOT_RE.sub(lambda m: m.group(0).replace(".", _SENT_ABBREV_SENTINEL), raw)
    # Protect numbered-list prefixes at start-of-string or start-of-line ('1. Foo', '2. Bar') so '1.' never splits standalone
    protected = re.sub(
        r"(^|\n)([ \t]*\d{1,3})\.([ \t]+)",
        lambda m: f"{m.group(1)}{m.group(2)}{_SENT_ABBREV_SENTINEL}{m.group(3)}",
        protected,
    )
    parts = [
        p.replace(_SENT_ABBREV_SENTINEL, ".").strip()
        for p in re.split(
            r"(?<=[.!?])\s+|(?<=[。！？])\s*|\n\s*\n+|\n(?=[ \t]*(?:\d{1,3}\u0000|[-*\u2022])[ \t]+)",
            protected,
        )
    ]
    return [p for p in parts if p]


def trim_to_complete_sentences(
    text: str,
    *,
    source_text: str,
    max_chars: int | None = None,
    max_words: int | None = None,
    glossary: dict[str, str] | list[str] | str | None = None,
    protected_spans: list[str] | None = None,
    hard_max_words: bool = False,
) -> str | None:
    """Trim over-long prose to complete sentences that fit budget while preserving anchors & protected spans."""
    t = (text or "").strip()
    if not t:
        return None
    orig_fa = audit_faithfulness_1to1(source_text, t, glossary=glossary, protected_spans=protected_spans)
    orig_recall = orig_fa["anchor_recall"]
    orig_missing_prot = len(orig_fa.get("missing_protected_spans") or [])
    orig_dropped_bullets = len(orig_fa.get("dropped_bullets") or [])

    chunks = split_sentences(t)
    if len(chunks) <= 1:
        return None

    src_wc_trim = effective_word_count(source_text)
    min_trim_words = 0 if (max_chars is not None or hard_max_words) else max(4, int(src_wc_trim * 0.55))

    def _fits_budget(cand: str) -> bool:
        if not cand:
            return False
        if max_chars is not None and len(cand) > max_chars:
            return False
        if max_words is not None and effective_word_count(cand) > max_words:
            return False
        if min_trim_words and effective_word_count(cand) < min_trim_words:
            return False
        if has_clipped_ending(cand, is_short_copy=False):
            return False
        return True

    joiner = "" if is_cjk_heavy(t) else " "
    best_trimmed: str | None = None
    for k in range(len(chunks) - 1, 0, -1):
        cand = joiner.join(chunks[:k]).strip()
        if not _fits_budget(cand):
            continue
        cand_fa = audit_faithfulness_1to1(source_text, cand, glossary=glossary, protected_spans=protected_spans)
        if len(cand_fa.get("missing_protected_spans") or []) > orig_missing_prot:
            continue
        if (not hard_max_words) and len(cand_fa.get("dropped_bullets") or []) > orig_dropped_bullets:
            continue
        if cand_fa["anchor_recall"] >= max(orig_recall - 1e-6, 0.999 if orig_recall >= 0.999 else orig_recall - 1e-6):
            best_trimmed = cand
            break

    # Fallback when a protected span (e.g. a trailing URL) lives in a later sentence:
    # drop non-protected middle sentences first so we fit max_words WITHOUT losing protected spans!
    if best_trimmed is None and protected_spans and len(chunks) >= 3:
        prot_clean = [str(sp or "").strip() for sp in protected_spans if str(sp or "").strip()]
        def _has_prot(s: str) -> bool:
            s_low = re.sub(r"\bwww\.", "", s, flags=re.IGNORECASE).lower()
            for sp in prot_clean:
                if sp in s:
                    return True
                if _is_url_span(sp) and re.sub(r"\bwww\.", "", sp, flags=re.IGNORECASE).lower() in s_low:
                    return True
            return False

        kept = list(chunks)
        # Drop non-protected sentences from the back (preserving index 0 and all protected sentences)
        while len(kept) > 1:
            cand_now = " ".join(kept).strip()
            if _fits_budget(cand_now):
                cand_fa = audit_faithfulness_1to1(source_text, cand_now, glossary=glossary, protected_spans=protected_spans)
                if len(cand_fa.get("missing_protected_spans") or []) <= orig_missing_prot:
                    best_trimmed = cand_now
                break
            drop_idx = next((i for i in range(len(kept) - 1, 0, -1) if not _has_prot(kept[i])), None)
            if drop_idx is None:
                break
            kept.pop(drop_idx)

    return best_trimmed


_LEXICAL_GROUND_STOPWORDS = frozenset({
    "the", "and", "for", "with", "your", "our", "their", "this", "that", "from",
    "are", "was", "were", "have", "has", "had", "can", "will", "about", "into",
    "more", "see", "also", "just", "very", "some", "such", "when", "where",
    "which", "while", "these", "those", "they", "them", "you", "its", "but",
    "all", "any", "how", "who", "what", "been", "being", "would", "could",
    "should", "than", "then", "only", "even", "still", "here", "there", "each",
    "other", "over", "under", "through", "between", "using", "used", "use",
    "may", "might", "must", "shall", "own", "same", "both", "much", "many",
})
_LEXICAL_NEGATIONS = frozenset({
    "not", "never", "no", "none", "without", "doesn't", "don't", "didn't",
    "isn't", "aren't", "wasn't", "weren't", "won't", "can't", "cannot",
    "hardly", "rarely", "neither", "nor",
})


_HEDGE_OR_CORREL_RE = re.compile(
    r"\b(?:may|might|could|suggests?|suggested|suggesting|correlates?|correlated|correlation|"
    r"associated\s+with|linked\s+to|tends?\s+to|partially|likely|unlikely|appears?\s+to|"
    r"tentative(?:ly)?|modest(?:ly)?|weak(?:ly)?|some\s+evidence|preliminary|plausib(?:le|ly))\b",
    re.IGNORECASE,
)
_STRONG_CAUSAL_OR_ABS_RE = re.compile(
    r"\b(?:proves?|proved|proven|causes?|caused|causing|drives?|drove|driven|"
    r"determines?|determined|guarantees?|guaranteed|always|never|eliminates?|eliminated|"
    r"undeniably|conclusively|definitively|solely|inevitably)\b",
    re.IGNORECASE,
)


def detect_modality_escalation(source_text: str, sentence: str) -> bool:
    """Detect academic/technical meaning drift where hedged/correlational source language is upgraded
    into strong causal or absolute claims absent from source_text (e.g. 'correlates with' -> 'drives').
    """
    src = (source_text or "").strip()
    sent = (sentence or "").strip()
    if not src or not sent or is_likely_non_english(src):
        return False
    if not _HEDGE_OR_CORREL_RE.search(src):
        return False
    src_strong = {m.group(0).lower() for m in _STRONG_CAUSAL_OR_ABS_RE.finditer(src)}
    sent_strong = {m.group(0).lower() for m in _STRONG_CAUSAL_OR_ABS_RE.finditer(sent)}
    # Strip quoted spans in output so verbatim quotes aren't flagged
    sent_unquoted = re.sub(r'["\u201c][^"\u201d\n]{1,300}["\u201d]', " ", sent)
    sent_strong_unq = {m.group(0).lower() for m in _STRONG_CAUSAL_OR_ABS_RE.finditer(sent_unquoted)}
    new_strong = sent_strong_unq - src_strong
    return bool(new_strong)


def sentence_lexically_grounded(sentence: str, source_text: str) -> bool:
    """Return True when a sentence is directly grounded in source_text lexically.

    Guards against DeBERTa NLI false-positive 'neutral' outputs on technical
    identifiers (e.g. HTTP headers like X-RateLimit-Remaining) or tiny pronoun
    shifts ('current quota' -> 'your current quota'). Never exempts sentences
    with newly introduced negations, modality/causality escalations, or numbers absent from source_text.
    """
    sent = (sentence or "").strip()
    src = (source_text or "").strip()
    if not sent or not src:
        return False

    sent_low = sent.lower().replace("\u2019", "'")
    src_low = src.lower().replace("\u2019", "'")

    # Never exempt if the sentence introduces a negation word not in source_text.
    sent_words_all = re.findall(r"[^\W_]+(?:[-'_/][^\W_]+)*", sent_low)
    src_words_set = set(re.findall(r"[^\W_]+(?:[-'_/][^\W_]+)*", src_low))
    if any(w in _LEXICAL_NEGATIONS and w not in src_words_set for w in sent_words_all):
        return False

    # Never exempt if the sentence flips availability polarity (e.g. 'is ready' -> 'almost ready').
    if detect_availability_polarity_flip(src, sent):
        return False

    # Never exempt if the sentence escalates hedged/correlational source language into hard causal/absolute claims.
    if detect_modality_escalation(src, sent):
        return False

    # Never exempt if the sentence introduces any numeric token absent from source_text.
    sent_nums = re.findall(r"\d+(?:[.,]\d+)*", sent_low)
    if sent_nums and any(n not in src_low for n in sent_nums):
        return False

    content_tokens = [
        w for w in sent_words_all
        if len(w) >= 3 and w not in _LEXICAL_GROUND_STOPWORDS and w not in _LEXICAL_NEGATIONS
    ]
    if len(content_tokens) < 3:
        return False

    # Distinctive technical identifier (hyphenated header, snake_case, URL/path) shared with source_text
    has_shared_tech_id = any(
        (("-" in tok or "_" in tok or "/" in tok) and len(tok) >= 6 and tok in src_low)
        for tok in content_tokens
    )

    # Check direct token match or substring match (handles singular/plural & hyphen splits).
    matched = 0
    for tok in content_tokens:
        if tok in src_words_set or tok in src_low:
            matched += 1
        elif len(tok) >= 5 and tok[:-1] in src_low:
            matched += 1
    threshold = 0.55 if has_shared_tech_id else 0.72
    return (matched / len(content_tokens)) >= threshold


def _normalize_unsupported_sentences(
    raw_unsup: list[Any] | None,
    candidate_text: str,
) -> list[dict[str, Any]]:
    """Normalize NLI unsupported_sentences (accepting both indexed dicts and legacy strings) into indexed dicts."""
    if not raw_unsup:
        return []
    cand_sents = split_sentences(candidate_text)
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in raw_unsup:
        if isinstance(item, dict):
            utxt = str(item.get("text") or "").strip()
            if not utxt or utxt in seen:
                continue
            seen.add(utxt)
            if "index" in item and item["index"] is not None:
                s_idx = int(item["index"])
            else:
                s_idx = next((i for i, cs in enumerate(cand_sents) if cs == utxt), len(out))
            entry: dict[str, Any] = {"index": s_idx, "text": utxt}
            if item.get("entailment") is not None:
                entry["entailment"] = round(float(item["entailment"]), 4)
            if item.get("contradiction") is not None:
                entry["contradiction"] = round(float(item["contradiction"]), 4)
            out.append(entry)
        else:
            utxt = str(item or "").strip()
            if not utxt or utxt in seen:
                continue
            seen.add(utxt)
            s_idx = next((i for i, cs in enumerate(cand_sents) if cs == utxt), len(out))
            out.append({"index": s_idx, "text": utxt})
    return out


def _remove_sentence_from_text(text: str, sentence: str) -> str:
    """Remove a standalone sentence from text while preserving paragraph breaks cleanly."""
    paras = [p.strip() for p in re.split(r"\n\s*\n+", text.strip()) if p.strip()]
    new_paras: list[str] = []
    removed = False
    for p in paras:
        sents = split_sentences(p)
        kept: list[str] = []
        for s in sents:
            if (not removed) and s == sentence:
                removed = True
                continue
            kept.append(s)
        if kept:
            new_paras.append(" ".join(kept))
    return "\n\n".join(new_paras).strip()


def apply_strict_postprocess(
    *,
    text: str,
    faithfulness: dict[str, Any],
    guards: dict[str, Any],
    source_text: str,
    glossary: dict[str, str] | list[str] | str | None = None,
    protected_spans: list[str] | None = None,
    max_words: int | None = None,
    is_span_reroll: bool = False,
) -> tuple[str, dict[str, Any], dict[str, Any]]:
    """Apply strict-mode auto-pruning of standalone unsupported sentences & compute faithfulness['strict_passed']."""
    cur_text = (text or "").strip()
    cur_fa = dict(faithfulness or {})
    cur_guards = dict(guards or {})
    cur_issues = list(cur_fa.get("issues") or [])
    cur_viols = list(cur_guards.get("violations") or [])
    cur_unsup = _normalize_unsupported_sentences(cur_fa.get("unsupported_sentences"), cur_text)

    pruned_sentences: list[str] = []
    if cur_unsup and cur_text:
        base_audit = audit_faithfulness_1to1(
            source_text,
            cur_text,
            glossary=glossary,
            is_span_reroll=is_span_reroll,
            protected_spans=protected_spans,
        )
        base_recall = base_audit["anchor_recall"]
        base_missing_urls = len(base_audit.get("missing_urls") or [])
        base_missing_prot = len(base_audit.get("missing_protected_spans") or [])

        remaining_unsup: list[dict[str, Any]] = []
        for u in cur_unsup:
            u_txt = u["text"]
            candidate_pruned = _remove_sentence_from_text(cur_text, u_txt)
            # Must leave >= 1 sentence and actually change text
            if not candidate_pruned or candidate_pruned == cur_text:
                remaining_unsup.append(u)
                continue
            rem_sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n\s*\n+", candidate_pruned) if s.strip()]
            if len(rem_sents) < 1:
                remaining_unsup.append(u)
                continue
            re_audit = audit_faithfulness_1to1(
                source_text,
                candidate_pruned,
                glossary=glossary,
                is_span_reroll=is_span_reroll,
                protected_spans=protected_spans,
            )
            if (
                re_audit["anchor_recall"] >= base_recall - 1e-6
                and len(re_audit.get("missing_urls") or []) <= base_missing_urls
                and len(re_audit.get("missing_protected_spans") or []) <= base_missing_prot
            ):
                cur_text = candidate_pruned
                pruned_sentences.append(u_txt)
            else:
                remaining_unsup.append(u)

        if pruned_sentences:
            re_final = audit_faithfulness_1to1(
                source_text,
                cur_text,
                glossary=glossary,
                is_span_reroll=is_span_reroll,
                protected_spans=protected_spans,
            )
            had_nli_con = "nli_contradiction" in cur_issues
            cur_fa = _faithfulness_summary(re_final)
            cur_issues = list(cur_fa.get("issues") or [])
            if had_nli_con:
                cur_fa["zero_hallucination"] = False
                if "nli_contradiction" not in cur_issues:
                    cur_issues.append("nli_contradiction")
            if remaining_unsup:
                cur_fa["unsupported_sentences"] = remaining_unsup
                if "unsupported_claim" not in cur_issues:
                    cur_issues.append("unsupported_claim")
            else:
                cur_fa.pop("unsupported_sentences", None)
                cur_issues = [iss for iss in cur_issues if iss != "unsupported_claim"]
            cur_fa["issues"] = cur_issues
            cur_guards["strict_pruned_sentences"] = pruned_sentences
            if max_words and int(max_words) > 0 and len(cur_text.split()) <= int(max_words):
                cur_viols = [v for v in cur_viols if v != "over_max_words"]
                cur_guards["violations"] = cur_viols

    eff_mw = int(max_words) if (max_words and int(max_words) > 0) else None
    over_max_words = ("over_max_words" in cur_viols) or bool(eff_mw is not None and effective_word_count(cur_text) > eff_mw)
    if over_max_words and "over_max_words" not in cur_viols:
        cur_viols.append("over_max_words")
        cur_guards["violations"] = cur_viols

    final_issues = list(cur_fa.get("issues") or [])
    if over_max_words and "over_max_words" not in final_issues:
        final_issues.append("over_max_words")
        cur_fa["issues"] = final_issues
    cur_fa["strict_passed"] = bool(
        not (cur_fa.get("missing_urls") or [])
        and not (cur_fa.get("missing_protected_spans") or [])
        and (is_span_reroll or ("low_anchor_recall" not in final_issues))
        and ("hallucinated_tokens" not in final_issues)
        and not (cur_fa.get("hallucinated_tokens") or [])
        and ("language_mismatch" not in final_issues)
        and ("language_mismatch" not in cur_viols)
        and ("nli_contradiction" not in final_issues)
        and ("invented_quote" not in final_issues)
        and ("rate_unit_mismatch" not in final_issues)
        and ("dropped_bullet" not in final_issues)
        and ("person_mismatch" not in cur_viols)
        and ("person_mismatch" not in final_issues)
        and ("audience_mismatch" not in cur_viols)
        and ("audience_mismatch" not in final_issues)
        and ("tense_mismatch" not in cur_viols)
        and ("tense_mismatch" not in final_issues)
        and ("tense_clash" not in cur_viols)
        and ("tense_clash" not in final_issues)
        and not any(str(v).startswith("slop_word:") for v in cur_viols)
        and not (cur_fa.get("unsupported_sentences") or [])
        and ("length_explosion" not in final_issues)
        and (not over_max_words)
    )
    return cur_text, cur_fa, cur_guards


def enforce_max_words_budget(
    *,
    text: str,
    faithfulness: dict[str, Any] | None,
    guards: dict[str, Any] | None,
    source_text: str,
    max_words: int | None,
    glossary: dict[str, str] | list[str] | str | None = None,
    protected_spans: list[str] | None = None,
    is_span_reroll: bool = False,
) -> tuple[str, dict[str, Any] | None, dict[str, Any]]:
    """Unconditionally enforce an explicit max_words budget (whether strict=True or strict=False).

    Prefers complete-sentence trimming preserving maximum anchors & protected spans, falling back to
    clean clause/word trimming (never mid-word clipping) when a single sentence exceeds max_words.
    """
    cur_text = (text or "").strip()
    cur_fa = dict(faithfulness) if faithfulness is not None else None
    cur_guards = dict(guards or {})
    eff_mw = int(max_words) if (max_words is not None and int(max_words) > 0) else None
    if eff_mw is None or not cur_text or effective_word_count(cur_text) <= eff_mw:
        return cur_text, cur_fa, cur_guards

    def _preserve_fa_meta(old_fa: dict[str, Any] | None, new_txt: str) -> dict[str, Any] | None:
        if old_fa is None:
            return None
        re_raw = audit_faithfulness_1to1(
            source_text,
            new_txt,
            glossary=glossary,
            is_span_reroll=is_span_reroll,
            protected_spans=protected_spans,
        )
        new_fa = _faithfulness_summary(re_raw)
        if "nli_contradiction" in (old_fa.get("issues") or []):
            new_fa["zero_hallucination"] = False
            if "nli_contradiction" not in new_fa["issues"]:
                new_fa["issues"].append("nli_contradiction")
        old_unsup = _normalize_unsupported_sentences(old_fa.get("unsupported_sentences"), cur_text)
        if old_unsup:
            kept_unsup = [u for u in old_unsup if u.get("text") and u["text"] in new_txt]
            if kept_unsup:
                new_fa["unsupported_sentences"] = kept_unsup
                if "unsupported_claim" not in new_fa["issues"]:
                    new_fa["issues"].append("unsupported_claim")
        return new_fa

    trimmed: str | None = None

    # 1. Try pruning standalone unsupported sentences first if they exist
    if cur_fa and cur_fa.get("unsupported_sentences"):
        trial = cur_text
        for u in _normalize_unsupported_sentences(cur_fa.get("unsupported_sentences"), cur_text):
            next_t = _remove_sentence_from_text(trial, u["text"])
            if next_t and next_t != trial:
                trial = next_t
            if effective_word_count(trial) <= eff_mw:
                trimmed = trial
                break

    # 2. Try lossless complete-sentence trimming
    if trimmed is None:
        trimmed = trim_to_complete_sentences(
            cur_text,
            source_text=source_text,
            max_words=eff_mw,
            glossary=glossary,
            protected_spans=protected_spans,
            hard_max_words=True,
        )

    # 3. Search complete-sentence subsets fitting <= eff_mw maximizing anchor retention & protected spans
    if trimmed is None:
        chunks = split_sentences(cur_text)
        joiner = "" if is_cjk_heavy(cur_text) else " "
        if len(chunks) >= 2:
            candidates_sub: list[str] = []
            # All valid prefixes
            for k in range(len(chunks) - 1, 0, -1):
                c_pre = joiner.join(chunks[:k]).strip()
                if c_pre and effective_word_count(c_pre) <= eff_mw:
                    candidates_sub.append(c_pre)
            # Single-sentence drops (e.g. drop a middle/trailing sentence to preserve anchors in sentence 0 & last)
            if len(chunks) <= 10:
                for drop_i in range(len(chunks) - 1, -1, -1):
                    rem = [ch for j, ch in enumerate(chunks) if j != drop_i]
                    if rem:
                        c_drop = joiner.join(rem).strip()
                        if c_drop and effective_word_count(c_drop) <= eff_mw:
                            candidates_sub.append(c_drop)
                # Two-sentence drops for 4..8 sentence drafts
                if not candidates_sub and len(chunks) >= 4:
                    for i in range(len(chunks) - 1, 0, -1):
                        for j in range(i - 1, -1, -1):
                            rem = [ch for k, ch in enumerate(chunks) if k not in (i, j)]
                            if rem:
                                c_drop2 = joiner.join(rem).strip()
                                if c_drop2 and effective_word_count(c_drop2) <= eff_mw:
                                    candidates_sub.append(c_drop2)
            # Individual sentences that fit
            for ch in chunks:
                if effective_word_count(ch) <= eff_mw:
                    candidates_sub.append(ch)

            seen_c: set[str] = set()
            best_score: tuple[float, ...] | None = None
            for cand in candidates_sub:
                if cand in seen_c or has_clipped_ending(cand, is_short_copy=False):
                    continue
                seen_c.add(cand)
                fa_c = audit_faithfulness_1to1(
                    source_text,
                    cand,
                    glossary=glossary,
                    is_span_reroll=is_span_reroll,
                    protected_spans=protected_spans,
                )
                score = (
                    -float(len(fa_c.get("missing_protected_spans") or [])),
                    float(fa_c["anchor_recall"]),
                    -float(len(fa_c.get("dropped_bullets") or [])),
                    float(effective_word_count(cand)),
                )
                if best_score is None or score > best_score:
                    best_score = score
                    trimmed = cand

    # 4. Single-sentence clean clause/word fallback (never mid-word clipping)
    if trimmed is None:
        base_sent = split_sentences(cur_text)[0] if split_sentences(cur_text) else cur_text
        if is_cjk_heavy(base_sent):
            max_chars_cjk = max(4, eff_mw * 2)
            clipped_cjk = base_sent[:max_chars_cjk].rstrip("、，；：,;: ")
            trimmed = f"{clipped_cjk}。" if clipped_cjk and clipped_cjk[-1] not in "。！？.!?" else clipped_cjk
        else:
            # Prefer a clean clause boundary inside eff_mw words
            words = base_sent.split()
            prefix_txt = " ".join(words[:eff_mw])
            clause_matches = list(re.finditer(r"[,;:]\s+", prefix_txt))
            chosen = prefix_txt
            for m in reversed(clause_matches):
                cand_cl = prefix_txt[: m.start()].strip()
                if effective_word_count(cand_cl) >= max(3, eff_mw // 2):
                    chosen = cand_cl
                    break
            c_words = chosen.split()
            while len(c_words) > 3:
                last_clean = re.sub(r"[^a-zA-Z']", "", c_words[-1]).lower()
                if last_clean in _DANGLING_END_WORDS:
                    c_words.pop()
                else:
                    break
            chosen = " ".join(c_words).rstrip(",;:-—– ")
            if chosen and chosen[-1] not in '.!?"\')]':
                chosen += "."
            trimmed = chosen

    if trimmed and trimmed != cur_text and effective_word_count(trimmed) <= eff_mw:
        cur_text = trimmed
        cur_fa = _preserve_fa_meta(cur_fa, cur_text)
        cur_viols = [v for v in (cur_guards.get("violations") or []) if v != "over_max_words"]
        cur_guards["violations"] = cur_viols
        cur_guards["max_words_trimmed"] = True
        if cur_fa is not None:
            cur_fa["issues"] = [iss for iss in (cur_fa.get("issues") or []) if iss != "over_max_words"]

    return cur_text, cur_fa, cur_guards


def select_best_translation_candidate(
    candidates: list[str],
    *,
    source_text: str,
    target_words: int | None = None,
    max_words: int | None = None,
    max_chars: int | None = None,
    logit_scores: list[dict[str, Any]] | None = None,
    cand_ppls: list[float] | None = None,
    nli_scores: list[dict[str, Any]] | None = None,
    glossary: dict[str, str] | list[str] | str | None = None,
    protected_spans: list[str] | None = None,
    is_short_copy: bool = False,
    single_paragraph: bool = False,
    join_paragraphs: bool = False,
    avoid_text: str | None = None,
    prefix_text: str = "",
    suffix_text: str = "",
    is_span_reroll: bool = False,
    is_mid_document: bool = False,
    forbidden_terms: list[str] | None = None,
    fmt: str | None = None,
    person: str = "auto",
    audience: str = "auto",
    tense: str = "auto",
    no_anecdotes: bool | None = None,
    strict: bool = False,
    is_notes_mode: bool = False,
    context: str | None = None,
) -> dict[str, Any]:
    """v3 Human-Faithful Joint Guard: Zero-Hallucination + 100% Anchor Recall + Anti-Copy + NLI + Human Logit/PPL Zone."""
    if not candidates:
        raise ValueError("candidates list must not be empty.")

    scored: list[dict[str, Any]] = []
    src_wc = max(1, effective_word_count(source_text))
    short_mode = bool(is_short_copy or (src_wc <= 12 and not re.search(r"[.!?。！？]", source_text or "")))
    eff_single_para = bool(single_paragraph or short_mode)
    eff_join_para = bool(join_paragraphs and not short_mode and not is_span_reroll)
    explicit_max_chars = bool(max_chars and int(max_chars) > 0)
    eff_max_chars: int | None = int(max_chars) if explicit_max_chars else None
    eff_max_words: int | None = int(max_words) if (max_words and int(max_words) > 0) else None
    if eff_max_chars is None and (fmt or "").strip().lower() == "x_post":
        eff_max_chars = 280
    min_cand_words = max(2, int(src_wc * 0.50)) if (short_mode or is_span_reroll) else min(14, max(5, int(src_wc * 0.60)))
    if eff_max_words is not None:
        min_cand_words = min(min_cand_words, max(2, int(eff_max_words * 0.50)))
    min_w = min(min_cand_words, max(2 if (short_mode or is_span_reroll) else 5, int((target_words or src_wc) * 0.45)))
    src_low = (source_text or "").lower()
    src_norm = re.sub(r"\s+", " ", src_low).strip()
    avoid_norm = re.sub(r"\s+", " ", (avoid_text or "").lower()).strip() if avoid_text else ""
    src_has_bro_emoji = bool(_BRO_EMOJI_RE.search(source_text or ""))
    src_has_comment_cta = bool(_COMMENT_CTA_RE.search(source_text or ""))
    src_has_contrib = bool(_CONTRIBUTOR_SHOUTOUT_RE.search(source_text or ""))
    src_has_fp_singular = _count_first_person_singular(source_text or "") > 0
    src_has_fp_any = src_has_fp_singular or (_count_first_person_plural(source_text or "") > 0)
    src_has_anecdote = bool(_ANECDOTE_CUE_RE.search(source_text or ""))
    eff_person = (person or "auto").strip().lower()
    fmt_low = (fmt or "").strip().lower()
    leading_salutation = (
        extract_leading_email_salutation(source_text)
        if (fmt_low in ("email", "email_reply", "cold_email") and not is_span_reroll and not is_mid_document)
        else None
    )
    eff_no_anecdotes = (
        (fmt_low in _REFERENCE_NO_ANECDOTE_FMTS)
        if no_anecdotes is None
        else bool(no_anecdotes)
    )
    clean_forbidden = [t.strip().lower() for t in (forbidden_terms or []) if t and t.strip()]

    for idx, raw in enumerate(candidates):
        raw_pre_dedup = _PROMPT_ECHO_BLOCK_RE.sub("", (raw or "").strip()).strip()
        raw_pre_dedup = re.sub(r"\n{3,}", "\n\n", raw_pre_dedup)
        dup_paras = has_duplicate_paragraphs(raw_pre_dedup)
        pre_trim = clean_generated_text(raw, source_text=source_text, single_paragraph=False)
        multi_para_expanded = bool(
            eff_single_para and len([p for p in re.split(r"\n\s*\n+", pre_trim) if p.strip()]) > 1
        )
        c = clean_generated_text(
            raw,
            source_text=source_text,
            single_paragraph=eff_single_para,
            join_paragraphs=eff_join_para,
        )
        # Preserve an explicit leading email salutation bullet (e.g. '- Hi Sarah') when email-trained LoRAs
        # omit the greeting line (since Cleanroom strips greetings during training).
        if leading_salutation is not None and c:
            sal_txt, sal_name = leading_salutation
            head_slice = c[:48]
            if (
                not _EMAIL_GREETING_RE.match(c)
                and not re.match(r"^(?:hi|hello|hey|dear)\b", c, re.IGNORECASE)
                and not re.search(rf"\b{re.escape(sal_name)}\b", head_slice, re.IGNORECASE)
            ):
                c = f"{sal_txt},\n\n{c}"
        fa = audit_faithfulness_1to1(
            source_text,
            c,
            glossary=glossary,
            is_span_reroll=is_span_reroll,
            protected_spans=protected_spans,
            target_words=target_words,
        )

        slop_ok, sv, burst = editorial_slop_gate(c, source_text=source_text, allow_quotes=False, min_words=min_w)
        dangling = has_dangling_colon(c)
        orphan_any, orphan_why = has_orphan_reference(c)
        orphan = bool(orphan_any and orphan_why != "dangling_colon")
        clipped = has_clipped_ending(c, is_short_copy=short_mode)

        # 1. Hard Zero-Hallucination penalties
        cost = (
            60.0 * len(fa["halluc_urls"])
            + 60.0 * len(fa["halluc_handles"])
            + 35.0 * (len(fa["halluc_dollars"]) + len(fa["halluc_percents"]))
            + 25.0 * len(fa["halluc_numbers"])
            + 18.0 * (len(fa["halluc_entities"]) + len(fa["halluc_topic"]))
        )
        # 2. Dominant Anchor Fact Recall + Protected Span + Quote/Rate-Unit penalties
        #    Per-anchor missing penalties (>= 40.0) guarantee missing anchors/facts ALWAYS outrank over_max_chars!
        cost += (
            60.0 * len(fa["missing_urls"])
            + 50.0 * len(fa["missing_handles"])
            + 50.0 * (len(fa["missing_dollars"]) + len(fa["missing_percents"]))
            + 42.0 * len(fa["missing_numbers"])
            + 40.0 * len(fa["missing_entities"])
            + 40.0 * len(fa.get("missing_phrases") or [])
            + 90.0 * len(fa.get("missing_protected_spans") or [])
            + 120.0 * (1.0 - fa["anchor_recall"])
        )
        if fa.get("invented_quotes"):
            cost += 95.0 * len(fa["invented_quotes"])
        if fa.get("invented_timeframes"):
            cost += (35.0 if strict else 14.0) * len(fa["invented_timeframes"])
        if fa.get("rate_unit_mismatches"):
            cost += 100.0 * len(fa["rate_unit_mismatches"])
        lang_mismatch = (
            ("language_mismatch" in fa.get("issues", []))
            or bool(is_cjk_heavy(source_text) and not is_cjk_heavy(c))
            or bool(
                is_likely_non_english(source_text)
                and effective_word_count(c) >= 5
                and not is_likely_non_english(c)
            )
        )
        if lang_mismatch:
            cost += 120.0
            if "language_mismatch" not in fa["issues"]:
                fa["issues"].append("language_mismatch")
        # 3. Anti-Copy Ceiling: reject verbatim AI phrasing copies in translate mode while using a gentler
        #    notes-mode ramp so faithful bullet expansions are not displaced by meaning-flipped/padded drafts!
        src_is_non_en = is_likely_non_english(source_text or "")
        low_anchor_src = int(fa.get("total_anchors", 0)) <= 1
        copy_ov = fa["copy_4gram"]
        if is_notes_mode:
            copy_soft_start = 0.42 if src_is_non_en else 0.38
            copy_ceil_flag = 0.70 if src_is_non_en else 0.65
        else:
            copy_soft_start = 0.42 if src_is_non_en else 0.15
            copy_ceil_flag = 0.52 if src_is_non_en else 0.22
        if (not short_mode) and copy_ov > copy_soft_start:
            # In translate mode: #1 empirical Pangram 4.2 predictor (r=-0.566), capped strictly below
            # missing-anchor/hallucination penalties (+50..120) so faithfulness always wins.
            # In notes mode: gentle tiebreaker only (capped at 14.0) so concise bullet notes aren't forced into filler.
            if is_notes_mode:
                copy_pen = (copy_ov - copy_soft_start) * 30.0
                cost += min(14.0, copy_pen)
            elif src_is_non_en:
                copy_pen = (copy_ov - copy_soft_start) * 35.0
                cost += min(16.0, copy_pen)
            else:
                copy_pen = (copy_ov - copy_soft_start) * 110.0
                cost += min(46.0, copy_pen)
        # Heavy per-bullet coverage guard: never let a shorter draft that dropped a bullet beat a complete draft
        dropped_b = fa.get("dropped_bullets") or []
        if dropped_b:
            cost += 95.0 * len(dropped_b)
        # Anti-Verbatim-Echo Guard (applies to short tweets/taglines AND full prose rephrase mode!)
        cand_norm = re.sub(r"\s+", " ", c.lower()).strip()
        src_norm_nopunct = re.sub(r"[^\w\s]", "", src_norm).replace("_", "").strip()
        cand_norm_nopunct = re.sub(r"[^\w\s]", "", cand_norm).replace("_", "").strip()
        verbatim_echo = False
        if src_norm_nopunct and cand_norm_nopunct == src_norm_nopunct:
            # Penalize exact byte-identical source echo strongly so any faithful rewrite wins,
            # while staying below severe multi-anchor/hallucination penalties (+150..300) so an unfaithful
            # rewrite never silently beats a faithful echo (Pro Batch-2 choppy-notes retry generates fresh rewrites).
            cost += 95.0
            verbatim_echo = True
        elif short_mode:
            if copy_ov > 0.45:
                cost += (copy_ov - 0.45) * 65.0
            if copy_ov >= 0.85:
                verbatim_echo = True
        elif is_notes_mode:
            # In notes mode, avoid the +38.0 cliff at 0.58; keep a mild tiebreaker for near-paste >=0.92.
            if copy_ov >= 0.92:
                cost += 12.0
        elif copy_ov >= (0.88 if src_is_non_en else 0.58):
            verbatim_echo = True
            cost += 38.0 + (copy_ov - 0.55) * 45.0
        # During revise() rerolls, heavily penalize echoing the rejected span verbatim
        if avoid_norm:
            avoid_ov = non_anchor_4gram_copy_ratio(avoid_text or "", c)
            if cand_norm == avoid_norm:
                cost += 90.0
            elif avoid_ov >= 0.55:
                cost += (avoid_ov - 0.45) * 80.0

        # 3b. Domain-agnostic probability geometry: external FDGPT/Binoculars or in-place base curvature
        #     (Uncalibrated raw vLLM PPL is recorded in telemetry ONLY so clean low-PPL technical prose isn't penalized.)
        lg = logit_scores[idx] if (logit_scores and idx < len(logit_scores)) else None
        cand_vllm_ppl: float | None = (
            round(float(cand_ppls[idx]), 2)
            if (cand_ppls and idx < len(cand_ppls) and float(cand_ppls[idx]) > 0)
            else None
        )
        if isinstance(lg, dict):
            if "fast_detectgpt_z" in lg and "binoculars_ratio" in lg:
                z = float(lg["fast_detectgpt_z"])
                bino = float(lg["binoculars_ratio"])
                cost += abs(z - (-0.4)) * 1.2 + abs(bino - 0.99) * 8.0
                if z < -2.0:
                    cost += (abs(z) - 2.0) * 6.0
            elif "base_z" in lg:
                bz = float(lg["base_z"])
                bppl = float(lg.get("base_ppl", 0.0))
                if bz > 2.2:
                    cost += (bz - 2.2) * 3.0
                elif bz < -2.2:
                    cost += (abs(bz) - 2.2) * 2.5
                else:
                    cost += abs(bz - 0.3) * 0.6
                if bppl > 0:
                    if bppl < 9.5:
                        cost += (9.5 - bppl) * 1.5
                    elif bppl > 36.0:
                        cost += min(12.0, (bppl - 36.0) * 0.35)

        if "polarity_flip" in fa.get("issues", []):
            cost += 110.0

        # 3c. Dominant GPU-batched NLI semantic faithfulness guard (catches invented prose & polarity flips)
        nli_ent: float | None = None
        nli_con: float | None = None
        nli_unsup: float | None = None
        nli_viols: list[str] = []
        nli_item = nli_scores[idx] if (nli_scores and idx < len(nli_scores)) else None
        if isinstance(nli_item, dict):
            contradiction_max = float(nli_item.get("contradiction_max", 0.0))
            entailment_mean = float(nli_item.get("entailment_mean", 1.0))
            unsupported_frac = float(nli_item.get("unsupported_frac", 0.0))
            raw_unsup_sents = _normalize_unsupported_sentences(nli_item.get("unsupported_sentences"), c)
            unsup_sents = [
                u for u in raw_unsup_sents
                if not (
                    float(u.get("contradiction", contradiction_max)) < 0.20
                    and sentence_lexically_grounded(u.get("text", ""), source_text)
                )
            ]
            if raw_unsup_sents and len(unsup_sents) < len(raw_unsup_sents):
                unsupported_frac = round(
                    unsupported_frac * (len(unsup_sents) / max(1, len(raw_unsup_sents))),
                    4,
                )
            nli_con = round(contradiction_max, 4)
            nli_ent = round(entailment_mean, 4)
            nli_unsup = round(unsupported_frac, 4)
            if contradiction_max >= 0.45:
                cost += contradiction_max * 100.0
                nli_viols.append(f"nli_contradiction:{contradiction_max:.2f}")
                # High NLI contradiction MUST mark faithfulness.zero_hallucination = False!
                fa["zero_hallucination"] = False
                if "nli_contradiction" not in fa["issues"]:
                    fa["issues"].append("nli_contradiction")
            if unsupported_frac > 0.35 or unsup_sents:
                if strict or len(unsup_sents) >= 3:
                    # In strict mode or when fabricating 3+ unsupported sentences/paragraphs,
                    # faithfulness strictly dominates copy_ceiling.
                    cost += 35.0 + unsupported_frac * 55.0 + 18.0 * len(unsup_sents)
                    nli_viols.append(f"nli_unsupported:{unsupported_frac:.2f}")
                else:
                    # In non-strict mode (notes drafting), ramp smoothly with unsupported_frac
                    # (no sudden +73pt cliff at 0.45 on 2-sentence drafts!) so natural human-cadence
                    # drafts with 1-2 low-contradiction connective bridges aren't harshly rejected.
                    low_contra_bridge = (
                        contradiction_max < 0.25
                        and all(float(u.get("contradiction", contradiction_max)) < 0.25 for u in unsup_sents)
                    )
                    if low_contra_bridge:
                        cost += 4.0 * len(unsup_sents) + unsupported_frac * 20.0 + max(0.0, unsupported_frac - 0.55) * 90.0
                    else:
                        cost += 7.0 * len(unsup_sents) + unsupported_frac * 30.0 + max(0.0, unsupported_frac - 0.55) * 90.0
                    if unsupported_frac > 0.65:
                        nli_viols.append(f"nli_unsupported:{unsupported_frac:.2f}")
                if "unsupported_claim" not in fa["issues"]:
                    fa["issues"].append("unsupported_claim")
                if unsup_sents:
                    fa["unsupported_sentences"] = unsup_sents
            else:
                cost += unsupported_frac * (32.0 if strict else 12.0)
            ent_weight = 38.0 if (strict or low_anchor_src or src_is_non_en) else 10.0
            ent_target = 0.82 if (strict or low_anchor_src or src_is_non_en) else 0.68
            cost += max(0.0, ent_target - entailment_mean) * ent_weight

        # 4. Length ratio, max_words, max_chars & span-scoped obedience
        ref_tw = int(target_words) if (target_words and int(target_words) > 0) else src_wc
        if eff_max_words is not None:
            ref_tw = min(ref_tw, eff_max_words)
        r = fa["cand_words"] / max(ref_tw, 1)
        length_viols: list[str] = []
        craft_viols: list[str] = []
        if is_span_reroll:
            if r > 1.65:
                cost += 80.0 + (r - 1.65) * 40.0
                length_viols.append("span_length_blowup")
            elif r < 0.45:
                cost += 80.0 + (0.45 - r) * 40.0
                length_viols.append("span_too_short")
        else:
            max_ratio = 1.25
            if r < 0.78:
                cost += (0.78 - r) * 32.0
                if r < 0.62:
                    cost += (0.62 - r) * 60.0
                    craft_viols.append("under_length")
            elif r > max_ratio:
                cost += (r - max_ratio) * (38.0 if (short_mode or fmt_low == "x_post") else 28.0)
                if (not target_words) and src_wc <= 65 and r > 1.38:
                    cost += 28.0
                    length_viols.append("tail_bloat")
                if r > 1.45:
                    cost += 35.0
                    length_viols.append("length_bloat")
                if r > 1.70:
                    cost += 45.0
                    length_viols.append("length_explosion")
        if eff_max_words is not None and fa["cand_words"] > eff_max_words:
            cost += 55.0 + (fa["cand_words"] - eff_max_words) * 1.5
            length_viols.append("over_max_words")
        if eff_max_chars is not None and len(c) > eff_max_chars:
            if explicit_max_chars:
                cost += 40.0 + min(35.0, (len(c) - eff_max_chars) * 0.4)
            else:
                # Implicit x_post 280-char soft cap must NEVER outrank dropped_bullet or missing anchors
                cost += min(30.0, 12.0 + (len(c) - eff_max_chars) * 0.25)
            length_viols.append("over_max_chars")
        if fa["cand_words"] < min_cand_words:
            cost += 30.0
        if clipped:
            cost += 100.0
        if dup_paras:
            cost += 100.0
        dup_sents = has_duplicate_sentences(c)
        if dup_sents:
            cost += 75.0
        if multi_para_expanded:
            cost += 60.0

        # 5. Mid-doc opener, surrounding-echo, local-repetition, filler-bloat, bro-emoji,
        #    contributor shoutout, comment CTA, glossary leak, forbidden terms, person & no_anecdotes guards, slop
        cand_low = c.lower()
        extra_viols: list[str] = []
        surr_echo = bool(
            is_span_reroll
            and (prefix_text or suffix_text)
            and has_surrounding_echo(
                c,
                prefix_text=prefix_text,
                suffix_text=suffix_text,
                source_text=source_text,
            )
        )
        if surr_echo:
            cost += 65.0
            extra_viols.append("surrounding_echo")
        if not src_is_non_en:
            local_rep_cost, local_rep_viols = detect_local_repetition(c, source_text=source_text)
            if local_rep_cost > 0:
                cost += local_rep_cost
                craft_viols.extend(local_rep_viols)
            filler_cost, filler_viols = detect_filler_bloat(c, source_text=source_text)
            if filler_cost > 0:
                cost += filler_cost
                craft_viols.extend(filler_viols)
        # Late-2026 Tier-1 frozen 98-pattern subtle AI tell scorer (language-gated EN/FR/DE/ES/JA,
        # strictly gated on absent from source_text except outline_directive_leak).
        tier1_cost, tier1_viols = detect_late_2026_tier1_tells(c, source_text=source_text)
        if tier1_cost > 0:
            cost += tier1_cost
            craft_viols.extend(tier1_viols)
        # Unprompted fluff-padding / meta-writing / empty-outro guard (strictly source-gated, EN-only, rev 2026-12-29-v2).
        fluff_cost, fluff_viols = detect_unprompted_fluff_padding(c, source_text=source_text, person=eff_person)
        if fluff_cost > 0:
            cost += fluff_cost
            craft_viols.extend(fluff_viols)
        # Unprompted email-greeting/acknowledgment bleed guard (e.g. 'Thanks for the feedback.' absent from notes/context).
        greet_cost, greet_viols = detect_unprompted_email_greeting_bleed(
            c,
            source_text=source_text,
            context=context or "",
        )
        if greet_cost > 0:
            cost += greet_cost
            extra_viols.extend(greet_viols)
        # Unprompted prose colon & semicolon guard (strictly source-gated on 0 in source_text, EN-only).
        punct_cost, punct_viols = detect_unprompted_punct_tells(c, source_text=source_text)
        if punct_cost > 0:
            cost += punct_cost
            craft_viols.extend(punct_viols)
        if fa.get("invented_quotes"):
            extra_viols.append("invented_quote")
        if fa.get("invented_timeframes"):
            extra_viols.append("invented_timeframe")
        if fa.get("rate_unit_mismatches"):
            extra_viols.append("rate_unit_mismatch")
        for msp in fa.get("missing_protected_spans") or []:
            extra_viols.append(f"missing_protected:{msp}")
        mid_doc_opener = bool(is_mid_document and _MID_DOC_OPENER_RE.search(c))
        if mid_doc_opener:
            cost += 80.0
            extra_viols.append("mid_doc_opener")
        if (not src_has_bro_emoji) and _BRO_EMOJI_RE.search(c):
            cost += 35.0
            extra_viols.append("bro_emoji")
        if (not src_has_contrib) and _CONTRIBUTOR_SHOUTOUT_RE.search(c):
            cost += 60.0
            extra_viols.append("contributor_shoutout")
        if (not src_has_comment_cta) and _COMMENT_CTA_RE.search(c):
            cost += 60.0
            extra_viols.append("comment_cta")
        if glossary and glossary_definition_leak(glossary, c, source_text=source_text):
            cost += 85.0
            extra_viols.append("glossary_leak")
        for ft in clean_forbidden:
            if _matches_forbidden_term(ft, cand_low):
                cost += 90.0
                extra_viols.append(f"forbidden_term:{ft}")

        # Deterministic person, audience & tense guards (English pronouns/tense outside quotes).
        # Calibrated strictly below hard faithfulness / hallucination / missing-anchor penalties (+40..120)
        # so pronoun/tense guards never promote a hallucinated candidate over a faithful one!
        if not is_likely_non_english(source_text or ""):
            c_unquoted = re.sub(r'["\u201c][^"\u201d\n]{1,300}["\u201d]', " ", c)
            src_unquoted = re.sub(r'["\u201c][^"\u201d\n]{1,300}["\u201d]', " ", source_text or "")
            if eff_person == "none":
                fp_hits = _count_first_person_singular(c_unquoted) + _count_first_person_plural(c_unquoted)
                if fp_hits > 0:
                    cost += min(32.0, 16.0 * fp_hits)
                    extra_viols.append("person_mismatch")
                if not _SECOND_PERSON_RE.search(src_unquoted):
                    sp_hits = _count_second_person(c_unquoted)
                    if sp_hits > 0:
                        cost += min(24.0, 10.0 * sp_hits)
                        if "person_mismatch" not in extra_viols:
                            extra_viols.append("person_mismatch")
            elif eff_person == "we":
                fp_sing_hits = _count_first_person_singular(c_unquoted)
                if fp_sing_hits > 0:
                    cost += min(32.0, 16.0 * fp_sing_hits)
                    extra_viols.append("person_mismatch")
            elif eff_person == "i":
                if _count_first_person_plural(src_unquoted) == 0:
                    fp_plur_hits = _count_first_person_plural(c_unquoted)
                    if fp_plur_hits > 0:
                        cost += min(32.0, 16.0 * fp_plur_hits)
                        extra_viols.append("person_mismatch")

            aud_cost, aud_viols = detect_audience_mismatch(
                c,
                source_text=source_text,
                audience=audience,
                fmt=fmt,
            )
            if aud_cost > 0:
                cost += aud_cost
                extra_viols.extend(aud_viols)

            tense_cost, tense_viols = detect_tense_issues(
                c,
                source_text=source_text,
                tense=tense,
            )
            if tense_cost > 0:
                cost += tense_cost
                extra_viols.extend(tense_viols)

            # Deterministic no_anecdotes guard (English anecdote cues)
            if eff_no_anecdotes and not src_has_anecdote and _ANECDOTE_CUE_RE.search(c):
                cost += 65.0
                extra_viols.append("anecdote_violation")
        else:
            pov_flip = detect_french_pov_flip(source_text or "", c)
            if pov_flip:
                cost += 50.0
                extra_viols.append(f"pov_flip:{pov_flip}")
        if dropped_b:
            extra_viols.append("dropped_bullet")
        if lang_mismatch:
            extra_viols.append("language_mismatch")

        prompt_echo = has_prompt_echo(c)
        if prompt_echo:
            cost += 100.0
        stilted_hits = [
            w for w in _STILTED_SWAP_WORDS
            if re.search(rf"\b{re.escape(w)}\b", cand_low) and not re.search(rf"\b{re.escape(w)}\b", src_low)
        ]
        if stilted_hits:
            cost += 6.0 * len(stilted_hits)
        if dangling:
            cost += 9.0
        if orphan:
            cost += 7.0
        non_ent_sv = [v for v in sv if not v.startswith(("new_entity:", "new_number:", "brand_leak:"))]
        for v in non_ent_sv:
            if v == "broken_grammar":
                cost += 60.0
            elif v.startswith("slop_word:"):
                cost += 25.0
            elif v in _STRUCTURAL_PATTERN_NAMES:
                cost += 22.0
            elif v in ("staccato_chain", "repeated_openers"):
                cost += 18.0
            else:
                cost += 4.0

        # 2x Sentence-1 Opener Slop Guard: catch Qwen3.5 cold-start web-AI openers before LoRA locks in
        s1_slop = detect_sentence1_opener_slop(c)
        if s1_slop:
            cost += 20.0 * len(s1_slop)
            extra_viols.extend(f"opener_slop:{tag}" for tag in s1_slop)

        all_viols = list(dict.fromkeys(
            (["prompt_echo"] if prompt_echo else [])
            + (["verbatim_echo"] if verbatim_echo else [])
            + (["duplicate_paragraph"] if dup_paras else [])
            + (["duplicate_sentence"] if dup_sents else [])
            + (["multi_paragraph"] if multi_para_expanded else [])
            + (["clipped_ending"] if clipped else [])
            + length_viols
            + extra_viols
            + craft_viols
            + [f"stilted:{w}" for w in stilted_hits]
            + [f"halluc:{t}" for t in fa["hallucinated_tokens"]]
            + [f"missing:{a}" for a in fa["missing_anchors"]]
            + (["copy_ceiling"] if (not short_mode and copy_ov > copy_ceil_flag) else [])
            + (["dangling_colon"] if dangling else [])
            + ([orphan_why] if (orphan and orphan_why) else [])
            + nli_viols
            + non_ent_sv
        ))
        entity_ok = (len(fa["halluc_entities"]) + len(fa["halluc_urls"]) + len(fa["halluc_handles"])) == 0
        topic_ok = len(fa["halluc_topic"]) == 0
        number_ok = (
            len(fa["halluc_dollars"])
            + len(fa["halluc_percents"])
            + len(fa["halluc_numbers"])
            + len(fa["missing_dollars"])
            + len(fa["missing_percents"])
            + len(fa.get("rate_unit_mismatches") or [])
        ) == 0
        slop_clean = len(non_ent_sv) == 0 and (len(extra_viols) == 0)
        nli_ok = (nli_con is None) or (nli_con < 0.45)
        passed_all = (
            (not prompt_echo)
            and (not verbatim_echo)
            and (not dup_paras)
            and (not dup_sents)
            and (not multi_para_expanded)
            and (not clipped)
            and (not length_viols)
            and fa["zero_hallucination"]
            and fa["anchor_recall"] >= 0.999
            and not (fa.get("missing_protected_spans") or [])
            and (short_mode or copy_ov <= copy_ceil_flag)
            and slop_clean
            and nli_ok
            and (not dangling)
            and (not orphan)
            and fa["cand_words"] >= min_cand_words
        )
        scored_item: dict[str, Any] = {
            "index": idx,
            "text": c,
            "cost": round(cost, 4),
            "passed_all": passed_all,
            "entity_ok": entity_ok,
            "topic_ok": topic_ok,
            "number_ok": number_ok,
            "slop_ok": slop_clean,
            "dangling_colon": dangling,
            "orphan_ref": orphan,
            "clipped_ending": clipped,
            "burstiness_std": burst,
            "words": fa["cand_words"],
            "violations": all_viols,
            "faithfulness": fa,
        }
        if nli_ent is not None and nli_con is not None:
            scored_item["nli_entailment"] = nli_ent
            scored_item["nli_contradiction"] = nli_con
            scored_item["nli_unsupported_frac"] = nli_unsup
        if cand_vllm_ppl is not None:
            scored_item["vllm_ppl"] = cand_vllm_ppl
        scored.append(scored_item)

    def _candidate_rank_key(i: int) -> tuple[Any, ...]:
        item = scored[i]
        s_fa = item["faithfulness"]
        s_issues = set(s_fa.get("issues") or [])
        has_nli_contra = 1 if (
            ("nli_contradiction" in s_issues)
            or (item.get("nli_contradiction") is not None and float(item["nli_contradiction"]) >= 0.45)
        ) else 0
        has_lang = 1 if ("language_mismatch" in s_issues) else 0
        has_drop = 1 if (s_fa.get("dropped_bullets") or []) else 0
        has_miss = 1 if ((s_fa.get("missing_anchors") or []) or (s_fa.get("missing_protected_spans") or [])) else 0
        has_halluc = 1 if (s_fa.get("hallucinated_tokens") or []) else 0
        has_unsup_claim = 1 if ("unsupported_claim" in s_issues) else 0
        s_unsup_sents = s_fa.get("unsupported_sentences") or []
        s_nli_c = float(item.get("nli_contradiction") or 0.0)
        s_unsup_frac = float(item.get("nli_unsupported_frac") or 0.0)
        has_severe_unsup_claim = 1 if (
            has_unsup_claim
            and (
                s_nli_c >= 0.25
                or s_unsup_frac > 0.35
                or len(s_unsup_sents) >= 2
                or any(float(u.get("contradiction", 0.0)) >= 0.25 for u in s_unsup_sents if isinstance(u, dict))
            )
        ) else 0
        has_echo = 1 if ("verbatim_echo" in (item.get("violations") or [])) else 0
        if strict:
            return (has_nli_contra, has_lang, has_drop, has_miss, has_halluc, has_unsup_claim, has_echo, item["cost"], i)
        # Non-strict mode: protect hard factual integrity (contradiction, lang mismatch, polarity flip,
        # dropped bullets, hallucinations, severe unsupported claims, severe missing anchors) strictly ahead of
        # style/pronoun/audience/tense cost so pronoun guards never promote a hallucinated candidate,
        # while still letting a single low-contradiction connective bridge beat stiff literal copy!
        has_polarity = 1 if ("polarity_flip" in s_issues) else 0
        has_severe_fact_loss = 1 if (len(s_fa.get("missing_anchors") or []) >= 2 or (has_miss and has_halluc)) else 0
        return (has_nli_contra, has_lang, has_polarity, has_drop, has_halluc, has_severe_unsup_claim, has_severe_fact_loss, item["cost"], i)

    best_idx = min(range(len(scored)), key=_candidate_rank_key)
    best = scored[best_idx]
    best_text = best["text"]
    # Post-selection em-dash safety net: editorial_slop_gate already penalized em-dash candidates
    # during ranking; if even the winning candidate leaked an em/en-dash (and source has none), detox it cleanly.
    if ("\u2014" in best_text or "\u2013" in best_text) and not (source_text and ("\u2014" in source_text or "\u2013" in source_text)):
        best_text = detox_dashes_and_quotes(best_text)
    best_fa = best["faithfulness"]
    best_violations = list(best["violations"])

    def _preserve_nli_metadata(old_fa: dict[str, Any], new_fa: dict[str, Any], new_txt: str) -> dict[str, Any]:
        if "nli_contradiction" in old_fa.get("issues", []):
            new_fa["zero_hallucination"] = False
            if "nli_contradiction" not in new_fa["issues"]:
                new_fa["issues"].append("nli_contradiction")
        old_unsup = old_fa.get("unsupported_sentences") or []
        if old_unsup:
            kept_unsup = [u for u in old_unsup if isinstance(u, dict) and u.get("text") and u["text"] in new_txt]
            if kept_unsup:
                new_fa["unsupported_sentences"] = kept_unsup
                if "unsupported_claim" not in new_fa["issues"]:
                    new_fa["issues"].append("unsupported_claim")
        return new_fa

    # Safe post-selection rescue 1: if a mid-document span STILL begins with a reflex email greeting
    # followed by the real body sentence, strip ONLY that bogus greeting prefix cleanly.
    if is_mid_document and _STRIPPABLE_MID_DOC_GREETING_RE.match(best_text):
        stripped_greet = _STRIPPABLE_MID_DOC_GREETING_RE.sub("", best_text, count=1).strip()
        if stripped_greet and len(stripped_greet.split()) >= max(4, min_cand_words // 2):
            re_fa = audit_faithfulness_1to1(
                source_text,
                stripped_greet,
                glossary=glossary,
                is_span_reroll=is_span_reroll,
                protected_spans=protected_spans,
            )
            if (
                re_fa["anchor_recall"] >= best_fa["anchor_recall"] - 1e-6
                and len(re_fa.get("missing_protected_spans") or []) <= len(best_fa.get("missing_protected_spans") or [])
            ):
                best_text = stripped_greet
                best_fa = _preserve_nli_metadata(best_fa, re_fa, best_text)

    # Safe post-selection rescue 2: if winner still exceeds max_chars, hard max_words, or 1.28x input/target budget,
    # try cleanly trimming to the last complete sentence that preserves all anchors & protected spans and fits budget!
    over_chars = eff_max_chars is not None and len(best_text) > eff_max_chars
    budget_base = max(int(target_words) if (target_words and int(target_words) > 0) else 0, src_wc)
    soft_word_cap = int(round(budget_base * 1.28)) if budget_base >= 12 else 0
    if eff_max_words is not None:
        eff_word_cap = eff_max_words
    else:
        eff_word_cap = soft_word_cap
    over_hard_words = bool(eff_max_words is not None and effective_word_count(best_text) > eff_max_words)
    over_soft_words = bool(eff_max_words is None and soft_word_cap >= 15 and effective_word_count(best_text) > soft_word_cap)
    if over_chars or over_hard_words or over_soft_words:
        trimmed = trim_to_complete_sentences(
            best_text,
            source_text=source_text,
            max_chars=eff_max_chars,
            max_words=eff_word_cap if (eff_max_words is not None or eff_word_cap >= 12) else None,
            glossary=glossary,
            protected_spans=protected_spans,
            hard_max_words=bool(eff_max_words is not None),
        )
        if trimmed:
            best_text = trimmed
            re_fa = audit_faithfulness_1to1(
                source_text,
                best_text,
                glossary=glossary,
                is_span_reroll=is_span_reroll,
                protected_spans=protected_spans,
            )
            best_fa = _preserve_nli_metadata(best_fa, re_fa, best_text)
            if eff_max_words is not None and effective_word_count(best_text) <= eff_max_words:
                best_violations = [v for v in best_violations if v != "over_max_words"]
            if eff_max_chars is not None and len(best_text) <= eff_max_chars:
                best_violations = [v for v in best_violations if v != "over_max_chars"]

    if eff_max_words is not None and effective_word_count(best_text) > eff_max_words:
        if "over_max_words" not in best_violations:
            best_violations.append("over_max_words")

    # Never fail silently on unmet POV / audience / tense constraints: surface in faithfulness.issues!
    best_fa_summary = _faithfulness_summary(best_fa)
    unmet_constraint_tags = [
        tag for tag in ("person_mismatch", "audience_mismatch", "tense_mismatch", "tense_clash")
        if tag in best_violations
    ]
    if unmet_constraint_tags:
        cur_issues = list(best_fa_summary.get("issues") or [])
        for tag in unmet_constraint_tags:
            if tag not in cur_issues:
                cur_issues.append(tag)
        best_fa_summary["issues"] = cur_issues
        best_fa_summary["strict_passed"] = False

    guards_out: dict[str, Any] = {
        "passed_all": best["passed_all"] and ("over_max_words" not in best_violations) and (not unmet_constraint_tags),
        "zero_hallucination": best_fa["zero_hallucination"],
        "anchor_recall": best_fa["anchor_recall"],
        "copy_4gram": best_fa["copy_4gram"],
        "entity_ok": best["entity_ok"],
        "topic_ok": best["topic_ok"],
        "number_ok": best["number_ok"],
        "slop_ok": best["slop_ok"],
        "dangling_colon": best["dangling_colon"],
        "orphan_ref": best["orphan_ref"],
        "clipped_ending": best["clipped_ending"],
        "violations": best_violations,
        "guard_cost": best["cost"],
        "candidates_generated": len(candidates),
        "chosen_index": best_idx,
        "recipe_version": TRANSLATOR_RECIPE_VERSION,
    }
    if "nli_entailment" in best and "nli_contradiction" in best:
        guards_out["nli_entailment"] = best["nli_entailment"]
        guards_out["nli_contradiction"] = best["nli_contradiction"]
        if best.get("nli_unsupported_frac") is not None:
            guards_out["nli_unsupported_frac"] = best["nli_unsupported_frac"]
    if best.get("vllm_ppl") is not None:
        guards_out["vllm_ppl"] = best["vllm_ppl"]
    return {
        "text": best_text,
        "chosen_index": best_idx,
        "guard_cost": best["cost"],
        "passed_all_guards": guards_out["passed_all"],
        "faithfulness": best_fa_summary,
        "guards": guards_out,
        "all_scores": scored,
    }


# ==============================================================================
# 6. AGENTIC TARGETED REVISION PRIMITIVES (ATOMIC PATCH + SPAN VOICE-LORA REROLL)
# ==============================================================================

def apply_atomic_replacements(
    draft: str,
    replacements: list[dict[str, Any]],
) -> dict[str, Any]:
    """Apply surgical atomic token/phrase patches without touching surrounding pre-RLHF LoRA prose.

    Each item in `replacements` accepts `{"find": "...", "replace": "..."}` (also accepts
    `old`/`new` aliases and optional `count`: int, default 1).
    """
    updated = str(draft or "")
    applied: list[dict[str, Any]] = []
    unmatched: list[str] = []
    del_marker = "\uE000"
    while del_marker in updated:
        del_marker += "\uE000"
    used_deletion_marker = False

    for item in replacements or []:
        if not isinstance(item, dict):
            continue
        find_str = str(item.get("find") if item.get("find") is not None else item.get("old") or "")
        rep_str = str(item.get("replace") if item.get("replace") is not None else item.get("new") or "")
        if not find_str:
            continue
        lead_m = re.match(r"^[ \t]+", rep_str)
        lead_ws = lead_m.group(0) if lead_m else ""
        trail_m = re.search(r"[ \t]+$", rep_str) if rep_str.strip() else None
        trail_ws = trail_m.group(0) if trail_m else ""
        rep_core = detox_dashes_and_quotes(rep_str)
        rep_clean = f"{lead_ws}{rep_core}{trail_ws}" if rep_core else (rep_str if (rep_str and not rep_str.strip()) else "")
        sub_val = del_marker if rep_clean == "" else rep_clean
        max_count = int(item.get("count", 1))
        if max_count < 0:
            max_count = 0

        if find_str in updated:
            if max_count == 0:
                n_hits = updated.count(find_str)
                updated = updated.replace(find_str, sub_val)
            else:
                n_hits = min(updated.count(find_str), max_count)
                updated = updated.replace(find_str, sub_val, max_count)
            if rep_clean == "" and n_hits > 0:
                used_deletion_marker = True
            applied.append({"find": find_str, "replace": rep_clean, "count": n_hits, "match": "exact"})
            continue

        # Flexible whitespace fallback (handles minor newline/space differences)
        ws_pat = re.escape(find_str.strip()).replace(r"\ ", r"\s+")
        m = re.search(ws_pat, updated)
        if m:
            if max_count == 0:
                updated, n_hits = re.subn(ws_pat, lambda _: sub_val, updated)
            else:
                updated, n_hits = re.subn(ws_pat, lambda _: sub_val, updated, count=max_count)
            if rep_clean == "" and n_hits > 0:
                used_deletion_marker = True
            applied.append({"find": find_str, "replace": rep_clean, "count": n_hits, "match": "whitespace"})
        else:
            unmatched.append(find_str)

    if used_deletion_marker:
        esc = re.escape(del_marker)
        # Tidy spacing, punctuation, and sentence-start capitalization ONLY at deletion sites (preserve untouched text byte-for-byte!)
        updated = re.sub(rf"([ \t]+)(?:{esc}[ \t]*)+([.,;:!?])", r"\2", updated)
        updated = re.sub(rf"([ \t]+)(?:{esc}[ \t]*)+", f" {del_marker}", updated)
        updated = re.sub(rf"(?:{esc}[ \t]*)+([.,;:!?])", r"\1", updated)
        updated = re.sub(rf"([.!?])[ \t]*(?:{esc}[ \t]*)+,[ \t]*", rf"\1 {del_marker}", updated)
        updated = re.sub(rf"[ \t]*(?:{esc})+([ \t]*\r?\n)", rf"{del_marker}\1", updated)
        updated = re.sub(rf"(\r?\n)[ \t]*(?:{esc}[ \t]*)+", rf"\1{del_marker}", updated)
        updated = re.sub(rf"^(?:[ \t]*{esc}[ \t]*)+", del_marker, updated)
        updated = re.sub(rf"(?:[ \t]*{esc}[ \t]*)+$", "", updated)
        updated = re.sub(
            rf"(^|[.!?][ \t]+|\r?\n\r?\n)(?:[ \t]*{esc}[ \t]*)+([a-z])(?=[a-z'\u2019]*(?:\s|[.,;:!?]|$))",
            lambda m: f"{m.group(1)}{m.group(2).upper()}",
            updated,
        )
        updated = updated.replace(del_marker, "")
        updated = re.sub(r"\n{3,}", "\n\n", updated)

    return {
        "text": updated,
        "applied": applied,
        "unmatched": unmatched,
        "applied_count": sum(a["count"] for a in applied),
    }


def locate_target_span(
    draft: str,
    *,
    target_span: str | None = None,
    paragraph_index: int | None = None,
) -> dict[str, Any] | None:
    """Locate an exact substring or 0-based paragraph inside `draft`, returning (prefix, span, suffix)."""
    text = str(draft or "")
    if not text.strip():
        return None

    if target_span and target_span.strip():
        needle = target_span.strip()
        pos = text.find(needle)
        if pos != -1:
            return {
                "prefix": text[:pos],
                "span": text[pos : pos + len(needle)],
                "suffix": text[pos + len(needle) :],
                "locator": "target_span_exact",
            }
        ws_pat = re.escape(needle).replace(r"\ ", r"\s+")
        m = re.search(ws_pat, text)
        if m:
            return {
                "prefix": text[: m.start()],
                "span": text[m.start() : m.end()],
                "suffix": text[m.end() :],
                "locator": "target_span_whitespace",
            }
        raise ValueError("target_span was not found inside draft.")

    if paragraph_index is not None:
        idx = int(paragraph_index)
        # Preserve exact blank-line separators around each paragraph
        matches = list(re.finditer(r"[^\n]+(?:\n(?!\s*\n)[^\n]+)*", text))
        if idx < 0:
            idx = len(matches) + idx
        if idx < 0 or idx >= len(matches):
            raise ValueError(
                f"paragraph_index {paragraph_index} is out of range (draft has {len(matches)} paragraph(s))."
            )
        m = matches[idx]
        return {
            "prefix": text[: m.start()],
            "span": text[m.start() : m.end()],
            "suffix": text[m.end() :],
            "locator": f"paragraph_index:{idx}",
        }

    return None


def _last_sentence(text: str) -> str:
    t = (text or "").strip()
    if not t:
        return ""
    sents = re.split(r"(?<=[.!?])\s+", t)
    return sents[-1].strip()[-240:]


def _first_sentence(text: str) -> str:
    t = (text or "").strip()
    if not t:
        return ""
    sents = re.split(r"(?<=[.!?])\s+", t)
    return sents[0].strip()[:240]


_FORBIDDEN_FB_RE = re.compile(
    r"(?i:\b(?:remove(?:\s+all\s+mention\s+of)?|cut|drop|delete|omit|avoid|exclude|do\s+not\s+mention|don't\s+mention|no\s+mention\s+of)\s+)"
    r"([A-Z][A-Za-z0-9_.-]+(?:\s+[A-Z][A-Za-z0-9_.-]+)?|['\"][^'\"]{2,32}['\"])"
)


def extract_forbidden_terms_from_feedback(feedback: str | None) -> list[str]:
    """Extract explicitly excluded terms from deprecated feedback purely for candidate ranking penalty.

    NEVER echo feedback text into a pre-RLHF base model's prompt!
    """
    fb = (feedback or "").strip()
    if not fb:
        return []
    terms: list[str] = []
    seen: set[str] = set()
    for m in _FORBIDDEN_FB_RE.finditer(fb):
        raw = m.group(1).strip(" '\".,;:!?")
        if not raw or len(raw) < 2:
            continue
        low = raw.lower()
        if low in {"it", "this", "that", "them", "all", "any", "the", "a", "an", "completely", "entirely"}:
            continue
        if low not in seen:
            seen.add(low)
            terms.append(raw)
    return terms[:8]


def build_revise_span_prompt(
    *,
    original_span: str,
    voice: str,
    feedback: str | None = None,
    replacement_facts: str | None = None,
    fix_facts: str | None = None,
    prefix: str = "",
    suffix: str = "",
    glossary: dict[str, str] | list[str] | str | None = None,
    context: str | None = None,
    fmt: str = "auto",
    fallback_format: str = "prose",
    target_words: int | None = None,
    max_chars: int | None = None,
) -> tuple[str, str, int, dict[str, Any]]:
    """Build a pure-base voice-LoRA prompt to regenerate ONLY a targeted span/paragraph.

    CRITICAL PURE-BASE RULE: Prosode uses a pre-RLHF base model — NEVER put raw `feedback`,
    editing instructions ('make it shorter', 'remove X'), or surrounding prose into `Context:`
    or `Facts:` (base models print instructions verbatim or trigger pink-elephant echoes!).
    Pass ONLY positive factual content from `replacement_facts` (or `fix_facts` alias, or
    clean facts from `original_span`) + concise `Keep exact terms:` spelling list.
    """
    eff_facts = (replacement_facts or fix_facts or "").strip()
    forbidden = extract_forbidden_terms_from_feedback(feedback)

    if eff_facts:
        fact_seed = eff_facts
        choppy_notes = strip_prose_to_choppy_notes(fact_seed)
    else:
        # Clean fallback when caller sent deprecated `feedback` without `replacement_facts`/`fix_facts`:
        # NEVER echo `feedback` into Facts/Context! Use clean original span facts (minus excluded terms).
        cleaned_orig = original_span.strip()
        for ft in forbidden:
            cleaned_orig = re.sub(rf"\b{re.escape(ft)}\b", "", cleaned_orig, flags=re.IGNORECASE)
        cleaned_orig = re.sub(r"\s{2,}", " ", cleaned_orig).strip() or original_span.strip()
        fact_seed = cleaned_orig
        choppy_notes = strip_prose_to_choppy_notes(fact_seed)

    # Tight span word budget: honor explicit target_words or max_chars, else match replacement_facts / original_span
    span_words = max(1, len(original_span.split()))
    facts_words = max(1, len(fact_seed.split()))
    if target_words and int(target_words) > 0:
        span_tw = int(target_words)
    elif max_chars and int(max_chars) > 0:
        span_tw = max(4, min(facts_words + 6, int(int(max_chars) / 5.5)))
    elif eff_facts:
        span_tw = max(4, int(round(facts_words * (1.05 if facts_words <= 15 else 1.12))))
    else:
        span_tw = max(4, span_words)

    # Force span-scoped format when fmt='auto' so mid-doc spans never trigger full-article/title modes
    req_fmt = (fmt or "auto").strip().lower()
    span_fmt = ("sentence" if span_tw <= 18 else "paragraph") if req_fmt in ("", "auto", "default") else fmt
    struct = infer_input_structure(
        fact_seed,
        requested_format=span_fmt,
        fallback_format="paragraph",
        target_words=span_tw,
    )
    struct["forbidden_terms"] = forbidden

    # Pass ONLY explicit caller background context (never `feedback`, never surrounding draft prose)
    merged_ctx = context.strip() if (context and context.strip()) else None

    is_mid_doc = bool((prefix or "").strip())
    if is_mid_doc:
        span_hint = (
            f"Write ONE concise mid-document {'sentence' if span_tw <= 18 else 'paragraph'} "
            f"(~{span_tw} words) covering ONLY the facts below. No greeting, no intro, no extra paragraphs."
        )
    else:
        span_hint = (
            f"Write ONE concise {'sentence' if span_tw <= 18 else 'paragraph'} "
            f"(~{span_tw} words) covering ONLY the facts below. No extra paragraphs."
        )

    prompt = build_prompt(
        facts=choppy_notes,
        voice=voice,
        target_words=struct["target_words"],
        fmt=struct["format"],
        context=merged_ctx,
        glossary=glossary,
        structure_hint=span_hint,
    )
    audit_src = fact_seed
    return prompt, audit_src, struct["target_words"], struct
