#!/usr/bin/env python3
"""Prosode 100% Daytona Cold-On-Demand Multi-LoRA Inference Server (`daytona_infer_server.py`).

Lightweight FastAPI server designed to run inside a Daytona GPU sandbox (1x L40S / H100 / H200)
on port `8000` with cold-by-default (`$0/hr` idle) lifecycle:
  - `WARM_INFERENCE=false` (default): Daytona sandbox created with `autoStopInterval=5` (or 10) min.
  - `WARM_INFERENCE=true`: 1-flag flip sets `autoStopInterval=0` to keep the GPU sandbox warm.

Capabilities:
  - Loads pure pre-RLHF base model ONLY (`Qwen/Qwen3.5-9B-Base` default, `google/gemma-4-E4B` optional).
  - Primary engine: vLLM `AsyncLLMEngine` (`enable_lora=True`, `max_lora_rank=64`, `max_loras=12`,
    `max_model_len=32768`, `enable_prefix_caching=True`).
  - Automatic fallback: `transformers` + `peft` with `ZeroTellLogitsProcessor(damp_strength=0.0)`
    if `PROSODE_INFER_BACKEND=transformers` or `vllm` is not installed.
  - Dynamic Cloudflare R2 (`prosode-adapters`) -> local SSD adapter caching (`/tmp/prosode_adapters/`)
    with lock-protected atomic extraction and per-request `adapter_load_ms` timing.
  - Enforces Law 4 (`damp=0.0`, NO AntiPeak), hard Zero-Tell token ban, 32k context guard,
    and Cond D+ `K=4` 1-to-1 translation + anti-copy / zero-hallucination guard selection
    with automatic legacy v1 adapter detection via `prosode_meta.json` (`cleanroom.py`).
  - Exposes `GET /health` and `POST /infer` authenticated via `Authorization: Bearer <PROSODE_INTERNAL_SECRET>`
    (or `X-Prosode-Secret: <PROSODE_INTERNAL_SECRET>` when proxied behind Daytona preview headers).

Run inside Daytona sandbox:
  uvicorn daytona_infer_server:app --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import hmac
import inspect
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request
import uuid
import zipfile
from pathlib import Path
from typing import Any

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import cleanroom as _cleanroom_mod  # noqa: E402
from cleanroom import (  # noqa: E402
    ALLOWED_PURE_BASE_MODELS,
    DEFAULT_BASE_MODEL,
    DEFAULT_DECODE_CONFIG,
    FLUFF_PADDING_GUARD_REV,
    HEAVY_V1_RECIPE,
    HUMAN_FAITHFUL_V3_RECIPE,
    MAX_MODEL_LEN,
    MODERN_FAITHFUL_RECIPES,
    PROSODE_V3_RECIPE,
    PROSODE_V2_2_RECIPE,
    PROSODE_V2_1_RECIPE,
    PROSODE_V2_RECIPE,
    TRANSLATION_STOP_SEQUENCES,
    TRANSLATOR_RECIPE_VERSION,
    V2_TRANSLATOR_RECIPE,
    VOICE_PRE2022,
    ZERO_TELL_BAD_WORDS,
    ZERO_TELL_PUNCT_BAD_WORDS,
    ZeroTellLogitsProcessor,
    _faithfulness_summary,
    apply_atomic_replacements,
    apply_strict_postprocess,
    audit_faithfulness_1to1,
    build_control_prompt_lines,
    build_heavy_native_prompt,
    build_prompt,
    build_revise_span_prompt,
    build_telegraphic_prompt,
    build_translate_prompt,
    build_vllm_logit_bias,
    clean_generated_text,
    compute_translation_max_tokens,
    detect_modality_escalation,
    detect_unprompted_email_greeting_bleed,
    editorial_slop_gate,
    effective_word_count,
    enforce_context_budget,
    enforce_max_words_budget,
    ensure_anchors_in_notes,
    extract_forbidden_terms_from_feedback,
    format_glossary_block,
    has_duplicate_sentences,
    infer_input_structure,
    normalize_audience,
    normalize_goal,
    normalize_register,
    normalize_tense,
    resolve_effective_audience,
    is_cjk_heavy,
    is_likely_non_english,
    locate_target_span,
    merge_forbidden_terms,
    select_best_candidate,
    select_best_translation_candidate,
    sentence_lexically_grounded,
    split_sentences,
    strip_prose_to_choppy_notes,
    validate_pure_base_model,
)

SERVICE_NAME = "prosode-daytona-infer"
DEFAULT_R2_BUCKET = "prosode-adapters"
DEFAULT_HUMANBASE_R2_KEY = ""
DEFAULT_NLI_MODEL = "cross-encoder/nli-deberta-v3-small"
DEFAULT_MULTILINGUAL_NLI_MODEL = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"
LOCAL_ADAPTER_CACHE = Path(os.environ.get("PROSODE_ADAPTER_CACHE", "/tmp/prosode_adapters"))
ALLOWED_INFER_MODES = ("auto", "translate", "facts")


def _file_sha256(path_str: str | None) -> str | None:
    if not path_str:
        return None
    try:
        return hashlib.sha256(Path(path_str).read_bytes()).hexdigest()
    except Exception:
        return None


CLEANROOM_SHA256 = _file_sha256(getattr(_cleanroom_mod, "__file__", None))
INFER_SERVER_SHA256 = _file_sha256(__file__)


def read_adapter_meta(adapter_dir: Path | None) -> dict[str, Any]:
    """Read `prosode_meta.json` from an unpacked adapter directory (empty dict for legacy/none)."""
    if adapter_dir is None:
        return {}
    meta_path = adapter_dir / "prosode_meta.json"
    if not meta_path.is_file():
        return {}
    try:
        parsed = json.loads(meta_path.read_text(encoding="utf-8"))
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        return {}


def _sampling_params_fields(sp_cls: Any) -> set[str]:
    """Collect supported field names for vLLM SamplingParams (supports msgspec.Struct, dataclasses, and plain classes)."""
    fields: set[str] = set()
    fields.update(str(f) for f in (getattr(sp_cls, "__struct_fields__", ()) or ()))
    ann = getattr(sp_cls, "__annotations__", None)
    if isinstance(ann, dict):
        fields.update(str(k) for k in ann.keys())
    try:
        fields.update(inspect.signature(sp_cls.__init__).parameters.keys())
    except (TypeError, ValueError):
        pass
    fields.discard("self")
    fields.discard("args")
    fields.discard("kwargs")
    return fields


def _looks_like_bullet_list(text: str) -> bool:
    lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
    if not lines:
        return False
    bullet_lines = sum(1 for ln in lines if re.match(r"^(?:[-*\u2022]|\d+[.)])\s+", ln))
    return (bullet_lines / len(lines)) >= 0.5


def _trim_boundary_sentence(text: str, *, from_end: bool, max_chars: int = 140) -> str:
    """Extract a single compact seam sentence (<=max_chars) from prefix (last) or suffix (first)."""
    sents = [re.sub(r"\s+", " ", s).strip() for s in split_sentences(text or "") if s.strip()]
    if not sents:
        return ""
    raw = sents[-1] if from_end else sents[0]
    if len(raw) <= max_chars:
        return raw
    if from_end:
        tail = raw[-max_chars:]
        if " " in tail:
            tail = tail.split(" ", 1)[1].strip()
        return f"...{tail}"
    head = raw[:max_chars]
    if " " in head:
        head = head.rsplit(" ", 1)[0].strip()
    return f"{head}..."


def _build_heavy_reroll_span_inputs(
    *,
    original_span: str,
    eff_facts: str | None,
    prefix: str = "",
    suffix: str = "",
    context: str | None = None,
    span_tw: int = 60,
    is_single_para: bool = True,
    person: str = "auto",
    forbidden_terms: list[str] | None = None,
    include_boundary: bool = True,
    preserve_draft_mode: bool = False,
) -> tuple[str, str, str]:
    """Build clean heavy-mode reroll_span (input_text, input_kind, context_str).

    Avoids dumping 450-char raw prefix/suffix paragraphs (which triggers pink-elephant copying)
    by passing at most a compact 1-line boundary note (<=140c seam sentence per side), and extracts
    choppy sparse notes from original_span when eff_facts is empty.
    """
    span_ctx_parts: list[str] = []
    if context and context.strip():
        span_ctx_parts.append(context.strip()[:2500])

    if include_boundary:
        seam_bits: list[str] = []
        if prefix and prefix.strip():
            prev_s = _trim_boundary_sentence(prefix, from_end=True, max_chars=140)
            if prev_s:
                seam_bits.append(f'ends before span: "{prev_s}"')
        if suffix and suffix.strip():
            next_s = _trim_boundary_sentence(suffix, from_end=False, max_chars=140)
            if next_s:
                seam_bits.append(f'resumes after span: "{next_s}"')
        if seam_bits:
            span_ctx_parts.append("Boundary continuity only (never repeat seam text): " + " | ".join(seam_bits))

    span_ctx_parts.append(
        f"Write ONLY the replacement {'paragraph' if is_single_para else 'section'} "
        f"(~{span_tw} words, {'one tight paragraph' if is_single_para else 'matching structure'})."
    )

    if eff_facts and eff_facts.strip():
        heavy_span_input = eff_facts.strip()
        heavy_span_kind = "sparse_notes"
    elif preserve_draft_mode:
        heavy_span_input = (original_span or "").strip()
        heavy_span_kind = "ai_draft_rewrite"
    else:
        cleaned_orig = (original_span or "").strip()
        for ft in forbidden_terms or []:
            if ft and ft.strip():
                cleaned_orig = re.sub(rf"\b{re.escape(ft.strip())}\b", "", cleaned_orig, flags=re.IGNORECASE)
        cleaned_orig = re.sub(r"\s{2,}", " ", cleaned_orig).strip() or (original_span or "").strip()
        heavy_span_input = ensure_anchors_in_notes(
            cleaned_orig,
            strip_prose_to_choppy_notes(cleaned_orig, person=person),
        )
        heavy_span_kind = "sparse_notes"

    return heavy_span_input, heavy_span_kind, "\n\n".join(span_ctx_parts)


def _inject_control_lines(prompt_text: str, ctrl_lines: list[str]) -> str:
    """Inject POV/Audience/Tense/Goal/Register lines cleanly right before Facts:/Source draft:."""
    lines = [ln.strip() for ln in (ctrl_lines or []) if ln and ln.strip() and ln.strip() not in prompt_text]
    if not lines:
        return prompt_text
    block = "\n".join(lines)
    for anchor in ("\nFacts:\n", "\nSource draft:\n", "\nReplacement facts:\n", "\nPassage to rewrite:\n"):
        if anchor in prompt_text:
            return prompt_text.replace(anchor, f"\n{block}{anchor}", 1)
    return f"{block}\n{prompt_text}"


def _build_unmet_constraint_warnings(
    violations: list[str] | set[str] | None,
    *,
    person: str = "auto",
    audience: str = "auto",
    tense: str = "auto",
    fmt: str | None = None,
) -> list[str]:
    """Return clear actionable warnings whenever a requested POV/audience/tense constraint remains unmet."""
    vset = set(violations or ())
    out: list[str] = []
    if "person_mismatch" in vset:
        out.append(
            f"Requested POV constraint (person='{person}') remained unmet after retry (faithfulness.issues='person_mismatch'). "
            "Fix the specific pronoun span with a 1-4 word revise_in_voice(mode='atomic', replacements=[...]) micro-patch ($0 GPU cost, preserves voice cadence) instead of rewriting the sentence."
        )
    if "audience_mismatch" in vset:
        eff_aud = resolve_effective_audience(audience, fmt)
        out.append(
            f"Public audience constraint (audience='{eff_aud}') detected unprompted 'you'/'your' client-style address (faithfulness.issues='audience_mismatch'). "
            "Fix the specific 'your <noun>' / 'you' span with a 1-4 word revise_in_voice(mode='atomic', replacements=[...]) micro-patch ($0 GPU cost) instead of rewriting the sentence."
        )
    if "tense_mismatch" in vset:
        out.append(
            f"Requested tense constraint (tense='{tense}') remained unmet after retry (faithfulness.issues='tense_mismatch'). "
            "Fix the specific verb phrase (e.g. \"I've moved\" -> \"I moved\") with a 1-4 word revise_in_voice(mode='atomic', replacements=[...]) micro-patch ($0 GPU cost) instead of rewriting the sentence."
        )
    if "tense_clash" in vset:
        out.append(
            "Detected present-perfect + explicit past-time anchor tense clash (e.g. \"I've bought ... 6 years ago\"; faithfulness.issues='tense_clash'). "
            "Fix the specific verb phrase with a 1-4 word revise_in_voice(mode='atomic', replacements=[...]) micro-patch ($0 GPU cost) instead of rewriting the sentence."
        )
    return out


def _resolve_prompt_and_mode(
    *,
    is_v2_translator: bool = False,
    recipe_version: str = PROSODE_V3_RECIPE,
    mode: str,
    source_text: str | None,
    facts: str | None,
    prompt: str | None,
    voice_description: str,
    target_words: int | None,
    fmt: str,
    context: str | None,
    glossary: dict[str, str] | list[str] | str | None = None,
    fallback_format: str = "post",
    person: str = "auto",
) -> tuple[str, str, str, str, int]:
    """Build the exact prompt matching the adapter recipe & request mode.

    - `human_faithful_v3` (default): Information-Bottleneck routing. Innately infers structure
      (tagline, title, subtitle, email, or prose) from the input when `fmt="auto"`, strips any
      full prose `source_text` down to choppy lossless shorthand notes (100% anchors preserved,
      no arbitrary bullet cap), and attaches optional `glossary` term clarifications so ZERO AI
      syntax ever enters the voice LoRA's KV cache.
    - `translator_1to1_d_plus_v1` (v2): Preserved for backwards compatibility with existing v2 adapters.
    - `v1_legacy`: Preserved for legacy v1 sparse-note adapters.
    """
    norm_mode = (mode or "auto").strip().lower()
    if norm_mode not in ALLOWED_INFER_MODES and norm_mode != "notes":
        raise ValueError(f"Unsupported mode '{mode}'. Use one of: {', '.join(ALLOWED_INFER_MODES)}.")

    eff_source = (source_text or "").strip() or None
    eff_facts = (facts or "").strip() or None
    eff_prompt = (prompt or "").strip() or None

    if eff_prompt:
        audit_src = eff_source or eff_facts or eff_prompt
        tw = int(target_words) if (target_words and int(target_words) > 0) else max(4, effective_word_count(audit_src))
        return eff_prompt, "raw_prompt", audit_src, eff_facts or eff_prompt, tw

    if not (eff_source or eff_facts):
        raise ValueError("Provide at least one of 'source_text', 'draft', 'facts', or 'prompt'.")

    eff_recipe = recipe_version
    if not eff_recipe:
        eff_recipe = V2_TRANSLATOR_RECIPE if is_v2_translator else "v1_legacy"

    audit_preview = eff_source or eff_facts or ""
    eff_voice_desc = voice_description
    if (is_cjk_heavy(audit_preview) or is_likely_non_english(audit_preview)) and "same language" not in (eff_voice_desc or "").lower():
        eff_voice_desc = f"{(eff_voice_desc or '').strip()} (write in the same language as Notes)".strip()
    struct = infer_input_structure(
        audit_preview,
        requested_format=fmt,
        fallback_format=fallback_format,
        target_words=target_words,
    )
    eff_fmt = struct["format"]
    structure_hint = struct["structure_hint"]

    if eff_recipe in MODERN_FAITHFUL_RECIPES:
        audit_src = eff_source or eff_facts or ""
        choppy_notes = strip_prose_to_choppy_notes(audit_src, person=person)
        tw = struct["target_words"]
        built = build_prompt(
            facts=choppy_notes,
            voice=eff_voice_desc,
            target_words=tw,
            fmt=eff_fmt,
            context=context,
            glossary=glossary,
            structure_hint=structure_hint,
        )
        return built, "human_faithful_v3", audit_src, choppy_notes, tw

    if eff_recipe == V2_TRANSLATOR_RECIPE or is_v2_translator:
        if norm_mode == "translate":
            use_translate = True
        elif norm_mode in ("facts", "notes"):
            use_translate = False
        else:
            if eff_source:
                use_translate = True
            else:
                use_translate = not _looks_like_bullet_list(eff_facts or "")

        if use_translate:
            src_body = eff_source or eff_facts or ""
            tw = int(target_words) if (target_words and int(target_words) > 0) else max(4, effective_word_count(src_body))
            built = build_translate_prompt(
                source_draft=src_body,
                voice=eff_voice_desc,
                target_words=tw,
                fmt=eff_fmt,
                context=context,
                glossary=glossary,
                structure_hint=structure_hint,
            )
            return built, "translate", src_body, src_body, tw

        facts_body = eff_facts or eff_source or ""
        tw = (
            int(target_words)
            if (target_words and int(target_words) > 0)
            else max(12 if struct["is_short_copy"] else 40, int(round(effective_word_count(facts_body) * 1.25)))
        )
        built = build_telegraphic_prompt(
            facts=facts_body,
            voice=eff_voice_desc,
            target_words=tw,
            fmt=eff_fmt,
            context=context,
            glossary=glossary,
            structure_hint=structure_hint,
        )
        audit_src = eff_source or facts_body
        return built, "facts", audit_src, facts_body, tw

    # Legacy v1 sparse-note adapter fallback
    facts_body = eff_facts or eff_source or ""
    tw = int(target_words) if (target_words and int(target_words) > 0) else (
        max(4, effective_word_count(eff_source)) if eff_source else 140
    )
    built = build_prompt(
        facts=facts_body,
        voice=eff_voice_desc,
        target_words=tw,
        fmt=eff_fmt,
        context=context,
        glossary=glossary,
        structure_hint=structure_hint,
    )
    audit_src = eff_source or facts_body
    return built, "legacy_v1", audit_src, facts_body, tw


_VERBATIM_NEG_PREFIX_RE = re.compile(
    r"(?:^|\s)(?:not|never|no|don't|doesn't|didn't|isn't|aren't|wasn't|weren't|won't|can't|cannot|without|neither|nor|hardly|rarely)\s+$"
)


def _normalize_verbatim_unit(text: str) -> str:
    """Normalize text for exact-verbatim NLI bypass (lowercase, strip bullet prefixes, collapse spaces, strip trailing punct)."""
    lines: list[str] = []
    for ln in (text or "").splitlines():
        s = re.sub(r"^\s*(?:[-*\u2022]|\d+[.)])\s+", "", ln).strip()
        if s:
            lines.append(s)
    joined = " ".join(lines).lower()
    joined = (
        joined.replace("\u2019", "'")
        .replace("\u2018", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
    )
    joined = re.sub(r"\s+", " ", joined).strip()
    joined = re.sub(r"[.!?;:,。！？；：、]+$", "", joined).strip()
    return joined


def _is_exact_verbatim_source_match(sentence: str, source_text: str) -> bool:
    """Return True when normalized sentence (>=12 chars) matches source_text or any source bullet/sentence verbatim."""
    norm_s = _normalize_verbatim_unit(sentence)
    if len(norm_s) < 12:
        return False

    def _safe_substr(needle: str, haystack: str) -> bool:
        start = 0
        while True:
            pos = haystack.find(needle, start)
            if pos == -1:
                return False
            end = pos + len(needle)
            left_ok = pos == 0 or not haystack[pos - 1].isalnum()
            right_ok = end == len(haystack) or not haystack[end].isalnum()
            neg_before = bool(_VERBATIM_NEG_PREFIX_RE.search(haystack[max(0, pos - 24) : pos]))
            if left_ok and right_ok and not neg_before:
                return True
            start = pos + 1

    norm_src = _normalize_verbatim_unit(source_text)
    if norm_src and _safe_substr(norm_s, norm_src):
        return True

    for ln in (source_text or "").splitlines():
        clean_ln = re.sub(r"^\s*(?:[-*\u2022]|\d+[.)])\s+", "", ln).strip()
        if not clean_ln:
            continue
        norm_ln = _normalize_verbatim_unit(clean_ln)
        if norm_s == norm_ln or (norm_ln and _safe_substr(norm_s, norm_ln)):
            return True
        for sub_s in split_sentences(clean_ln):
            norm_sub = _normalize_verbatim_unit(sub_s)
            if norm_s == norm_sub or (norm_sub and _safe_substr(norm_s, norm_sub)):
                return True
    return False


def is_warm_inference() -> bool:
    return os.environ.get("WARM_INFERENCE", "false").strip().lower() in ("1", "true", "yes")


def get_auto_stop_interval() -> int:
    if is_warm_inference():
        return 0
    raw = os.environ.get("DAYTONA_AUTO_STOP_INTERVAL", "5").strip()
    try:
        return max(1, int(raw))
    except ValueError:
        return 5


def get_sandbox_id() -> str:
    return (
        os.environ.get("DAYTONA_SANDBOX_ID")
        or os.environ.get("HOSTNAME")
        or "local-sandbox"
    ).strip()


# ==============================================================================
# 1. CLOUDFLARE R2 -> LOCAL SSD ADAPTER CACHE
# ==============================================================================

def _has_r2_credentials() -> bool:
    return bool(
        os.environ.get("R2_ACCOUNT_ID", "").strip()
        and os.environ.get("R2_ACCESS_KEY_ID", "").strip()
        and os.environ.get("R2_SECRET_ACCESS_KEY", "").strip()
    )


def _make_r2_client() -> tuple[Any, str]:
    import boto3
    from botocore.config import Config

    acct = os.environ.get("R2_ACCOUNT_ID", "").strip()
    bucket = (os.environ.get("R2_BUCKET") or DEFAULT_R2_BUCKET).strip()
    ak = os.environ.get("R2_ACCESS_KEY_ID", "").strip()
    sk = os.environ.get("R2_SECRET_ACCESS_KEY", "").strip()
    if not (acct and bucket and ak and sk):
        raise RuntimeError(
            "Missing R2 credentials (R2_ACCOUNT_ID, R2_ACCESS_KEY_ID, R2_SECRET_ACCESS_KEY, R2_BUCKET)."
        )
    s3 = boto3.client(
        "s3",
        endpoint_url=f"https://{acct}.r2.cloudflarestorage.com",
        aws_access_key_id=ak,
        aws_secret_access_key=sk,
        region_name="auto",
        config=Config(
            signature_version="s3v4",
            connect_timeout=8,
            read_timeout=20,
            max_pool_connections=16,
            retries={"max_attempts": 3, "mode": "standard"},
        ),
    )
    return s3, bucket


def _download_r2_object_maybe_split(s3: Any, bucket: str, key: str) -> bytes:
    """Download an R2 object, transparently falling back to `.part0`, `.part1`, ... if split (>300 MiB)."""
    clean_key = key.lstrip("/")
    try:
        return s3.get_object(Bucket=bucket, Key=clean_key)["Body"].read()
    except Exception:
        parts: list[bytes] = []
        idx = 0
        while idx < 32:
            try:
                chunk = s3.get_object(Bucket=bucket, Key=f"{clean_key}.part{idx}")["Body"].read()
                parts.append(chunk)
                idx += 1
            except Exception:
                if idx == 0:
                    raise
                break
        return b"".join(parts)


def _safe_extract_tar(raw_bytes: bytes, dest_dir: Path) -> None:
    dest_resolved = dest_dir.resolve()
    with tarfile.open(fileobj=io.BytesIO(raw_bytes), mode="r:*") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            target = (dest_dir / Path(member.name).name).resolve()
            if not str(target).startswith(str(dest_resolved)):
                continue
            extracted = tf.extractfile(member)
            if extracted is not None:
                target.write_bytes(extracted.read())


def _safe_extract_zip(raw_bytes: bytes, dest_dir: Path) -> None:
    dest_resolved = dest_dir.resolve()
    with zipfile.ZipFile(io.BytesIO(raw_bytes), mode="r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            target = (dest_dir / Path(info.filename).name).resolve()
            if not str(target).startswith(str(dest_resolved)):
                continue
            target.write_bytes(zf.read(info))


def _evict_lru_adapters_if_needed(root: Path, protected: Path) -> None:
    """Keep unpacked local SSD adapter cache bounded on compact 60GB disks."""
    try:
        max_cached = int(os.environ.get("PROSODE_MAX_CACHED_ADAPTERS", "60"))
    except ValueError:
        max_cached = 60
    if max_cached <= 0 or not root.is_dir():
        return
    try:
        entries: list[tuple[float, Path]] = []
        prot_resolved = protected.resolve()
        for voice_dir in root.iterdir():
            if not voice_dir.is_dir():
                continue
            for sub in voice_dir.iterdir():
                if not sub.is_dir() or sub.name.startswith(".tmp_"):
                    continue
                if sub.resolve() == prot_resolved:
                    continue
                marker = sub / ".last_used"
                try:
                    ts = marker.stat().st_mtime if marker.is_file() else sub.stat().st_mtime
                except OSError:
                    ts = 0.0
                entries.append((ts, sub))
        # Keep (max_cached - 1) oldest entries alongside `protected`
        overflow = len(entries) - max(1, max_cached - 1)
        if overflow > 0:
            entries.sort(key=lambda item: item[0])
            for _, victim in entries[:overflow]:
                shutil.rmtree(victim, ignore_errors=True)
    except Exception:
        pass


def _parallel_hf_download_heavy(repo_id: str, out_dir: Path, hf_tok: str | None, max_workers: int = 24) -> str:
    """Download a multi-shard HF repo via pure-C `curl | dd` HTTP/2 Range-GET pipelines.

    Eliminates Python GIL / in-process TLS ceiling (~346 MB/s -> up to 2.17 GB/s on fast 25 Gbps
    Daytona RTX PRO 6000 hosts, while keeping concurrency tuned at 24 streams to avoid TCP collapse
    on capped 400-600 MB/s nodes). Automatically falls back to `urllib` if `curl`/`dd` are unavailable.
    """
    import concurrent.futures
    from huggingface_hub import snapshot_download

    os.environ["HF_HUB_DISABLE_XET"] = "1"
    out_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id,
        local_dir=str(out_dir),
        token=hf_tok,
        allow_patterns=["*.json", "vocab.json", "merges.txt", "tokenizer*"],
        max_workers=8,
    )
    idx_file = out_dir / "model.safetensors.index.json"
    if not idx_file.is_file():
        return snapshot_download(
            repo_id,
            local_dir=str(out_dir),
            token=hf_tok,
            allow_patterns=["*.safetensors", "*.json", "tokenizer*", "vocab*", "merges*"],
            max_workers=16,
        )
    idx_data = json.loads(idx_file.read_text(encoding="utf-8"))
    shard_names = sorted(set((idx_data.get("weight_map") or {}).values()))
    hdrs = {"Authorization": f"Bearer {hf_tok}"} if hf_tok else {}

    def _resolve_shard(sname: str) -> tuple[str, str, int]:
        u = f"https://huggingface.co/{repo_id}/resolve/main/{sname}"
        req = urllib.request.Request(u, headers=hdrs, method="HEAD")
        with urllib.request.urlopen(req, timeout=30) as resp:
            return sname, resp.geturl(), int(resp.headers.get("Content-Length", 0))

    with concurrent.futures.ThreadPoolExecutor(max_workers=min(16, max(1, len(shard_names)))) as ex:
        shard_meta = list(ex.map(_resolve_shard, shard_names))

    # Sort largest shards first so the 3.65 GB shard finishes with minimal tail latency
    shard_meta.sort(key=lambda item: item[2], reverse=True)
    eff_workers = int(os.environ.get("PROSODE_HEAVY_DL_WORKERS", str(max_workers)) or max_workers)
    use_curl = bool(shutil.which("curl") and shutil.which("dd") and shutil.which("bash"))

    if use_curl:
        tasks: list[tuple[str, Path, int, int]] = []
        for sname, cdn_url, sz in shard_meta:
            fp = out_dir / sname
            if fp.is_file() and fp.stat().st_size == sz and sz > 0:
                continue
            with open(fp, "wb") as f:
                f.truncate(sz)
            n_splits = 3 if sz > 3_000_000_000 else (2 if sz > 1_000_000_000 else 1)
            part_sz = (sz + n_splits - 1) // n_splits
            for i in range(n_splits):
                s = i * part_sz
                if s >= sz:
                    break
                e = min(sz - 1, s + part_sz - 1)
                tasks.append((cdn_url, fp, s, e))

        def _dl_range_curl(t: tuple[str, Path, int, int]) -> int:
            cdn_url, fp, start, end = t
            expected = end - start + 1
            bash_script = (
                'set -o pipefail; '
                'curl -sS --fail --connect-timeout 15 --max-time 300 '
                '-w "%{stderr}%{size_download}" '
                f'-r {start}-{end} "$1" '
                f'| dd of="$2" bs=4M oflag=seek_bytes seek={start} conv=notrunc status=none'
            )
            for attempt in range(4):
                proc = subprocess.run(
                    ["bash", "-c", bash_script, "_", cdn_url, str(fp)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                    timeout=320,
                )
                stderr_txt = (proc.stderr or b"").decode("utf-8", "ignore").strip()
                got_bytes = 0
                if stderr_txt:
                    last_tok = stderr_txt.splitlines()[-1].strip()
                    if last_tok.isdigit():
                        got_bytes = int(last_tok)
                if proc.returncode == 0 and got_bytes == expected:
                    return expected
                if attempt == 3:
                    raise RuntimeError(
                        f"curl|dd failed {fp.name} {start}-{end}: rc={proc.returncode} "
                        f"got={got_bytes}/{expected} err={stderr_txt[:200]}"
                    )
                time.sleep(1.0 * (attempt + 1))
            return 0

        if tasks:
            with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, eff_workers)) as ex:
                sum(ex.map(_dl_range_curl, tasks))
    else:
        chunk_bytes = 32 * 1024 * 1024
        py_tasks: list[tuple[str, Path, int, int]] = []
        for sname, cdn_url, sz in shard_meta:
            fp = out_dir / sname
            if fp.is_file() and fp.stat().st_size == sz and sz > 0:
                continue
            with open(fp, "wb") as f:
                f.truncate(sz)
            for start in range(0, sz, chunk_bytes):
                py_tasks.append((cdn_url, fp, start, min(sz - 1, start + chunk_bytes - 1)))

        def _dl_chunk(t: tuple[str, Path, int, int]) -> int:
            cdn_url, fp, start, end = t
            for attempt in range(4):
                try:
                    req = urllib.request.Request(cdn_url, headers={"Range": f"bytes={start}-{end}"})
                    with urllib.request.urlopen(req, timeout=60) as resp:
                        buf = resp.read()
                    if len(buf) != (end - start + 1):
                        raise OSError(f"Short read {len(buf)} != {end - start + 1}")
                    fd = os.open(str(fp), os.O_WRONLY)
                    try:
                        os.pwrite(fd, buf, start)
                    finally:
                        os.close(fd)
                    return len(buf)
                except Exception:
                    if attempt == 3:
                        raise
                    time.sleep(1.2 * (attempt + 1))
            return 0

        if py_tasks:
            with concurrent.futures.ThreadPoolExecutor(max_workers=48) as ex:
                sum(ex.map(_dl_chunk, py_tasks))
    shutil.rmtree(out_dir / ".cache", ignore_errors=True)
    return str(out_dir)


def download_adapter_to_ssd(
    voice_id: str,
    adapter_key: str,
    *,
    adapter_url: str | None = None,
    cache_root: Path | None = None,
) -> tuple[Path, float]:
    """Download & unpack a LoRA adapter from R2 (or signed URL) to local SSD cache."""
    root = cache_root or LOCAL_ADAPTER_CACHE
    safe_vid = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in voice_id)[:64] or "voice"
    cache_id = adapter_key or adapter_url or "default"
    key_hash = hashlib.sha256(cache_id.encode("utf-8")).hexdigest()[:12]
    target_dir = root / safe_vid / key_hash

    if (target_dir / "adapter_config.json").is_file() and (target_dir / "adapter_model.safetensors").is_file():
        try:
            (target_dir / ".last_used").touch()
        except OSError:
            pass
        return target_dir, 0.0

    # Local path passthrough (handy for local smoke testing)
    if adapter_key and Path(adapter_key).is_dir() and (Path(adapter_key) / "adapter_config.json").is_file():
        return Path(adapter_key), 0.0

    t0 = time.perf_counter()
    staging = root / safe_vid / f".tmp_{key_hash}_{uuid.uuid4().hex[:8]}"
    staging.mkdir(parents=True, exist_ok=True)
    try:
        if adapter_url:
            req = urllib.request.Request(adapter_url, headers={"User-Agent": "prosode-daytona-infer/1.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                raw = resp.read()
            if adapter_url.lower().endswith(".zip") or raw[:2] == b"PK":
                _safe_extract_zip(raw, staging)
            else:
                _safe_extract_tar(raw, staging)
        else:
            from boto3.s3.transfer import TransferConfig

            s3, bucket = _make_r2_client()
            key = adapter_key.lstrip("/")
            xfer_cfg = TransferConfig(
                multipart_threshold=8 * 1024 * 1024,
                multipart_chunksize=16 * 1024 * 1024,
                max_concurrency=8,
                use_threads=True,
            )
            if key.endswith(".tar.gz") or key.endswith(".tgz"):
                arc_path = staging / "_adapter.tar.gz"
                s3.download_file(bucket, key, str(arc_path), Config=xfer_cfg)
                with tarfile.open(str(arc_path), mode="r:*") as tf:
                    dest_resolved = staging.resolve()
                    for member in tf.getmembers():
                        if not member.isfile():
                            continue
                        target = (staging / Path(member.name).name).resolve()
                        if not str(target).startswith(str(dest_resolved)):
                            continue
                        extracted = tf.extractfile(member)
                        if extracted is not None:
                            target.write_bytes(extracted.read())
                arc_path.unlink(missing_ok=True)
            elif key.endswith(".zip"):
                arc_path = staging / "_adapter.zip"
                s3.download_file(bucket, key, str(arc_path), Config=xfer_cfg)
                _safe_extract_zip(arc_path.read_bytes(), staging)
                arc_path.unlink(missing_ok=True)
            else:
                prefix = key.rstrip("/")
                for fname in ("adapter_config.json", "adapter_model.safetensors", "prosode_meta.json"):
                    try:
                        raw = s3.get_object(Bucket=bucket, Key=f"{prefix}/{fname}")["Body"].read()
                        (staging / fname).write_bytes(raw)
                    except Exception:
                        if fname != "prosode_meta.json":
                            raise

        if not (staging / "adapter_config.json").is_file() or not (staging / "adapter_model.safetensors").is_file():
            raise RuntimeError(
                f"Adapter '{cache_id}' missing required adapter_config.json or adapter_model.safetensors."
            )

        if target_dir.exists():
            shutil.rmtree(target_dir, ignore_errors=True)
        target_dir.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(staging), str(target_dir))
        try:
            (target_dir / ".last_used").touch()
        except OSError:
            pass
        _evict_lru_adapters_if_needed(root, target_dir)
    finally:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)

    load_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return target_dir, load_ms


# ==============================================================================
# 2. MULTI-LORA INFERENCE ENGINE (vLLM PRIMARY + TRANSFORMERS/PEFT FALLBACK)
# ==============================================================================

class DaytonaInferenceEngine:
    """Multi-LoRA GPU inference engine enforcing Law 1, Law 4 (damp=0.0), 32k context & K=2 guards."""

    def __init__(self, base_model: str | None = None, preferred_backend: str | None = None) -> None:
        raw_base = (base_model or os.environ.get("PROSODE_BASE_MODEL", DEFAULT_BASE_MODEL)).strip()
        self.heavy_mode = (
            os.environ.get("PROSODE_HEAVY_MODE", "false").strip().lower() in ("1", "true", "yes")
            or "prosode-heavy" in raw_base.lower()
            or "35b-a3b" in raw_base.lower()
        )
        self.base_model = raw_base if self.heavy_mode else validate_pure_base_model(raw_base)
        self._think_end_id: int | None = None
        self.preferred_backend = (
            preferred_backend or os.environ.get("PROSODE_INFER_BACKEND", "auto")
        ).strip().lower()
        self.backend: str = "uninitialized"
        self.tokenizer: Any = None
        self.vllm_engine: Any = None
        self.hf_model: Any = None
        self.logit_bias: dict[int, float] = {}
        self.logits_processor: Any = None
        self._init_lock = asyncio.Lock()
        self._load_task: asyncio.Task[None] | None = None
        self._adapter_locks: dict[str, asyncio.Lock] = {}
        self._lora_id_map: dict[str, int] = {}
        self._loaded_peft_adapters: set[str] = set()
        self._served_requests = 0
        self._startup_ms: float | None = None
        self.max_model_len: int = MAX_MODEL_LEN
        # llama.cpp backend: a running llama-server with the 4-bit base model and voices as GGUF LoRAs
        self.llamacpp_url = os.environ.get("PROSODE_LLAMACPP_URL", "http://127.0.0.1:8080").rstrip("/")
        self._llamacpp_lora_ids: dict[str, int] = {}
        # Lightweight GPU-batched NLI Semantic Faithfulness Reranker (~288MB VRAM, ~10-20ms)
        self.enable_nli_guard = (
            os.environ.get("PROSODE_ENABLE_NLI_GUARD", "true").strip().lower() not in ("0", "false", "no")
        )
        self.nli_model_id = (os.environ.get("PROSODE_NLI_MODEL") or DEFAULT_NLI_MODEL).strip()
        self.nli_tokenizer: Any = None
        self.nli_model: Any = None
        self._nli_label_map: tuple[int, int, int] = (0, 1, 2)  # (contradiction, entailment, neutral)
        self._nli_lock = asyncio.Lock()
        self._nli_task: asyncio.Task[None] | None = None
        self._nli_failed = False
        # Lazy-loaded multilingual NLI judge (mDeBERTa-v3-base-mnli-xnli) — 0ms impact on English cold start;
        # loads on-demand in ~2s onto GPU on the first French/Spanish/German/etc. request!
        self.multilingual_nli_model_id = (
            os.environ.get("PROSODE_MULTILINGUAL_NLI_MODEL") or DEFAULT_MULTILINGUAL_NLI_MODEL
        ).strip()
        self.mnli_tokenizer: Any = None
        self.mnli_model: Any = None
        self._mnli_label_map: tuple[int, int, int] = (2, 0, 1)  # resolved dynamically from config.id2label
        self._mnli_lock = asyncio.Lock()
        self._mnli_failed = False
        self._engine_dead = False
        self._load_error: str | None = None
        self.humanbase_active: bool = False
        self.humanbase_r2_key: str | None = None

    @property
    def ready(self) -> bool:
        if self._engine_dead:
            return False
        if self.backend == "vllm":
            if self.vllm_engine is None:
                return False
            if bool(getattr(self.vllm_engine, "errored", False)):
                self._engine_dead = True
                return False
            return True
        if self.backend == "llamacpp":
            return True
        return self.backend == "transformers" and self.hf_model is not None

    def _budget_new_tokens(self, max_tokens: int) -> int:
        if self.backend == "llamacpp":
            return min(int(max_tokens), max(1, self.max_model_len // 2))
        return int(max_tokens)

    @staticmethod
    def _is_fatal_engine_error(exc: BaseException) -> bool:
        cls_name = type(exc).__name__.lower()
        msg = str(exc or "").lower()
        fatal_markers = (
            "enginedeaderror",
            "enginecoreerror",
            "outofmemoryerror",
            "cuda out of memory",
            "cuda error",
            "cublas",
            "worker died",
            "engine died",
            "background loop has errored",
            "illegal memory access",
        )
        return any(m in cls_name or m in msg for m in fatal_markers)

    def mark_engine_dead(self, reason: str) -> None:
        self._engine_dead = True
        self.backend = "unloaded"
        self.vllm_engine = None
        print(f"[{SERVICE_NAME}] FATAL engine error — marking unhealthy for sandbox replacement: {reason[:300]}", flush=True)

    @property
    def nli_ready(self) -> bool:
        return self.nli_model is not None and self.nli_tokenizer is not None

    @property
    def mnli_ready(self) -> bool:
        return self.mnli_model is not None and self.mnli_tokenizer is not None

    def trigger_background_load(self) -> None:
        """Start loading model weights asynchronously without blocking the caller."""
        if self.ready:
            self.trigger_nli_background_load()
            return
        if self._load_task is None or self._load_task.done():
            self._load_task = asyncio.create_task(self.ensure_loaded())

    def trigger_nli_background_load(self) -> None:
        """Start loading the lightweight NLI judge in the background after the base model is ready."""
        if not self.enable_nli_guard or self.nli_ready or self._nli_failed:
            return
        if self._nli_task is None or self._nli_task.done():
            try:
                self._nli_task = asyncio.create_task(self._ensure_nli_loaded())
            except RuntimeError:
                pass

    def _get_lora_int_id(self, adapter_key: str) -> int:
        if adapter_key not in self._lora_id_map:
            digest = int(hashlib.sha256(adapter_key.encode("utf-8")).hexdigest()[:8], 16)
            self._lora_id_map[adapter_key] = max(1, digest & 0x7FFFFFFF)
        return self._lora_id_map[adapter_key]

    async def ensure_loaded(self) -> None:
        if self.ready:
            self.trigger_nli_background_load()
            return
        async with self._init_lock:
            if self.ready:
                self.trigger_nli_background_load()
                return
            try:
                await asyncio.to_thread(self._load_sync)
                self._load_error = None
            except Exception as exc:
                self._load_error = f"{type(exc).__name__}: {exc}"[:400]
                raise
        self.trigger_nli_background_load()

    async def _ensure_nli_loaded(self) -> None:
        if not self.enable_nli_guard or self.nli_ready or self._nli_failed:
            return
        async with self._nli_lock:
            if self.nli_ready or self._nli_failed:
                return
            await asyncio.to_thread(self._load_nli_sync)

    def _load_nli_sync(self) -> None:
        """Load the lightweight NLI faithfulness judge (~288MB fp16) with graceful fallback."""
        if not self.enable_nli_guard or self.nli_ready or self._nli_failed:
            return
        try:
            import torch
            import torch.nn.functional as F
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            allow_cpu = os.environ.get("PROSODE_NLI_ALLOW_CPU", "false").strip().lower() in ("1", "true", "yes")
            use_cuda = torch.cuda.is_available()
            if not use_cuda and not allow_cpu:
                self._nli_failed = True
                return

            t0 = time.perf_counter()
            try:
                tok = AutoTokenizer.from_pretrained(self.nli_model_id, local_files_only=True)
                mdl = AutoModelForSequenceClassification.from_pretrained(
                    self.nli_model_id,
                    dtype=(torch.float16 if use_cuda else torch.float32),
                    local_files_only=True,
                )
            except Exception:
                tok = AutoTokenizer.from_pretrained(self.nli_model_id)
                mdl = AutoModelForSequenceClassification.from_pretrained(
                    self.nli_model_id,
                    dtype=(torch.float16 if use_cuda else torch.float32),
                )
            device = "cuda" if use_cuda else "cpu"
            mdl = mdl.to(device).eval()

            id2label = {int(k): str(v).lower() for k, v in getattr(mdl.config, "id2label", {}).items()}
            con_idx = next((i for i, lbl in id2label.items() if "contra" in lbl), 0)
            ent_idx = next((i for i, lbl in id2label.items() if "entail" in lbl), 1)
            neu_idx = next((i for i, lbl in id2label.items() if "neut" in lbl), 2)

            # Warm up 1 tiny pair so first real request runs at steady-state ~10-20ms
            enc = tok(["A"], ["A"], return_tensors="pt", truncation=True, max_length=64).to(device)
            with torch.no_grad():
                _ = F.softmax(mdl(**enc).logits.float(), dim=-1)

            self.nli_tokenizer = tok
            self.nli_model = mdl
            self._nli_label_map = (con_idx, ent_idx, neu_idx)
            load_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            print(
                f"[{SERVICE_NAME}] NLI guard ready model={self.nli_model_id} device={device} "
                f"labels={id2label} load_ms={load_ms}",
                flush=True,
            )
        except Exception as exc:
            self._nli_failed = True
            print(f"[{SERVICE_NAME}] NLI guard unavailable ({exc}); continuing without NLI reranker.", flush=True)

    async def _ensure_mnli_loaded(self) -> None:
        if not self.enable_nli_guard or self.mnli_ready or self._mnli_failed or not self.multilingual_nli_model_id:
            return
        async with self._mnli_lock:
            if self.mnli_ready or self._mnli_failed:
                return
            await asyncio.to_thread(self._load_mnli_sync)

    def _load_mnli_sync(self) -> None:
        """Lazily load multilingual NLI judge (mDeBERTa-v3-base-mnli-xnli) on first non-English request."""
        if not self.enable_nli_guard or self.mnli_ready or self._mnli_failed or not self.multilingual_nli_model_id:
            return
        try:
            import torch
            import torch.nn.functional as F
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            allow_cpu = os.environ.get("PROSODE_NLI_ALLOW_CPU", "false").strip().lower() in ("1", "true", "yes")
            use_cuda = torch.cuda.is_available()
            if not use_cuda and not allow_cpu:
                self._mnli_failed = True
                return

            t0 = time.perf_counter()
            os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
            try:
                tok = AutoTokenizer.from_pretrained(self.multilingual_nli_model_id, local_files_only=True)
                mdl = AutoModelForSequenceClassification.from_pretrained(
                    self.multilingual_nli_model_id,
                    dtype=(torch.float16 if use_cuda else torch.float32),
                    local_files_only=True,
                )
            except Exception:
                tok = AutoTokenizer.from_pretrained(self.multilingual_nli_model_id)
                mdl = AutoModelForSequenceClassification.from_pretrained(
                    self.multilingual_nli_model_id,
                    dtype=(torch.float16 if use_cuda else torch.float32),
                )
            device = "cuda" if use_cuda else "cpu"
            mdl = mdl.to(device).eval()

            id2label = {int(k): str(v).lower() for k, v in getattr(mdl.config, "id2label", {}).items()}
            con_idx = next((i for i, lbl in id2label.items() if "contra" in lbl), 2)
            ent_idx = next((i for i, lbl in id2label.items() if "entail" in lbl), 0)
            neu_idx = next((i for i, lbl in id2label.items() if "neut" in lbl), 1)

            enc = tok(["Bonjour."], ["Bonjour."], return_tensors="pt", truncation=True, max_length=64).to(device)
            with torch.no_grad():
                _ = F.softmax(mdl(**enc).logits.float(), dim=-1)

            self.mnli_tokenizer = tok
            self.mnli_model = mdl
            self._mnli_label_map = (con_idx, ent_idx, neu_idx)
            load_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            print(
                f"[{SERVICE_NAME}] Multilingual NLI guard ready model={self.multilingual_nli_model_id} "
                f"device={device} labels={id2label} load_ms={load_ms}",
                flush=True,
            )
        except Exception as exc:
            self._mnli_failed = True
            print(f"[{SERVICE_NAME}] Multilingual NLI unavailable ({exc}); skipping NLI on non-English.", flush=True)

    @staticmethod
    def _select_nli_premise_window(premise: str, hypothesis: str, max_premise_words: int = 135) -> str:
        """Select the top matching 2-3 source sentences/bullets (~60-135 words) for a hypothesis sentence.

        nli-deberta-v3-small is trained on short SNLI/MNLI premises; feeding a 180-240w multi-fact
        wall of text causes spurious 0.98 contradiction scores on later verbatim sentences. Matching
        each hypothesis sentence to its best-overlapping source sentences keeps DeBERTa sharp and
        accurate on both medium (~100-240w) and long (>240w) documents.
        """
        words = premise.split()
        if effective_word_count(premise) <= 65:
            return premise
        # Prefer natural bullet lines / sentences from the source premise
        raw_lines = [ln.strip() for ln in premise.splitlines() if ln.strip()]
        units: list[str] = []
        for ln in raw_lines:
            ln_sents = split_sentences(ln)
            if ln_sents:
                units.extend(ln_sents)
            else:
                units.append(ln)
        if len(units) <= 2:
            if len(words) <= max_premise_words:
                return premise
            # Fallback to overlapping 85-word chunks for single-wall-of-text sources
            units = []
            for start in range(0, len(words), 65):
                ch = " ".join(words[start : start + 90])
                if ch:
                    units.append(ch)
                if start + 90 >= len(words):
                    break
        hyp_low = _cleanroom_mod._split_cjk_latin_boundaries(hypothesis or "").lower()
        hyp_tokens = {
            w
            for w in re.findall(r"[^\W_]+(?:[-'_/][^\W_]+)*", hyp_low)
            if len(w) >= 3
        }
        if is_cjk_heavy(hyp_low):
            for run in re.findall(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff]{2,}", hyp_low):
                for j in range(len(run) - 1):
                    hyp_tokens.add(run[j : j + 2])
        hyp_nums = set(re.findall(r"\d+(?:[.,]\d+)*", hyp_low))
        if not hyp_tokens:
            return " ".join(words[:max_premise_words])
        scored: list[tuple[int, int, str]] = []
        for idx, unit in enumerate(units):
            u_low = _cleanroom_mod._split_cjk_latin_boundaries(unit).lower()
            overlap = sum(2 if ("-" in tok or "_" in tok or "/" in tok) else 1 for tok in hyp_tokens if tok in u_low)
            overlap += sum(3 for n in hyp_nums if n in u_low)
            scored.append((overlap, -idx, unit))
        scored.sort(reverse=True)
        picked_indices: list[int] = []
        total_w = 0
        for ov, neg_idx, unit in scored:
            if picked_indices and ov == 0:
                break
            uw = effective_word_count(unit)
            if picked_indices and (total_w + uw > max_premise_words or len(picked_indices) >= 3):
                break
            picked_indices.append(-neg_idx)
            total_w += uw
        if not picked_indices:
            return " ".join(words[:max_premise_words])
        picked_indices.sort()
        return " ".join(units[i] for i in picked_indices)

    def _score_candidates_nli_sync(
        self,
        *,
        source_text: str,
        candidates: list[str],
        glossary: dict[str, str] | list[str] | str | None = None,
        prefer_strong_nli: bool = False,
    ) -> list[dict[str, Any]] | None:
        """Score all K candidates in GPU-batched forward pass(es) against source_text (+ glossary)."""
        if not candidates or not (source_text or "").strip():
            return None
        non_en = is_likely_non_english(source_text)
        nli_id_low = str(self.nli_model_id or "").lower()
        primary_is_multilingual = any(tag in nli_id_low for tag in ("mdeberta", "xnli", "multilingual"))
        if (non_en or prefer_strong_nli) and not primary_is_multilingual and self.mnli_ready:
            active_model = self.mnli_model
            active_tok = self.mnli_tokenizer
            active_label_map = self._mnli_label_map
        elif non_en and not primary_is_multilingual:
            return None
        else:
            if not self.nli_ready:
                if self.mnli_ready:
                    active_model = self.mnli_model
                    active_tok = self.mnli_tokenizer
                    active_label_map = self._mnli_label_map
                else:
                    return None
            else:
                active_model = self.nli_model
                active_tok = self.nli_tokenizer
                active_label_map = self._nli_label_map
        try:
            import torch
            import torch.nn.functional as F

            premise = (source_text or "").strip()
            glossary_txt = format_glossary_block(glossary) if glossary else ""
            if glossary_txt:
                premise = f"{premise}\n{glossary_txt}"
            premise_words = effective_word_count(premise)
            use_sentence_window = premise_words > 65

            pairs: list[tuple[str, str]] = []
            # Per candidate: (sent_start_idx, unit_count, full_pair_idx_or_None, unit_orig_indices)
            slices: list[tuple[int, int, int | None, list[int | None]]] = []
            for raw in candidates:
                cleaned = clean_generated_text(raw, source_text=source_text, single_paragraph=False).strip()
                if not cleaned:
                    slices.append((len(pairs), 0, None, []))
                    continue
                sents = [s for s in split_sentences(cleaned) if re.search(r"[^\W\d_]", s)]
                if not sents:
                    sents = [cleaned]
                # Score up to 24 sentences per candidate (evenly sampled across long docs)
                if len(sents) > 24:
                    sample_idxs = sorted({round(i * (len(sents) - 1) / 23) for i in range(24)})
                    sampled_items = [(i, sents[i]) for i in sample_idxs]
                else:
                    sampled_items = [(i, s) for i, s in enumerate(sents)]
                # Keep all sampled main sentences, plus hedged compound sub-clauses (capped at 12 extra)
                eval_units: list[tuple[str, int | None]] = [(s, idx) for idx, s in sampled_items]
                seen_units: set[str] = {s for _, s in sampled_items}
                extra_clauses = 0
                for _, s in sampled_items:
                    if extra_clauses >= 12:
                        break
                    sub_parts = [
                        p.strip()
                        for p in re.split(r",\s+(?:but|however|though|although|yet)\s+|;\s+", s, flags=re.IGNORECASE)
                        if len(p.strip().split()) >= 4
                    ]
                    if len(sub_parts) > 1:
                        for sp in sub_parts[:2]:
                            if sp not in seen_units and extra_clauses < 12:
                                seen_units.add(sp)
                                eval_units.append((sp, None))
                                extra_clauses += 1
                    # Also check trailing conjunctive action clauses (e.g. "... and fixed a few bugs with the old tool")
                    # so tacked-on invented claims don't hide inside an otherwise-entailed compound sentence.
                    if extra_clauses < 12:
                        conj_m = re.search(
                            r"(?:,?\s+and\s+)((?:fixed|added|removed|built|changed|updated|migrated|shipped|rewrote|dropped|cut|cleaned|improved|resolved|patched|rebuilt|created|launched|replaced|upgraded|reduced|increased)\b.+)$",
                            s,
                            flags=re.IGNORECASE,
                        )
                        if conj_m:
                            conj_clause = conj_m.group(1).strip()
                            if len(conj_clause.split()) >= 4 and conj_clause not in seen_units:
                                seen_units.add(conj_clause)
                                eval_units.append((conj_clause, None))
                                extra_clauses += 1
                s_start = len(pairs)
                unit_orig_indices: list[int | None] = []
                for unit_txt, orig_idx in eval_units:
                    win_premise = self._select_nli_premise_window(premise, unit_txt) if use_sentence_window else premise
                    pairs.append((win_premise, unit_txt))
                    unit_orig_indices.append(orig_idx)
                full_idx: int | None = None
                # Only run full-doc NLI pair on short sources/drafts where DeBERTa-small stays well-calibrated
                if len(sents) > 1 and premise_words <= 85 and effective_word_count(cleaned) <= 85:
                    full_idx = len(pairs)
                    pairs.append((premise, cleaned))
                slices.append((s_start, len(eval_units), full_idx, unit_orig_indices))

            if not pairs:
                return None

            device = next(active_model.parameters()).device
            con_idx, ent_idx, _ = active_label_map
            probs: list[list[float]] = []
            batch_size = 48
            with torch.no_grad():
                for start in range(0, len(pairs), batch_size):
                    chunk = pairs[start : start + batch_size]
                    enc = active_tok(
                        [p[0] for p in chunk],
                        [p[1] for p in chunk],
                        return_tensors="pt",
                        padding=True,
                        truncation=True,
                        max_length=512,
                    ).to(device)
                    probs.extend(F.softmax(active_model(**enc).logits.float(), dim=-1).cpu().tolist())
                    del enc

            out_scores: list[dict[str, Any]] = []
            for s_start, s_count, full_idx, unit_orig_indices in slices:
                if s_count == 0:
                    out_scores.append({
                        "contradiction_max": 0.0,
                        "entailment_mean": 0.0,
                        "unsupported_frac": 1.0,
                        "unsupported_sentences": [],
                    })
                    continue
                sent_probs = probs[s_start : s_start + s_count]
                unit_premises = [pairs[s_start + i][0] for i in range(s_count)]
                unit_texts = [pairs[s_start + i][1] for i in range(s_count)]
                # Exempt directly lexically grounded sentences ONLY when NLI does NOT detect contradiction
                # (prevents subject/object swaps, role swaps, or causality upgrades from bypassing NLI!).
                c_max = 0.0
                e_sum = 0.0
                unsup_count = 0
                unsup_sents: list[dict[str, Any]] = []
                for uprem, utxt, orig_idx, p in zip(unit_premises, unit_texts, unit_orig_indices, sent_probs):
                    if _is_exact_verbatim_source_match(utxt, premise):
                        e_sum += 1.0
                        continue
                    p_con = float(p[con_idx])
                    p_ent = float(p[ent_idx])
                    lex_grounded = sentence_lexically_grounded(utxt, premise)
                    if lex_grounded and p_con < 0.25:
                        e_sum += max(p_ent, 0.85)
                        continue
                    c_max = max(c_max, p_con)
                    e_sum += p_ent
                    if p_ent < 0.45 or p_con >= 0.45:
                        unsup_count += 1
                    if orig_idx is not None and effective_word_count(utxt) >= 5 and (p_con >= 0.45 or p_ent < 0.36):
                        unsup_sents.append({
                            "index": int(orig_idx),
                            "text": utxt,
                            "matched_source": uprem[:320],
                            "entailment": round(p_ent, 4),
                            "contradiction": round(p_con, 4),
                        })
                if full_idx is not None:
                    full_con = float(probs[full_idx][con_idx])
                    all_verbatim = all(_is_exact_verbatim_source_match(ut, premise) for ut in unit_texts)
                    if (not all_verbatim) and (
                        full_con >= 0.45 or not all(sentence_lexically_grounded(ut, premise) for ut in unit_texts)
                    ):
                        c_max = max(c_max, full_con)
                e_mean = e_sum / s_count
                unsup = unsup_count / s_count
                out_scores.append({
                    "contradiction_max": round(float(c_max), 4),
                    "entailment_mean": round(float(e_mean), 4),
                    "unsupported_frac": round(float(unsup), 4),
                    "unsupported_sentences": unsup_sents,
                })
            return out_scores
        except Exception as exc:
            print(f"[{SERVICE_NAME}] NLI scoring skipped: {exc}", flush=True)
            return None

    @staticmethod
    def _select_best_source_sentence(premise: str, hypothesis: str) -> str:
        """Select the single best-matching source sentence/bullet for reverse-NLI equivalence checks."""
        raw_lines = [ln.strip() for ln in (premise or "").splitlines() if ln.strip()]
        units: list[str] = []
        for ln in raw_lines:
            clean_ln = re.sub(r"^\s*[-*\u2022]\s+", "", ln).strip()
            ln_sents = split_sentences(clean_ln)
            if ln_sents:
                units.extend(ln_sents)
            elif clean_ln:
                units.append(clean_ln)
        if not units:
            return (premise or "").strip()
        if len(units) == 1:
            return units[0]
        hyp_low = _cleanroom_mod._split_cjk_latin_boundaries(hypothesis or "").lower()
        hyp_tokens = {
            w for w in re.findall(r"[^\W_]+(?:[-'_/][^\W_]+)*", hyp_low) if len(w) >= 3
        }
        if is_cjk_heavy(hyp_low):
            for run in re.findall(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff]{2,}", hyp_low):
                for j in range(len(run) - 1):
                    hyp_tokens.add(run[j : j + 2])
        hyp_nums = set(re.findall(r"\d+(?:[.,]\d+)*", hyp_low))
        best_u = units[0]
        best_score = (-1.0, 0)
        for idx, u in enumerate(units):
            u_low = _cleanroom_mod._split_cjk_latin_boundaries(u).lower()
            ov = sum(2.0 if ("-" in tok or "_" in tok or "/" in tok) else 1.0 for tok in hyp_tokens if tok in u_low)
            ov += sum(3.0 for n in hyp_nums if n in u_low)
            # Normalize slightly so a giant run-on line doesn't always beat a tight exact match
            norm_ov = ov / max(1.0, math.sqrt(max(effective_word_count(u), 4)))
            key = (norm_ov, -idx)
            if key > best_score:
                best_score = key
                best_u = u
        return best_u

    def _audit_winner_sentences_bidirectional_sync(
        self,
        *,
        source_text: str,
        draft_text: str,
        glossary: dict[str, str] | list[str] | str | None = None,
        context: str | None = None,
        prefer_strong_nli: bool = False,
    ) -> dict[str, Any] | None:
        """Run fast bidirectional per-sentence NLI audit on the winning draft (~15-30ms on H100).

        Forward pair: (matched_source_window -> output_sentence) catches invented claims, contradictions,
          subject/object swaps, and causal/modality upgrades.
        Reverse pair: (output_window_around_sentence -> best_matching_source_sentence) catches dropped
          qualifiers/caveats without penalizing splitting one long source sentence into two output sentences.
        """
        cleaned = (draft_text or "").strip()
        premise = (source_text or "").strip()
        if not cleaned or not premise:
            return None
        non_en = is_likely_non_english(premise)
        use_mnli = self.mnli_ready and (non_en or prefer_strong_nli)
        if use_mnli:
            active_model = self.mnli_model
            active_tok = self.mnli_tokenizer
            active_label_map = self._mnli_label_map
            judge_name = "mdeberta"
        elif self.nli_ready and not non_en:
            active_model = self.nli_model
            active_tok = self.nli_tokenizer
            active_label_map = self._nli_label_map
            judge_name = "deberta"
        elif self.mnli_ready:
            active_model = self.mnli_model
            active_tok = self.mnli_tokenizer
            active_label_map = self._mnli_label_map
            judge_name = "mdeberta"
        else:
            return None

        try:
            import torch
            import torch.nn.functional as F

            full_premise = premise
            glossary_txt = format_glossary_block(glossary) if glossary else ""
            if glossary_txt:
                full_premise = f"{full_premise}\n{glossary_txt}"

            sents = [s for s in split_sentences(cleaned) if re.search(r"[^\W\d_]", s)]
            if not sents:
                sents = [cleaned]
            if len(sents) > 24:
                sample_idxs = sorted({round(i * (len(sents) - 1) / 23) for i in range(24)})
                sampled = [(i, sents[i]) for i in sample_idxs]
            else:
                sampled = [(i, s) for i, s in enumerate(sents)]

            fwd_pairs: list[tuple[str, str]] = []
            rev_pairs: list[tuple[str, str]] = []
            meta_rows: list[tuple[int, str, str, str]] = []

            use_win = effective_word_count(full_premise) > 65
            for orig_idx, s_txt in sampled:
                win_prem = self._select_nli_premise_window(full_premise, s_txt, max_premise_words=115) if use_win else full_premise
                best_src = self._select_best_source_sentence(premise, s_txt)
                # Reverse premise includes neighboring output sentence(s) so splitting 1 source sentence into 2
                # crisp output sentences does not false-flag 'dropped_qualifier'.
                lo = max(0, orig_idx - 1)
                hi = min(len(sents), orig_idx + 2)
                cand_win = " ".join(sents[lo:hi])
                fwd_pairs.append((win_prem, s_txt))
                rev_pairs.append((cand_win, best_src))
                meta_rows.append((orig_idx, s_txt, win_prem, best_src))

            all_pairs = fwd_pairs + rev_pairs
            device = next(active_model.parameters()).device
            con_idx, ent_idx, _ = active_label_map
            probs: list[list[float]] = []
            batch_size = 48
            with torch.no_grad():
                for start in range(0, len(all_pairs), batch_size):
                    chunk = all_pairs[start : start + batch_size]
                    enc = active_tok(
                        [p[0] for p in chunk],
                        [p[1] for p in chunk],
                        return_tensors="pt",
                        padding=True,
                        truncation=True,
                        max_length=512,
                    ).to(device)
                    probs.extend(F.softmax(active_model(**enc).logits.float(), dim=-1).cpu().tolist())
                    del enc

            n_s = len(sampled)
            fwd_probs = probs[:n_s]
            rev_probs = probs[n_s:]

            audit_rows: list[dict[str, Any]] = []
            drift_rows: list[dict[str, Any]] = []

            for (orig_idx, s_txt, win_prem, best_src), fp, rp in zip(meta_rows, fwd_probs, rev_probs):
                if _is_exact_verbatim_source_match(s_txt, premise):
                    fwd_con = 0.0
                    fwd_ent = 1.0
                    rev_ent = 1.0
                    status = "grounded"
                    reason: str | None = None
                else:
                    fwd_con = float(fp[con_idx])
                    fwd_ent = float(fp[ent_idx])
                    rev_con = float(rp[con_idx])
                    rev_ent = float(rp[ent_idx])

                    mod_esc = detect_modality_escalation(best_src, s_txt) or detect_modality_escalation(win_prem, s_txt)
                    lex_ok = sentence_lexically_grounded(s_txt, win_prem) and fwd_con < 0.25 and (not mod_esc)
                    s_wc = effective_word_count(s_txt)
                    src_wc = effective_word_count(best_src)

                    status = "grounded"
                    reason = None
                    greet_pen, _ = detect_unprompted_email_greeting_bleed(
                        s_txt,
                        source_text=premise,
                        context=context or "",
                    )
                    if fwd_con >= 0.45:
                        status = "contradiction"
                        reason = "contradiction"
                    elif greet_pen > 0:
                        status = "unsupported"
                        reason = "unprompted_greeting"
                    elif mod_esc:
                        status = "drift"
                        reason = "modality_shift"
                    elif (not lex_ok) and s_wc >= 5 and fwd_ent < 0.36:
                        status = "unsupported"
                        reason = "unsupported_claim"
                    elif (not lex_ok) and s_wc >= 3 and fwd_ent < 0.15 and rev_ent < 0.15:
                        status = "unsupported"
                        reason = "unsupported_claim"
                    elif rev_con >= 0.55 and (not lex_ok):
                        status = "drift"
                        reason = "meaning_shift"
                    elif (not lex_ok) and src_wc >= 8 and s_wc >= 5 and rev_ent < 0.20 and fwd_ent < 0.65:
                        status = "drift"
                        reason = "dropped_qualifier"

                row: dict[str, Any] = {
                    "index": int(orig_idx),
                    "sentence": s_txt,
                    "matched_source": best_src[:320],
                    "status": status,
                    "entailment": round(fwd_ent, 4),
                    "contradiction": round(fwd_con, 4),
                    "reverse_entailment": round(rev_ent, 4),
                }
                if reason:
                    row["reason"] = reason
                audit_rows.append(row)
                if status != "grounded":
                    drift_rows.append(row)

            return {
                "judge": judge_name,
                "sentence_audit": audit_rows,
                "drift_sentences": drift_rows,
            }
        except Exception as exc:
            print(f"[{SERVICE_NAME}] Bidirectional sentence audit skipped: {exc}", flush=True)
            return None

    async def _audit_winner_sentences_bidirectional(
        self,
        *,
        source_text: str,
        draft_text: str,
        glossary: dict[str, str] | list[str] | str | None = None,
        context: str | None = None,
        prefer_strong_nli: bool = False,
    ) -> dict[str, Any] | None:
        if not self.enable_nli_guard or not (source_text or "").strip() or not (draft_text or "").strip():
            return None
        non_en = is_likely_non_english(source_text)
        if (non_en or prefer_strong_nli) and not self.mnli_ready and not self._mnli_failed:
            try:
                await asyncio.wait_for(self._ensure_mnli_loaded(), timeout=20.0)
            except Exception:
                pass
        return await asyncio.to_thread(
            self._audit_winner_sentences_bidirectional_sync,
            source_text=source_text,
            draft_text=draft_text,
            glossary=glossary,
            context=context,
            prefer_strong_nli=prefer_strong_nli,
        )

    async def _maybe_promote_non_contradicted_runner_up(
        self,
        *,
        selected: dict[str, Any],
        winner_text: str,
        winner_faithfulness: dict[str, Any],
        winner_guards: dict[str, Any],
        winner_bidir: dict[str, Any],
        audit_source: str,
        glossary: dict[str, str] | list[str] | str | None = None,
        context: str | None = None,
        strict: bool = False,
        prefer_strong_nli: bool = False,
    ) -> tuple[str, dict[str, Any], dict[str, Any], dict[str, Any], bool]:
        """If post-selection bidirectional sentence_audit flags a contradiction on the winner,
        audit up to the top 4 non-bad runner-ups and promote the lowest-cost clean candidate
        with ZERO sentence-level contradictions before returning the response.
        """
        win_drift = winner_bidir.get("drift_sentences") or []
        if not any(r.get("status") == "contradiction" for r in win_drift):
            return winner_text, winner_faithfulness, winner_guards, winner_bidir, False

        all_scores = list(selected.get("all_scores") or [])
        chosen_idx = selected.get("chosen_index")
        win_recall = float(winner_faithfulness.get("anchor_recall", 1.0))
        win_norm = re.sub(r"\s+", " ", (winner_text or "").strip().lower())

        runner_ups = [
            item for item in all_scores
            if (chosen_idx is None or item.get("index") != chosen_idx)
            and str(item.get("text") or "").strip()
        ]
        runner_ups.sort(key=lambda it: (float(it.get("cost", 0.0)), int(it.get("index", 0))))

        checked = 0
        for item in runner_ups:
            if checked >= 4:
                break
            cand_txt = str(item.get("text") or "").strip()
            if re.sub(r"\s+", " ", cand_txt.lower()) == win_norm:
                continue
            raw_fa = item.get("faithfulness")
            fa_sum = _faithfulness_summary(raw_fa) if isinstance(raw_fa, dict) and "anchor_recall" in raw_fa else None
            viols = list(item.get("violations") or [])
            if self._is_bad_runner_up(item, fa_sum, viols, strict=strict):
                continue
            if isinstance(fa_sum, dict) and float(fa_sum.get("anchor_recall", 1.0)) + 1e-6 < win_recall - 0.05:
                continue
            checked += 1
            cand_bidir = await self._audit_winner_sentences_bidirectional(
                source_text=audit_source,
                draft_text=cand_txt,
                glossary=glossary,
                context=context,
                prefer_strong_nli=prefer_strong_nli,
            )
            if cand_bidir is None:
                continue
            c_drift = cand_bidir.get("drift_sentences") or []
            if any(r.get("status") == "contradiction" for r in c_drift):
                continue
            if strict and any(r.get("status") == "unsupported" for r in c_drift):
                continue

            new_fa = dict(fa_sum) if isinstance(fa_sum, dict) else dict(winner_faithfulness)
            new_guards = dict(winner_guards)
            new_guards["cost"] = round(float(item.get("cost", 0.0)), 4)
            new_guards["violations"] = viols
            new_guards["passed_all"] = bool(item.get("passed_all", False))
            new_guards["contradiction_swap_applied"] = True
            if item.get("nli_entailment") is not None:
                new_guards["nli_entailment"] = item["nli_entailment"]
            if item.get("nli_contradiction") is not None:
                new_guards["nli_contradiction"] = item["nli_contradiction"]
            selected["chosen_index"] = item.get("index")
            return cand_txt, new_fa, new_guards, cand_bidir, True

        return winner_text, winner_faithfulness, winner_guards, winner_bidir, False

    def _resolve_baked_humanbase_dir(self, hb_key: str) -> Path | None:
        if not hb_key or self.base_model != DEFAULT_BASE_MODEL:
            return None
        for env_key, default_p in (
            ("PROSODE_BAKED_MODEL_DIR", "/opt/prosode_humanbase_v2_fp8"),
            ("PROSODE_HUMANBASE_MERGED_DIR", "/tmp/prosode_humanbase_v2"),
        ):
            raw_p = os.environ.get(env_key, default_p).strip()
            if not raw_p:
                continue
            cand = Path(raw_p)
            marker = cand / ".prosode_hb_key"
            if (
                marker.is_file()
                and marker.read_text(encoding="utf-8").strip() == hb_key
                and (cand / "config.json").is_file()
            ):
                return cand
        return None

    def _maybe_prepare_humanbase_merged_dir(
        self,
        base_model_path: str,
        pre_extracted_lora_dir: Path | None = None,
    ) -> str:
        """Download Stage-0 non-news HumanBase LoRA from R2 (if configured & present) and merge ONCE
        into `/tmp/prosode_humanbase_v2` inside an isolated subprocess so 100% GPU VRAM is reclaimed
        before vLLM `EngineCore` initializes.

        Zero-latency fast path: if a pre-baked HumanBase directory (e.g. `/opt/prosode_humanbase_v2_fp8`)
        is present in the snapshot with a matching `.prosode_hb_key`, reuses it directly in 0ms!
        """
        hb_key = os.environ.get("PROSODE_HUMANBASE_R2_KEY", DEFAULT_HUMANBASE_R2_KEY).strip()
        if self.heavy_mode or not hb_key or self.base_model != DEFAULT_BASE_MODEL:
            return base_model_path
        baked = self._resolve_baked_humanbase_dir(hb_key)
        if baked is not None:
            self.humanbase_active = True
            self.humanbase_r2_key = hb_key
            print(f"[{SERVICE_NAME}] Reusing pre-baked HumanBase dir: {baked}", flush=True)
            return str(baked)
        if not _has_r2_credentials():
            return base_model_path
        merged_dir = Path(os.environ.get("PROSODE_HUMANBASE_MERGED_DIR", "/tmp/prosode_humanbase_v2"))
        marker = merged_dir / ".prosode_hb_key"
        try:

            lora_dir = merged_dir.parent / "prosode_humanbase_lora"
            if (
                pre_extracted_lora_dir is not None
                and (pre_extracted_lora_dir / "adapter_config.json").is_file()
                and (pre_extracted_lora_dir / "adapter_model.safetensors").is_file()
            ):
                lora_dir = pre_extracted_lora_dir
                print(f"[{SERVICE_NAME}] Using overlapped HumanBase R2:{hb_key} from {lora_dir}; merging in subprocess...", flush=True)
            else:
                s3, bucket = _make_r2_client()
                t0 = time.perf_counter()
                raw = _download_r2_object_maybe_split(s3, bucket, hb_key)
                if lora_dir.exists():
                    shutil.rmtree(lora_dir, ignore_errors=True)
                lora_dir.mkdir(parents=True, exist_ok=True)
                with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tf:
                    tf.extractall(lora_dir)
                dl_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                print(f"[{SERVICE_NAME}] Downloaded HumanBase R2:{hb_key} ({len(raw)/1e6:.1f} MB) in {dl_ms}ms; merging in subprocess...", flush=True)

            # Merge in isolated child process so PyTorch's CUDA caching allocator never fragments vLLM startup VRAM.
            # Streaming shard-by-shard GPU safetensors merge keeps peak host RAM ~5.5 GiB (safe on 24 GiB containers)
            # and runs ~4x faster than instantiating full AutoModel + PeftModel + save_pretrained().
            merge_code = (
                "import gc, json, math, os, shutil, sys, torch\n"
                "from pathlib import Path\n"
                "from safetensors import safe_open\n"
                "from safetensors.torch import load_file, save_file\n"
                "base_p, lora_p, out_p = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])\n"
                "out_p_tmp = out_p.parent / (out_p.name + '.tmp')\n"
                "if out_p_tmp.exists(): shutil.rmtree(out_p_tmp, ignore_errors=True)\n"
                "out_p_tmp.mkdir(parents=True, exist_ok=True)\n"
                "cfg_file = lora_p / 'adapter_config.json'\n"
                "wt_file = lora_p / 'adapter_model.safetensors'\n"
                "cfg = json.loads(cfg_file.read_text(encoding='utf-8'))\n"
                "can_stream = (\n"
                "    str(cfg.get('peft_type', '')).upper() == 'LORA'\n"
                "    and wt_file.is_file()\n"
                "    and not cfg.get('use_dora')\n"
                "    and not cfg.get('fan_in_fan_out')\n"
                "    and not cfg.get('modules_to_save')\n"
                "    and not cfg.get('rank_pattern')\n"
                "    and not cfg.get('alpha_pattern')\n"
                "    and not cfg.get('lora_bias')\n"
                "    and str(cfg.get('bias') or 'none').lower() == 'none'\n"
                ")\n"
                "shards = sorted(p.name for p in base_p.iterdir() if p.is_file() and p.name.endswith('.safetensors'))\n"
                "if can_stream and shards:\n"
                "    dev = 'cuda:0' if torch.cuda.is_available() else 'cpu'\n"
                "    r = float(cfg['r'])\n"
                "    alpha = float(cfg['lora_alpha'])\n"
                "    scale = alpha / (math.sqrt(r) if cfg.get('use_rslora') else r)\n"
                "    lora_sd = load_file(str(wt_file), device=dev)\n"
                "    pairs = {}\n"
                "    for k in list(lora_sd.keys()):\n"
                "        if k.endswith('.lora_A.weight'):\n"
                "            pfx = k[:-len('.lora_A.weight')]\n"
                "            bk = pfx + '.lora_B.weight'\n"
                "            if bk not in lora_sd:\n"
                "                raise RuntimeError(f'Missing lora_B for {k}')\n"
                "            bk_clean = pfx\n"
                "            for strip_p in ('base_model.model.', 'base_model.'):\n"
                "                if bk_clean.startswith(strip_p):\n"
                "                    bk_clean = bk_clean[len(strip_p):]\n"
                "                    break\n"
                "            pairs[bk_clean + '.weight'] = (lora_sd[k], lora_sd[bk])\n"
                "    for item in base_p.iterdir():\n"
                "        if item.is_file() and not item.name.endswith('.safetensors'):\n"
                "            shutil.copy2(str(item), str(out_p_tmp / item.name))\n"
                "    merged_cnt = 0\n"
                "    for sname in shards:\n"
                "        spath = base_p / sname\n"
                "        with safe_open(str(spath), framework='pt', device='cpu') as sf:\n"
                "            meta = sf.metadata() or {'format': 'pt'}\n"
                "        tensors = load_file(str(spath), device='cpu')\n"
                "        for tk in list(tensors.keys()):\n"
                "            if tk in pairs:\n"
                "                a_w, b_w = pairs[tk]\n"
                "                orig_dtype = tensors[tk].dtype\n"
                "                w_gpu = tensors[tk].to(device=dev, dtype=torch.float32)\n"
                "                w_gpu.addmm_(b_w.float(), a_w.float(), beta=1.0, alpha=scale)\n"
                "                tensors[tk] = w_gpu.to(dtype=orig_dtype).cpu()\n"
                "                del w_gpu\n"
                "                merged_cnt += 1\n"
                "        save_file(tensors, str(out_p_tmp / sname), metadata=meta)\n"
                "        del tensors\n"
                "        gc.collect()\n"
                "        if dev.startswith('cuda'):\n"
                "            torch.cuda.empty_cache()\n"
                "    if merged_cnt != len(pairs):\n"
                "        raise RuntimeError(f'Streaming merge matched {merged_cnt}/{len(pairs)} LoRA tensors')\n"
                "    if out_p.exists(): shutil.rmtree(out_p, ignore_errors=True)\n"
                "    out_p_tmp.rename(out_p)\n"
                "    print(f'STREAM_MERGE_OK shards={len(shards)} merged={merged_cnt} dev={dev}', flush=True)\n"
                "else:\n"
                "    try:\n"
                "        import transformers.integrations.hub_kernels as _hk\n"
                "        _hk.kernelize = lambda model, *a, **kw: model\n"
                "    except Exception:\n"
                "        pass\n"
                "    try:\n"
                "        import transformers.modeling_utils as _mu\n"
                "        _mu.PreTrainedModel.set_use_kernels = lambda s, *a, **kw: None\n"
                "    except Exception:\n"
                "        pass\n"
                "    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer\n"
                "    from peft import PeftModel\n"
                "    cfg_m = AutoConfig.from_pretrained(str(base_p), trust_remote_code=True)\n"
                "    archs = getattr(cfg_m, 'architectures', None) or []\n"
                "    cls = AutoModelForImageTextToText if any('ConditionalGeneration' in a or 'ImageTextToText' in a for a in archs) else AutoModelForCausalLM\n"
                "    mdl = cls.from_pretrained(str(base_p), dtype=torch.bfloat16, device_map='auto', trust_remote_code=True)\n"
                "    mdl = PeftModel.from_pretrained(mdl, str(lora_p)).merge_and_unload()\n"
                "    mdl.save_pretrained(str(out_p_tmp), safe_serialization=True)\n"
                "    AutoTokenizer.from_pretrained(str(base_p), trust_remote_code=True).save_pretrained(str(out_p_tmp))\n"
                "    if out_p.exists(): shutil.rmtree(out_p, ignore_errors=True)\n"
                "    out_p_tmp.rename(out_p)\n"
                "    print('PEFT_MERGE_OK', flush=True)\n"
            )
            t_m = time.perf_counter()
            proc = subprocess.run(
                [sys.executable, "-c", merge_code, base_model_path, str(lora_dir), str(merged_dir)],
                capture_output=True,
                text=True,
                env=os.environ.copy(),
                timeout=240,
            )
            if proc.returncode != 0:
                raise RuntimeError(f"merge subprocess rc={proc.returncode}: {(proc.stderr or proc.stdout)[-400:]}")
            marker.write_text(hb_key, encoding="utf-8")
            self.humanbase_active = True
            self.humanbase_r2_key = hb_key
            merge_note = (proc.stdout or "").strip().splitlines()[-1] if (proc.stdout or "").strip() else "ok"
            print(
                f"[{SERVICE_NAME}] HumanBase merged -> {merged_dir} in {round(time.perf_counter() - t_m, 1)}s ({merge_note})",
                flush=True,
            )
            # Reclaim 19.3 GB of unmerged base .safetensors blobs in HF cache on small-SSD sandboxes
            # (leaving tokenizer/config JSON files untouched; restarts reuse merged_dir via .prosode_hb_key).
            reclaim_base = os.environ.get("PROSODE_RECLAIM_BASE_AFTER_MERGE", "true").strip().lower() in ("1", "true", "yes")
            if reclaim_base and base_model_path != str(merged_dir):
                try:
                    bp = Path(base_model_path)
                    if bp.is_dir() and any(str(bp).startswith(p) for p in ("/opt/hf_cache", "/root/.cache/huggingface")):
                        reclaimed_bytes = 0
                        for sf in bp.glob("*.safetensors"):
                            real_p = sf.resolve()
                            if real_p.is_file() and real_p != sf:
                                reclaimed_bytes += real_p.stat().st_size
                                real_p.unlink(missing_ok=True)
                            sf.unlink(missing_ok=True)
                        if lora_dir.exists():
                            shutil.rmtree(lora_dir, ignore_errors=True)
                        if reclaimed_bytes > 0:
                            print(
                                f"[{SERVICE_NAME}] Reclaimed {reclaimed_bytes / 1e9:.2f} GB unmerged base shards after HumanBase merge",
                                flush=True,
                            )
                except Exception as r_exc:
                    print(f"[{SERVICE_NAME}] Base shard reclaim skipped: {r_exc}", flush=True)
            return str(merged_dir)
        except Exception as exc:
            print(f"[{SERVICE_NAME}] HumanBase merge skipped ({hb_key}): {exc}", flush=True)
            return base_model_path

    async def _score_candidates_nli(
        self,
        *,
        source_text: str,
        candidates: list[str],
        glossary: dict[str, str] | list[str] | str | None = None,
        prefer_strong_nli: bool = False,
    ) -> list[dict[str, Any]] | None:
        if not self.enable_nli_guard or not candidates:
            return None
        non_en = is_likely_non_english(source_text)
        nli_id_low = str(self.nli_model_id or "").lower()
        primary_is_multilingual = any(tag in nli_id_low for tag in ("mdeberta", "xnli", "multilingual"))
        if (non_en or prefer_strong_nli) and not primary_is_multilingual:
            if not self.mnli_ready and not self._mnli_failed:
                try:
                    await asyncio.wait_for(self._ensure_mnli_loaded(), timeout=25.0)
                except Exception:
                    if non_en:
                        return None
            if non_en and not self.mnli_ready:
                return None
        if not (non_en or (prefer_strong_nli and self.mnli_ready)):
            if self._nli_failed:
                return None
            if not self.nli_ready:
                self.trigger_nli_background_load()
                if self._nli_task is not None and not self._nli_task.done():
                    try:
                        await asyncio.wait_for(asyncio.shield(self._nli_task), timeout=8.0)
                    except Exception:
                        return None
            if not self.nli_ready:
                return None
        return await asyncio.to_thread(
            self._score_candidates_nli_sync,
            source_text=source_text,
            candidates=candidates,
            glossary=glossary,
            prefer_strong_nli=prefer_strong_nli,
        )

    def _load_sync(self) -> None:
        # Start fast parallel hf-xet base-model prefetch IMMEDIATELY (overlapped with transformers/vllm imports)
        # so 19.3GB Qwen3.5-9B-Base shards land on local NVMe in ~10s at ~1.9 GB/s instead of stalling on FUSE!
        import threading

        prefetch_result: dict[str, Any] = {"path": None, "ms": 0.0, "err": None}
        hb_prefetch_result: dict[str, Any] = {"lora_dir": None, "ms": 0.0, "err": None}

        def _bg_prefetch_humanbase() -> None:
            hb_key = os.environ.get("PROSODE_HUMANBASE_R2_KEY", DEFAULT_HUMANBASE_R2_KEY).strip()
            if self.heavy_mode or not hb_key or self.base_model != DEFAULT_BASE_MODEL or not _has_r2_credentials():
                return
            if self._resolve_baked_humanbase_dir(hb_key) is not None:
                return
            merged_dir = Path(os.environ.get("PROSODE_HUMANBASE_MERGED_DIR", "/tmp/prosode_humanbase_v2"))
            t_hb = time.perf_counter()
            try:
                s3, bucket = _make_r2_client()
                raw = _download_r2_object_maybe_split(s3, bucket, hb_key)
                lora_dir = merged_dir.parent / "prosode_humanbase_lora"
                if lora_dir.exists():
                    shutil.rmtree(lora_dir, ignore_errors=True)
                lora_dir.mkdir(parents=True, exist_ok=True)
                with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tf:
                    tf.extractall(lora_dir)
                hb_prefetch_result["lora_dir"] = lora_dir
                hb_prefetch_result["ms"] = round((time.perf_counter() - t_hb) * 1000.0, 1)
                print(
                    f"[{SERVICE_NAME}] Overlapped HumanBase R2:{hb_key} ({len(raw)/1e6:.1f} MB) ready in {hb_prefetch_result['ms']}ms",
                    flush=True,
                )
            except Exception as exc:
                hb_prefetch_result["err"] = str(exc)

        def _bg_prefetch_model() -> None:
            # If pre-baked or merged HumanBase dir already exists on NVMe, skip HF network prefetch completely!
            hb_key = os.environ.get("PROSODE_HUMANBASE_R2_KEY", DEFAULT_HUMANBASE_R2_KEY).strip()
            baked_dir = self._resolve_baked_humanbase_dir(hb_key)
            if baked_dir is not None:
                prefetch_result["path"] = str(baked_dir)
                return
            if os.environ.get("HF_HUB_OFFLINE", "").strip().lower() in ("1", "true", "yes"):
                return
            if Path(self.base_model).is_dir():
                prefetch_result["path"] = self.base_model
                return
            t_pf = time.perf_counter()
            try:
                from huggingface_hub import snapshot_download

                # If snapshot ENTRYPOINT (prosode-infer-v5/v6) is already prefetching base weights in the
                # background at container boot, wait cleanly for it (up to 150s) instead of double-downloading!
                pf_lock = Path("/tmp/prosode_prefetch.lock")
                pf_done = Path("/tmp/prosode_prefetch.done")
                if pf_lock.exists() and not pf_done.exists():
                    wait_deadline = time.perf_counter() + 150.0
                    while pf_lock.exists() and not pf_done.exists() and time.perf_counter() < wait_deadline:
                        time.sleep(0.25)
                # Check if local cache already contains ALL safetensors shards (zero network needed)
                try:
                    local_dir = snapshot_download(self.base_model, local_files_only=True)
                    ld_path = Path(local_dir)
                    idx_file = ld_path / "model.safetensors.index.json"
                    if idx_file.is_file():
                        req_shards = set((json.loads(idx_file.read_text(encoding="utf-8")).get("weight_map") or {}).values())
                        all_present = bool(req_shards) and all((ld_path / s).is_file() for s in req_shards)
                    else:
                        all_present = (ld_path / "model.safetensors").is_file()
                    if all_present:
                        prefetch_result["path"] = local_dir
                        prefetch_result["ms"] = round((time.perf_counter() - t_pf) * 1000.0, 1)
                        print(
                            f"[{SERVICE_NAME}] Reusing ENTRYPOINT prefetched {self.base_model} -> {local_dir} "
                            f"in {prefetch_result['ms']}ms",
                            flush=True,
                        )
                        return
                except Exception:
                    pass
                hf_tok = os.environ.get("HF_TOKEN", "").strip() or None
                if self.heavy_mode:
                    heavy_local_dir = Path(os.environ.get("PROSODE_HEAVY_LOCAL_DIR", "/tmp/prosode_heavy_model"))
                    dl_dir = _parallel_hf_download_heavy(self.base_model, heavy_local_dir, hf_tok, max_workers=24)
                else:
                    if os.environ.get("HF_HUB_DISABLE_XET", "").strip() != "1":
                        os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
                    dl_dir = snapshot_download(
                        self.base_model,
                        allow_patterns=["*.safetensors", "*.json", "tokenizer*", "vocab*", "merges*"],
                        token=hf_tok,
                        max_workers=16,
                    )
                prefetch_result["path"] = dl_dir
                prefetch_result["ms"] = round((time.perf_counter() - t_pf) * 1000.0, 1)
                print(
                    f"[{SERVICE_NAME}] Prefetched {self.base_model} -> {dl_dir} "
                    f"in {prefetch_result['ms']}ms",
                    flush=True,
                )
            except Exception as exc:
                prefetch_result["err"] = str(exc)

        prefetch_thread: threading.Thread | None = None
        hb_prefetch_thread: threading.Thread | None = None
        if self.preferred_backend != "llamacpp":
            prefetch_thread = threading.Thread(target=_bg_prefetch_model, daemon=True)
            prefetch_thread.start()
            hb_prefetch_thread = threading.Thread(target=_bg_prefetch_humanbase, daemon=True)
            hb_prefetch_thread.start()

        # Container-safe shims (httpx2/brotli & disable Triton kernelize without gcc)
        try:
            import brotli
            import httpx2._decoders as _h2d

            try:
                brotli.Decompressor().process(b"", output_buffer_limit=1)
            except TypeError:
                _orig_init = _h2d.BrotliDecoder.__init__

                def _compat_init(s: Any) -> None:
                    _orig_init(s)
                    _orig_fn = s._decompress
                    s._decompress = lambda data, output_buffer_limit=None, _f=_orig_fn: _f(data)

                _h2d.BrotliDecoder.__init__ = _compat_init  # type: ignore[method-assign]
        except Exception:
            pass
        try:
            import transformers.integrations.hub_kernels as _hk

            _hk.kernelize = lambda model, *a, **kw: model  # type: ignore[assignment]
        except Exception:
            pass
        try:
            import transformers.modeling_utils as _mu

            _mu.PreTrainedModel.set_use_kernels = lambda s, *a, **kw: None  # type: ignore[method-assign]
        except Exception:
            pass

        from transformers import AutoTokenizer

        t0 = time.perf_counter()
        hf_tok = os.environ.get("HF_TOKEN", "").strip() or None
        tok_source = str(
            (
                None
                if self.heavy_mode
                else self._resolve_baked_humanbase_dir(
                    os.environ.get("PROSODE_HUMANBASE_R2_KEY", DEFAULT_HUMANBASE_R2_KEY).strip()
                )
            )
            or self.base_model
        )
        try:
            # Prefer baked local tokenizer files first (0.1s, avoids waiting on network)
            self.tokenizer = AutoTokenizer.from_pretrained(
                tok_source, trust_remote_code=True, local_files_only=True
            )
        except Exception:
            self.tokenizer = AutoTokenizer.from_pretrained(self.base_model, trust_remote_code=True, token=hf_tok)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        if self.heavy_mode:
            tid = self.tokenizer.convert_tokens_to_ids("</think>")
            self._think_end_id = int(tid) if isinstance(tid, int) and tid >= 0 else None
        # Ban ONLY punctuation (em-dashes, en-dashes, '--', curly quotes) at decode time.
        # Never mid-decode ban English words (which creates syntax holes like 'to into');
        # slop lexicon & frames are filtered cleanly via input pre-cleaning + K-candidate ranking.
        self.logit_bias = build_vllm_logit_bias(
            self.tokenizer,
            penalty=-100.0,
            ban_curly_quotes=True,
            ban_tier1_words=False,
        )
        self.logits_processor = ZeroTellLogitsProcessor(
            self.tokenizer,
            ban_curly_quotes=True,
            ban_tier1_words=False,
            damp_strength=0.0,  # Law 4: NO AntiPeak distortion
        )

        if self.preferred_backend == "llamacpp":
            self._refresh_llamacpp_loras_sync(wait_s=120.0)
            self.backend = "llamacpp"
            self._startup_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            print(
                f"[{SERVICE_NAME}] llama.cpp ready url={self.llamacpp_url} "
                f"max_model_len={self.max_model_len} voices={sorted(self._llamacpp_lora_ids)} "
                f"banned_tokens={len(self.logit_bias)}",
                flush=True,
            )
            return

        use_vllm = self.preferred_backend in ("auto", "vllm")
        if use_vllm:
            try:
                # Container-safe defaults (no nvcc/deep_gemm needed in runtime Docker images).
                # Note on vLLM v0.21.0 EngineCore startup: AsyncLLM.__init__ unconditionally uses
                # EngineCoreClient.make_async_mp_client(...) (in-proc asyncio raises NotImplementedError
                # in vllm/v1/engine/core_client.py), so VLLM_ENABLE_V1_MULTIPROCESSING=0 only affects
                # sync LLMEngine. Keep VLLM_WORKER_MULTIPROC_METHOD=spawn for thread-safety inside
                # uvicorn/asyncio.to_thread, and disable redundant CUDA-graph memory-profiler passes.
                os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
                os.environ.setdefault("VLLM_USE_DEEP_GEMM", "0")
                os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
                os.environ.setdefault("VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS", "0")

                from vllm import AsyncEngineArgs, AsyncLLMEngine

                # Wait for overlapped weight prefetch & HumanBase R2 fetch to finish so EngineCore loads 100% from local NVMe!
                if prefetch_thread is not None:
                    prefetch_thread.join(timeout=420.0 if self.heavy_mode else 180.0)
                if hb_prefetch_thread is not None:
                    hb_prefetch_thread.join(timeout=60.0)
                resolved_model = str(prefetch_result.get("path") or self.base_model)
                resolved_model = self._maybe_prepare_humanbase_merged_dir(
                    resolved_model,
                    pre_extracted_lora_dir=hb_prefetch_result.get("lora_dir"),
                )
                arg_fields = {f.name for f in dataclasses.fields(AsyncEngineArgs)}
                enforce_eager = os.environ.get("VLLM_ENFORCE_EAGER", "false").strip().lower() in (
                    "1", "true", "yes"
                )
                vllm_max_model_len = int(
                    os.environ.get("VLLM_MAX_MODEL_LEN", "6144" if self.heavy_mode else str(MAX_MODEL_LEN))
                )
                vllm_max_loras = int(os.environ.get("VLLM_MAX_LORAS", "3" if self.heavy_mode else "12"))
                vllm_max_lora_rank = int(os.environ.get("VLLM_MAX_LORA_RANK", "64"))
                vllm_quant = os.environ.get("VLLM_QUANTIZATION", "").strip()
                engine_kwargs: dict[str, Any] = {
                    "model": resolved_model,
                    "dtype": "bfloat16",
                    "enable_lora": True,
                    "max_lora_rank": vllm_max_lora_rank,
                    "max_loras": vllm_max_loras,
                    "max_model_len": vllm_max_model_len,
                    "enable_prefix_caching": True,
                    "trust_remote_code": True,
                    "gpu_memory_utilization": float(
                        os.environ.get("VLLM_GPU_MEM_UTIL", "0.92" if self.heavy_mode else "0.80")
                    ),
                }
                if vllm_quant and "quantization" in arg_fields:
                    engine_kwargs["quantization"] = vllm_quant
                if "max_num_seqs" in arg_fields:
                    engine_kwargs["max_num_seqs"] = int(
                        os.environ.get("VLLM_MAX_NUM_SEQS", "12" if self.heavy_mode else "32")
                    )
                if "max_num_batched_tokens" in arg_fields:
                    engine_kwargs["max_num_batched_tokens"] = int(
                        os.environ.get("VLLM_MAX_NUM_BATCHED_TOKENS", "4096" if self.heavy_mode else "16384")
                    )
                if "enable_chunked_prefill" in arg_fields:
                    engine_kwargs["enable_chunked_prefill"] = True
                if "language_model_only" in arg_fields:
                    engine_kwargs["language_model_only"] = True
                if "gdn_prefill_backend" in arg_fields:
                    engine_kwargs["gdn_prefill_backend"] = os.environ.get("VLLM_GDN_PREFILL_BACKEND", "triton")
                if enforce_eager:
                    engine_kwargs["enforce_eager"] = True
                elif "compilation_config" in arg_fields:
                    # Skip slow 37s inductor compile (mode=0) while capturing FULL decode CUDA graphs
                    # for K=1..8 batches (covers adaptive K=2,3,4,6 cleanly and boots faster than capturing 12/16).
                    try:
                        from vllm.config import CompilationConfig, CUDAGraphMode

                        engine_kwargs["compilation_config"] = CompilationConfig(
                            mode=0,
                            cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
                            cudagraph_capture_sizes=[1, 2, 4, 8] if self.heavy_mode else [1, 2, 3, 4, 6, 8],
                        )
                    except Exception:
                        engine_kwargs["enforce_eager"] = False

                engine_args = AsyncEngineArgs(**engine_kwargs)
                self.vllm_engine = AsyncLLMEngine.from_engine_args(engine_args)
                self.backend = "vllm"
                self._startup_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                print(
                    f"[{SERVICE_NAME}] vLLM ready model={self.base_model} heavy={self.heavy_mode} "
                    f"max_model_len={vllm_max_model_len} enforce_eager={enforce_eager} "
                    f"banned_tokens={len(self.logit_bias)} startup_ms={self._startup_ms}",
                    flush=True,
                )
                return
            except Exception as exc:
                if self.preferred_backend == "vllm":
                    raise
                print(f"[{SERVICE_NAME}] vLLM unavailable ({exc}); falling back to transformers+PEFT.", flush=True)

        # Fallback: transformers + PEFT
        import torch
        from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText

        if prefetch_thread is not None:
            prefetch_thread.join(timeout=180.0)
        if hb_prefetch_thread is not None:
            hb_prefetch_thread.join(timeout=60.0)
        resolved_tf_model = str(prefetch_result.get("path") or self.base_model)
        resolved_tf_model = self._maybe_prepare_humanbase_merged_dir(
            resolved_tf_model,
            pre_extracted_lora_dir=hb_prefetch_result.get("lora_dir"),
        )
        cfg = AutoConfig.from_pretrained(resolved_tf_model, trust_remote_code=True)
        archs = getattr(cfg, "architectures", None) or []
        is_mm = any("ConditionalGeneration" in a or "ImageTextToText" in a for a in archs)
        cls = AutoModelForImageTextToText if is_mm else AutoModelForCausalLM
        self.hf_model = cls.from_pretrained(
            resolved_tf_model,
            dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        ).eval()
        self.backend = "transformers"
        self._startup_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        print(
            f"[{SERVICE_NAME}] transformers+PEFT ready model={self.base_model} humanbase={self.humanbase_active} startup_ms={self._startup_ms}",
            flush=True,
        )

    async def _prepare_adapter(
        self, voice_id: str, adapter_key: str | None, adapter_url: str | None = None
    ) -> tuple[Path | None, float]:
        if not (adapter_key or adapter_url):
            return None, 0.0
        cache_key = adapter_key or adapter_url or voice_id
        lock = self._adapter_locks.setdefault(cache_key, asyncio.Lock())
        async with lock:
            return await asyncio.to_thread(
                download_adapter_to_ssd,
                voice_id,
                adapter_key or "",
                adapter_url=adapter_url,
            )

    def _build_vllm_sampling_params(
        self,
        *,
        max_tokens: int,
        temperature: float,
        min_p: float,
        repetition_penalty: float,
        num_candidates: int,
        frequency_penalty: float = DEFAULT_DECODE_CONFIG["frequency_penalty"],
        stop_sequences: list[str] | None = None,
    ) -> Any:
        from vllm import SamplingParams

        kwargs: dict[str, Any] = {
            "n": num_candidates,
            "temperature": temperature,
            "min_p": min_p,
            "repetition_penalty": repetition_penalty,
            "max_tokens": max_tokens,
        }
        sp_fields = _sampling_params_fields(SamplingParams)
        if "frequency_penalty" in sp_fields and frequency_penalty is not None:
            kwargs["frequency_penalty"] = float(frequency_penalty)
        if "stop" in sp_fields and stop_sequences:
            kwargs["stop"] = list(stop_sequences)
        if "bad_words" in sp_fields:
            kwargs["bad_words"] = ZERO_TELL_PUNCT_BAD_WORDS
        if "logit_bias" in sp_fields and self.logit_bias:
            kwargs["logit_bias"] = self.logit_bias
        if "logprobs" in sp_fields:
            kwargs["logprobs"] = 0  # Populates cumulative_logprob for human-zone PPL scoring
        return SamplingParams(**kwargs)

    def _score_candidates_base_curvature_sync(self, candidates: list[str]) -> list[dict[str, float]] | None:
        """Compute exact Fast-DetectGPT conditional curvature + PPL under the already-loaded pure base model.

        Runs 1 single batched forward pass with LoRA temporarily disabled (~80ms on L40S/H100, 0 extra VRAM,
        100% domain-agnostic with zero hardcoded phrase lists).
        """
        if self.hf_model is None or self.tokenizer is None or not candidates:
            return None
        import torch
        import torch.nn.functional as F
        from peft import PeftModel

        device = next(self.hf_model.parameters()).device
        is_peft = isinstance(self.hf_model, PeftModel)
        prev_side = getattr(self.tokenizer, "padding_side", "left")
        self.tokenizer.padding_side = "right"
        cleaned = [(c or "").strip() or " " for c in candidates]
        scores: list[dict[str, float]] = []

        try:
            if is_peft:
                self.hf_model.disable_adapter_layers()
            enc = self.tokenizer(
                cleaned,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512,
            ).to(device)
            input_ids = enc["input_ids"]
            attn = enc["attention_mask"]

            with torch.no_grad():
                logits = self.hf_model(input_ids=input_ids, attention_mask=attn).logits[:, :-1, :].float()

            target_ids = input_ids[:, 1:]
            valid_mask = attn[:, 1:].float()
            log_probs = F.log_softmax(logits, dim=-1)
            probs = log_probs.exp()
            chosen_lp = log_probs.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)

            mu = (probs * log_probs).sum(dim=-1)
            var = torch.clamp((probs * (log_probs ** 2)).sum(dim=-1) - (mu ** 2), min=1e-6)

            for i in range(len(candidates)):
                m = valid_mask[i]
                n_tok = float(m.sum().item())
                if n_tok < 8:
                    scores.append({"base_z": 0.0, "base_ppl": 0.0})
                    continue
                diff_sum = float(((chosen_lp[i] - mu[i]) * m).sum().item())
                var_sum = float((var[i] * m).sum().item())
                bz = diff_sum / math.sqrt(max(var_sum, 1e-6))
                nll = float(((-chosen_lp[i]) * m).sum().item()) / n_tok
                bppl = math.exp(min(nll, 20.0))
                scores.append({"base_z": round(bz, 3), "base_ppl": round(bppl, 2)})
            del enc, logits, log_probs, probs
        except Exception as exc:
            print(f"[{SERVICE_NAME}] base curvature scoring skipped: {exc}", flush=True)
            return None
        finally:
            self.tokenizer.padding_side = prev_side
            if is_peft:
                self.hf_model.enable_adapter_layers()
        return scores

    def _generate_transformers_sync(
        self,
        *,
        prompt: str,
        adapter_dir: Path | None,
        adapter_name: str,
        max_tokens: int,
        temperature: float,
        min_p: float,
        repetition_penalty: float,
        num_candidates: int,
    ) -> tuple[list[str], int, int, list[dict[str, float]] | None]:
        import torch
        from peft import PeftModel
        from transformers import LogitsProcessorList

        if adapter_dir is not None:
            if not isinstance(self.hf_model, PeftModel):
                self.hf_model = PeftModel.from_pretrained(self.hf_model, str(adapter_dir), adapter_name=adapter_name)
                self._loaded_peft_adapters.add(adapter_name)
            else:
                if adapter_name not in self._loaded_peft_adapters:
                    self.hf_model.load_adapter(str(adapter_dir), adapter_name=adapter_name)
                    self._loaded_peft_adapters.add(adapter_name)
                self.hf_model.set_adapter(adapter_name)
        elif isinstance(self.hf_model, PeftModel):
            self.hf_model.disable_adapter_layers()

        device = next(self.hf_model.parameters()).device
        enc = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=MAX_MODEL_LEN).to(device)
        in_len = int(enc["input_ids"].shape[1])

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_tokens,
            "do_sample": temperature > 0.0,
            "num_return_sequences": num_candidates,
            "repetition_penalty": repetition_penalty,
            "logits_processor": LogitsProcessorList([self.logits_processor]),
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
        }
        if temperature > 0.0:
            gen_kwargs["temperature"] = temperature
            gen_kwargs["min_p"] = min_p

        try:
            with torch.no_grad():
                out = self.hf_model.generate(**enc, **gen_kwargs)
        finally:
            if adapter_dir is None and isinstance(self.hf_model, PeftModel):
                self.hf_model.enable_adapter_layers()

        candidates: list[str] = []
        completion_tokens = 0
        for row in out:
            gen_ids = row[in_len:]
            completion_tokens += int(gen_ids.shape[0])
            candidates.append(self.tokenizer.decode(gen_ids, skip_special_tokens=True))

        curv_scores = (
            self._score_candidates_base_curvature_sync(candidates)
            if len(candidates) >= 2
            else None
        )
        return candidates, in_len, completion_tokens, curv_scores

    def _refresh_llamacpp_loras_sync(self, wait_s: float = 0.0) -> None:
        """Map voice folder names to llama-server LoRA ids (started with --lora <voice>/adapter.gguf)
        and read the per-slot context size from GET /props."""
        import httpx

        deadline = time.monotonic() + wait_s
        while True:
            try:
                if httpx.get(f"{self.llamacpp_url}/health", timeout=5.0).status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            if time.monotonic() >= deadline:
                raise RuntimeError(f"llama-server is not reachable at {self.llamacpp_url}")
            time.sleep(2.0)
        adapters = httpx.get(f"{self.llamacpp_url}/lora-adapters", timeout=10.0).json()
        ids: dict[str, int] = {}
        for a in adapters:
            parts = str(a.get("path") or "").replace("\\", "/").rsplit("/", 2)
            if len(parts) >= 2:
                ids[parts[-2]] = int(a["id"])
        self._llamacpp_lora_ids = ids
        try:
            props_resp = httpx.get(f"{self.llamacpp_url}/props", timeout=5.0)
            if props_resp.status_code == 200:
                props = props_resp.json()
                n_ctx = int((props.get("default_generation_settings") or {}).get("n_ctx") or 0)
                if n_ctx > 0:
                    self.max_model_len = min(MAX_MODEL_LEN, n_ctx)
        except (httpx.HTTPError, ValueError, TypeError, KeyError, AttributeError):
            pass

    def _llamacpp_lora_id(self, adapter_dir: Path) -> int:
        name = Path(adapter_dir).name
        if name not in self._llamacpp_lora_ids:
            self._refresh_llamacpp_loras_sync()
        if name not in self._llamacpp_lora_ids:
            raise RuntimeError(
                f"Voice '{name}' is not loaded in llama-server. Convert it to {name}/adapter.gguf "
                "and restart llama-server so it loads the new adapter."
            )
        return self._llamacpp_lora_ids[name]

    async def _generate_llamacpp(
        self,
        *,
        prompt: str,
        adapter_dir: Path | None,
        max_tokens: int,
        temperature: float,
        min_p: float,
        repetition_penalty: float,
        num_candidates: int,
        stop_seqs: list[str] | None,
        frequency_penalty: float = DEFAULT_DECODE_CONFIG["frequency_penalty"],
        temp_spread: bool = False,
    ) -> tuple[list[str], int, int, list[float] | None]:
        import httpx

        # Always refresh LoRA IDs before dispatch so a restarted llama-server with shifted IDs never routes to the wrong voice
        await asyncio.to_thread(self._refresh_llamacpp_loras_sync)
        chosen = await asyncio.to_thread(self._llamacpp_lora_id, adapter_dir) if adapter_dir is not None else None
        # Name every loaded voice: llama-server applies all of them at full scale when the list is empty
        lora = [{"id": i, "scale": 1.0 if i == chosen else 0.0} for i in sorted(set(self._llamacpp_lora_ids.values()))]
        use_spread = bool(temp_spread and num_candidates >= 2 and 0.0 < float(temperature) <= 0.55)
        temp_ladder = (
            [round(min(0.78, float(temperature) + i * 0.08), 3) for i in range(num_candidates)]
            if use_spread
            else [float(temperature)] * num_candidates
        )
        payload: dict[str, Any] = {
            "prompt": prompt,
            "n_predict": self._budget_new_tokens(max_tokens),
            "temperature": temperature,
            "min_p": min_p,
            # Same order as the transformers path: penalty over the whole sequence, then temperature, then min_p
            "repeat_penalty": repetition_penalty,
            "repeat_last_n": 32768,  # whole sequence; llama-server rejects -1
            "frequency_penalty": float(frequency_penalty),
            "samplers": ["penalties", "temperature", "min_p"],
            "logit_bias": [[tid, bias] for tid, bias in self.logit_bias.items()],
            "stop": list(stop_seqs or []),
            "n_probs": 1,
            "cache_prompt": True,
            "lora": lora,
        }
        async with httpx.AsyncClient(timeout=600.0) as client:

            async def one_candidate(t_val: float) -> dict[str, Any]:
                seed = int.from_bytes(os.urandom(4), "little") & 0x7FFFFFFF
                resp = await client.post(
                    f"{self.llamacpp_url}/completion",
                    json={**payload, "temperature": t_val, "seed": seed},
                )
                resp.raise_for_status()
                return resp.json()

            results = await asyncio.gather(*(one_candidate(tv) for tv in temp_ladder))

        candidates = [str(r.get("content") or "") for r in results]
        ppls: list[float] = []
        for r in results:
            lps = [float(p["logprob"]) for p in (r.get("completion_probabilities") or []) if "logprob" in p]
            ppls.append(math.exp(min(20.0, max(-20.0, -sum(lps) / len(lps)))) if len(lps) >= 10 else 0.0)
        prompt_tokens = int(results[0].get("tokens_evaluated") or 0) if results else 0
        completion_tokens = sum(int(r.get("tokens_predicted") or 0) for r in results)
        return candidates, prompt_tokens, completion_tokens, (ppls if any(p > 0 for p in ppls) else None)

    async def _run_heavy_two_phase_generation(
        self,
        *,
        heavy_prompt: str,
        budget_info: dict[str, Any],
        voice_id: str,
        adapter_dir: Path | None,
        adapter_key: str | None,
        adapter_url: str | None,
        prose_max_tokens: int,
        temperature: float,
        min_p: float,
        repetition_penalty: float,
        num_candidates: int,
        frequency_penalty: float = DEFAULT_DECODE_CONFIG["frequency_penalty"],
        seed_offset: int = 0,
        max_think_tokens: int = 1400,
    ) -> tuple[list[str], int, int, list[float] | None, int, int]:
        """Two-phase native <think> -> prose generation on Prosode Heavy 35B FP8 with strictly distinct prose seeds."""
        from vllm import SamplingParams

        k = max(1, min(int(num_candidates), 6))
        lora_req = None
        if adapter_dir is not None:
            from vllm.lora.request import LoRARequest

            cache_key = adapter_key or adapter_url or voice_id
            lora_req = LoRARequest(
                lora_name=f"{voice_id}:{cache_key[-24:]}",
                lora_int_id=self._get_lora_int_id(cache_key),
                lora_path=str(adapter_dir),
            )

        base_seed = int(time.time_ns() & 0x7FFFFFF) + int(seed_offset) * 1009
        stop_tids = [self._think_end_id] if self._think_end_id is not None else None
        sp_think_kw: dict[str, Any] = {
            "n": k,
            "temperature": 0.80,
            "top_p": 0.95,
            "max_tokens": int(max_think_tokens),
            "stop": ["</think>"],
            "include_stop_str_in_output": False,
            "seed": base_seed,
        }
        if stop_tids:
            sp_think_kw["stop_token_ids"] = stop_tids
        sp_think = SamplingParams(**sp_think_kw)

        async def _consume_stream(prompt_s: str, sp_obj: Any, rid: str) -> tuple[Any, dict[int, Any]]:
            last_ro = None
            by_idx: dict[int, Any] = {}
            async for req_output in self.vllm_engine.generate(
                prompt_s,
                sp_obj,
                request_id=rid,
                lora_request=lora_req,
            ):
                last_ro = req_output
                for out_item in getattr(req_output, "outputs", None) or []:
                    idx_key = getattr(out_item, "index", len(by_idx))
                    by_idx[int(idx_key)] = out_item
            return last_ro, by_idx

        req_t_id = f"prosode_hv_t_{uuid.uuid4().hex}"
        t_final, t_by_idx = await asyncio.wait_for(_consume_stream(heavy_prompt, sp_think, req_t_id), timeout=78.0)
        t_outs = [t_by_idx[i] for i in sorted(t_by_idx)]
        if t_final is None or not t_outs:
            raise RuntimeError("Heavy Phase-1 thinking returned no outputs.")

        prompt_tokens = len(getattr(t_final, "prompt_token_ids", None) or []) or int(
            budget_info.get("prompt_tokens_est") or 0
        )
        reasoning_tokens = sum(len(getattr(o, "token_ids", None) or []) for o in t_outs)

        sp_fields = _sampling_params_fields(SamplingParams)

        async def _gen_prose_one(ci: int, think_item: Any) -> Any:
            th_text = (think_item.text or "").strip()
            p_prompt = heavy_prompt + th_text + "\n</think>\n\n"
            sp_kw: dict[str, Any] = {
                "n": 1,
                "temperature": float(temperature),
                "min_p": float(min_p),
                "repetition_penalty": float(repetition_penalty),
                "max_tokens": int(prose_max_tokens),
                "seed": base_seed + 17 * ci + 100,
            }
            if "frequency_penalty" in sp_fields and frequency_penalty is not None:
                sp_kw["frequency_penalty"] = float(frequency_penalty)
            if "bad_words" in sp_fields:
                sp_kw["bad_words"] = ZERO_TELL_PUNCT_BAD_WORDS
            if "logit_bias" in sp_fields and self.logit_bias:
                sp_kw["logit_bias"] = self.logit_bias
            if "logprobs" in sp_fields:
                sp_kw["logprobs"] = 0
            _, p_by_idx = await _consume_stream(p_prompt, SamplingParams(**sp_kw), f"prosode_hv_p_{uuid.uuid4().hex}_{ci}")
            return p_by_idx.get(0) or (next(iter(p_by_idx.values())) if p_by_idx else None)

        p_items = await asyncio.wait_for(
            asyncio.gather(*(_gen_prose_one(ci, to) for ci, to in enumerate(t_outs))),
            timeout=78.0,
        )
        valid_p = [p for p in p_items if p is not None]
        if not valid_p:
            raise RuntimeError("Heavy Phase-2 prose generation returned no outputs.")

        raw_candidates: list[str] = []
        prose_tokens = 0
        ppls_tmp: list[float] = []
        for p in valid_p:
            txt = (p.text or "").replace("<|im_end|>", "").strip()
            raw_candidates.append(txt)
            tids = getattr(p, "token_ids", None) or []
            prose_tokens += len(tids)
            cum_lp = getattr(p, "cumulative_logprob", None)
            if isinstance(cum_lp, (int, float)) and len(tids) >= 10:
                ppls_tmp.append(math.exp(min(20.0, max(-20.0, -float(cum_lp) / len(tids)))))
            else:
                ppls_tmp.append(0.0)
        cand_ppls = ppls_tmp if any(x > 0 for x in ppls_tmp) else None
        return raw_candidates, int(prompt_tokens), int(reasoning_tokens + prose_tokens), cand_ppls, int(reasoning_tokens), int(prose_tokens)

    async def _run_raw_generation(
        self,
        *,
        safe_prompt: str,
        budget_info: dict[str, Any],
        voice_id: str,
        adapter_dir: Path | None,
        adapter_key: str | None,
        adapter_url: str | None,
        eff_max_tokens: int,
        temperature: float,
        min_p: float,
        repetition_penalty: float,
        num_candidates: int,
        stop_seqs: list[str] | None,
        frequency_penalty: float = DEFAULT_DECODE_CONFIG["frequency_penalty"],
        temp_spread: bool = False,
    ) -> tuple[list[str], int, int, list[float] | None, list[dict[str, float]] | None]:
        k = max(1, min(int(num_candidates), 12))
        cand_ppls: list[float] | None = None
        cand_logit_scores: list[dict[str, float]] | None = None

        if self.backend == "vllm":
            lora_req = None
            if adapter_dir is not None:
                from vllm.lora.request import LoRARequest

                cache_key = adapter_key or adapter_url or voice_id
                lora_req = LoRARequest(
                    lora_name=f"{voice_id}:{cache_key[-24:]}",
                    lora_int_id=self._get_lora_int_id(cache_key),
                    lora_path=str(adapter_dir),
                )
            # When caller requests multiple candidates at low temperature (<= 0.55), stagger per-candidate
            # temperatures in parallel via vLLM continuous batching so return_candidates: 4 yields genuinely
            # distinct variations instead of deduplicating 3 identical copies down to 1.
            use_spread = bool(temp_spread and k >= 2 and 0.0 < float(temperature) <= 0.55)
            if use_spread:
                base_t = float(temperature)
                step = 0.08
                temp_ladder = [round(min(0.78, base_t + i * step), 3) for i in range(k)]

                async def _gen_one(slot: int, t_val: float) -> tuple[Any, Any]:
                    sp_one = self._build_vllm_sampling_params(
                        max_tokens=eff_max_tokens,
                        temperature=t_val,
                        min_p=min_p,
                        repetition_penalty=repetition_penalty,
                        frequency_penalty=frequency_penalty,
                        num_candidates=1,
                        stop_sequences=stop_seqs,
                    )
                    rid = f"prosode_{uuid.uuid4().hex}_{slot}"
                    last_req = None
                    last_item = None
                    async for ro in self.vllm_engine.generate(
                        safe_prompt,
                        sp_one,
                        request_id=rid,
                        lora_request=lora_req,
                    ):
                        last_req = ro
                        outs = getattr(ro, "outputs", None) or []
                        if outs:
                            last_item = outs[0]
                    return last_req, last_item

                spread_res = await asyncio.wait_for(
                    asyncio.gather(*(_gen_one(i, tv) for i, tv in enumerate(temp_ladder))),
                    timeout=82.0,
                )
                all_outputs = [item for _, item in spread_res if item is not None]
                final_output = next((ro for ro, _ in spread_res if ro is not None), None)
            else:
                sampling_params = self._build_vllm_sampling_params(
                    max_tokens=eff_max_tokens,
                    temperature=temperature,
                    min_p=min_p,
                    repetition_penalty=repetition_penalty,
                    frequency_penalty=frequency_penalty,
                    num_candidates=k,
                    stop_sequences=stop_seqs,
                )
                req_id = f"prosode_{uuid.uuid4().hex}"
                final_output = None
                # In vLLM V1, when n > 1, earlier-finishing candidates stop appearing in later
                # streamed RequestOutput chunks; accumulate by output.index so ALL K candidates
                # (especially the crispest/shortest ones that hit EOS first!) are preserved.
                async def _consume_vllm_stream() -> tuple[Any, dict[int, Any]]:
                    last_ro = None
                    by_idx: dict[int, Any] = {}
                    async for req_output in self.vllm_engine.generate(
                        safe_prompt,
                        sampling_params,
                        request_id=req_id,
                        lora_request=lora_req,
                    ):
                        last_ro = req_output
                        for out_item in getattr(req_output, "outputs", None) or []:
                            idx_key = getattr(out_item, "index", len(by_idx))
                            by_idx[int(idx_key)] = out_item
                    return last_ro, by_idx

                final_output, outputs_by_index = await asyncio.wait_for(_consume_vllm_stream(), timeout=82.0)

                all_outputs = [outputs_by_index[i] for i in sorted(outputs_by_index)]
            if final_output is None or not all_outputs:
                raise RuntimeError("vLLM engine returned no completion outputs.")

            raw_candidates = [o.text for o in all_outputs]
            ppls_tmp: list[float] = []
            for o in all_outputs:
                cum_lp = getattr(o, "cumulative_logprob", None)
                tids = getattr(o, "token_ids", None) or []
                if isinstance(cum_lp, (int, float)) and len(tids) >= 10:
                    ppls_tmp.append(math.exp(min(20.0, max(-20.0, -float(cum_lp) / len(tids)))))
                else:
                    ppls_tmp.append(0.0)
            if any(p > 0 for p in ppls_tmp):
                cand_ppls = ppls_tmp
            prompt_tokens = len(getattr(final_output, "prompt_token_ids", None) or []) or budget_info["prompt_tokens_est"]
            completion_tokens = sum(len(getattr(o, "token_ids", None) or []) for o in all_outputs)
        elif self.backend == "llamacpp":
            raw_candidates, prompt_tokens, completion_tokens, cand_ppls = await self._generate_llamacpp(
                prompt=safe_prompt,
                adapter_dir=adapter_dir,
                max_tokens=eff_max_tokens,
                temperature=temperature,
                min_p=min_p,
                repetition_penalty=repetition_penalty,
                num_candidates=k,
                stop_seqs=stop_seqs,
                frequency_penalty=frequency_penalty,
                temp_spread=temp_spread,
            )
            prompt_tokens = prompt_tokens or budget_info["prompt_tokens_est"]
        else:
            adapter_name = f"adp_{self._get_lora_int_id(adapter_key or adapter_url or voice_id)}"
            raw_candidates, prompt_tokens, completion_tokens, cand_logit_scores = await asyncio.to_thread(
                self._generate_transformers_sync,
                prompt=safe_prompt,
                adapter_dir=adapter_dir,
                adapter_name=adapter_name,
                max_tokens=eff_max_tokens,
                temperature=temperature,
                min_p=min_p,
                repetition_penalty=repetition_penalty,
                num_candidates=k,
            )

        return raw_candidates, int(prompt_tokens), int(completion_tokens), cand_ppls, cand_logit_scores

    @staticmethod
    def _adaptive_num_candidates(
        requested_k: int,
        *,
        target_words: int,
        prompt_tokens_est: int,
        backend: str = "vllm",
    ) -> int:
        """Scale parallel candidate count K smoothly on long documents/contexts so decode latency
        and token cost stay fast while keeping full K=6 on short/medium copy."""
        k = max(1, min(int(requested_k), 12))
        if backend not in ("vllm", "llamacpp") and target_words >= 140:
            k = min(k, 4)
        if target_words > 900 or prompt_tokens_est > 8000:
            return min(k, 2)
        if target_words > 450 or prompt_tokens_est > 4000:
            return min(k, 3)
        if target_words > 220 or prompt_tokens_est > 2000:
            return min(k, 4)
        return k

    @staticmethod
    def _needs_quality_retry(
        selected: dict[str, Any],
        *,
        long_doc: bool = False,
        strict: bool = False,
        return_candidates: int = 1,
        temperature: float = DEFAULT_DECODE_CONFIG["temperature"],
        is_notes_mode: bool = False,
        heavy_mode: bool = False,
    ) -> bool:
        """Trigger 1 fast automatic retry batch when batch 1 has low anchor recall, NLI contradiction, hallucination, clipping,
        missing URLs/protected spans, invented quotes, rate/unit swaps, length explosion, max_words overflow, anecdotes,
        surrounding span echo, or duplicate sentences."""
        fa = selected.get("faithfulness") or {}
        guards = selected.get("guards") or {}
        issues = set(fa.get("issues") or [])
        violations = set(guards.get("violations") or [])
        recall = float(fa.get("anchor_recall", 1.0))
        nli_c = guards.get("nli_contradiction")
        clipped = bool(guards.get("clipped_ending"))
        if clipped:
            return True
        if "surrounding_echo" in violations or "duplicate_sentence" in violations:
            return True
        # Always retry on high-impact faithfulness & budget violations (even on long docs!)
        if len(fa.get("missing_urls") or []) > 0:
            return True
        if len(fa.get("missing_protected_spans") or []) > 0:
            return True
        if "invented_quote" in issues:
            return True
        if "rate_unit_mismatch" in issues:
            return True
        if "length_explosion" in issues:
            return True
        if "over_max_words" in violations:
            return True
        if "anecdote_violation" in violations:
            return True
        if "dropped_bullet" in issues or "dropped_bullet" in violations:
            return True
        if "language_mismatch" in issues or "language_mismatch" in violations:
            return True
        if any(v.startswith("pov_flip:") for v in violations):
            return True
        if "person_mismatch" in violations:
            return True
        if "audience_mismatch" in violations:
            return True
        if "tense_mismatch" in violations or "tense_clash" in violations:
            return True
        if "unprompted_greeting" in violations:
            return True
        if strict:
            if len(fa.get("unsupported_sentences") or []) > 0:
                return True
        if long_doc:
            if recall < 0.62:
                return True
            if isinstance(nli_c, (int, float)) and float(nli_c) >= 0.65:
                return True
            hard_halluc = any(
                len(fa.get(k) or []) > 0
                for k in ("halluc_urls", "halluc_handles", "halluc_dollars", "halluc_percents")
            )
            if hard_halluc:
                return True
            return False
        if recall < 0.75:
            return True
        if isinstance(nli_c, (int, float)) and float(nli_c) >= 0.45:
            return True
        if len(fa.get("hallucinated_tokens") or []) > 0:
            return True
        if "verbatim_echo" in violations:
            # Skip wasteful Batch-2 retry when caller explicitly asked for multiple low-temp candidates
            # and Batch 1 already yielded >=2 distinct faithful variations (via temp spread).
            if return_candidates > 1 and float(temperature) <= 0.55:
                uniq_texts = {
                    re.sub(r"\s+", " ", str(s.get("text") or "").strip().lower())
                    for s in (selected.get("all_scores") or [])
                    if str(s.get("text") or "").strip()
                }
                if len(uniq_texts) >= 2:
                    return False
            return True
        if not is_notes_mode:
            copy_ov = float(fa.get("copy_4gram", 0.0) or 0.0)
            has_ai_slop_tell = any(
                v in ("pseudo_deep", "not_x_but_y", "cross_sent_contrast") or v.startswith("slop_word:")
                for v in violations
            )
            if copy_ov >= 0.45 or ("copy_ceiling" in violations and has_ai_slop_tell):
                return True
        return False

    @staticmethod
    def _is_bad_runner_up(
        item: dict[str, Any],
        fa_sum: dict[str, Any] | None,
        viols: list[str],
        *,
        strict: bool = False,
    ) -> bool:
        """Return True when a non-winning candidate has hard hallucination/contradiction/structural defects
        and should NOT be padded into multi-candidate responses.
        """
        vset = set(viols or [])
        hard_v = {
            "nli_contradiction",
            "prompt_echo",
            "clipped_ending",
            "duplicate_paragraph",
            "duplicate_sentence",
            "surrounding_echo",
            "broken_grammar",
            "anecdote_violation",
            "glossary_leak",
            "invented_quote",
            "rate_unit_mismatch",
            "dropped_bullet",
            "language_mismatch",
        }
        if vset & hard_v:
            return True
        if any(v.startswith(("halluc:", "missing_protected:", "forbidden_term:")) for v in vset):
            return True
        if item.get("nli_contradiction") is not None and float(item["nli_contradiction"]) >= 0.45:
            return True
        if isinstance(fa_sum, dict):
            if (fa_sum.get("hallucinated_tokens") or []) or (fa_sum.get("invented_quotes") or []):
                return True
            if (fa_sum.get("missing_protected_spans") or []) or (fa_sum.get("dropped_bullets") or []):
                return True
            if "language_mismatch" in (fa_sum.get("issues") or []):
                return True
            if fa_sum.get("rate_unit_mismatches") or []:
                return True
            if strict:
                if (fa_sum.get("unsupported_sentences") or []) or float(fa_sum.get("anchor_recall", 1.0)) < 0.999:
                    return True
        return False

    @staticmethod
    def _format_top_candidates(
        selected: dict[str, Any],
        limit: int,
        *,
        winner_text: str | None = None,
        winner_faithfulness: dict[str, Any] | None = None,
        winner_violations: list[str] | None = None,
        prefix: str = "",
        suffix: str = "",
        strict: bool = False,
        filter_bad_runner_ups: bool = True,
        stats_out: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Return up to `limit` (1..4) unique faithful candidates sorted by ascending guard_cost.

        Always includes the winning candidate (#1), and prunes runner-ups (#2..#4) that have hard
        hallucination/contradiction/structural violations instead of padding the list with bad rejects.
        """
        clamped = max(1, min(4, int(limit)))
        all_scores = list(selected.get("all_scores") or [])
        chosen_idx = selected.get("chosen_index")
        all_scores.sort(
            key=lambda item: (
                0 if (chosen_idx is not None and item.get("index") == chosen_idx) else 1,
                float(item.get("cost", 0.0)),
                int(item.get("index", 0)),
            )
        )
        seen_keys: set[str] = set()
        out: list[dict[str, Any]] = []
        filtered_count = 0
        for item in all_scores:
            is_winner = (chosen_idx is not None and item.get("index") == chosen_idx)
            raw_txt = (winner_text if (is_winner and winner_text is not None) else str(item.get("text") or "")).strip()
            if not raw_txt:
                continue
            full_txt = f"{prefix}{raw_txt}{suffix}" if (prefix or suffix) else raw_txt
            norm_key = re.sub(r"\s+", " ", full_txt.lower())
            if norm_key in seen_keys:
                continue
            seen_keys.add(norm_key)
            if is_winner and winner_faithfulness is not None:
                fa_sum = winner_faithfulness
            else:
                fa_raw = item.get("faithfulness")
                fa_sum = _faithfulness_summary(fa_raw) if isinstance(fa_raw, dict) and "anchor_recall" in fa_raw else None
            viols = (
                list(winner_violations)
                if (is_winner and winner_violations is not None)
                else list(item.get("violations") or [])
            )
            if (not is_winner) and filter_bad_runner_ups and DaytonaInferenceEngine._is_bad_runner_up(
                item, fa_sum, viols, strict=strict
            ):
                filtered_count += 1
                continue
            cand_row: dict[str, Any] = {
                "text": full_txt,
                "faithfulness": fa_sum,
                "guard_cost": round(float(item.get("cost", 0.0)), 4),
                "violations": viols,
            }
            if "nli_entailment" in item and item["nli_entailment"] is not None:
                cand_row["nli_entailment"] = round(float(item["nli_entailment"]), 4)
            if "nli_contradiction" in item and item["nli_contradiction"] is not None:
                cand_row["nli_contradiction"] = round(float(item["nli_contradiction"]), 4)
            out.append(cand_row)
            if len(out) >= clamped:
                break
        if stats_out is not None:
            stats_out["filtered_candidates_count"] = filtered_count
        return out

    async def infer(
        self,
        *,
        voice_id: str = "default",
        adapter_key: str | None = None,
        adapter_url: str | None = None,
        source_text: str | None = None,
        draft: str | None = None,
        mode: str = "auto",
        facts: str | None = None,
        prompt: str | None = None,
        voice_description: str = VOICE_PRE2022,
        fmt: str = "auto",
        voice_context_type: str = "post",
        target_words: int | None = None,
        max_words: int | None = None,
        max_chars: int | None = None,
        context: str | None = None,
        glossary: dict[str, str] | list[str] | str | None = None,
        protected_spans: list[str] | None = None,
        person: str = "auto",
        audience: str = "auto",
        tense: str = "auto",
        goal: str | None = None,
        register: str = "auto",
        no_anecdotes: bool | None = None,
        strict: bool = False,
        sentence_audit: bool = False,
        avoid: list[str] | None = None,
        banned_strings: list[str] | None = None,
        return_candidates: int = 1,
        max_tokens: int = 512,
        temperature: float = DEFAULT_DECODE_CONFIG["temperature"],
        min_p: float = DEFAULT_DECODE_CONFIG["min_p"],
        repetition_penalty: float = DEFAULT_DECODE_CONFIG["repetition_penalty"],
        frequency_penalty: float = DEFAULT_DECODE_CONFIG["frequency_penalty"],
        num_candidates: int = DEFAULT_DECODE_CONFIG["num_candidates"],
        truncate_context: bool = False,
        avoid_text: str | None = None,
        forbidden_terms: list[str] | None = None,
    ) -> dict[str, Any]:
        """Generate K candidates with damp=0.0 + punctuation Zero-Tell ban and rank via v3 faithfulness + human-zone guard."""
        await self.ensure_loaded()
        is_cold = self._served_requests == 0
        self._served_requests += 1

        adapter_dir, adapter_load_ms = await self._prepare_adapter(voice_id, adapter_key, adapter_url)
        adapter_meta = read_adapter_meta(adapter_dir)
        detected_recipe = str(adapter_meta.get("recipe_version") or "").strip()
        effective_recipe = detected_recipe or (TRANSLATOR_RECIPE_VERSION if adapter_dir is None else "v1_legacy")
        is_modern_faithful = effective_recipe in (*MODERN_FAITHFUL_RECIPES, V2_TRANSLATOR_RECIPE)

        # If caller left the generic default voice description, honor the adapter's trained voice_description
        resolved_voice = voice_description
        if (
            adapter_dir is not None
            and resolved_voice == VOICE_PRE2022
            and isinstance(adapter_meta.get("voice_description"), str)
            and adapter_meta["voice_description"].strip()
        ):
            resolved_voice = adapter_meta["voice_description"].strip()

        fallback_fmt = str(voice_context_type or adapter_meta.get("context_type") or "post").strip() or "post"
        eff_source = (source_text or draft or "").strip() or None
        eff_max_words = int(max_words) if (max_words is not None and int(max_words) > 0) else None
        struct = infer_input_structure(
            eff_source or (facts or ""),
            requested_format=fmt,
            fallback_format=fallback_fmt,
            target_words=target_words,
        )
        eff_target_words = target_words
        if eff_max_words is not None:
            base_tw = int(target_words) if (target_words and int(target_words) > 0) else struct["target_words"]
            eff_target_words = min(base_tw, eff_max_words)
        built_prompt, resolved_mode, audit_source, facts_ref, resolved_tw = _resolve_prompt_and_mode(
            is_v2_translator=(effective_recipe == V2_TRANSLATOR_RECIPE),
            recipe_version=effective_recipe,
            mode=mode,
            source_text=eff_source,
            facts=facts,
            prompt=prompt,
            voice_description=resolved_voice,
            target_words=eff_target_words,
            fmt=fmt,
            context=context,
            glossary=glossary,
            fallback_format=fallback_fmt,
            person=person,
        )
        if eff_max_words is not None:
            resolved_tw = min(resolved_tw, eff_max_words)

        eff_audience = normalize_audience(audience)
        eff_tense = normalize_tense(tense)
        eff_goal = normalize_goal(goal)
        eff_register = normalize_register(register)
        ctrl_lines = build_control_prompt_lines(
            person=person,
            audience=eff_audience,
            tense=eff_tense,
            goal=eff_goal,
            register=eff_register,
            fmt=struct["format"],
            source_text=audit_source or "",
            lang="fr" if is_likely_non_english(audit_source or "") and re.search(r"\b(?:le|la|les|des|une|pour|avec|dans)\b", (audit_source or "").lower()) else "en",
        )
        built_prompt = _inject_control_lines(built_prompt, ctrl_lines)
        person_prompt_hint = " ".join(ctrl_lines)

        merged_forbidden = merge_forbidden_terms(forbidden_terms, avoid, banned_strings)
        clamped_return_candidates = max(1, min(4, int(return_candidates)))

        eff_max_tokens = max_tokens
        stop_seqs: list[str] | None = None
        if resolved_mode in (*MODERN_FAITHFUL_RECIPES, "translate", "translate_telegraphic") and audit_source:
            eff_max_tokens = compute_translation_max_tokens(
                audit_source,
                requested_max_tokens=max_tokens,
                target_words=resolved_tw if (resolved_mode in MODERN_FAITHFUL_RECIPES or eff_max_words is not None) else target_words,
            )
            stop_seqs = list(TRANSLATION_STOP_SEQUENCES)

        # Guarantee safe headroom without letting long-doc candidates ramble for 3,600+ tokens and stall the batch
        if resolved_tw <= 220:
            headroom_floor = min(4096, int(resolved_tw * 2.4 + 24))
        else:
            headroom_floor = min(4096, int(resolved_tw * 1.65 + 190))
        if eff_max_words is not None and protected_spans:
            headroom_floor = min(4096, headroom_floor + 96)
        eff_max_tokens = max(eff_max_tokens, 120, headroom_floor)
        if struct["is_short_copy"]:
            base_stops = list(stop_seqs or TRANSLATION_STOP_SEQUENCES)
            if "\n\n" not in base_stops:
                base_stops.append("\n\n")
            stop_seqs = base_stops

        heavy_reasoning_tokens = 0
        heavy_prose_tokens = 0
        if self.heavy_mode and self.backend == "vllm":
            heavy_in_text = eff_source or (facts or "") or (prompt or "")
            heavy_kind = (
                "ai_draft_rewrite"
                if (eff_source and not _looks_like_bullet_list(eff_source))
                else ("dense_outline" if effective_word_count(heavy_in_text) >= 120 else "sparse_notes")
            )
            heavy_prompt = build_heavy_native_prompt(
                self.tokenizer,
                input_text=heavy_in_text,
                voice_description=resolved_voice,
                target_words=resolved_tw,
                input_kind=heavy_kind,
                person=person,
                audience=eff_audience,
                tense=eff_tense,
                goal=eff_goal,
                register=eff_register,
                fmt=struct["format"],
                no_anecdotes=no_anecdotes,
                context=context,
                glossary=glossary,
            )
            eff_max_tokens = min(1400, max(250, int(resolved_tw * 2.2) + 250))
            eff_num_candidates = max(1, min(int(num_candidates or 4), 4))
            if clamped_return_candidates > 1:
                eff_num_candidates = max(eff_num_candidates, clamped_return_candidates)
            is_long_doc = resolved_tw >= 500
            use_temp_spread = False
            heavy_model_len = int(os.environ.get("VLLM_MAX_MODEL_LEN", "6144"))
            safe_prompt, budget_info = enforce_context_budget(
                heavy_prompt,
                max_model_len=heavy_model_len,
                max_new_tokens=eff_max_tokens + 1400,
                tokenizer=self.tokenizer,
                truncate_context=True,
            )
            prompt_tokens_est = int(budget_info.get("prompt_tokens_est") or 0)
            (
                raw_candidates,
                prompt_tokens,
                completion_tokens,
                cand_ppls,
                heavy_reasoning_tokens,
                heavy_prose_tokens,
            ) = await self._run_heavy_two_phase_generation(
                heavy_prompt=safe_prompt,
                budget_info=budget_info,
                voice_id=voice_id,
                adapter_dir=adapter_dir,
                adapter_key=adapter_key,
                adapter_url=adapter_url,
                prose_max_tokens=eff_max_tokens,
                temperature=temperature,
                min_p=min_p,
                repetition_penalty=repetition_penalty,
                frequency_penalty=frequency_penalty,
                num_candidates=eff_num_candidates,
                seed_offset=0,
            )
            cand_logit_scores = None
            is_modern_faithful = True
            resolved_mode = f"heavy_{heavy_kind}"
            effective_recipe = detected_recipe or HEAVY_V1_RECIPE
        else:
            safe_prompt, budget_info = enforce_context_budget(
                built_prompt,
                max_model_len=self.max_model_len,
                max_new_tokens=self._budget_new_tokens(eff_max_tokens),
                tokenizer=self.tokenizer,
                truncate_context=truncate_context,
            )
            prompt_tokens_est = int(budget_info.get("prompt_tokens_est") or 0)
            eff_num_candidates = self._adaptive_num_candidates(
                int(num_candidates),
                target_words=resolved_tw,
                prompt_tokens_est=prompt_tokens_est,
                backend=self.backend,
            )
            if clamped_return_candidates > 1:
                eff_num_candidates = max(eff_num_candidates, clamped_return_candidates)
            is_long_doc = resolved_tw >= 500 or prompt_tokens_est >= 4000

            use_temp_spread = bool(clamped_return_candidates > 1 and 0.0 < float(temperature) <= 0.55)
            raw_candidates, prompt_tokens, completion_tokens, cand_ppls, cand_logit_scores = await self._run_raw_generation(
                safe_prompt=safe_prompt,
                budget_info=budget_info,
                voice_id=voice_id,
                adapter_dir=adapter_dir,
                adapter_key=adapter_key,
                adapter_url=adapter_url,
                eff_max_tokens=eff_max_tokens,
                temperature=temperature,
                min_p=min_p,
                repetition_penalty=repetition_penalty,
                frequency_penalty=frequency_penalty,
                num_candidates=eff_num_candidates,
                stop_seqs=stop_seqs,
                temp_spread=use_temp_spread,
            )

        norm_req_mode = (mode or "auto").strip().lower()
        is_notes_mode = norm_req_mode in ("notes", "facts") or (
            norm_req_mode not in ("translate", "translate_telegraphic")
            and resolved_mode != "translate"
            and (
                _looks_like_bullet_list(eff_source)
                if eff_source
                else _looks_like_bullet_list(facts or "")
            )
        )

        retry_used = False
        if is_modern_faithful and (eff_source or (facts and facts.strip())):
            sel_tw = (
                resolved_tw
                if (
                    resolved_mode not in ("translate", *MODERN_FAITHFUL_RECIPES)
                    or target_words
                    or eff_max_words is not None
                    or struct["is_short_copy"]
                )
                else None
            )
            cand_nli_scores = await self._score_candidates_nli(
                source_text=audit_source,
                candidates=raw_candidates,
                glossary=glossary,
                prefer_strong_nli=bool(sentence_audit or strict),
            )
            selected = select_best_translation_candidate(
                raw_candidates,
                source_text=audit_source,
                target_words=sel_tw,
                max_words=eff_max_words,
                max_chars=max_chars,
                logit_scores=cand_logit_scores,
                cand_ppls=cand_ppls,
                nli_scores=cand_nli_scores,
                glossary=glossary,
                protected_spans=protected_spans,
                is_short_copy=struct["is_short_copy"],
                single_paragraph=struct["is_short_copy"],
                avoid_text=avoid_text,
                forbidden_terms=merged_forbidden,
                fmt=struct["format"],
                person=person,
                audience=eff_audience,
                tense=eff_tense,
                no_anecdotes=no_anecdotes,
                strict=strict,
                is_notes_mode=is_notes_mode,
                context=context,
            )
            # Automatic 1-batch rescue if best candidate still failed anchor recall, NLI, hallucination, clipping, or verbatim echo
            if self._needs_quality_retry(
                selected,
                long_doc=is_long_doc,
                strict=strict,
                return_candidates=clamped_return_candidates,
                temperature=float(temperature),
                is_notes_mode=is_notes_mode,
                heavy_mode=bool(self.heavy_mode),
            ):
                retry_used = True
                sel_fa = selected.get("faithfulness") or {}
                sel_guards = selected.get("guards") or {}
                sel_viols = set(sel_guards.get("violations") or [])
                sel_nli_c = sel_guards.get("nli_contradiction")
                is_echo_only_retry = (
                    ("verbatim_echo" in sel_viols or float(sel_fa.get("copy_4gram", 0.0)) >= 0.78)
                    and float(sel_fa.get("anchor_recall", 1.0)) >= 0.85
                    and len(sel_fa.get("hallucinated_tokens") or []) == 0
                    and not bool(sel_guards.get("clipped_ending"))
                    and not (isinstance(sel_nli_c, (int, float)) and float(sel_nli_c) >= 0.45)
                    and ("dropped_bullet" not in sel_viols)
                )
                retry_notes = ensure_anchors_in_notes(
                    audit_source,
                    strip_prose_to_choppy_notes(audit_source, aggressive=is_echo_only_retry, person=person),
                )
                retry_voice = resolved_voice
                cjk_hint = ""
                if is_cjk_heavy(audit_source):
                    if "same language" not in (retry_voice or "").lower():
                        retry_voice = f"{(retry_voice or '').strip()} (write in the same language as Notes)".strip()
                    cjk_hint = "Write strictly in the same language and script as the notes."
                if is_echo_only_retry:
                    retry_hint = (
                        f"{struct['structure_hint']} {person_prompt_hint} {cjk_hint} Rewrite completely in fresh natural cadence using the target voice "
                        "(never repeat the input phrasing verbatim). Keep every exact fact, name, and number."
                    ).strip()
                    retry_temp = min(1.05, max(float(temperature), 0.92))
                else:
                    retry_hint = (
                        f"{struct['structure_hint']} {person_prompt_hint} {cjk_hint} Cover every exact name, number, and fact below naturally in the target voice "
                        "(do not copy bullet phrasing verbatim). Invent nothing."
                    ).strip()
                    # Keep retry temperature in the proven human-decoding band (never collapse to 0.55,
                    # which causes verbatim echoing and AI-detector regressions).
                    retry_temp = round(max(0.85, min(float(temperature) - 0.02, 0.92)), 3) if float(temperature) >= 0.70 else float(temperature)
                unmet_ctrl_viols = [
                    v for v in ("person_mismatch", "audience_mismatch", "tense_mismatch", "tense_clash")
                    if v in sel_viols
                ]
                retry_ctrl_lines = build_control_prompt_lines(
                    person=person,
                    audience=eff_audience,
                    tense=eff_tense,
                    goal=eff_goal,
                    register=eff_register,
                    fmt=struct["format"],
                    source_text=audit_source or "",
                    reinforced_violations=unmet_ctrl_viols,
                )
                retry_prompt = build_prompt(
                    facts=retry_notes,
                    voice=retry_voice,
                    target_words=resolved_tw,
                    fmt=struct["format"],
                    context=context,
                    glossary=glossary,
                    structure_hint=retry_hint,
                )
                retry_prompt = _inject_control_lines(retry_prompt, retry_ctrl_lines)
                safe_retry_prompt, retry_budget = enforce_context_budget(
                    retry_prompt,
                    max_model_len=self.max_model_len,
                    max_new_tokens=self._budget_new_tokens(eff_max_tokens),
                    tokenizer=self.tokenizer,
                    truncate_context=truncate_context,
                )
                if is_long_doc:
                    retry_k = min(eff_num_candidates, 2)
                elif resolved_tw > 220 or prompt_tokens_est > 2000:
                    retry_k = min(eff_num_candidates, 4)
                else:
                    retry_k = max(eff_num_candidates, 4) if self.backend in ("vllm", "llamacpp") else eff_num_candidates
                if self.heavy_mode and self.backend == "vllm":
                    # On echo/high-copy retries, rebuild the heavy prompt from choppy `retry_notes`
                    # (`input_kind="sparse_notes"`) so Batch 2 NEVER re-feeds verbatim AI-slop prose!
                    # On unmet POV/audience/tense retries, rebuild with reinforced_violations!
                    use_choppy_heavy_retry = bool(
                        is_echo_only_retry
                        or ("verbatim_echo" in sel_viols)
                        or float(sel_fa.get("copy_4gram", 0.0)) >= 0.45
                    )
                    if (use_choppy_heavy_retry and retry_notes) or unmet_ctrl_viols:
                        heavy_retry_raw = build_heavy_native_prompt(
                            self.tokenizer,
                            input_text=retry_notes if (use_choppy_heavy_retry and retry_notes) else heavy_in_text,
                            voice_description=retry_voice,
                            target_words=resolved_tw,
                            input_kind="sparse_notes" if (use_choppy_heavy_retry and retry_notes) else heavy_kind,
                            person=person,
                            audience=eff_audience,
                            tense=eff_tense,
                            goal=eff_goal,
                            register=eff_register,
                            fmt=struct["format"],
                            no_anecdotes=no_anecdotes,
                            context=context,
                            glossary=glossary,
                            reinforced_violations=unmet_ctrl_viols,
                        )
                        heavy_model_len = int(os.environ.get("VLLM_MAX_MODEL_LEN", "6144"))
                        heavy_retry_prompt, heavy_retry_budget = enforce_context_budget(
                            heavy_retry_raw,
                            max_model_len=heavy_model_len,
                            max_new_tokens=eff_max_tokens + 1400,
                            tokenizer=self.tokenizer,
                            truncate_context=True,
                        )
                    else:
                        heavy_retry_prompt, heavy_retry_budget = safe_prompt, budget_info
                    heavy_retry_k = min(max(eff_num_candidates, 3), 4) if use_choppy_heavy_retry else min(eff_num_candidates, 2)
                    heavy_retry_temp = min(1.02, max(float(retry_temp), 0.94)) if use_choppy_heavy_retry else retry_temp
                    r_cands, r_pt, r_ct, r_ppls, r_rt, r_ptok = await self._run_heavy_two_phase_generation(
                        heavy_prompt=heavy_retry_prompt,
                        budget_info=heavy_retry_budget,
                        voice_id=voice_id,
                        adapter_dir=adapter_dir,
                        adapter_key=adapter_key,
                        adapter_url=adapter_url,
                        prose_max_tokens=eff_max_tokens,
                        temperature=heavy_retry_temp,
                        min_p=min_p,
                        repetition_penalty=repetition_penalty,
                        frequency_penalty=frequency_penalty,
                        num_candidates=heavy_retry_k,
                        seed_offset=1,
                    )
                    r_logits = None
                    heavy_reasoning_tokens += r_rt
                    heavy_prose_tokens += r_ptok
                else:
                    r_cands, r_pt, r_ct, r_ppls, r_logits = await self._run_raw_generation(
                        safe_prompt=safe_retry_prompt,
                        budget_info=retry_budget,
                        voice_id=voice_id,
                        adapter_dir=adapter_dir,
                        adapter_key=adapter_key,
                        adapter_url=adapter_url,
                        eff_max_tokens=eff_max_tokens,
                        temperature=retry_temp,
                        min_p=min_p,
                        repetition_penalty=repetition_penalty,
                        frequency_penalty=frequency_penalty,
                        num_candidates=retry_k,
                        stop_seqs=stop_seqs,
                    )
                prompt_tokens += r_pt
                completion_tokens += r_ct
                r_nli = await self._score_candidates_nli(
                    source_text=audit_source,
                    candidates=r_cands,
                    glossary=glossary,
                    prefer_strong_nli=bool(sentence_audit or strict),
                )
                all_cands = list(raw_candidates) + list(r_cands)
                all_ppls: list[float] | None = None
                if cand_ppls or r_ppls:
                    all_ppls = (list(cand_ppls) if cand_ppls else [0.0] * len(raw_candidates)) + (
                        list(r_ppls) if r_ppls else [0.0] * len(r_cands)
                    )
                all_logits: list[dict[str, float]] | None = None
                if cand_logit_scores or r_logits:
                    all_logits = (
                        list(cand_logit_scores) if cand_logit_scores else [{} for _ in raw_candidates]
                    ) + (list(r_logits) if r_logits else [{} for _ in r_cands])
                all_nli: list[dict[str, Any]] | None = None
                if cand_nli_scores or r_nli:
                    all_nli = (
                        list(cand_nli_scores)
                        if cand_nli_scores
                        else [{"contradiction_max": 0.0, "entailment_mean": 1.0, "unsupported_frac": 0.0}] * len(raw_candidates)
                    ) + (
                        list(r_nli)
                        if r_nli
                        else [{"contradiction_max": 0.0, "entailment_mean": 1.0, "unsupported_frac": 0.0}] * len(r_cands)
                    )
                selected = select_best_translation_candidate(
                    all_cands,
                    source_text=audit_source,
                    target_words=sel_tw,
                    max_words=eff_max_words,
                    max_chars=max_chars,
                    logit_scores=all_logits,
                    cand_ppls=all_ppls,
                    nli_scores=all_nli,
                    glossary=glossary,
                    protected_spans=protected_spans,
                    is_short_copy=struct["is_short_copy"],
                    single_paragraph=struct["is_short_copy"],
                    avoid_text=avoid_text,
                    forbidden_terms=merged_forbidden,
                    fmt=struct["format"],
                    person=person,
                    audience=eff_audience,
                    tense=eff_tense,
                    no_anecdotes=no_anecdotes,
                    strict=strict,
                    is_notes_mode=is_notes_mode,
                    context=context,
                )
            faithfulness = selected["faithfulness"]
        else:
            source_ref = ((context or "") + "\n" + audit_source).strip()
            selected = select_best_candidate(
                raw_candidates,
                source_text=source_ref,
                facts=facts_ref,
                target_words=resolved_tw,
            )
            faithfulness = (
                _faithfulness_summary(
                    audit_faithfulness_1to1(
                        eff_source or audit_source,
                        selected["text"],
                        glossary=glossary,
                        protected_spans=protected_spans,
                    )
                )
                if (eff_source or (facts and facts.strip()))
                else None
            )

        final_text = selected["text"]
        guards_out = dict(selected["guards"])
        guards_out["num_candidates"] = eff_num_candidates
        guards_out["temp_spread_used"] = bool(use_temp_spread)
        if is_likely_non_english(audit_source or ""):
            guards_out["nli_model"] = "mdeberta" if self.mnli_ready else "none"
        else:
            guards_out["nli_model"] = "deberta" if self.nli_ready else "none"
        if retry_used:
            guards_out["quality_retry_used"] = True

        if strict and faithfulness is not None:
            final_text, faithfulness, guards_out = apply_strict_postprocess(
                text=final_text,
                faithfulness=faithfulness,
                guards=guards_out,
                source_text=audit_source,
                glossary=glossary,
                protected_spans=protected_spans,
                max_words=eff_max_words,
                is_span_reroll=False,
            )

        # Unconditional explicit max_words enforcement (applies even when strict=False)
        if eff_max_words is not None and effective_word_count(final_text) > eff_max_words:
            final_text, faithfulness, guards_out = enforce_max_words_budget(
                text=final_text,
                faithfulness=faithfulness,
                guards=guards_out,
                source_text=audit_source,
                max_words=eff_max_words,
                glossary=glossary,
                protected_spans=protected_spans,
                is_span_reroll=False,
            )
            if strict and faithfulness is not None:
                final_text, faithfulness, guards_out = apply_strict_postprocess(
                    text=final_text,
                    faithfulness=faithfulness,
                    guards=guards_out,
                    source_text=audit_source,
                    glossary=glossary,
                    protected_spans=protected_spans,
                    max_words=eff_max_words,
                    is_span_reroll=False,
                )

        # Winning-candidate bidirectional per-sentence NLI meaning-drift audit (~15-30ms warm)
        if audit_source and final_text and faithfulness is not None:
            bidir = await self._audit_winner_sentences_bidirectional(
                source_text=audit_source,
                draft_text=final_text,
                glossary=glossary,
                context=context,
                prefer_strong_nli=bool(sentence_audit or strict),
            )
            if bidir is not None:
                # If bidirectional sentence_audit flags a contradiction on the winner, demote it and
                # promote the lowest-cost clean runner-up BEFORE returning the response.
                final_text, faithfulness, guards_out, bidir, _swapped = await self._maybe_promote_non_contradicted_runner_up(
                    selected=selected,
                    winner_text=final_text,
                    winner_faithfulness=faithfulness,
                    winner_guards=guards_out,
                    winner_bidir=bidir,
                    audit_source=audit_source,
                    glossary=glossary,
                    context=context,
                    strict=strict,
                    prefer_strong_nli=bool(sentence_audit or strict),
                )
                guards_out["audit_nli_model"] = bidir["judge"]
                drift_rows = bidir.get("drift_sentences") or []
                if drift_rows:
                    faithfulness["drift_sentences"] = drift_rows
                    cur_issues = list(faithfulness.get("issues") or [])
                    if (
                        "meaning_drift" not in cur_issues
                        and "nli_contradiction" not in cur_issues
                        and "unsupported_claim" not in cur_issues
                    ):
                        cur_issues.append("meaning_drift")
                        faithfulness["issues"] = cur_issues
                    if strict and any(r.get("status") in ("contradiction", "unsupported") for r in drift_rows):
                        faithfulness["strict_passed"] = False
                if sentence_audit or strict:
                    faithfulness["sentence_audit"] = bidir.get("sentence_audit") or []

        # Never fail silently on unmet POV / audience / tense constraints after final selection + postprocess
        infer_warnings: list[str] = _build_unmet_constraint_warnings(
            guards_out.get("violations"),
            person=person,
            audience=eff_audience,
            tense=eff_tense,
            fmt=struct["format"],
        )
        if infer_warnings and faithfulness is not None:
            cur_iss = list(faithfulness.get("issues") or [])
            for tag in ("person_mismatch", "audience_mismatch", "tense_mismatch", "tense_clash"):
                if tag in (guards_out.get("violations") or []) and tag not in cur_iss:
                    cur_iss.append(tag)
            faithfulness["issues"] = cur_iss
            faithfulness["strict_passed"] = False
        if faithfulness is not None:
            final_copy_ov = float(faithfulness.get("copy_4gram", 0.0) or 0.0)
            if final_copy_ov >= 0.75:
                infer_warnings.append(
                    f"High source phrasing overlap (copy_4gram={final_copy_ov:.2f}): the model closely mirrored the input wording. "
                    "Pass shorter 5-10 word shorthand fragments or re-roll with revise_in_voice(mode='reroll_full') for stronger voice rewrite."
                )
            if "unprompted_greeting" in (guards_out.get("violations") or []):
                infer_warnings.append(
                    "Detected an unprompted email-greeting opener (e.g. 'Thanks for the feedback.') absent from notes/context. "
                    "Delete it via revise_in_voice(mode='atomic', replacements=[{find: ..., replace: ''}]) ($0 GPU cost)."
                )

        total_tokens = int(prompt_tokens) + int(completion_tokens)
        usage_payload: dict[str, Any] = {
            "prompt_tokens": int(prompt_tokens),
            "completion_tokens": int(completion_tokens),
            "total_tokens": total_tokens,
        }
        if self.heavy_mode:
            usage_payload["reasoning_tokens"] = int(heavy_reasoning_tokens)
            usage_payload["prose_tokens"] = int(heavy_prose_tokens)
        resp: dict[str, Any] = {
            "text": final_text,
            "usage": usage_payload,
            "model": self.base_model,
            "tier": "heavy" if self.heavy_mode else "standard",
            "voice_id": voice_id,
            "adapter_key": adapter_key,
            "adapter_load_ms": adapter_load_ms,
            "recipe_version": effective_recipe,
            "mode": resolved_mode,
            "inferred_format": struct["format"],
            "sandbox_id": get_sandbox_id(),
            "cold_start": is_cold,
            "backend": self.backend,
            "humanbase_active": self.humanbase_active,
            "humanbase_r2_key": self.humanbase_r2_key,
            "guards": guards_out,
            "faithfulness": faithfulness,
        }
        if infer_warnings:
            resp["warnings"] = infer_warnings
        if clamped_return_candidates > 1:
            cand_stats: dict[str, Any] = {}
            resp["candidates"] = self._format_top_candidates(
                selected,
                clamped_return_candidates,
                winner_text=final_text,
                winner_faithfulness=faithfulness,
                winner_violations=guards_out.get("violations"),
                strict=strict,
                filter_bad_runner_ups=True,
                stats_out=cand_stats,
            )
            if cand_stats.get("filtered_candidates_count", 0) > 0:
                resp["filtered_candidates_count"] = int(cand_stats["filtered_candidates_count"])
        return resp

    async def revise(
        self,
        *,
        voice_id: str = "default",
        adapter_key: str | None = None,
        adapter_url: str | None = None,
        draft: str,
        source_text: str | None = None,
        mode: str | None = None,
        replacements: list[dict[str, Any]] | None = None,
        target_span: str | None = None,
        paragraph_index: int | None = None,
        replacement_facts: str | None = None,
        feedback: str | None = None,
        fix_facts: str | None = None,
        voice_description: str = VOICE_PRE2022,
        fmt: str = "auto",
        voice_context_type: str = "post",
        target_words: int | None = None,
        max_words: int | None = None,
        max_chars: int | None = None,
        context: str | None = None,
        glossary: dict[str, str] | list[str] | str | None = None,
        protected_spans: list[str] | None = None,
        person: str = "auto",
        audience: str = "auto",
        tense: str = "auto",
        goal: str | None = None,
        register: str = "auto",
        no_anecdotes: bool | None = None,
        strict: bool = False,
        sentence_audit: bool = False,
        avoid: list[str] | None = None,
        banned_strings: list[str] | None = None,
        return_candidates: int = 1,
        max_tokens: int = 512,
        temperature: float = DEFAULT_DECODE_CONFIG["temperature"],
        min_p: float = DEFAULT_DECODE_CONFIG["min_p"],
        repetition_penalty: float = DEFAULT_DECODE_CONFIG["repetition_penalty"],
        frequency_penalty: float = DEFAULT_DECODE_CONFIG["frequency_penalty"],
        num_candidates: int = DEFAULT_DECODE_CONFIG["num_candidates"],
        truncate_context: bool = False,
    ) -> dict[str, Any]:
        """Agentic targeted revision without frontier-LLM rewrites.

        - Mode `atomic`: applies exact token/phrase `replacements` in-place (0 GPU tokens, preserves
          ~99% of pre-RLHF LoRA tokens untouched).
        - Mode `reroll_span`: locates `target_span` or `paragraph_index` and re-generates ONLY that
          passage with the user's pre-RLHF voice LoRA using ONLY positive `replacement_facts`
          (or `fix_facts` alias; NEVER passes raw editing `feedback` to the base model).
        - Mode `reroll_full`: re-generates the entire draft with the voice LoRA from positive
          `replacement_facts` / `source_text` + concise exact-term `glossary`.
        """
        working_draft = str(draft or "").strip()
        if not working_draft:
            raise ValueError("Provide a non-empty 'draft' to revise.")

        req_mode = (mode or "").strip().lower()
        if req_mode and req_mode not in ("auto", "atomic", "reroll_span", "reroll_full"):
            raise ValueError("Unsupported revise mode. Use 'atomic', 'reroll_span', or 'reroll_full'.")

        warnings_out: list[str] = []
        if feedback and feedback.strip():
            warnings_out.append(
                "'feedback' is deprecated and ignored by pre-RLHF voice models; "
                "pass positive 'replacement_facts' and/or 'avoid' instead."
            )

        eff_max_words = int(max_words) if (max_words is not None and int(max_words) > 0) else None
        clamped_return_candidates = max(1, min(4, int(return_candidates)))
        eff_facts = (replacement_facts or fix_facts or "").strip() or None
        has_reps = bool(replacements and len(replacements) > 0)
        has_span = bool((target_span and target_span.strip()) or paragraph_index is not None)
        has_avoid = bool((avoid and len(avoid) > 0) or (banned_strings and len(banned_strings) > 0))
        has_reroll_intent = bool(
            eff_facts or (feedback and feedback.strip()) or has_span or has_avoid or req_mode in ("reroll_span", "reroll_full")
        )

        applied_info: dict[str, Any] | None = None
        if has_reps:
            applied_info = apply_atomic_replacements(working_draft, replacements or [])
            working_draft = applied_info["text"]

        # Pure atomic mode: instant $0 GPU fix, zero LoRA tokens touched outside replacement spans
        if req_mode == "atomic" or (has_reps and not has_reroll_intent and req_mode != "reroll_full"):
            if not has_reps:
                raise ValueError("mode='atomic' requires non-empty 'replacements'.")
            audit_ref = (source_text or draft).strip()
            faithfulness = _faithfulness_summary(
                audit_faithfulness_1to1(
                    audit_ref,
                    working_draft,
                    glossary=glossary,
                    protected_spans=protected_spans,
                )
            )
            if strict:
                working_draft, faithfulness, _ = apply_strict_postprocess(
                    text=working_draft,
                    faithfulness=faithfulness,
                    guards={"violations": []},
                    source_text=audit_ref,
                    glossary=glossary,
                    protected_spans=protected_spans,
                    max_words=eff_max_words,
                    is_span_reroll=True,
                )
            atomic_resp: dict[str, Any] = {
                "text": working_draft,
                "revise_mode": "atomic",
                "applied_replacements": applied_info["applied"] if applied_info else [],
                "unmatched_replacements": applied_info["unmatched"] if applied_info else [],
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                "model": self.base_model,
                "voice_id": voice_id,
                "adapter_key": adapter_key,
                "adapter_load_ms": 0.0,
                "recipe_version": TRANSLATOR_RECIPE_VERSION,
                "sandbox_id": get_sandbox_id(),
                "cold_start": False,
                "backend": self.backend,
                "faithfulness": faithfulness,
            }
            if warnings_out:
                atomic_resp["warnings"] = warnings_out
            return atomic_resp

        # Span-level voice-LoRA re-roll (preserves surrounding paragraphs verbatim)
        span_loc = (
            None
            if req_mode == "reroll_full"
            else locate_target_span(working_draft, target_span=target_span, paragraph_index=paragraph_index)
        )
        if req_mode == "reroll_span" and span_loc is None:
            raise ValueError("mode='reroll_span' requires 'target_span' or 'paragraph_index'.")

        if span_loc is not None:
            await self.ensure_loaded()
            is_cold = self._served_requests == 0
            self._served_requests += 1

            adapter_dir, adapter_load_ms = await self._prepare_adapter(voice_id, adapter_key, adapter_url)
            adapter_meta = read_adapter_meta(adapter_dir)
            resolved_voice = voice_description
            if (
                adapter_dir is not None
                and resolved_voice == VOICE_PRE2022
                and isinstance(adapter_meta.get("voice_description"), str)
                and adapter_meta["voice_description"].strip()
            ):
                resolved_voice = adapter_meta["voice_description"].strip()

            fallback_fmt = str(voice_context_type or adapter_meta.get("context_type") or "prose").strip() or "prose"
            span_tw_req = (
                min(int(target_words), eff_max_words)
                if (target_words and eff_max_words is not None)
                else (eff_max_words if eff_max_words is not None else target_words)
            )
            span_prompt, span_audit_src, span_tw, span_struct = build_revise_span_prompt(
                original_span=span_loc["span"],
                voice=resolved_voice,
                feedback=feedback,
                replacement_facts=replacement_facts,
                fix_facts=fix_facts,
                prefix=span_loc["prefix"],
                suffix=span_loc["suffix"],
                glossary=glossary,
                context=context,
                fmt=fmt,
                fallback_format=fallback_fmt,
                target_words=span_tw_req,
                max_chars=max_chars,
            )
            eff_audience = normalize_audience(audience)
            eff_tense = normalize_tense(tense)
            eff_goal = normalize_goal(goal)
            eff_register = normalize_register(register)
            span_ctrl_lines = build_control_prompt_lines(
                person=person,
                audience=eff_audience,
                tense=eff_tense,
                goal=eff_goal,
                register=eff_register,
                fmt=span_struct["format"],
                source_text=span_audit_src or "",
            )
            span_prompt = _inject_control_lines(span_prompt, span_ctrl_lines)
            if eff_max_words is not None:
                span_tw = min(span_tw, eff_max_words)
            eff_max_tokens = max(160, min(max_tokens, int(span_tw * 2.6 + 64)))
            is_single_para = "\n\n" not in span_loc["span"]
            is_mid_doc = bool(span_loc["prefix"].strip())
            span_forbidden = merge_forbidden_terms(span_struct.get("forbidden_terms"), avoid, banned_strings)
            span_stops = list(TRANSLATION_STOP_SEQUENCES)
            span_reasoning_tokens = 0
            span_prose_tokens = 0
            if self.heavy_mode and self.backend == "vllm":
                heavy_span_input, heavy_span_kind, heavy_span_ctx = _build_heavy_reroll_span_inputs(
                    original_span=span_loc["span"],
                    eff_facts=eff_facts,
                    prefix=span_loc["prefix"],
                    suffix=span_loc["suffix"],
                    context=context,
                    span_tw=span_tw,
                    is_single_para=is_single_para,
                    person=person,
                    forbidden_terms=span_forbidden,
                    include_boundary=True,
                )
                heavy_span_prompt = build_heavy_native_prompt(
                    self.tokenizer,
                    input_text=heavy_span_input,
                    voice_description=resolved_voice,
                    target_words=span_tw,
                    input_kind=heavy_span_kind,
                    person=person,
                    audience=eff_audience,
                    tense=eff_tense,
                    goal=eff_goal,
                    register=eff_register,
                    fmt=span_struct["format"],
                    no_anecdotes=no_anecdotes,
                    context=heavy_span_ctx,
                    glossary=glossary,
                )
                heavy_model_len = int(os.environ.get("VLLM_MAX_MODEL_LEN", "6144"))
                eff_max_tokens = min(900, max(180, int(span_tw * 2.4) + 160))
                eff_num_candidates = max(1, min(int(num_candidates or 4), 4))
                if clamped_return_candidates > 1:
                    eff_num_candidates = max(eff_num_candidates, clamped_return_candidates)
                safe_prompt, budget_info = enforce_context_budget(
                    heavy_span_prompt,
                    max_model_len=heavy_model_len,
                    max_new_tokens=eff_max_tokens + 900,
                    tokenizer=self.tokenizer,
                    truncate_context=True,
                )
                span_is_long = span_tw >= 500
                (
                    raw_candidates,
                    prompt_tokens,
                    completion_tokens,
                    cand_ppls,
                    span_reasoning_tokens,
                    span_prose_tokens,
                ) = await self._run_heavy_two_phase_generation(
                    heavy_prompt=safe_prompt,
                    budget_info=budget_info,
                    voice_id=voice_id,
                    adapter_dir=adapter_dir,
                    adapter_key=adapter_key,
                    adapter_url=adapter_url,
                    prose_max_tokens=eff_max_tokens,
                    temperature=temperature,
                    min_p=min_p,
                    repetition_penalty=repetition_penalty,
                    frequency_penalty=frequency_penalty,
                    num_candidates=eff_num_candidates,
                    seed_offset=0,
                    max_think_tokens=900,
                )
                cand_logit_scores = None
            else:
                safe_prompt, budget_info = enforce_context_budget(
                    span_prompt,
                    max_model_len=self.max_model_len,
                    max_new_tokens=self._budget_new_tokens(eff_max_tokens),
                    tokenizer=self.tokenizer,
                    truncate_context=truncate_context,
                )
                span_prompt_est = int(budget_info.get("prompt_tokens_est") or 0)
                eff_num_candidates = self._adaptive_num_candidates(
                    int(num_candidates),
                    target_words=span_tw,
                    prompt_tokens_est=span_prompt_est,
                    backend=self.backend,
                )
                if clamped_return_candidates > 1:
                    eff_num_candidates = max(eff_num_candidates, clamped_return_candidates)
                span_is_long = span_tw >= 500 or span_prompt_est >= 4000
                raw_candidates, prompt_tokens, completion_tokens, cand_ppls, cand_logit_scores = await self._run_raw_generation(
                    safe_prompt=safe_prompt,
                    budget_info=budget_info,
                    voice_id=voice_id,
                    adapter_dir=adapter_dir,
                    adapter_key=adapter_key,
                    adapter_url=adapter_url,
                    eff_max_tokens=eff_max_tokens,
                    temperature=temperature,
                    min_p=min_p,
                    repetition_penalty=repetition_penalty,
                    frequency_penalty=frequency_penalty,
                    num_candidates=eff_num_candidates,
                    stop_seqs=span_stops,
                )
            span_nli_scores = await self._score_candidates_nli(
                source_text=span_audit_src,
                candidates=raw_candidates,
                glossary=glossary,
            )
            span_is_notes_mode = bool((replacement_facts and replacement_facts.strip()) or (fix_facts and fix_facts.strip()))
            selected = select_best_translation_candidate(
                raw_candidates,
                source_text=span_audit_src,
                target_words=span_tw,
                max_words=eff_max_words,
                max_chars=max_chars,
                logit_scores=cand_logit_scores,
                cand_ppls=cand_ppls,
                nli_scores=span_nli_scores,
                glossary=glossary,
                protected_spans=protected_spans,
                is_short_copy=False,
                single_paragraph=is_single_para,
                join_paragraphs=False,
                avoid_text=span_loc["span"],
                prefix_text=span_loc["prefix"],
                suffix_text=span_loc["suffix"],
                is_span_reroll=True,
                is_mid_document=is_mid_doc,
                forbidden_terms=span_forbidden,
                fmt=span_struct["format"],
                person=person,
                audience=eff_audience,
                tense=eff_tense,
                no_anecdotes=no_anecdotes,
                strict=strict,
                is_notes_mode=span_is_notes_mode,
            )
            retry_used = False
            if self._needs_quality_retry(selected, long_doc=span_is_long, strict=strict):
                retry_used = True
                retry_temp = max(0.84, min(float(temperature), 0.90)) if float(temperature) >= 0.70 else float(temperature)
                sel_viols = set((selected.get("guards") or {}).get("violations") or [])
                span_unmet_ctrl = [
                    v for v in ("person_mismatch", "audience_mismatch", "tense_mismatch", "tense_clash")
                    if v in sel_viols
                ]
                if self.heavy_mode and self.backend == "vllm":
                    had_surr_echo = "surrounding_echo" in sel_viols
                    r_heavy_in, r_heavy_kind, r_heavy_ctx = _build_heavy_reroll_span_inputs(
                        original_span=span_loc["span"],
                        eff_facts=eff_facts,
                        prefix=span_loc["prefix"],
                        suffix=span_loc["suffix"],
                        context=context,
                        span_tw=span_tw,
                        is_single_para=is_single_para,
                        person=person,
                        forbidden_terms=span_forbidden,
                        include_boundary=not had_surr_echo,
                    )
                    r_heavy_prompt = build_heavy_native_prompt(
                        self.tokenizer,
                        input_text=r_heavy_in,
                        voice_description=resolved_voice,
                        target_words=span_tw,
                        input_kind=r_heavy_kind,
                        person=person,
                        audience=eff_audience,
                        tense=eff_tense,
                        goal=eff_goal,
                        register=eff_register,
                        fmt=span_struct["format"],
                        no_anecdotes=no_anecdotes,
                        context=r_heavy_ctx,
                        glossary=glossary,
                        reinforced_violations=span_unmet_ctrl,
                    )
                    heavy_model_len = int(os.environ.get("VLLM_MAX_MODEL_LEN", "6144"))
                    safe_retry_prompt, retry_budget = enforce_context_budget(
                        r_heavy_prompt,
                        max_model_len=heavy_model_len,
                        max_new_tokens=eff_max_tokens + 900,
                        tokenizer=self.tokenizer,
                        truncate_context=True,
                    )
                    r_cands, r_pt, r_ct, r_ppls, r_rt, r_ptok = await self._run_heavy_two_phase_generation(
                        heavy_prompt=safe_retry_prompt,
                        budget_info=retry_budget,
                        voice_id=voice_id,
                        adapter_dir=adapter_dir,
                        adapter_key=adapter_key,
                        adapter_url=adapter_url,
                        prose_max_tokens=eff_max_tokens,
                        temperature=retry_temp,
                        min_p=min_p,
                        repetition_penalty=repetition_penalty,
                        frequency_penalty=frequency_penalty,
                        num_candidates=min(eff_num_candidates, 2),
                        seed_offset=1,
                        max_think_tokens=900,
                    )
                    r_logits = None
                    span_reasoning_tokens += r_rt
                    span_prose_tokens += r_ptok
                else:
                    retry_notes = ensure_anchors_in_notes(span_audit_src, strip_prose_to_choppy_notes(span_audit_src))
                    retry_hint = (
                        f"Write ONE concise {'mid-document ' if is_mid_doc else ''}"
                        f"{'sentence' if span_tw <= 18 else 'paragraph'} (~{span_tw} words) "
                        "covering ONLY the exact facts below. No greeting, no extra paragraphs."
                    )
                    retry_prompt = build_prompt(
                        facts=retry_notes,
                        voice=resolved_voice,
                        target_words=span_tw,
                        fmt=span_struct["format"],
                        context=context,
                        glossary=glossary,
                        structure_hint=retry_hint,
                    )
                    retry_span_ctrl = build_control_prompt_lines(
                        person=person,
                        audience=eff_audience,
                        tense=eff_tense,
                        goal=eff_goal,
                        register=eff_register,
                        fmt=span_struct["format"],
                        source_text=span_audit_src or "",
                        reinforced_violations=span_unmet_ctrl,
                    )
                    retry_prompt = _inject_control_lines(retry_prompt, retry_span_ctrl)
                    safe_retry_prompt, retry_budget = enforce_context_budget(
                        retry_prompt,
                        max_model_len=self.max_model_len,
                        max_new_tokens=self._budget_new_tokens(eff_max_tokens),
                        tokenizer=self.tokenizer,
                        truncate_context=truncate_context,
                    )
                    retry_k = min(eff_num_candidates, 2) if span_is_long else (
                        min(eff_num_candidates, 4) if span_tw > 220 else max(eff_num_candidates, 4)
                    )
                    r_cands, r_pt, r_ct, r_ppls, r_logits = await self._run_raw_generation(
                        safe_prompt=safe_retry_prompt,
                        budget_info=retry_budget,
                        voice_id=voice_id,
                        adapter_dir=adapter_dir,
                        adapter_key=adapter_key,
                        adapter_url=adapter_url,
                        eff_max_tokens=eff_max_tokens,
                        temperature=retry_temp,
                        min_p=min_p,
                        repetition_penalty=repetition_penalty,
                        frequency_penalty=frequency_penalty,
                        num_candidates=retry_k,
                        stop_seqs=span_stops,
                    )
                prompt_tokens += r_pt
                completion_tokens += r_ct
                r_nli = await self._score_candidates_nli(
                    source_text=span_audit_src,
                    candidates=r_cands,
                    glossary=glossary,
                )
                all_cands = list(raw_candidates) + list(r_cands)
                all_ppls = None
                if cand_ppls or r_ppls:
                    all_ppls = (list(cand_ppls) if cand_ppls else [0.0] * len(raw_candidates)) + (
                        list(r_ppls) if r_ppls else [0.0] * len(r_cands)
                    )
                all_logits = None
                if cand_logit_scores or r_logits:
                    all_logits = (
                        list(cand_logit_scores) if cand_logit_scores else [{} for _ in raw_candidates]
                    ) + (list(r_logits) if r_logits else [{} for _ in r_cands])
                all_nli = None
                if span_nli_scores or r_nli:
                    all_nli = (
                        list(span_nli_scores)
                        if span_nli_scores
                        else [{"contradiction_max": 0.0, "entailment_mean": 1.0, "unsupported_frac": 0.0}] * len(raw_candidates)
                    ) + (
                        list(r_nli)
                        if r_nli
                        else [{"contradiction_max": 0.0, "entailment_mean": 1.0, "unsupported_frac": 0.0}] * len(r_cands)
                    )
                selected = select_best_translation_candidate(
                    all_cands,
                    source_text=span_audit_src,
                    target_words=span_tw,
                    max_words=eff_max_words,
                    max_chars=max_chars,
                    logit_scores=all_logits,
                    cand_ppls=all_ppls,
                    nli_scores=all_nli,
                    glossary=glossary,
                    protected_spans=protected_spans,
                    is_short_copy=False,
                    single_paragraph=is_single_para,
                    join_paragraphs=False,
                    avoid_text=span_loc["span"],
                    prefix_text=span_loc["prefix"],
                    suffix_text=span_loc["suffix"],
                    is_span_reroll=True,
                    is_mid_document=is_mid_doc,
                    forbidden_terms=span_forbidden,
                    fmt=span_struct["format"],
                    person=person,
                    audience=eff_audience,
                    tense=eff_tense,
                    no_anecdotes=no_anecdotes,
                    strict=strict,
                    is_notes_mode=span_is_notes_mode,
                )

            revised_span = selected["text"].strip()
            selected_fa = selected["faithfulness"]
            guards_out = dict(selected["guards"])
            if retry_used:
                guards_out["quality_retry_used"] = True
            if strict:
                revised_span, selected_fa, guards_out = apply_strict_postprocess(
                    text=revised_span,
                    faithfulness=selected_fa,
                    guards=guards_out,
                    source_text=span_audit_src,
                    glossary=glossary,
                    protected_spans=protected_spans,
                    max_words=eff_max_words,
                    is_span_reroll=True,
                )
            if eff_max_words is not None and effective_word_count(revised_span) > eff_max_words:
                revised_span, selected_fa, guards_out = enforce_max_words_budget(
                    text=revised_span,
                    faithfulness=selected_fa,
                    guards=guards_out,
                    source_text=span_audit_src,
                    max_words=eff_max_words,
                    glossary=glossary,
                    protected_spans=protected_spans,
                    is_span_reroll=True,
                )
                if strict and selected_fa is not None:
                    revised_span, selected_fa, guards_out = apply_strict_postprocess(
                        text=revised_span,
                        faithfulness=selected_fa,
                        guards=guards_out,
                        source_text=span_audit_src,
                        glossary=glossary,
                        protected_spans=protected_spans,
                        max_words=eff_max_words,
                        is_span_reroll=True,
                    )
            stitched = f"{span_loc['prefix']}{revised_span}{span_loc['suffix']}"
            # Original-span no-regression guard: warn if revised_span introduced new hard violations absent in original_span
            _, orig_sv, _ = editorial_slop_gate(span_loc["span"], min_words=2)
            orig_hard: set[str] = set()
            if "broken_grammar" in orig_sv:
                orig_hard.add("broken_grammar")
            if has_duplicate_sentences(span_loc["span"]):
                orig_hard.add("duplicate_sentence")
            rev_viols_set = set(guards_out.get("violations") or [])
            rev_hard_candidates = {
                v.split(":", 1)[0]
                for v in rev_viols_set
                if v in ("surrounding_echo", "broken_grammar", "dropped_bullet", "duplicate_sentence")
                or v.startswith("nli_contradiction:")
            }
            if isinstance(selected_fa, dict):
                if "nli_contradiction" in (selected_fa.get("issues") or []):
                    rev_hard_candidates.add("nli_contradiction")
                if selected_fa.get("dropped_bullets") or []:
                    rev_hard_candidates.add("dropped_bullet")
            new_hard_viols = sorted(rev_hard_candidates - orig_hard)
            if new_hard_viols:
                guards_out["span_regression_detected"] = True
                guards_out["span_new_hard_violations"] = new_hard_viols
                warnings_out.append(
                    f"reroll_span regression guard: revised span introduced hard violation(s): {', '.join(new_hard_viols)}"
                )

            # When source_text is provided, ALWAYS run stitched full-document faithfulness audit!
            stitched_doc_faithfulness: dict[str, Any] | None = None
            if source_text and source_text.strip():
                stitched_doc_faithfulness = _faithfulness_summary(
                    audit_faithfulness_1to1(
                        source_text,
                        stitched,
                        glossary=glossary,
                        protected_spans=protected_spans,
                    )
                )
                if strict:
                    _, stitched_doc_faithfulness, _ = apply_strict_postprocess(
                        text=stitched,
                        faithfulness=stitched_doc_faithfulness,
                        guards=guards_out,
                        source_text=source_text,
                        glossary=glossary,
                        protected_spans=protected_spans,
                        max_words=eff_max_words,
                    )
            # Keep primary faithfulness aligned with replacement_facts when provided, else stitched document faithfulness
            full_faithfulness = selected_fa if (eff_facts or stitched_doc_faithfulness is None) else stitched_doc_faithfulness
            span_resp: dict[str, Any] = {
                "text": stitched,
                "tier": "heavy" if self.heavy_mode else "standard",
                "revise_mode": "reroll_span",
                "locator": span_loc["locator"],
                "original_span": span_loc["span"],
                "revised_span": revised_span,
                "applied_replacements": applied_info["applied"] if applied_info else [],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    **({"reasoning_tokens": span_reasoning_tokens, "prose_tokens": span_prose_tokens} if self.heavy_mode else {}),
                    "total_tokens": prompt_tokens + completion_tokens,
                },
                "model": self.base_model,
                "voice_id": voice_id,
                "adapter_key": adapter_key,
                "adapter_load_ms": adapter_load_ms,
                "recipe_version": str(adapter_meta.get("recipe_version") or (HEAVY_V1_RECIPE if self.heavy_mode else TRANSLATOR_RECIPE_VERSION)),
                "inferred_format": span_struct["format"],
                "sandbox_id": get_sandbox_id(),
                "cold_start": is_cold,
                "backend": self.backend,
                "guards": guards_out,
                "faithfulness": full_faithfulness,
            }
            if stitched_doc_faithfulness is not None:
                span_resp["document_faithfulness"] = stitched_doc_faithfulness
            if clamped_return_candidates > 1:
                span_resp["candidates"] = self._format_top_candidates(
                    selected,
                    clamped_return_candidates,
                    winner_text=revised_span,
                    winner_faithfulness=selected_fa,
                    winner_violations=guards_out.get("violations"),
                    prefix=span_loc["prefix"],
                    suffix=span_loc["suffix"],
                )
            span_ctrl_warnings = _build_unmet_constraint_warnings(
                guards_out.get("violations"),
                person=person,
                audience=eff_audience,
                tense=eff_tense,
                fmt=span_struct["format"],
            )
            if span_ctrl_warnings:
                warnings_out.extend(span_ctrl_warnings)
                if isinstance(full_faithfulness, dict):
                    cur_iss = list(full_faithfulness.get("issues") or [])
                    for tag in ("person_mismatch", "audience_mismatch", "tense_mismatch", "tense_clash"):
                        if tag in (guards_out.get("violations") or []) and tag not in cur_iss:
                            cur_iss.append(tag)
                    full_faithfulness["issues"] = cur_iss
                    full_faithfulness["strict_passed"] = False
            if isinstance(selected_fa, dict):
                span_copy_ov = float(selected_fa.get("copy_4gram", 0.0) or 0.0)
                if span_copy_ov >= 0.75:
                    warnings_out.append(
                        f"High source phrasing overlap on reroll_span (copy_4gram={span_copy_ov:.2f}): the revised span closely mirrored the input wording. "
                        "Pass shorter 5-10 word shorthand replacement_facts or re-roll with avoid=[...] for stronger voice rewrite."
                    )
            if warnings_out:
                span_resp["warnings"] = warnings_out
            return span_resp

        # Full voice-LoRA re-roll: NEVER concatenate raw `feedback` into `Context:` for the pre-RLHF base model!
        reroll_source = (eff_facts or source_text or working_draft).strip()
        reroll_forbidden = merge_forbidden_terms(extract_forbidden_terms_from_feedback(feedback), avoid, banned_strings)
        clean_ctx = (context or "").strip() or None
        res = await self.infer(
            voice_id=voice_id,
            adapter_key=adapter_key,
            adapter_url=adapter_url,
            source_text=reroll_source,
            voice_description=voice_description,
            fmt=fmt,
            voice_context_type=voice_context_type,
            target_words=target_words,
            max_words=eff_max_words,
            max_chars=max_chars,
            context=clean_ctx,
            glossary=glossary,
            protected_spans=protected_spans,
            person=person,
            audience=audience,
            tense=tense,
            goal=goal,
            register=register,
            no_anecdotes=no_anecdotes,
            strict=strict,
            avoid=avoid,
            banned_strings=banned_strings,
            return_candidates=clamped_return_candidates,
            max_tokens=max_tokens,
            temperature=temperature,
            min_p=min_p,
            repetition_penalty=repetition_penalty,
            frequency_penalty=frequency_penalty,
            num_candidates=num_candidates,
            truncate_context=truncate_context,
            avoid_text=working_draft,
            forbidden_terms=reroll_forbidden,
        )
        res["revise_mode"] = "reroll_full"
        if applied_info:
            res["applied_replacements"] = applied_info["applied"]
        merged_full_warnings = list(warnings_out) + [
            w for w in (res.get("warnings") or []) if w not in warnings_out
        ]
        if merged_full_warnings:
            res["warnings"] = merged_full_warnings
        return res


# ==============================================================================
# 3. AUTHENTICATED FASTAPI SERVER (PORT 8000)
# ==============================================================================

try:
    from pydantic import BaseModel as _PydanticBaseModel
    from pydantic import Field as _PydanticField

    class InferRequest(_PydanticBaseModel):
        model_config = {"populate_by_name": True}
        voice_id: str = _PydanticField(default="default", min_length=1, max_length=128)
        adapter_key: str | None = None
        adapter_url: str | None = None
        source_text: str | None = None
        draft: str | None = None
        mode: str = _PydanticField(default="auto", max_length=32)
        facts: str | None = None
        prompt: str | None = None
        voice_description: str = _PydanticField(default=VOICE_PRE2022, max_length=2000)
        format: str = _PydanticField(default="auto", max_length=64)
        voice_context_type: str = _PydanticField(default="post", max_length=64)
        target_words: int | None = _PydanticField(default=None, ge=3, le=2000)
        max_words: int | None = _PydanticField(default=None, ge=3, le=4000)
        max_chars: int | None = _PydanticField(default=None, ge=20, le=20000)
        context: str | None = None
        glossary: dict[str, str] | list[Any] | str | None = None
        protected_spans: list[str] | None = None
        person: str = _PydanticField(default="auto", max_length=16)
        audience: str = _PydanticField(default="auto", max_length=120)
        tense: str = _PydanticField(default="auto", max_length=16)
        goal: str | None = _PydanticField(default=None, max_length=200)
        voice_register: str = _PydanticField(default="auto", alias="register", max_length=16)
        no_anecdotes: bool | None = None
        strict: bool = False
        sentence_audit: bool = False
        avoid: list[str] | None = None
        banned_strings: list[str] | None = None
        return_candidates: int = _PydanticField(default=1, ge=1, le=4)
        max_tokens: int = _PydanticField(default=512, ge=16, le=8192)
        temperature: float = _PydanticField(default=DEFAULT_DECODE_CONFIG["temperature"], ge=0.0, le=2.0)
        min_p: float = _PydanticField(default=DEFAULT_DECODE_CONFIG["min_p"], ge=0.0, le=1.0)
        repetition_penalty: float = _PydanticField(default=DEFAULT_DECODE_CONFIG["repetition_penalty"], ge=1.0, le=1.5)
        frequency_penalty: float = _PydanticField(default=DEFAULT_DECODE_CONFIG["frequency_penalty"], ge=-2.0, le=2.0)
        num_candidates: int = _PydanticField(default=DEFAULT_DECODE_CONFIG["num_candidates"], ge=1, le=12)
        truncate_context: bool = False
        tier: str | None = None

    class ReviseRequest(_PydanticBaseModel):
        model_config = {"populate_by_name": True}
        voice_id: str = _PydanticField(default="default", min_length=1, max_length=128)
        tier: str | None = None
        adapter_key: str | None = None
        adapter_url: str | None = None
        draft: str = _PydanticField(min_length=1)
        source_text: str | None = None
        mode: str | None = _PydanticField(default=None, max_length=32)
        replacements: list[dict[str, Any]] | None = None
        target_span: str | None = None
        paragraph_index: int | None = None
        replacement_facts: str | None = None
        feedback: str | None = None
        fix_facts: str | None = None
        voice_description: str = _PydanticField(default=VOICE_PRE2022, max_length=2000)
        format: str = _PydanticField(default="auto", max_length=64)
        voice_context_type: str = _PydanticField(default="post", max_length=64)
        target_words: int | None = _PydanticField(default=None, ge=3, le=2000)
        max_words: int | None = _PydanticField(default=None, ge=3, le=4000)
        max_chars: int | None = _PydanticField(default=None, ge=20, le=20000)
        context: str | None = None
        glossary: dict[str, str] | list[Any] | str | None = None
        protected_spans: list[str] | None = None
        person: str = _PydanticField(default="auto", max_length=16)
        audience: str = _PydanticField(default="auto", max_length=120)
        tense: str = _PydanticField(default="auto", max_length=16)
        goal: str | None = _PydanticField(default=None, max_length=200)
        voice_register: str = _PydanticField(default="auto", alias="register", max_length=16)
        no_anecdotes: bool | None = None
        strict: bool = False
        sentence_audit: bool = False
        avoid: list[str] | None = None
        banned_strings: list[str] | None = None
        return_candidates: int = _PydanticField(default=1, ge=1, le=4)
        max_tokens: int = _PydanticField(default=512, ge=16, le=8192)
        temperature: float = _PydanticField(default=DEFAULT_DECODE_CONFIG["temperature"], ge=0.0, le=2.0)
        min_p: float = _PydanticField(default=DEFAULT_DECODE_CONFIG["min_p"], ge=0.0, le=1.0)
        repetition_penalty: float = _PydanticField(default=DEFAULT_DECODE_CONFIG["repetition_penalty"], ge=1.0, le=1.5)
        frequency_penalty: float = _PydanticField(default=DEFAULT_DECODE_CONFIG["frequency_penalty"], ge=-2.0, le=2.0)
        num_candidates: int = _PydanticField(default=DEFAULT_DECODE_CONFIG["num_candidates"], ge=1, le=12)
        truncate_context: bool = False
except ImportError:  # pragma: no cover
    InferRequest = Any  # type: ignore[assignment,misc]
    ReviseRequest = Any  # type: ignore[assignment,misc]


def create_app(engine: DaytonaInferenceEngine | None = None) -> Any:
    """Create the authenticated Daytona FastAPI inference app (`GET /health`, `POST /infer`)."""
    from contextlib import asynccontextmanager
    from fastapi import Depends, FastAPI, Header, HTTPException, status
    from fastapi.responses import JSONResponse

    svc = engine or DaytonaInferenceEngine()

    @asynccontextmanager
    async def _lifespan(_app: Any):
        eager = os.environ.get("PROSODE_EAGER_LOAD", "false").strip().lower() in ("1", "true", "yes")
        if eager:
            svc.trigger_background_load()
        yield

    app = FastAPI(title="Prosode Daytona Multi-LoRA Inference Server", version="2.2.0", lifespan=_lifespan)

    def require_internal_auth(
        authorization: str | None = Header(default=None),
        x_prosode_secret: str | None = Header(default=None),
    ) -> None:
        expected = os.environ.get("PROSODE_INTERNAL_SECRET", "").strip()
        if not expected:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="PROSODE_INTERNAL_SECRET is not configured on inference server.",
            )
        provided = ""
        if authorization and authorization.lower().startswith("bearer "):
            provided = authorization[7:].strip()
        elif x_prosode_secret and x_prosode_secret.strip():
            provided = x_prosode_secret.strip()
        if not provided:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Missing Bearer token (PROSODE_INTERNAL_SECRET).",
            )
        if not hmac.compare_digest(provided, expected):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Invalid internal Bearer token.",
            )

    @app.get("/health", dependencies=[Depends(require_internal_auth)])
    async def health() -> dict[str, Any]:
        return {
            "ok": True,
            "service": SERVICE_NAME,
            "provider": "daytona",
            "recipe_version": TRANSLATOR_RECIPE_VERSION,
            "cleanroom_sha256": CLEANROOM_SHA256,
            "infer_server_sha256": INFER_SERVER_SHA256,
            "fluff_guard_rev": FLUFF_PADDING_GUARD_REV,
            "runtime_prefix": os.environ.get("R2_RUNTIME_PREFIX", "runtime"),
            "sandbox_id": get_sandbox_id(),
            "ready": svc.ready,
            "tier": "heavy" if svc.heavy_mode else "standard",
            "heavy_mode": svc.heavy_mode,
            "backend": svc.backend,
            "model": svc.base_model,
            "humanbase_active": svc.humanbase_active,
            "humanbase_r2_key": svc.humanbase_r2_key,
            "nli_ready": svc.nli_ready,
            "nli_model": svc.nli_model_id if svc.enable_nli_guard else None,
            "allowed_base_models": list(ALLOWED_PURE_BASE_MODELS),
            "max_model_len": svc.max_model_len,
            "warm_inference": is_warm_inference(),
            "auto_stop_interval": get_auto_stop_interval(),
            "decode_defaults": DEFAULT_DECODE_CONFIG,
            "startup_ms": svc._startup_ms,
            "startup_error": svc._load_error,
            "engine_dead": svc._engine_dead,
        }

    @app.post("/infer", dependencies=[Depends(require_internal_auth)])
    async def run_infer(req: InferRequest) -> Any:
        eff_source = (req.source_text or req.draft or "").strip() or None
        eff_facts = (req.facts or "").strip() or None
        eff_prompt = (req.prompt or "").strip() or None
        if not (eff_source or eff_facts or eff_prompt):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Provide at least one of 'source_text', 'draft', 'facts', or 'prompt'.",
            )

        try:
            preview_prompt, _, _, _, _ = _resolve_prompt_and_mode(
                recipe_version=TRANSLATOR_RECIPE_VERSION,
                mode=req.mode,
                source_text=eff_source,
                facts=eff_facts,
                prompt=eff_prompt,
                voice_description=req.voice_description,
                target_words=req.target_words,
                fmt=req.format,
                context=req.context,
                glossary=req.glossary,
                fallback_format=req.voice_context_type,
            )
            enforce_context_budget(
                preview_prompt,
                max_model_len=svc.max_model_len,
                max_new_tokens=svc._budget_new_tokens(req.max_tokens),
                truncate_context=req.truncate_context,
            )
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

        if not svc.ready:
            svc.trigger_background_load()
            return JSONResponse(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                headers={"Retry-After": "15"},
                content={
                    "warming": True,
                    "retry_after_sec": 15,
                    "detail": "Model weights are still loading. Retry in ~15 seconds.",
                },
            )

        try:
            return await svc.infer(
                voice_id=req.voice_id,
                adapter_key=req.adapter_key,
                adapter_url=req.adapter_url,
                source_text=req.source_text,
                draft=req.draft,
                mode=req.mode,
                facts=req.facts,
                prompt=req.prompt,
                voice_description=req.voice_description,
                fmt=req.format,
                voice_context_type=req.voice_context_type,
                target_words=req.target_words,
                max_words=req.max_words,
                max_chars=req.max_chars,
                context=req.context,
                glossary=req.glossary,
                protected_spans=req.protected_spans,
                person=req.person,
                audience=req.audience,
                tense=req.tense,
                goal=req.goal,
                register=req.voice_register,
                no_anecdotes=req.no_anecdotes,
                strict=req.strict,
                sentence_audit=req.sentence_audit,
                avoid=req.avoid,
                banned_strings=req.banned_strings,
                return_candidates=req.return_candidates,
                max_tokens=req.max_tokens,
                temperature=req.temperature,
                min_p=req.min_p,
                repetition_penalty=req.repetition_penalty,
                frequency_penalty=req.frequency_penalty,
                num_candidates=req.num_candidates,
                truncate_context=req.truncate_context,
            )
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        except asyncio.TimeoutError:
            svc.mark_engine_dead("vLLM generation exceeded 82s timeout")
            return JSONResponse(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                headers={"Retry-After": "15"},
                content={
                    "warming": True,
                    "engine_restarting": True,
                    "retry_after_sec": 15,
                    "detail": "Inference engine timed out and is restarting on a fresh GPU. Retry in ~15 seconds.",
                },
            )
        except Exception as exc:
            if svc._is_fatal_engine_error(exc):
                svc.mark_engine_dead(f"{type(exc).__name__}: {exc}")
                return JSONResponse(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    headers={"Retry-After": "15"},
                    content={
                        "warming": True,
                        "engine_restarting": True,
                        "retry_after_sec": 15,
                        "detail": "Inference engine hit a GPU error and is restarting on a fresh GPU. Retry in ~15 seconds.",
                    },
                )
            raise

    @app.post("/revise", dependencies=[Depends(require_internal_auth)])
    async def run_revise(req: ReviseRequest) -> Any:
        req_mode = (req.mode or "").strip().lower()
        has_facts = bool((req.replacement_facts and req.replacement_facts.strip()) or (req.fix_facts and req.fix_facts.strip()))
        has_avoid = bool((req.avoid and len(req.avoid) > 0) or (req.banned_strings and len(req.banned_strings) > 0))
        if not (
            (req.replacements and len(req.replacements) > 0)
            or has_facts
            or (req.feedback and req.feedback.strip())
            or (req.target_span and req.target_span.strip())
            or req.paragraph_index is not None
            or req.glossary
            or has_avoid
            or req_mode == "reroll_full"
        ):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Provide 'replacements', 'replacement_facts', 'fix_facts', 'target_span', 'paragraph_index', 'glossary', 'avoid', or mode='reroll_full'.",
            )
        has_reps = bool(req.replacements and len(req.replacements) > 0)
        has_span = bool((req.target_span and req.target_span.strip()) or req.paragraph_index is not None)
        has_reroll_intent = bool(
            has_facts or (req.feedback and req.feedback.strip()) or has_span or has_avoid or req_mode in ("reroll_span", "reroll_full")
        )
        needs_gpu = not (req_mode == "atomic" or (has_reps and not has_reroll_intent))
        if needs_gpu and not svc.ready:
            svc.trigger_background_load()
            return JSONResponse(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                headers={"Retry-After": "15"},
                content={
                    "warming": True,
                    "retry_after_sec": 15,
                    "detail": "Model weights are still loading. Retry in ~15 seconds.",
                },
            )
        try:
            return await svc.revise(
                voice_id=req.voice_id,
                adapter_key=req.adapter_key,
                adapter_url=req.adapter_url,
                draft=req.draft,
                source_text=req.source_text,
                mode=req.mode,
                replacements=req.replacements,
                target_span=req.target_span,
                paragraph_index=req.paragraph_index,
                replacement_facts=req.replacement_facts,
                feedback=req.feedback,
                fix_facts=req.fix_facts,
                voice_description=req.voice_description,
                fmt=req.format,
                voice_context_type=req.voice_context_type,
                target_words=req.target_words,
                max_words=req.max_words,
                max_chars=req.max_chars,
                context=req.context,
                glossary=req.glossary,
                protected_spans=req.protected_spans,
                person=req.person,
                audience=req.audience,
                tense=req.tense,
                goal=req.goal,
                register=req.voice_register,
                no_anecdotes=req.no_anecdotes,
                strict=req.strict,
                avoid=req.avoid,
                banned_strings=req.banned_strings,
                return_candidates=req.return_candidates,
                max_tokens=req.max_tokens,
                temperature=req.temperature,
                min_p=req.min_p,
                repetition_penalty=req.repetition_penalty,
                frequency_penalty=req.frequency_penalty,
                num_candidates=req.num_candidates,
                truncate_context=req.truncate_context,
            )
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        except asyncio.TimeoutError:
            svc.mark_engine_dead("vLLM revise exceeded 82s timeout")
            return JSONResponse(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                headers={"Retry-After": "15"},
                content={
                    "warming": True,
                    "engine_restarting": True,
                    "retry_after_sec": 15,
                    "detail": "Inference engine timed out and is restarting on a fresh GPU. Retry in ~15 seconds.",
                },
            )
        except Exception as exc:
            if svc._is_fatal_engine_error(exc):
                svc.mark_engine_dead(f"{type(exc).__name__}: {exc}")
                return JSONResponse(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    headers={"Retry-After": "15"},
                    content={
                        "warming": True,
                        "engine_restarting": True,
                        "retry_after_sec": 15,
                        "detail": "Inference engine hit a GPU error and is restarting on a fresh GPU. Retry in ~15 seconds.",
                    },
                )
            raise

    return app


def _build_default_app() -> Any:
    try:
        return create_app()
    except ImportError:  # pragma: no cover
        return None


app = _build_default_app()


def main() -> None:
    import argparse
    import uvicorn

    ap = argparse.ArgumentParser(description="Prosode multi-LoRA inference server.")
    ap.add_argument("--host", default=os.environ.get("HOST", "0.0.0.0"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8000")))
    ap.add_argument("--backend", choices=["auto", "vllm", "transformers", "llamacpp"], default=None)
    ap.add_argument("--llamacpp-url", default=None)
    ap.add_argument("--base-model", default=None)
    args, _ = ap.parse_known_args()
    if args.backend:
        os.environ["PROSODE_INFER_BACKEND"] = args.backend
    if args.llamacpp_url:
        os.environ["PROSODE_LLAMACPP_URL"] = args.llamacpp_url
    if args.base_model:
        os.environ["PROSODE_BASE_MODEL"] = args.base_model
    uvicorn.run(create_app(), host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
