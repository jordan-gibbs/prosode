#!/usr/bin/env python3
"""Zero-dependency Python stdio MCP server for self-hosted Prosode voice LoRAs.

Connects Claude Code, Cursor, Codex CLI, or any MCP client directly to a local
`engine/daytona_infer_server.py` instance without external MCP SDK packages.

For zero-GPU hosted usage instead, point your MCP client to:
  https://prosode.dev/v1/mcp
"""
from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
ENGINE_DIR = REPO_ROOT / "engine"
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

import cleanroom  # noqa: E402

SERVER_NAME = "prosode-local"
SERVER_VERSION = "0.6.0"
PROTOCOL_VERSION = "2025-11-25"

INSTRUCTIONS = (
    "Self-hosted Prosode V3 writing-style LoRA MCP server (Two-Layer Architecture: pure-user pre-RLHF Standard 9B / Pro 35B LoRA + distilled Voice Playbook). "
    "Before calling draft_in_voice, call get_voice_playbook so you organize notes in the author's exact post anatomy, recommended_params (person, audience, tense, register), and custom rules. "
    "Lock POV, readership, tense, and intent cleanly via person ('auto'|'I'|'we'|'none'), audience ('auto'|'public'|'direct'|'team' or short readership string - defaults 'public' on posts/articles to block client-email 'you'/'your' leaks), tense ('auto'|'past'|'present'|'future'), goal (<=200 chars), and register ('auto'|'casual'|'plain'|'technical'|'formal') instead of stuffing framing instructions into notes. "
    "Prefer mode='notes' with naked, choppy 5-12 word telegraphic fact bullets (string or array of strings; NEVER full polished AI sentences, meta-writing prefixes like 'Bottom line:'/'Takeaway:', filler intros/outros, or contrast templates like 'It's not X, it's Y'). "
    "Include an explicit subject (I, you, they, @handle, or exact name) on EVERY bullet so POV never flips, define unfamiliar product/brand names or jargon in glossary, pass return_candidates: 2-4 on ONE call, and pass person='none', no_anecdotes=true, and strict=true for impersonal explainers/FAQs. "
    "Inspect faithfulness.issues, dropped_bullets, and warnings before showing the user. "
    "Never rewrite Prosode output into new full sentences with a chat LLM; use revise_in_voice (mode='atomic' / 'delete_sentences' for 1-4 word micro-patches and filler pruning, or mode='reroll_span' with positive replacement_facts and/or avoid for sentence-level rewrites)."
)

TOOLS = [
    {
        "name": "list_local_voices",
        "description": "List trained local Prosode LoRA adapters found in PROSODE_ADAPTERS_DIR.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "get_voice_playbook",
        "description": "Read the auto-distilled Prosode V3 Voice Playbook (post anatomy, bullet-prep rules, recommended_params, exemplars, Skill Markdown) from a local adapter's prosode_meta.json.",
        "inputSchema": {
            "type": "object",
            "required": ["voice"],
            "properties": {
                "voice": {"type": "string", "description": "Adapter folder name inside PROSODE_ADAPTERS_DIR or absolute path."},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "preview_cleanroom",
        "description": "Dry-run the Zero-Orphan Cleanroom filter on candidate writing samples before training.",
        "inputSchema": {
            "type": "object",
            "required": ["samples"],
            "properties": {
                "samples": {"type": "array", "items": {"type": "string"}},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "draft_in_voice",
        "description": "Render naked choppy 5-12 word telegraphic notes (preferred; string or array of strings) or translate complete factual source_text 1-to-1 into a local Prosode V3 writing-style LoRA with anchor-recall, framing locks, and NLI faithfulness verification.",
        "inputSchema": {
            "type": "object",
            "required": ["voice"],
            "properties": {
                "voice": {"type": "string", "description": "Adapter folder name inside PROSODE_ADAPTERS_DIR or absolute path."},
                "notes": {
                    "oneOf": [
                        {"type": "string"},
                        {"type": "array", "items": {"type": "string"}},
                    ],
                    "description": "Choppy 5-12 word telegraphic fact bullets (string or array of strings) with explicit subjects on every bullet (preferred; never polished AI sentences).",
                },
                "source_text": {"type": "string", "description": "Complete factual draft for 1-to-1 voice translation."},
                "mode": {
                    "type": "string",
                    "enum": ["auto", "translate", "rephrase", "notes"],
                    "default": "auto",
                    "description": "Optional mode: 'auto' (default), 'translate' (alias 'rephrase'), or 'notes'.",
                },
                "format": {"type": "string", "default": "auto"},
                "context": {"type": "string", "description": "Optional background context (up to 32k tokens)."},
                "glossary": {"type": "object", "additionalProperties": {"type": "string"}},
                "protected_spans": {
                    "type": "array",
                    "items": {"type": "string", "maxLength": 300},
                    "maxItems": 40,
                    "description": "Verbatim spans (links, inline code, names, exact figures) that must appear unchanged.",
                },
                "avoid": {
                    "type": "array",
                    "items": {"type": "string", "maxLength": 300},
                    "maxItems": 40,
                    "description": "Phrases or claims from prior attempts that must not return (enforced via ranking/retry, never injected into prompt).",
                },
                "banned_strings": {
                    "type": "array",
                    "items": {"type": "string", "maxLength": 200},
                    "maxItems": 40,
                    "description": "Strings or words forbidden in the output (enforced via ranking/retry).",
                },
                "person": {
                    "type": "string",
                    "enum": ["auto", "I", "we", "none"],
                    "default": "auto",
                    "description": "Pronoun perspective lock: 'auto', 'I' (first-person singular), 'we' (first-person plural), or 'none' (third-person).",
                },
                "audience": {
                    "type": "string",
                    "default": "auto",
                    "maxLength": 120,
                    "description": "Reader/audience lock: 'auto', 'public' (blocks unprompted 'you'/'your' client-email leaks), 'direct', 'team', or short readership string.",
                },
                "tense": {
                    "type": "string",
                    "enum": ["auto", "past", "present", "future"],
                    "default": "auto",
                    "description": "Grammatical tense lock: 'auto', 'past', 'present', or 'future'.",
                },
                "goal": {
                    "type": "string",
                    "maxLength": 200,
                    "description": "Optional short communicative intent (<=200 chars) kept separate from factual notes.",
                },
                "register": {
                    "type": "string",
                    "enum": ["auto", "casual", "plain", "technical", "formal"],
                    "default": "auto",
                    "description": "Tone/formality register lock: 'auto', 'casual', 'plain', 'technical', or 'formal'.",
                },
                "no_anecdotes": {
                    "type": "boolean",
                    "description": "Suppress personal anecdotes or ungrounded stories.",
                },
                "strict": {
                    "type": "boolean",
                    "default": False,
                    "description": "When true, auto-retries or prunes unsupported claims and runs full bidirectional sentence_audit.",
                },
                "sentence_audit": {
                    "type": "boolean",
                    "default": False,
                    "description": "When true, returns full sentence-by-sentence bidirectional NLI meaning-drift report in faithfulness.sentence_audit.",
                },
                "target_words": {"type": "integer", "minimum": 3, "maximum": 2000},
                "max_words": {"type": "integer", "minimum": 3, "maximum": 4000},
                "max_chars": {"type": "integer", "minimum": 20, "maximum": 20000},
                "max_tokens": {"type": "integer", "minimum": 16, "maximum": 4096},
                "return_candidates": {"type": "integer", "minimum": 1, "maximum": 4, "default": 2},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "revise_in_voice",
        "description": "Fix a draft with atomic replacements, sentence deletions, or targeted span/full re-rolling (pass positive replacement_facts and/or avoid only; never pass editing instructions).",
        "inputSchema": {
            "type": "object",
            "required": ["voice", "draft"],
            "properties": {
                "voice": {"type": "string"},
                "draft": {"type": "string"},
                "source_text": {"type": "string"},
                "mode": {"type": "string", "enum": ["atomic", "delete_sentences", "reroll_span", "reroll_full"]},
                "replacements": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "required": ["find", "replace"],
                        "properties": {
                            "find": {"type": "string"},
                            "replace": {"type": "string"},
                            "count": {"type": "integer"},
                        },
                    },
                },
                "deletions": {"type": "array", "items": {"type": "string", "maxLength": 4000}, "maxItems": 50},
                "delete_sentences": {
                    "type": "array",
                    "items": {"oneOf": [{"type": "integer", "minimum": 0}, {"type": "string"}]},
                    "maxItems": 50,
                },
                "delete_sentence_indices": {"type": "array", "items": {"type": "integer", "minimum": 0}, "maxItems": 50},
                "target_span": {"type": "string"},
                "paragraph_index": {"type": "integer"},
                "replacement_facts": {"type": "string"},
                "fix_facts": {"type": "string"},
                "format": {"type": "string", "default": "auto"},
                "context": {"type": "string"},
                "glossary": {"type": "object", "additionalProperties": {"type": "string"}},
                "protected_spans": {"type": "array", "items": {"type": "string", "maxLength": 300}, "maxItems": 40},
                "avoid": {"type": "array", "items": {"type": "string", "maxLength": 300}, "maxItems": 40},
                "banned_strings": {"type": "array", "items": {"type": "string", "maxLength": 200}, "maxItems": 40},
                "person": {"type": "string", "enum": ["auto", "I", "we", "none"], "default": "auto"},
                "audience": {"type": "string", "default": "auto", "maxLength": 120},
                "tense": {"type": "string", "enum": ["auto", "past", "present", "future"], "default": "auto"},
                "goal": {"type": "string", "maxLength": 200},
                "register": {"type": "string", "enum": ["auto", "casual", "plain", "technical", "formal"], "default": "auto"},
                "no_anecdotes": {"type": "boolean"},
                "strict": {"type": "boolean", "default": False},
                "sentence_audit": {"type": "boolean", "default": False},
                "target_words": {"type": "integer", "minimum": 3, "maximum": 2000},
                "max_words": {"type": "integer", "minimum": 3, "maximum": 4000},
                "max_chars": {"type": "integer", "minimum": 20, "maximum": 20000},
                "max_tokens": {"type": "integer", "minimum": 16, "maximum": 4096},
                "return_candidates": {"type": "integer", "minimum": 1, "maximum": 4, "default": 1},
            },
            "additionalProperties": False,
        },
    },
]


def _adapters_dir() -> Path:
    return Path(os.environ.get("PROSODE_ADAPTERS_DIR", str(REPO_ROOT / "adapters"))).resolve()


def _resolve_adapter(voice: str) -> tuple[str, str]:
    candidate = Path(voice)
    if candidate.is_dir() and (candidate / "adapter_config.json").is_file():
        return candidate.name, str(candidate.resolve())
    in_dir = _adapters_dir() / voice
    if in_dir.is_dir() and (in_dir / "adapter_config.json").is_file():
        return voice, str(in_dir.resolve())
    raise FileNotFoundError(f"Local adapter not found for voice '{voice}' in {_adapters_dir()}")


def _post_engine(path: str, payload: dict[str, Any]) -> dict[str, Any]:
    base_url = os.environ.get("PROSODE_LOCAL_URL", "http://127.0.0.1:8000").rstrip("/")
    secret = os.environ.get("PROSODE_INTERNAL_SECRET", "local-dev-secret")
    req = urllib.request.Request(
        f"{base_url}{path}",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {secret}"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            return json.loads(resp.read().decode("utf-8", errors="replace"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Engine HTTP {exc.code}: {body}") from exc


def _call_tool(name: str, args: dict[str, Any]) -> dict[str, Any]:
    if name == "list_local_voices":
        root = _adapters_dir()
        voices = []
        if root.is_dir():
            for child in sorted(root.iterdir()):
                if child.is_dir() and (child / "adapter_config.json").is_file():
                    meta_file = child / "prosode_meta.json"
                    meta = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.is_file() else {}
                    voices.append({
                        "voice": child.name,
                        "path": str(child),
                        "base_model": meta.get("base_model"),
                        "recipe_version": meta.get("recipe_version"),
                        "clean_samples": meta.get("clean_samples"),
                        "has_playbook": bool(meta.get("playbook") or meta.get("playbook_markdown")),
                        "voice_description": meta.get("voice_description"),
                    })
        return {"adapters_dir": str(root), "voices": voices}

    if name == "get_voice_playbook":
        voice_id, adapter_path = _resolve_adapter(args["voice"])
        meta_file = Path(adapter_path) / "prosode_meta.json"
        meta = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.is_file() else {}
        return {
            "voice": voice_id,
            "recipe_version": meta.get("recipe_version"),
            "playbook_source": meta.get("playbook_source"),
            "playbook": meta.get("playbook"),
            "playbook_markdown": meta.get("playbook_markdown"),
        }

    if name == "preview_cleanroom":
        report = cleanroom.clean_corpus(args.get("samples") or [])
        return {
            "raw_count": report["raw_count"],
            "kept_count": report["kept_count"],
            "dropped_count": report["raw_count"] - report["kept_count"],
            "upsample_factor": report["upsample_factor"],
            "reasons": report["reasons"],
        }

    if name == "draft_in_voice":
        voice_id, adapter_path = _resolve_adapter(args["voice"])
        raw_notes = args.get("notes")
        if isinstance(raw_notes, list):
            notes_text = "\n".join(
                (ln if ln.lstrip().startswith(("-", "*")) else f"- {ln}")
                for ln in (str(x).strip() for x in raw_notes)
                if ln
            )
        else:
            notes_text = str(raw_notes or "").strip()
        source_text = str(args.get("source_text") or "").strip()
        if not (notes_text or source_text):
            raise ValueError("Provide either 'notes' (choppy telegraphic bullets) or 'source_text'.")
        payload: dict[str, Any] = {
            "voice_id": voice_id,
            "adapter_key": adapter_path,
            "format": args.get("format", "auto"),
        }
        if notes_text:
            payload["facts"] = notes_text
        if source_text:
            payload["source_text"] = source_text
        req_mode = args.get("mode")
        if req_mode is not None:
            norm_mode = str(req_mode).strip().lower()
            payload["mode"] = "translate" if norm_mode == "rephrase" else norm_mode
        for opt in (
            "context",
            "glossary",
            "protected_spans",
            "avoid",
            "banned_strings",
            "person",
            "audience",
            "tense",
            "goal",
            "register",
            "no_anecdotes",
            "strict",
            "sentence_audit",
            "target_words",
            "max_words",
            "max_chars",
            "max_tokens",
            "return_candidates",
        ):
            if opt in args and args[opt] is not None:
                payload[opt] = args[opt]
        return _post_engine("/infer", payload)

    if name == "revise_in_voice":
        voice_id, adapter_path = _resolve_adapter(args["voice"])
        draft_text = str(args["draft"])
        payload = {
            "voice_id": voice_id,
            "adapter_key": adapter_path,
            "draft": draft_text,
        }
        req_mode = args.get("mode")
        if req_mode is not None:
            norm_mode = str(req_mode).strip().lower()
            payload["mode"] = "atomic" if norm_mode == "delete_sentences" else norm_mode

        merged_reps: list[dict[str, Any]] = list(args.get("replacements") or [])
        for del_str in args.get("deletions") or []:
            if str(del_str):
                merged_reps.append({"find": str(del_str), "replace": ""})
        sent_list: list[str] | None = None
        for idx_or_str in list(args.get("delete_sentence_indices") or []) + list(args.get("delete_sentences") or []):
            if isinstance(idx_or_str, int):
                if sent_list is None:
                    sent_list = cleanroom.split_sentences(draft_text)
                if 0 <= idx_or_str < len(sent_list):
                    merged_reps.append({"find": sent_list[idx_or_str], "replace": ""})
            elif str(idx_or_str).strip():
                merged_reps.append({"find": str(idx_or_str), "replace": ""})
        if merged_reps:
            payload["replacements"] = merged_reps

        for opt in (
            "source_text",
            "target_span",
            "paragraph_index",
            "replacement_facts",
            "fix_facts",
            "format",
            "context",
            "glossary",
            "protected_spans",
            "avoid",
            "banned_strings",
            "person",
            "audience",
            "tense",
            "goal",
            "register",
            "no_anecdotes",
            "strict",
            "sentence_audit",
            "target_words",
            "max_words",
            "max_chars",
            "max_tokens",
            "return_candidates",
        ):
            if opt in args and args[opt] is not None:
                payload[opt] = args[opt]
        return _post_engine("/revise", payload)

    raise ValueError(f"Unknown tool: {name}")


def _write_message(msg: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(msg, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def handle_request(req: dict[str, Any]) -> dict[str, Any] | None:
    req_id = req.get("id")
    method = req.get("method", "")
    params = req.get("params") or {}

    if method == "notifications/initialized":
        return None

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": params.get("protocolVersion") or PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
                "instructions": INSTRUCTIONS,
            },
        }

    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}}

    if method == "tools/call":
        tool_name = params.get("name", "")
        tool_args = params.get("arguments") or {}
        try:
            result = _call_tool(tool_name, tool_args)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(result, indent=2, ensure_ascii=False)}],
                    "isError": False,
                },
            }
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": f"Error: {exc}"}],
                    "isError": True,
                },
            }

    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}

    if req_id is None:
        return None
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def main() -> int:
    for line in sys.stdin:
        raw = line.strip()
        if not raw:
            continue
        try:
            req = json.loads(raw)
        except json.JSONDecodeError as exc:
            _write_message({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(exc)}})
            continue
        resp = handle_request(req)
        if resp is not None:
            _write_message(resp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
