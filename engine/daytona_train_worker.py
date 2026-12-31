#!/usr/bin/env python3
r"""Lightweight Daytona H200/H100 training trigger & remote executor for Prosode voice LoRAs.

Wraps our existing single-sandbox `scripts/daytona_run.py` (which enforces project labels
and strictly deletes ONLY its own sandbox in `finally:`) so you can run a Prosode Pure-Base voice
fine-tune on Daytona H200/H100 directly from your workstation CLI.

Host usage (launches ephemeral Daytona GPU sandbox via scripts/daytona_run.py):
  ..\SYSTEMONE\.venv\Scripts\python.exe prosode-gpu\daytona_train_worker.py \
      --voice-id founder_voice \
      --voice-desc "Blunt, concrete founder voice, short paragraphs, zero corporate polish" \
      --samples-file data\levelsio\train_tweets.jsonl \
      --base-model Qwen/Qwen3.5-9B-Base \
      --gpu H200

Inside the Daytona sandbox, `--execute-remote` runs the full Zero-Orphan Cleanroom + Pre-2022 mix +
Pure-Base LoRA SFT (r=16, alpha=32) and saves the adapter under `models/prosode_<voice_id>/`
(automatically synced back locally by `scripts/daytona_run.py`) plus optional Cloudflare R2 upload
and signed webhook callbacks when R2 / callback env vars are provided.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import hmac
import io
import json
import math
import os
import random
import subprocess
import sys
import tarfile
import time
import uuid
from pathlib import Path
from typing import Any

THIS_DIR = Path(__file__).resolve().parent
WORKSPACE = THIS_DIR.parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))
if str(WORKSPACE / "scripts") not in sys.path:
    sys.path.insert(0, str(WORKSPACE / "scripts"))

from cleanroom import (  # noqa: E402
    DEFAULT_BASE_MODEL,
    SPARSE_NOTE_SYSTEM_PROMPT,
    VOICE_PRE2022,
    build_prompt,
    clean_corpus,
    is_clean_pre2022_passage,
    normalize_sparse_notes,
    validate_pure_base_model,
)

NOTE_EXTRACTOR_MODEL = "Qwen/Qwen3-4B"


def _sign_webhook(raw_body: bytes, secret: str, ts: str) -> str:
    digest = hmac.new(secret.encode("utf-8"), f"{ts}.".encode("utf-8") + raw_body, hashlib.sha256).hexdigest()
    return f"sha256={digest}"


def _post_status(callback_url: str | None, *, job_id: str, voice_id: str, status: str, extra: dict[str, Any] | None = None) -> None:
    if not callback_url:
        return
    import urllib.request

    payload: dict[str, Any] = {
        "job_id": job_id,
        "voice_id": voice_id,
        "status": status,
        "timestamp": int(time.time()),
        "runner": "daytona",
    }
    if extra:
        payload.update(extra)
    raw = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    ts = str(payload["timestamp"])
    headers = {"Content-Type": "application/json", "X-Prosode-Timestamp": ts}
    secret = os.environ.get("PROSODE_WEBHOOK_SECRET", "").strip()
    if secret:
        headers["X-Prosode-Signature"] = _sign_webhook(raw, secret, ts)
    req = urllib.request.Request(callback_url, data=raw, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            print(f"[daytona-webhook] status={status} HTTP {resp.status}", flush=True)
    except Exception as exc:
        print(f"[daytona-webhook] warning status={status}: {exc}", flush=True)


def _load_samples_from_file(path: Path) -> list[str | dict[str, Any]]:
    raw = path.read_text(encoding="utf-8", errors="replace").strip()
    if not raw:
        return []
    if path.suffix.lower() == ".jsonl":
        return [json.loads(ln) for ln in raw.splitlines() if ln.strip()]
    if raw[0] in ("[", "{"):
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            return parsed
        if isinstance(parsed, dict) and isinstance(parsed.get("samples"), list):
            return parsed["samples"]
    return [blk.strip() for blk in raw.split("\n\n") if blk.strip()]


def _load_samples_from_url(url: str) -> list[str | dict[str, Any]]:
    import urllib.request

    with urllib.request.urlopen(url, timeout=60) as resp:
        text = resp.read().decode("utf-8", errors="replace").strip()
    if not text:
        return []
    if text[0] in ("[", "{"):
        try:
            parsed = json.loads(text)
            if isinstance(parsed, list):
                return parsed
            if isinstance(parsed, dict) and isinstance(parsed.get("samples"), list):
                return parsed["samples"]
        except json.JSONDecodeError:
            pass
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if lines and all(ln.startswith("{") and ln.endswith("}") for ln in lines[:5]):
        return [json.loads(ln) for ln in lines]
    return [blk.strip() for blk in text.split("\n\n") if blk.strip()]


def _upload_adapter_r2(adapter_dir: Path, adapter_key: str) -> dict[str, Any] | None:
    acct = os.environ.get("R2_ACCOUNT_ID", "").strip()
    bucket = os.environ.get("R2_BUCKET", "").strip()
    ak = os.environ.get("R2_ACCESS_KEY_ID", "").strip()
    sk = os.environ.get("R2_SECRET_ACCESS_KEY", "").strip()
    if not (acct and bucket and ak and sk):
        return None
    import boto3
    from botocore.config import Config

    s3 = boto3.client(
        "s3",
        endpoint_url=f"https://{acct}.r2.cloudflarestorage.com",
        aws_access_key_id=ak,
        aws_secret_access_key=sk,
        region_name="auto",
        config=Config(signature_version="s3v4"),
    )
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for fname in ("adapter_config.json", "adapter_model.safetensors", "prosode_meta.json"):
            fp = adapter_dir / fname
            if fp.is_file():
                tf.add(fp, arcname=fname)
    payload = buf.getvalue()
    key = adapter_key.lstrip("/")
    s3.put_object(Bucket=bucket, Key=key, Body=payload, ContentType="application/gzip")
    print(f"[daytona-r2] Uploaded {key} ({len(payload) / 1024 / 1024:.2f} MB)", flush=True)
    return {"adapter_key": key, "bytes": len(payload)}


def _free_gpu() -> None:
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _extract_notes_remote(texts: list[str], batch_size: int = 24, label: str = "Notes") -> list[str]:
    import torch
    from model_compat import apply_runtime_shims
    from transformers import AutoModelForCausalLM, AutoTokenizer

    apply_runtime_shims()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(NOTE_EXTRACTOR_MODEL, trust_remote_code=True)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    mdl = AutoModelForCausalLM.from_pretrained(
        NOTE_EXTRACTOR_MODEL,
        dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    ).eval()

    out: list[str] = []
    t0 = time.time()
    for i in range(0, len(texts), batch_size):
        chunk = texts[i : i + batch_size]
        prompts = [
            tok.apply_chat_template(
                [
                    {"role": "system", "content": SPARSE_NOTE_SYSTEM_PROMPT},
                    {"role": "user", "content": f"Extract terse notes:\n\n{t[:1800]}"},
                ],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            for t in chunk
        ]
        enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=640).to(device)
        in_len = enc["input_ids"].shape[1]
        with torch.no_grad():
            gen = mdl.generate(
                **enc,
                max_new_tokens=140,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
            )
        for j in range(len(chunk)):
            raw = tok.decode(gen[j, in_len:], skip_special_tokens=True).strip()
            out.append(normalize_sparse_notes(raw, fallback_text=chunk[j]))
    print(f"[{label}] Extracted {len(out)} sparse notes in {time.time() - t0:.1f}s", flush=True)
    del mdl, tok
    _free_gpu()
    return out


def execute_remote_job(job_path: Path) -> None:
    """Run inside the Daytona GPU sandbox to execute the Prosode LoRA training job."""
    import torch
    from datasets import load_dataset
    from model_compat import apply_runtime_shims, load_base_lm
    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

    apply_runtime_shims()
    job = json.loads(job_path.read_text(encoding="utf-8"))
    job_id = job["job_id"]
    voice_id = job["voice_id"]
    voice_desc = job["voice_description"]
    base_model = validate_pure_base_model(job.get("base_model", DEFAULT_BASE_MODEL))
    callback_url = job.get("callback_url")
    adapter_key = job.get("adapter_key") or f"adapters/{voice_id}/{job_id}/adapter.tar.gz"
    lora_r = int(job.get("lora_r", 16))
    lora_alpha = int(job.get("lora_alpha", 32))
    epochs = int(job.get("epochs", 2))
    lr = float(job.get("learning_rate", 1.5e-4))
    fmt = str(job.get("format", "post"))
    n_cc = int(job.get("pre2022_cc", 240))
    n_c4 = int(job.get("pre2022_c4", 160))

    t_all = time.time()
    try:
        _post_status(callback_url, job_id=job_id, voice_id=voice_id, status="cleaning", extra={"base_model": base_model})

        if job.get("samples"):
            raw_samples = job["samples"]
        elif job.get("samples_url"):
            raw_samples = _load_samples_from_url(job["samples_url"])
        else:
            raise ValueError("Job manifest missing 'samples' or 'samples_url'.")

        clean_report = clean_corpus(raw_samples)
        clean_samples = clean_report["samples"]
        min_clean_samples = max(1, int(os.environ.get("PROSODE_MIN_CLEAN_SAMPLES", "20")))
        if len(clean_samples) < min_clean_samples:
            raise ValueError(
                f"Only {len(clean_samples)} clean samples survived cleanroom (minimum {min_clean_samples} required; reasons={clean_report['reasons']})."
            )

        # Load Pre-2022 multi-domain human foundation (cc_news + c4)
        pre2022: list[dict[str, Any]] = []
        seen: set[str] = set()
        for ds_name, cfg, lim, tag in [("vblagoje/cc_news", None, n_cc, "cc_news"), ("allenai/c4", "en", n_c4, "c4")]:
            ds = load_dataset(ds_name, cfg, split="train", streaming=True) if cfg else load_dataset(ds_name, split="train", streaming=True)
            got = 0
            for idx, row in enumerate(ds):
                if idx > 25000 or got >= lim:
                    break
                ok, cl = is_clean_pre2022_passage(row.get("text") or "")
                if not ok or cl[:80].lower() in seen:
                    continue
                seen.add(cl[:80].lower())
                pre2022.append({"id": f"pre2022_{tag}_{got:04d}", "text": cl, "words": len(cl.split())})
                got += 1
            print(f"[Pre-2022 {tag}] {got} passages", flush=True)

        all_notes = _extract_notes_remote(
            [r["text"] for r in pre2022] + [s["text"] for s in clean_samples],
            label="Daytona-Notes",
        )
        pre_notes = all_notes[: len(pre2022)]
        user_notes = all_notes[len(pre2022) :]

        upsample = clean_report["upsample_factor"]
        sft_examples = [
            {"prompt": build_prompt(n, VOICE_PRE2022, r["words"], fmt="editorial"), "target": r["text"]}
            for r, n in zip(pre2022, pre_notes)
        ]
        for s, n in zip(clean_samples, user_notes):
            ex = {"prompt": build_prompt(n, voice_desc, s["words"], fmt=s.get("format") or fmt), "target": s["text"]}
            sft_examples.extend([ex] * upsample)

        _post_status(
            callback_url,
            job_id=job_id,
            voice_id=voice_id,
            status="training",
            extra={
                "base_model": base_model,
                "clean_samples": len(clean_samples),
                "total_sft_examples": len(sft_examples),
            },
        )

        t_train = time.time()
        random.seed(2026)
        torch.manual_seed(2026)
        device = "cuda" if torch.cuda.is_available() else "cpu"

        tok = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        tok.padding_side = "right"
        eos_id = tok.eos_token_id

        encoded: list[tuple[list[int], list[int]]] = []
        for ex in sft_examples:
            p_ids = tok.encode(ex["prompt"], add_special_tokens=True)
            t_ids = tok.encode(ex["target"], add_special_tokens=False) + [eos_id]
            ids = (p_ids + t_ids)[:1024]
            pc = min(len(p_ids), len(ids))
            labels = [-100] * pc + ids[pc:]
            if any(x != -100 for x in labels):
                encoded.append((ids, labels))

        model, is_mm = load_base_lm(base_model, use_bf16=True, device_map="auto")
        model.config.use_cache = False
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

        lkw: dict[str, Any] = {
            "r": lora_r,
            "lora_alpha": lora_alpha,
            "lora_dropout": 0.05,
            "bias": "none",
            "task_type": "CAUSAL_LM",
            "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        }
        if is_mm:
            lkw["exclude_modules"] = r".*(visual|vision|audio|multi_modal_projector|merger).*"
        model = get_peft_model(model, LoraConfig(**lkw))

        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
        bsz, ga = 8, 2
        total_steps = max(math.ceil(len(encoded) / (bsz * ga)) * epochs, 1)
        sched = get_cosine_schedule_with_warmup(opt, int(0.08 * total_steps), total_steps)

        model.train()
        gstep = 0
        final_loss = 0.0
        for ep in range(epochs):
            random.shuffle(encoded)
            rl, nb = 0.0, 0
            opt.zero_grad(set_to_none=True)
            for i in range(0, len(encoded), bsz):
                batch = encoded[i : i + bsz]
                ml = max(len(x[0]) for x in batch)
                inp = torch.full((len(batch), ml), tok.pad_token_id, dtype=torch.long, device=device)
                att = torch.zeros((len(batch), ml), dtype=torch.long, device=device)
                lbl = torch.full((len(batch), ml), -100, dtype=torch.long, device=device)
                for j, (ids, lb) in enumerate(batch):
                    L = len(ids)
                    inp[j, :L] = torch.tensor(ids, dtype=torch.long)
                    att[j, :L] = 1
                    lbl[j, :L] = torch.tensor(lb, dtype=torch.long)
                out = model(input_ids=inp, attention_mask=att, labels=lbl)
                (out.loss / ga).backward()
                rl += float(out.loss.detach().cpu())
                nb += 1
                if (i // bsz + 1) % ga == 0 or (i + bsz) >= len(encoded):
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    sched.step()
                    opt.zero_grad(set_to_none=True)
                    gstep += 1
                    final_loss = round(rl / max(nb, 1), 4)
                    if gstep % 25 == 0 or gstep == total_steps:
                        print(f"[prosode_{voice_id} ep {ep + 1}/{epochs} step {gstep}/{total_steps}] loss={final_loss:.4f}", flush=True)

        save_dir = WORKSPACE / "models" / f"prosode_{voice_id}"
        save_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(save_dir), safe_serialization=True)
        train_secs = round(time.time() - t_train, 1)

        meta = {
            "job_id": job_id,
            "voice_id": voice_id,
            "voice_description": voice_desc,
            "base_model": base_model,
            "lora_r": lora_r,
            "lora_alpha": lora_alpha,
            "clean_samples": len(clean_samples),
            "upsample_factor": upsample,
            "final_loss": final_loss,
            "train_seconds": train_secs,
            "total_seconds": round(time.time() - t_all, 1),
        }
        (save_dir / "prosode_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

        r2_info = _upload_adapter_r2(save_dir, adapter_key) if job.get("r2_upload") else None
        summary = {**meta, "local_adapter_dir": str(save_dir), "r2": r2_info}
        out_res = WORKSPACE / "results" / f"prosode_train_{voice_id}_{job_id}.json"
        out_res.parent.mkdir(parents=True, exist_ok=True)
        out_res.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[Daytona-Prosode] Saved adapter -> {save_dir} ({train_secs}s train)", flush=True)

        _post_status(callback_url, job_id=job_id, voice_id=voice_id, status="ready", extra=summary)
    except Exception as exc:
        _post_status(callback_url, job_id=job_id, voice_id=voice_id, status="failed", extra={"error": f"{type(exc).__name__}: {exc}"})
        raise


def build_daytona_launch_command(
    *,
    python_exe: str,
    job_rel_path: str,
    run_id: str,
    gpu: str = "H200",
    spot: bool = True,
    ttl: int = 45,
) -> list[str]:
    """Construct the subprocess command invoking our safe single-sandbox `scripts/daytona_run.py`."""
    remote_cmd = f"python3 prosode-gpu/daytona_train_worker.py --execute-remote --job-file {job_rel_path}"
    cmd = [
        python_exe,
        str(WORKSPACE / "scripts" / "daytona_run.py"),
        "--gpu",
        gpu,
        "--ttl",
        str(ttl),
        "--run-id",
        run_id,
        "--upload",
        "prosode-gpu",
        "--cmd",
        remote_cmd,
    ]
    if spot:
        cmd.append("--spot")
    else:
        cmd.append("--no-spot")
    return cmd


def main() -> None:
    ap = argparse.ArgumentParser(description="Trigger or execute a Prosode voice LoRA fine-tune on Daytona H200/H100.")
    ap.add_argument("--execute-remote", action="store_true", help="Internal flag: run inside Daytona GPU sandbox.")
    ap.add_argument("--job-file", type=str, default=None, help="Path to job manifest JSON (used with --execute-remote).")
    ap.add_argument("--voice-id", type=str, default=None, help="Voice identifier (e.g. founder_voice).")
    ap.add_argument("--voice-desc", type=str, default="Authentic personal writing voice (direct, concrete, zero hype).")
    ap.add_argument("--samples-file", type=str, default=None, help="Local JSON/JSONL/TXT file of user writing samples.")
    ap.add_argument("--samples-url", type=str, default=None, help="Signed HTTP/R2 URL of user writing samples.")
    ap.add_argument("--base-model", type=str, default=DEFAULT_BASE_MODEL, help="Pure pre-RLHF base model.")
    ap.add_argument("--format", type=str, default="post", help="Primary writing format label (post, email, essay, x_post).")
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--gpu", type=str, default="H200", help="Target Daytona GPU (H200 or H100).")
    ap.add_argument(
        "--spot",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Prefer spot Daytona GPU (default: true; pass --no-spot for on-demand).",
    )
    ap.add_argument("--ttl", type=int, default=45, help="Sandbox TTL in minutes.")
    ap.add_argument("--adapter-key", type=str, default=None, help="R2 object key for uploaded adapter tar.gz.")
    ap.add_argument("--r2-upload", action="store_true", help="Upload trained adapter to Cloudflare R2 if creds present.")
    ap.add_argument("--callback-url", type=str, default=None, help="Optional webhook URL for status callbacks.")
    ap.add_argument("--dry-run", action="store_true", help="Stage manifest and print Daytona command without launching.")
    args = ap.parse_args()

    if args.execute_remote:
        if not args.job_file:
            raise SystemExit("--job-file is required with --execute-remote")
        execute_remote_job(WORKSPACE / args.job_file if not Path(args.job_file).is_absolute() else Path(args.job_file))
        return

    if not args.voice_id:
        raise SystemExit("--voice-id is required in launcher mode.")
    if not (args.samples_file or args.samples_url):
        raise SystemExit("Provide either --samples-file or --samples-url.")

    base_model = validate_pure_base_model(args.base_model)
    job_id = f"job_{uuid.uuid4().hex[:10]}"
    manifest: dict[str, Any] = {
        "job_id": job_id,
        "voice_id": args.voice_id,
        "voice_description": args.voice_desc,
        "base_model": base_model,
        "format": args.format,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "epochs": args.epochs,
        "learning_rate": args.lr,
        "adapter_key": args.adapter_key or f"adapters/{args.voice_id}/{job_id}/adapter.tar.gz",
        "r2_upload": args.r2_upload,
        "callback_url": args.callback_url,
    }
    if args.samples_file:
        manifest["samples"] = _load_samples_from_file(Path(args.samples_file))
    else:
        manifest["samples_url"] = args.samples_url

    jobs_dir = THIS_DIR / ".daytona_jobs"
    jobs_dir.mkdir(parents=True, exist_ok=True)
    job_file = jobs_dir / f"{job_id}.json"
    job_file.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    job_rel = str(job_file.relative_to(WORKSPACE)).replace("\\", "/")

    # Prefer sibling SYSTEMONE venv Python if available (has daytona SDK preinstalled)
    sibling_py = WORKSPACE.parent / "SYSTEMONE" / ".venv" / "Scripts" / "python.exe"
    py_exe = str(sibling_py) if sibling_py.is_file() else sys.executable
    run_id = f"prosode-{args.voice_id[:12]}-{job_id[-6:]}"

    cmd = build_daytona_launch_command(
        python_exe=py_exe,
        job_rel_path=job_rel,
        run_id=run_id,
        gpu=args.gpu,
        spot=args.spot,
        ttl=args.ttl,
    )
    print(f"[Daytona-Prosode] Staged job manifest: {job_rel}")
    print(f"[Daytona-Prosode] Command: {' '.join(cmd)}")
    if args.dry_run:
        return

    try:
        subprocess.run(cmd, cwd=str(WORKSPACE), check=True)
    finally:
        # Remove staged job file after launch completes so user samples aren't left around
        if job_file.exists():
            job_file.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
