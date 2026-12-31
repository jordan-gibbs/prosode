/**
 * Prosode 100% Daytona Cold-GPU REST Orchestrator (Pure Cloudflare Workers Web APIs)
 *
 * Verified directly against Daytona SDK 2.5.0 (`daytona_api_client` + `daytona_toolbox_api_client`):
 *  - Base URL: `env.DAYTONA_API_URL || "https://app.daytona.io/api"`
 *  - Auth: `Authorization: Bearer ${env.DAYTONA_API_KEY}` (+ optional `X-Daytona-Organization-ID`)
 *  - Create sandbox: `POST /sandbox` (camelCase: `gpuType`, `autoStopInterval`, `autoDeleteInterval`, `ttlMinutes`, `buildInfo`)
 *  - Get / Start / AutoStop: `GET /sandbox/{id}`, `POST /sandbox/{id}/start`, `POST /sandbox/{id}/autostop/{interval}`
 *  - Toolbox Proxy URL: `GET /sandbox/{id}/toolbox-proxy-url` -> `{ url }`
 *  - Toolbox Upload: `POST {toolboxProxyUrl}/{id}/files/upload-v2?path=...` (`multipart/form-data`, field `file`)
 *  - Toolbox Session & Async Exec:
 *      `POST {toolboxProxyUrl}/{id}/process/session` (`{ sessionId }`)
 *      `POST {toolboxProxyUrl}/{id}/process/session/{sessionId}/exec` (`{ command, runAsync: true }`)
 *  - Port Preview URL: `GET /sandbox/{id}/ports/8000/preview-url` -> `{ url, token }`
 *    Requests to `url` authenticate with Daytona via `X-Daytona-Preview-Token: <token>`
 *    while passing `Authorization: Bearer <PROSODE_INTERNAL_SECRET>` to FastAPI.
 *
 * MULTI-AGENT SAFETY RULE:
 *  - Every Prosode sandbox is strictly labeled `{ project: "prosode-prod", role: "train"|"infer", voice_id }`.
 *  - NEVER lists/deletes sandboxes belonging to `SYSTEMONE` or any other project.
 */

export const DAYTONA_DEFAULT_API_URL = "https://app.daytona.io/api";
export const DAYTONA_GPU_IMAGE = "pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime";
export const PROSODE_PROJECT_LABEL = "prosode-prod";
export const INFER_PORT = 8000;
export const INFER_KV_KEY = "prosode:infer:active";
export const INFER_KV_KEY_HEAVY = "prosode:infer:heavy:active";
export const INFER_PRIMARY_COOLDOWN_KV_KEY = "prosode:infer:primary_cooldown";
export const INFER_PRIMARY_COOLDOWN_KV_KEY_HEAVY = "prosode:infer:heavy:primary_cooldown";

const DEFAULT_TRAIN_GPUS = ["H200", "H100"];
const DEFAULT_INFER_GPUS = ["L40S", "H100", "H200"];
const DEFAULT_HEAVY_INFER_GPUS = ["RTX_PRO_6000", "H100", "H200"];
const DEFAULT_HEAVY_MODEL = "Qwen/Qwen3.5-35B-A3B";

export function normalizeTier(tier) {
  const t = String(tier || "standard").trim().toLowerCase();
  return t === "pro" || t === "heavy" ? "heavy" : "standard";
}

function getInferKvKey(tier = "standard") {
  return normalizeTier(tier) === "heavy" ? INFER_KV_KEY_HEAVY : INFER_KV_KEY;
}

function getPrimaryCooldownKvKey(tier = "standard") {
  return normalizeTier(tier) === "heavy"
    ? INFER_PRIMARY_COOLDOWN_KV_KEY_HEAVY
    : INFER_PRIMARY_COOLDOWN_KV_KEY;
}

export function needsBootAutoStopGuard(snapshot, warm, desiredAutoStop) {
  if (warm || desiredAutoStop >= 4) return false;
  // Even pre-baked v7+ Spot L40S nodes can take 71-80s on slower hosts, and download fallback/heavy
  // snapshots take 90-175s, so guard ALL non-warm snapshots whenever desiredAutoStop < 4.
  return true;
}

function getOldestSandboxTimestampMs(cached, existing = null) {
  const candidates = [
    cached?.boot_started_at,
    cached?.updated_at,
    existing?.createdAt,
    existing?.created_at,
    existing?.updatedAt,
    existing?.updated_at,
  ]
    .map((v) => (v ? Date.parse(String(v)) : NaN))
    .filter((ms) => Number.isFinite(ms));
  return candidates.length > 0 ? Math.min(...candidates) : NaN;
}

function isStaleUnreadyBoot(cached, snapshot, env = {}, existing = null) {
  const bootTs = getOldestSandboxTimestampMs(cached, existing);
  if (!Number.isFinite(bootTs)) return true;
  const isFastV7Plus = /^prosode-infer-v(?:[7-9]|[1-9]\d)/i.test(String(snapshot || "").trim());
  const maxBootMs = isFastV7Plus
    ? Math.max(1000, Number(env.DAYTONA_PRIMARY_READY_TIMEOUT_MS || 120000))
    : STALE_UNHEALTHY_BOOT_MS;
  return Date.now() - bootTs > maxBootMs;
}

function parseSpotFlag(val, defaultVal = true) {
  const s = String(val ?? "").trim().toLowerCase();
  if (!s) return defaultVal;
  return s !== "false" && s !== "0" && s !== "no";
}

export function getSnapshotLadder(env = {}) {
  const primary = String(env.DAYTONA_INFER_SNAPSHOT || "").trim();
  const multiRaw = String(env.DAYTONA_INFER_FALLBACK_SNAPSHOTS || "").trim();
  const singleFb = String(env.DAYTONA_INFER_FALLBACK_SNAPSHOT || "").trim();
  const parts = [
    primary,
    ...multiRaw.split(",").map((s) => s.trim()),
    singleFb,
  ].filter(Boolean);
  const out = [];
  for (const snap of parts) {
    if (!out.includes(snap)) out.push(snap);
  }
  return out;
}

function getNextFallbackSnapshot(ladder, snap) {
  if (!Array.isArray(ladder) || ladder.length < 2 || !snap) return "";
  const idx = ladder.indexOf(snap);
  if (idx < 0 || idx + 1 >= ladder.length) return "";
  return ladder[idx + 1];
}

function isSnapshotCoolingDown(cooldown, snap, nowMs = Date.now()) {
  if (!cooldown || !snap) return false;
  const mapEntry = cooldown.cooldowns && cooldown.cooldowns[snap];
  if (mapEntry) {
    const untilMs = mapEntry.until ? Date.parse(mapEntry.until) : NaN;
    if (Number.isFinite(untilMs) && nowMs < untilMs) return true;
  }
  if (cooldown.primary === snap) {
    const untilMs = cooldown.until ? Date.parse(cooldown.until) : NaN;
    if (Number.isFinite(untilMs) && nowMs < untilMs) return true;
  }
  return false;
}

function isNoAvailableRunnersError(err) {
  const msg = String(err?.message || err || "").toLowerCase();
  return msg.includes("no available runners") || msg.includes("no runners");
}

function getInferPoolEnv(env = {}, tier = "standard") {
  const norm = normalizeTier(tier);
  if (norm !== "heavy") {
    return { ...env, _PROSODE_INFER_TIER: "standard" };
  }
  const heavySnap = String(env.DAYTONA_HEAVY_INFER_SNAPSHOT || "prosode-heavy-infer-v3-pro6000").trim();
  const heavyFallbackSnap = String(env.DAYTONA_HEAVY_INFER_FALLBACK_SNAPSHOT || "").trim();
  const heavyFallbackSnaps = String(env.DAYTONA_HEAVY_INFER_FALLBACK_SNAPSHOTS || "").trim();
  const heavySpot = parseSpotFlag(env.DAYTONA_HEAVY_INFER_SPOT, true) ? "true" : "false";
  const heavySpotFirst = String(env.DAYTONA_HEAVY_INFER_SPOT_FIRST_LADDER ?? env.DAYTONA_INFER_SPOT_FIRST_LADDER ?? "").trim();
  const heavyAutoStop = String(env.DAYTONA_HEAVY_AUTO_STOP_MIN || "5").trim();
  const heavyModel = String(env.DAYTONA_HEAVY_MODEL || env.HEAVY_BASE_MODEL || DEFAULT_HEAVY_MODEL).trim();
  const heavyGpus = String(env.DAYTONA_HEAVY_INFER_GPUS || DEFAULT_HEAVY_INFER_GPUS.join(",")).trim();
  return {
    ...env,
    _PROSODE_INFER_TIER: "heavy",
    DEFAULT_BASE_MODEL: heavyModel,
    DAYTONA_INFER_SNAPSHOT: heavySnap,
    DAYTONA_INFER_FALLBACK_SNAPSHOT: heavyFallbackSnap,
    // Always override Standard's DAYTONA_INFER_FALLBACK_SNAPSHOTS so Pro 35B never inherits 9B snapshots
    DAYTONA_INFER_FALLBACK_SNAPSHOTS: heavyFallbackSnaps,
    DAYTONA_INFER_SPOT_FIRST_LADDER: heavySpotFirst,
    DAYTONA_INFER_SPOT: heavySpot,
    DAYTONA_INFER_AUTO_STOP_MIN: heavyAutoStop,
    DAYTONA_INFER_GPUS: heavyGpus,
    DAYTONA_INFER_CPU: String(env.DAYTONA_HEAVY_INFER_CPU || "8"),
    DAYTONA_INFER_MEMORY: String(env.DAYTONA_HEAVY_INFER_MEMORY || "48"),
    DAYTONA_INFER_DISK: String(env.DAYTONA_HEAVY_INFER_DISK || "100"),
    DAYTONA_INFER_USE_VOLUME: "false",
    HF_HUB_DISABLE_XET: "1",
    VLLM_GPU_MEM_UTIL: String(env.VLLM_HEAVY_GPU_MEM_UTIL || "0.88"),
    VLLM_MAX_LORAS: String(env.VLLM_HEAVY_MAX_LORAS || "4"),
    VLLM_MAX_LORA_RANK: String(env.VLLM_HEAVY_MAX_LORA_RANK || "64"),
    VLLM_MAX_NUM_BATCHED_TOKENS: String(env.VLLM_HEAVY_MAX_NUM_BATCHED_TOKENS || "4096"),
    VLLM_ENABLE_V1_MULTIPROCESSING: "0",
    DAYTONA_HEALTH_WAIT_MS: String(env.DAYTONA_HEAVY_HEALTH_WAIT_MS || "55000"),
  };
}

const TRAIN_PIP_PACKAGES = [
  "jinja2>=3.1.6",
  "transformers>=5.0.0",
  "peft>=0.15.0",
  "accelerate>=1.2.0",
  "datasets>=3.2.0",
  "safetensors>=0.4.5",
  "huggingface_hub>=0.27.0",
  "sentencepiece>=0.2.0",
  "protobuf>=4.25.0",
  "brotli>=1.1.0",
  "boto3>=1.35.0",
];

const INFER_PIP_PACKAGES = [
  "jinja2>=3.1.6",
  "fastapi>=0.115.0",
  "uvicorn>=0.32.0",
  "pydantic>=2.9.0",
  "boto3>=1.35.0",
  "brotli>=1.1.0",
  "transformers>=5.0.0",
  "peft>=0.15.0",
  "accelerate>=1.2.0",
  "safetensors>=0.4.5",
  "huggingface_hub>=0.27.0",
  "sentencepiece>=0.2.0",
  "protobuf>=4.25.0",
];

export function isDaytonaConfigured(env = {}) {
  return Boolean(String(env.DAYTONA_API_KEY || "").trim());
}

export function isWarmInferenceEnabled(env = {}) {
  return String(env.WARM_INFERENCE || "false").trim().toLowerCase() === "true";
}

export function getProsodeProjectLabel(env = {}) {
  return String(env?.DAYTONA_PROJECT_LABEL || PROSODE_PROJECT_LABEL).trim() || PROSODE_PROJECT_LABEL;
}

export function getRuntimeR2Prefix(env = {}) {
  return String(env?.R2_RUNTIME_PREFIX || "runtime").trim().replace(/^\/+|\/+$/g, "") || "runtime";
}

export function getDaytonaBaseUrl(env = {}) {
  return String(env.DAYTONA_API_URL || DAYTONA_DEFAULT_API_URL).trim().replace(/\/+$/, "");
}

function getDaytonaHeaders(env = {}, extra = {}) {
  const apiKey = String(env.DAYTONA_API_KEY || "").trim();
  const headers = {
    Authorization: `Bearer ${apiKey}`,
    Accept: "application/json",
    "X-Daytona-Source": "prosode-worker",
    ...extra,
  };
  const orgId = String(env.DAYTONA_ORGANIZATION_ID || "").trim();
  if (orgId) {
    headers["X-Daytona-Organization-ID"] = orgId;
  }
  return headers;
}

function parseGpuList(raw, fallback) {
  if (!raw) return fallback;
  const list = String(raw)
    .split(",")
    .map((s) => s.trim().toUpperCase())
    .filter(Boolean);
  return list.length > 0 ? list : fallback;
}

function getKvBinding(env = {}) {
  return env.INFER_SANDBOX || env.WAITLIST || null;
}

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function fetchWithDeadline(url, init, timeoutMs, label = "fetch") {
  if (Number.isFinite(timeoutMs) && timeoutMs <= 0) {
    const err = new Error(`${label} timed out (budget exhausted)`);
    err.name = "AbortError";
    err.timedOut = true;
    throw err;
  }
  let controller = null;
  let timer = null;
  if (Number.isFinite(timeoutMs) && timeoutMs > 0 && typeof AbortController !== "undefined") {
    controller = new AbortController();
    timer = setTimeout(() => {
      const abortErr = new Error(`${label} timed out after ${Math.floor(timeoutMs)}ms`);
      abortErr.name = "AbortError";
      abortErr.timedOut = true;
      controller.abort(abortErr);
    }, Math.max(1, Math.floor(timeoutMs)));
  }
  const clear = () => {
    if (timer !== null) {
      clearTimeout(timer);
      timer = null;
    }
  };
  try {
    const res = await fetch(url, {
      ...init,
      ...(controller ? { signal: controller.signal } : {}),
    });
    return { res, controller, clear };
  } catch (err) {
    clear();
    if (controller?.signal?.aborted) {
      const timeoutErr = new Error(`${label} timed out after ${Math.floor(timeoutMs)}ms`);
      timeoutErr.name = "AbortError";
      timeoutErr.timedOut = true;
      throw timeoutErr;
    }
    throw err;
  }
}

async function daytonaFetchJson(env, path, { method = "GET", body = undefined, headers = {}, timeoutMs = undefined } = {}) {
  const url = `${getDaytonaBaseUrl(env)}${path}`;
  const reqHeaders = getDaytonaHeaders(
    env,
    body !== undefined ? { "Content-Type": "application/json", ...headers } : headers
  );
  const label = `Daytona ${method} ${path}`;
  const { res, controller, clear } = await fetchWithDeadline(
    url,
    {
      method,
      headers: reqHeaders,
      body: body !== undefined ? JSON.stringify(body) : undefined,
    },
    timeoutMs,
    label
  );
  let text;
  try {
    text = await res.text();
  } catch (err) {
    if (controller?.signal?.aborted) {
      const timeoutErr = new Error(`${label} timed out after ${Math.floor(timeoutMs)}ms`);
      timeoutErr.name = "AbortError";
      timeoutErr.timedOut = true;
      throw timeoutErr;
    }
    throw err;
  } finally {
    clear();
  }
  let data = null;
  try {
    data = text ? JSON.parse(text) : {};
  } catch {
    data = { raw: text };
  }
  if (!res.ok) {
    const msg = data?.message || data?.error || data?.detail || text.slice(0, 240) || `HTTP ${res.status}`;
    const err = new Error(`Daytona ${method} ${path} failed (${res.status}): ${msg}`);
    err.status = res.status;
    err.responseData = data;
    throw err;
  }
  return data;
}

// ============================================================================
// LOW-LEVEL DAYTONA REST & TOOLBOX PRIMITIVES
// ============================================================================

export async function createSandbox(env, payload, opts = {}) {
  return daytonaFetchJson(env, "/sandbox", { method: "POST", body: payload, timeoutMs: opts?.timeoutMs });
}

export async function getSandbox(env, sandboxId, opts = {}) {
  return daytonaFetchJson(env, `/sandbox/${encodeURIComponent(sandboxId)}`, { method: "GET", timeoutMs: opts?.timeoutMs });
}

/**
 * Check whether an ephemeral Daytona training sandbox has vanished (404) or terminated
 * (`error` / `stopped` / `archived` / `deleted`) so stale training jobs can be safely reaped.
 */
export async function isTrainingSandboxDead(env, sandboxId) {
  if (!isDaytonaConfigured(env) || !sandboxId) {
    return { dead: false, reason: "not_configured" };
  }
  try {
    const sbx = await getSandbox(env, sandboxId);
    const st = String(sbx?.state || "").trim().toLowerCase();
    if (["error", "stopped", "archived", "deleted", "destroyed", "build_failed"].includes(st)) {
      return { dead: true, reason: st };
    }
    return { dead: false, state: st };
  } catch (err) {
    if (Number(err?.status) === 404 || /not found/i.test(String(err?.message || ""))) {
      return { dead: true, reason: "not_found" };
    }
    return { dead: false, reason: "transient_error" };
  }
}

export async function startSandbox(env, sandboxId) {
  return daytonaFetchJson(env, `/sandbox/${encodeURIComponent(sandboxId)}/start`, { method: "POST" });
}

/**
 * Delete strictly a single Prosode sandbox by ID (never lists or touches other projects).
 */
export async function deleteSandboxById(env, sandboxId, opts = {}) {
  if (!isDaytonaConfigured(env) || !sandboxId) return { ok: false };
  const deadline = Number.isFinite(opts?.timeoutMs) && opts.timeoutMs > 0 ? Date.now() + opts.timeoutMs : null;
  const rem = () => (deadline === null ? undefined : Math.max(1, deadline - Date.now()));
  try {
    const sbx = await getSandbox(env, sandboxId, { timeoutMs: rem() });
    const expectedProject = getProsodeProjectLabel(env);
    if (sbx?.labels?.project && sbx.labels.project !== expectedProject) {
      return { ok: false, skipped: "foreign_project" };
    }
    if (deadline !== null && Date.now() >= deadline) {
      return { ok: false, error: "delete timed out before DELETE" };
    }
    await daytonaFetchJson(env, `/sandbox/${encodeURIComponent(sandboxId)}`, { method: "DELETE", timeoutMs: rem() });
    return { ok: true, deleted: sandboxId };
  } catch (err) {
    return { ok: false, error: err?.message || "delete failed" };
  }
}

export async function setAutoStopInterval(env, sandboxId, intervalMinutes, opts = {}) {
  const mins = Math.max(0, Math.round(Number(intervalMinutes) || 0));
  return daytonaFetchJson(
    env,
    `/sandbox/${encodeURIComponent(sandboxId)}/autostop/${mins}`,
    { method: "POST", timeoutMs: opts?.timeoutMs }
  );
}

export async function getToolboxProxyUrl(env, sandboxId, opts = {}) {
  const data = await daytonaFetchJson(
    env,
    `/sandbox/${encodeURIComponent(sandboxId)}/toolbox-proxy-url`,
    { method: "GET", timeoutMs: opts?.timeoutMs }
  );
  return String(data?.url || "").replace(/\/+$/, "");
}

export async function getPortPreviewUrl(env, sandboxId, port = INFER_PORT, opts = {}) {
  const data = await daytonaFetchJson(
    env,
    `/sandbox/${encodeURIComponent(sandboxId)}/ports/${port}/preview-url`,
    { method: "GET", timeoutMs: opts?.timeoutMs }
  );
  return {
    url: String(data?.url || "").replace(/\/+$/, ""),
    token: String(data?.token || ""),
    sandboxId: data?.sandboxId || data?.sandbox_id || sandboxId,
  };
}

export async function getSignedPortPreviewUrl(env, sandboxId, port = INFER_PORT, expiresInSeconds = 3600) {
  const data = await daytonaFetchJson(
    env,
    `/sandbox/${encodeURIComponent(sandboxId)}/ports/${port}/signed-preview-url?expiresInSeconds=${encodeURIComponent(
      String(expiresInSeconds)
    )}`,
    { method: "GET" }
  );
  return {
    url: String(data?.url || "").replace(/\/+$/, ""),
    token: String(data?.token || ""),
    sandboxId: data?.sandboxId || data?.sandbox_id || sandboxId,
  };
}

export async function waitForSandboxStarted(env, sandboxId, { maxWaitMs = 20000, pollMs = 1500, deadlineMs = undefined } = {}) {
  const localDeadline = Date.now() + maxWaitMs;
  const deadline = Number.isFinite(deadlineMs) ? Math.min(localDeadline, deadlineMs) : localDeadline;
  let last = null;
  while (Date.now() < deadline) {
    const rem = deadline - Date.now();
    if (rem <= 0) break;
    try {
      last = await getSandbox(env, sandboxId, { timeoutMs: rem });
    } catch (err) {
      if (err?.timedOut) {
        return { started: false, sandbox: last };
      }
      throw err;
    }
    const state = String(last?.state || "").toLowerCase();
    if (state === "started") {
      return { started: true, sandbox: last };
    }
    if (state === "error" || state === "build_failed" || state === "destroyed" || state === "destroying") {
      throw new Error(`Daytona sandbox ${sandboxId} entered terminal state '${state}'`);
    }
    const sleepMs = Math.min(pollMs, Math.max(0, deadline - Date.now()));
    if (sleepMs <= 0) break;
    await sleep(sleepMs);
  }
  return { started: false, sandbox: last };
}

export async function toolboxUploadFile(env, sandboxId, toolboxProxyUrl, remotePath, content, opts = {}) {
  const base = String(toolboxProxyUrl || "").replace(/\/+$/, "");
  const url = `${base}/${encodeURIComponent(sandboxId)}/files/upload-v2?path=${encodeURIComponent(remotePath)}`;
  const form = new FormData();
  const blob = content instanceof Blob ? content : new Blob([content], { type: "application/octet-stream" });
  const filename = remotePath.split("/").pop() || "file";
  form.append("file", blob, filename);

  const { res, controller, clear } = await fetchWithDeadline(
    url,
    {
      method: "POST",
      headers: getDaytonaHeaders(env),
      body: form,
    },
    opts?.timeoutMs,
    `Daytona toolbox upload ${remotePath}`
  );
  try {
    if (!res.ok) {
      const txt = await res.text().catch(() => "");
      throw new Error(`Daytona toolbox upload ${remotePath} failed (${res.status}): ${txt.slice(0, 200)}`);
    }
    return true;
  } catch (err) {
    if (controller?.signal?.aborted) {
      const timeoutErr = new Error(`Daytona toolbox upload ${remotePath} timed out`);
      timeoutErr.name = "AbortError";
      timeoutErr.timedOut = true;
      throw timeoutErr;
    }
    throw err;
  } finally {
    clear();
  }
}

export async function toolboxExec(env, sandboxId, toolboxProxyUrl, { command, cwd = "/workspace", timeout = 120 }) {
  const base = String(toolboxProxyUrl || "").replace(/\/+$/, "");
  const url = `${base}/${encodeURIComponent(sandboxId)}/process/execute`;
  const res = await fetch(url, {
    method: "POST",
    headers: getDaytonaHeaders(env, { "Content-Type": "application/json" }),
    body: JSON.stringify({ command, cwd, timeout }),
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(`Daytona toolbox exec failed (${res.status}): ${data?.message || JSON.stringify(data).slice(0, 200)}`);
  }
  return data;
}

function isTransientToolboxStatus(status) {
  return status === 404 || status === 500 || status === 502 || status === 503 || status === 504;
}

export async function toolboxCreateSession(env, sandboxId, toolboxProxyUrl, sessionId, opts = {}) {
  const base = String(toolboxProxyUrl || "").replace(/\/+$/, "");
  const url = `${base}/${encodeURIComponent(sandboxId)}/process/session`;
  const maxAttempts = Math.max(1, Number(opts?.retries ?? 1));
  const retryDelayMs = Math.max(0, Number(opts?.retryDelayMs ?? env?.DAYTONA_TOOLBOX_RETRY_DELAY_MS ?? 750));
  const deadline = Number.isFinite(opts?.timeoutMs) ? Date.now() + Math.max(1, opts.timeoutMs) : undefined;
  let lastErr = null;

  for (let attempt = 1; attempt <= maxAttempts; attempt++) {
    const attemptTimeoutMs = Number.isFinite(deadline) ? deadline - Date.now() : opts?.timeoutMs;
    if (Number.isFinite(attemptTimeoutMs) && attemptTimeoutMs <= 0) {
      const timeoutErr = new Error(`Daytona create session '${sessionId}' timed out`);
      timeoutErr.name = "AbortError";
      timeoutErr.timedOut = true;
      throw timeoutErr;
    }
    let controller = null;
    let clear = () => {};
    try {
      const fetched = await fetchWithDeadline(
        url,
        {
          method: "POST",
          headers: getDaytonaHeaders(env, { "Content-Type": "application/json" }),
          body: JSON.stringify({ sessionId }),
        },
        attemptTimeoutMs,
        `Daytona create session '${sessionId}'`
      );
      controller = fetched.controller;
      clear = fetched.clear;
      const res = fetched.res;
      // 409 Conflict simply means session already exists
      if (res.ok || res.status === 409) {
        return true;
      }
      const txt = await res.text().catch(() => "");
      const err = new Error(`Daytona create session '${sessionId}' failed (${res.status}): ${txt.slice(0, 200)}`);
      err.status = res.status;
      if (!isTransientToolboxStatus(res.status) || attempt >= maxAttempts) {
        throw err;
      }
      lastErr = err;
    } catch (err) {
      if (controller?.signal?.aborted || err?.timedOut) {
        const timeoutErr = new Error(`Daytona create session '${sessionId}' timed out`);
        timeoutErr.name = "AbortError";
        timeoutErr.timedOut = true;
        throw timeoutErr;
      }
      if (Number.isFinite(err?.status) && !isTransientToolboxStatus(err.status)) {
        throw err;
      }
      lastErr = err;
      if (attempt >= maxAttempts) {
        throw err;
      }
    } finally {
      clear();
    }
    const sleepMs = Number.isFinite(deadline)
      ? Math.min(retryDelayMs, Math.max(0, deadline - Date.now()))
      : retryDelayMs;
    if (sleepMs > 0) {
      await sleep(sleepMs);
    }
  }
  throw lastErr || new Error(`Daytona create session '${sessionId}' failed`);
}

export async function toolboxExecAsync(env, sandboxId, toolboxProxyUrl, sessionId, command, opts = {}) {
  const base = String(toolboxProxyUrl || "").replace(/\/+$/, "");
  const url = `${base}/${encodeURIComponent(sandboxId)}/process/session/${encodeURIComponent(sessionId)}/exec`;
  const maxAttempts = Math.max(1, Number(opts?.retries ?? 1));
  const retryDelayMs = Math.max(0, Number(opts?.retryDelayMs ?? env?.DAYTONA_TOOLBOX_RETRY_DELAY_MS ?? 750));
  const deadline = Number.isFinite(opts?.timeoutMs) ? Date.now() + Math.max(1, opts.timeoutMs) : undefined;
  let lastErr = null;

  for (let attempt = 1; attempt <= maxAttempts; attempt++) {
    const attemptTimeoutMs = Number.isFinite(deadline) ? deadline - Date.now() : opts?.timeoutMs;
    if (Number.isFinite(attemptTimeoutMs) && attemptTimeoutMs <= 0) {
      const timeoutErr = new Error("Daytona async session exec timed out");
      timeoutErr.name = "AbortError";
      timeoutErr.timedOut = true;
      throw timeoutErr;
    }
    let controller = null;
    let clear = () => {};
    try {
      const fetched = await fetchWithDeadline(
        url,
        {
          method: "POST",
          headers: getDaytonaHeaders(env, { "Content-Type": "application/json" }),
          body: JSON.stringify({ command, runAsync: true }),
        },
        attemptTimeoutMs,
        "Daytona async session exec"
      );
      controller = fetched.controller;
      clear = fetched.clear;
      const res = fetched.res;
      const data = await res.json().catch(() => ({}));
      if (res.ok) {
        return data;
      }
      const err = new Error(
        `Daytona async session exec failed (${res.status}): ${data?.message || JSON.stringify(data).slice(0, 200)}`
      );
      err.status = res.status;
      if (!isTransientToolboxStatus(res.status) || attempt >= maxAttempts) {
        throw err;
      }
      lastErr = err;
    } catch (err) {
      if (controller?.signal?.aborted || err?.timedOut) {
        const timeoutErr = new Error("Daytona async session exec timed out");
        timeoutErr.name = "AbortError";
        timeoutErr.timedOut = true;
        throw timeoutErr;
      }
      if (Number.isFinite(err?.status) && !isTransientToolboxStatus(err.status)) {
        throw err;
      }
      lastErr = err;
      if (attempt >= maxAttempts) {
        throw err;
      }
    } finally {
      clear();
    }
    const sleepMs = Number.isFinite(deadline)
      ? Math.min(retryDelayMs, Math.max(0, deadline - Date.now()))
      : retryDelayMs;
    if (sleepMs > 0) {
      await sleep(sleepMs);
    }
  }
  throw lastErr || new Error("Daytona async session exec failed");
}

// ============================================================================
// RUNTIME SCRIPT BOOTSTRAPPING (R2 `runtime/*.py` -> Sandbox `/workspace/`)
// ============================================================================

async function awaitWithDeadline(promise, deadlineMs, label = "Operation") {
  if (!Number.isFinite(deadlineMs)) {
    return promise;
  }
  const rem = deadlineMs - Date.now();
  if (rem <= 0) {
    Promise.resolve(promise).catch(() => {});
    const err = new Error(`${label} timed out (request deadline already exceeded)`);
    err.name = "AbortError";
    err.timedOut = true;
    throw err;
  }
  let timer = null;
  const timeoutPromise = new Promise((_, reject) => {
    timer = setTimeout(() => {
      const err = new Error(`${label} timed out after ${Math.floor(rem)}ms`);
      err.name = "AbortError";
      err.timedOut = true;
      reject(err);
    }, Math.max(1, Math.floor(rem)));
  });
  try {
    return await Promise.race([promise, timeoutPromise]);
  } catch (err) {
    Promise.resolve(promise).catch(() => {});
    throw err;
  } finally {
    if (timer !== null) clearTimeout(timer);
  }
}

export function snapshotHasEntrypointR2Sync(snapshotName) {
  // Heavy v* and Standard v8+ snapshots bake R2 runtime sync into ENTRYPOINT before uvicorn (t=0.2s autoboot).
  // Legacy Standard prosode-infer-v5/v6/v7 snapshots do NOT sync R2 in ENTRYPOINT and must be synced by the Worker.
  return /^(?:prosode-heavy-infer-v\d+|prosode-infer-v(?:[8-9]|[1-9]\d))/i.test(String(snapshotName || "").trim());
}

function encodeBase64Utf8(str) {
  const bytes = new TextEncoder().encode(String(str || ""));
  let bin = "";
  for (let i = 0; i < bytes.length; i++) {
    bin += String.fromCharCode(bytes[i]);
  }
  return btoa(bin);
}

function buildR2BotoRuntimeSyncSnippet(scriptNames) {
  const listPy = scriptNames.map((n) => `'${n}'`).join(",");
  return (
    '([ -n "${R2_ACCOUNT_ID:-}" ] && [ -n "${R2_ACCESS_KEY_ID:-}" ] && [ -n "${R2_SECRET_ACCESS_KEY:-}" ] && ' +
    `python3 -c "import os,boto3; s3=boto3.client('s3', endpoint_url=f'https://{os.environ[\\"R2_ACCOUNT_ID\\"]}.r2.cloudflarestorage.com', aws_access_key_id=os.environ['R2_ACCESS_KEY_ID'], aws_secret_access_key=os.environ['R2_SECRET_ACCESS_KEY'], region_name='auto'); pfx=(os.environ.get('R2_RUNTIME_PREFIX') or 'runtime').strip('/'); bkt=os.environ.get('R2_BUCKET') or 'prosode-adapters'; [open(f'/workspace/{fn}','wb').write(s3.get_object(Bucket=bkt,Key=f'{pfx}/{fn}')['Body'].read()) for fn in (${listPy},)]; print(f'[runtime-sync] synced {pfx} from R2', flush=True)" || true)`
  );
}

async function uploadRuntimeScriptsFromR2(env, sandboxId, toolboxProxyUrl, scriptNames, opts = {}) {
  if (!env.ADAPTERS || typeof env.ADAPTERS.get !== "function") {
    return [];
  }
  const deadlineMs = opts?.deadlineMs;
  const prefix = getRuntimeR2Prefix(env);
  const results = await Promise.all(
    scriptNames.map(async (name) => {
      let lastErr = null;
      const maxUploadAttempts = Math.max(1, Number(env?.DAYTONA_TOOLBOX_RETRIES ?? 4));
      const uploadRetryDelayMs = Math.max(0, Number(env?.DAYTONA_TOOLBOX_RETRY_DELAY_MS ?? 600));
      for (let attempt = 1; attempt <= maxUploadAttempts; attempt++) {
        try {
          if (Number.isFinite(deadlineMs) && deadlineMs - Date.now() <= 0) {
            const err = new Error(`R2 runtime upload ${name} exceeded request deadline`);
            err.name = "AbortError";
            err.timedOut = true;
            throw err;
          }
          const obj = await awaitWithDeadline(
            env.ADAPTERS.get(`${prefix}/${name}`),
            deadlineMs,
            `R2 get ${prefix}/${name}`
          );
          if (!obj) {
            console.error(`[daytona:r2-upload] missing R2 object ${prefix}/${name} for sandbox=${sandboxId}`);
            return null;
          }
          const text = await awaitWithDeadline(
            obj.text(),
            deadlineMs,
            `R2 body ${prefix}/${name}`
          );
          const timeoutMs = Number.isFinite(deadlineMs) ? deadlineMs - Date.now() : opts?.timeoutMs;
          if (Number.isFinite(timeoutMs) && timeoutMs <= 0) {
            const err = new Error(`Daytona toolbox upload ${name} exceeded request deadline`);
            err.name = "AbortError";
            err.timedOut = true;
            throw err;
          }
          await toolboxUploadFile(env, sandboxId, toolboxProxyUrl, `/workspace/${name}`, text, { timeoutMs });
          return name;
        } catch (err) {
          if (err?.timedOut) {
            throw err;
          }
          lastErr = err;
          if (attempt < maxUploadAttempts) {
            const sleepMs = Number.isFinite(deadlineMs)
              ? Math.min(uploadRetryDelayMs, Math.max(0, deadlineMs - Date.now()))
              : uploadRetryDelayMs;
            if (sleepMs > 0) await sleep(sleepMs);
          }
        }
      }
      console.error(
        `[daytona:r2-upload] failed ${prefix}/${name} sandbox=${sandboxId}: ${String(lastErr?.message || lastErr).slice(0, 200)}`
      );
      return null;
    })
  );
  return results.filter(Boolean);
}

function buildScriptFetchSnippet(env, scriptNames) {
  const codeBase = String(env.PROSODE_GPU_CODE_URL || "").trim().replace(/\/+$/, "");
  if (!codeBase) return "";
  return scriptNames
    .map(
      (name) =>
        `[ -f /workspace/${name} ] || curl -fsSL "${codeBase}/${name}" -o /workspace/${name}`
    )
    .join(" && ");
}

function buildCommonSandboxEnv(env, extra = {}) {
  const out = {
    PYTHONUNBUFFERED: "1",
    TOKENIZERS_PARALLELISM: "false",
    HF_XET_HIGH_PERFORMANCE: "1",
    PROSODE_BASE_MODEL: String(env.DEFAULT_BASE_MODEL || "Qwen/Qwen3.5-9B-Base"),
    R2_BUCKET: String(env.R2_BUCKET || "prosode-adapters"),
    R2_RUNTIME_PREFIX: getRuntimeR2Prefix(env),
    ...extra,
  };
  const passthroughKeys = [
    "PROSODE_INTERNAL_SECRET",
    "PROSODE_WEBHOOK_SECRET",
    "R2_ACCOUNT_ID",
    "R2_ACCESS_KEY_ID",
    "R2_SECRET_ACCESS_KEY",
    "HF_TOKEN",
  ];
  for (const key of passthroughKeys) {
    const val = String(env[key] || "").trim();
    if (val) out[key] = val;
  }
  return out;
}

// ============================================================================
// 1. EPHEMERAL DAYTONA TRAINING SANDBOX (`POST /v1/voices`)
// ============================================================================

export function buildTrainingSandboxPayload(env, jobPayload, gpuType) {
  const jobId = String(jobPayload.job_id || "job");
  const voiceId = String(jobPayload.voice_id || "voice");
  const tier = normalizeTier(jobPayload.tier);
  const trainEngines = String(
    jobPayload.train_engines || (tier === "heavy" ? "heavy_only" : "standard_only")
  )
    .trim()
    .toLowerCase();
  const isHeavy = tier === "heavy" || trainEngines === "dual" || trainEngines === "heavy_only";
  const safeName = `prosode-tr-${isHeavy ? "h-" : ""}${jobId.replace(/[^a-zA-Z0-9-]/g, "").slice(-14)}`.toLowerCase();
  const ttlMinutes = Math.max(
    isHeavy ? 45 : 20,
    Number(isHeavy ? env.DAYTONA_HEAVY_TRAIN_TTL_MINUTES || 120 : env.DAYTONA_TRAIN_TTL_MINUTES || 60)
  );
  // Daytona enforces ephemeral GPU sandboxes: autoDeleteInterval MUST be 0
  const autoDeleteInterval = 0;
  const snapshot = String(
    isHeavy
      ? env.DAYTONA_HEAVY_TRAIN_SNAPSHOT || env.DAYTONA_TRAIN_SNAPSHOT || "prosode-infer-v5"
      : env.DAYTONA_TRAIN_SNAPSHOT || ""
  ).trim();

  const interviewContextRaw = jobPayload.interview_context;
  const interviewContextEnv =
    interviewContextRaw && typeof interviewContextRaw === "string"
      ? interviewContextRaw.trim().slice(0, 2000)
      : interviewContextRaw && typeof interviewContextRaw === "object"
        ? JSON.stringify(interviewContextRaw).slice(0, 2000)
        : "";

  const sandboxEnv = buildCommonSandboxEnv(env, {
    PROSODE_JOB_ID: jobId,
    PROSODE_VOICE_ID: voiceId,
    PROSODE_TIER: tier,
    PROSODE_TRAIN_ENGINES: trainEngines,
    PROSODE_VOICE_DESCRIPTION: String(jobPayload.voice_description || ""),
    PROSODE_SAMPLES_R2_KEY: String(jobPayload.samples_r2_key || ""),
    PROSODE_BASE_MODEL: String(
      jobPayload.base_model || (trainEngines === "heavy_only" ? env.HEAVY_BASE_MODEL || "Qwen/Qwen3.5-35B-A3B" : env.DEFAULT_BASE_MODEL || "Qwen/Qwen3.5-9B-Base")
    ),
    PROSODE_ADAPTER_KEY: String(jobPayload.adapter_key || ""),
    ...(jobPayload.heavy_adapter_key ? { PROSODE_HEAVY_ADAPTER_KEY: String(jobPayload.heavy_adapter_key) } : {}),
    PROSODE_CALLBACK_URL: String(jobPayload.callback_url || ""),
    PROSODE_FORMAT: String(jobPayload.format || "post"),
    ...(isHeavy
      ? {
          PROSODE_HEAVY_BASE_MODEL: String(jobPayload.heavy_base_model || env.HEAVY_BASE_MODEL || "Qwen/Qwen3.5-35B-A3B"),
          PROSODE_HEAVY_STAGE0_R2_KEY: String(env.PROSODE_HEAVY_STAGE0_R2_KEY || ""),
          // Prevent prosode-infer-v5 ENTRYPOINT from prefetching 19 GB Qwen3.5-9B-Base at boot;
          // bootstrapAndLaunchTraining unsets HF_HUB_OFFLINE right before starting daytona_train_job.py.
          HF_HUB_OFFLINE: "1",
        }
      : {}),
    ...(interviewContextEnv ? { PROSODE_INTERVIEW_CONTEXT: interviewContextEnv } : {}),
    PROSODE_JOB_JSON: JSON.stringify(jobPayload),
  });

  const payload = {
    name: safeName,
    env: sandboxEnv,
    labels: {
      project: getProsodeProjectLabel(env),
      role: isHeavy ? "train-heavy" : "train",
      tier,
      voice_id: voiceId,
      job_id: jobId,
      "code-toolbox-language": "python",
    },
    public: false,
    spot: parseSpotFlag(env.DAYTONA_TRAIN_SPOT, true),
    autoStopInterval: ttlMinutes,
    autoDeleteInterval,
    ttlMinutes,
  };

  if (env.DAYTONA_TARGET) {
    payload.target = String(env.DAYTONA_TARGET).trim();
  }
  if (snapshot) {
    // Daytona rejects explicit cpu/memory/disk/gpu/gpuType when creating from a snapshot
    payload.snapshot = snapshot;
  } else {
    payload.cpu = Number(isHeavy ? env.DAYTONA_HEAVY_TRAIN_CPU || 16 : env.DAYTONA_TRAIN_CPU || 16);
    payload.memory = Number(isHeavy ? env.DAYTONA_HEAVY_TRAIN_MEMORY || 96 : env.DAYTONA_TRAIN_MEMORY || 64);
    payload.disk = Number(isHeavy ? env.DAYTONA_HEAVY_TRAIN_DISK || 180 : env.DAYTONA_TRAIN_DISK || 120);
    payload.gpu = 1;
    payload.gpuType = [gpuType];
    payload.buildInfo = {
      dockerfileContent: `FROM ${env.DAYTONA_GPU_IMAGE || DAYTONA_GPU_IMAGE}\n`,
    };
  }
  return payload;
}

async function bootstrapAndLaunchTraining(env, sandbox, jobPayload) {
  const sandboxId = sandbox.id;
  let current = sandbox;
  if (String(current.state || "").toLowerCase() !== "started") {
    const waited = await waitForSandboxStarted(env, sandboxId, { maxWaitMs: 60000, pollMs: 2000 });
    if (!waited.started) {
      throw new Error(`Daytona training sandbox ${sandboxId} did not reach started state in time`);
    }
    current = waited.sandbox;
  }

  const toolboxUrl =
    String(current.toolboxProxyUrl || current.toolbox_proxy_url || "").replace(/\/+$/, "") ||
    (await getToolboxProxyUrl(env, sandboxId));

  const scripts = ["cleanroom.py", "daytona_train_job.py"];
  const uploadedTrainScripts = await uploadRuntimeScriptsFromR2(env, sandboxId, toolboxUrl, scripts);

  const manifestWithSandbox = { ...jobPayload, sandbox_id: sandboxId };
  await toolboxUploadFile(
    env,
    sandboxId,
    toolboxUrl,
    "/workspace/job.json",
    JSON.stringify(manifestWithSandbox, null, 2)
  );

  const sessionId = `prosode-tr-${String(jobPayload.job_id || "run").slice(-10)}`;
  await toolboxCreateSession(env, sandboxId, toolboxUrl, sessionId);

  const trainEngines = String(jobPayload?.train_engines || "").trim().toLowerCase();
  const isHeavy = normalizeTier(jobPayload?.tier) === "heavy" || trainEngines === "dual" || trainEngines === "heavy_only";
  const fetchSnippet = buildScriptFetchSnippet(env, scripts);
  const r2FallbackSync =
    uploadedTrainScripts.length < scripts.length ? buildR2BotoRuntimeSyncSnippet(scripts) : "";
  const pipArgs = TRAIN_PIP_PACKAGES.map((p) => `'${p}'`).join(" ");
  const innerCmd = [
    "mkdir -p /workspace",
    "cd /workspace",
    "rm -rf /workspace/__pycache__",
    r2FallbackSync || null,
    trainEngines === "heavy_only"
      ? "(pkill -f prosode_prefetch 2>/dev/null || pkill -f prefetch 2>/dev/null || true); rm -rf /opt/hf_cache/hub/models--Qwen--Qwen3.5-9B* /root/.cache/huggingface/hub/models--Qwen--Qwen3.5-9B* /tmp/prosode_prefetch* 2>/dev/null || true"
      : null,
    isHeavy
      ? 'export LD_LIBRARY_PATH="/usr/local/lib/python3.12/dist-packages/nvidia/cu13/lib:/usr/local/nvidia/lib:/usr/local/nvidia/lib64:${LD_LIBRARY_PATH:-}"'
      : null,
    isHeavy ? "unset HF_HUB_OFFLINE HF_HUB_DISABLE_XET; export HF_XET_HIGH_PERFORMANCE=1" : null,
    fetchSnippet || null,
    `export DAYTONA_SANDBOX_ID='${sandboxId}'`,
    isHeavy
      ? `(python3 -c "import transformers, peft, boto3, jinja2; assert tuple(int(x) for x in jinja2.__version__.split('.')[:3]) >= (3,1,6)" 2>/dev/null || pip install -q -U ${pipArgs}) >> /tmp/prosode_train.log 2>&1`
      : `(python3 -c "import transformers, peft, datasets, boto3, jinja2; assert tuple(int(x) for x in jinja2.__version__.split('.')[:3]) >= (3,1,6)" 2>/dev/null || pip install -q -U ${pipArgs}) >> /tmp/prosode_train.log 2>&1`,
    "python3 /workspace/daytona_train_job.py --job-file /workspace/job.json >> /tmp/prosode_train.log 2>&1",
  ]
    .filter(Boolean)
    .join(" && ");

  // Idempotent lock so duplicate bootstrap calls never launch two concurrent trainings
  const guardedCmd = `[ -f /tmp/prosode_train.started ] || (touch /tmp/prosode_train.started && (${innerCmd}))`;

  await toolboxExecAsync(env, sandboxId, toolboxUrl, sessionId, guardedCmd);
  return { launched: true, sandboxId, sessionId };
}

/**
 * Provision an ephemeral 1x H200/H100 Daytona GPU sandbox for a voice fine-tune.
 * If the sandbox reaches `started` within ~12s, launches `daytona_train_job.py` immediately;
 * otherwise returns `launched: false` so `pollAndBootstrapTrainingSandbox` (called on
 * status polls) launches training the moment Daytona finishes booting the GPU node.
 */
export async function spawnTrainingSandbox(env, jobPayload, { ctx = null, onBootstrapped = null } = {}) {
  if (!isDaytonaConfigured(env)) {
    return {
      ok: false,
      configured: false,
      dispatched: false,
      launched: false,
      provider: "daytona",
      error: "Daytona API key (DAYTONA_API_KEY) not configured yet",
    };
  }

  // Persist tiny job manifest in R2 so lazy poll bootstrap can launch after >30s cold GPU boot
  if (env.ADAPTERS && typeof env.ADAPTERS.put === "function" && jobPayload?.job_id) {
    await env.ADAPTERS.put(
      `jobs/${jobPayload.job_id}/manifest.json`,
      JSON.stringify(jobPayload),
      { httpMetadata: { contentType: "application/json" } }
    ).catch(() => {});
  }

  const gpuOrder = parseGpuList(env.DAYTONA_TRAIN_GPUS, DEFAULT_TRAIN_GPUS);
  let sandbox = null;
  let chosenGpu = gpuOrder[0];
  let lastErr = null;

  for (const gpu of gpuOrder) {
    const payload = buildTrainingSandboxPayload(env, jobPayload, gpu);
    try {
      sandbox = await createSandbox(env, payload);
      chosenGpu = gpu;
      break;
    } catch (err) {
      lastErr = err;
      const errMsg = String(err?.message || "");
      // Daytona's wallet/credit gate can reject spot:false with HTTP 400 while spot:true succeeds cleanly.
      // Automatically fall back to spot:true once on the same GPU before moving to the next GPU.
      if (
        payload.spot === false &&
        /400|gpu credits|wallet|insufficient|capacity|quota|spot/i.test(errMsg)
      ) {
        try {
          sandbox = await createSandbox(env, { ...payload, spot: true });
          chosenGpu = gpu;
          break;
        } catch (spotErr) {
          lastErr = spotErr;
        }
      }
    }
  }

  if (!sandbox?.id) {
    return {
      ok: false,
      configured: true,
      dispatched: false,
      launched: false,
      provider: "daytona",
      error: lastErr?.message || "Failed to provision Daytona training sandbox",
    };
  }

  const syncWaitMs = Math.max(2000, Number(env.DAYTONA_TRAIN_SYNC_WAIT_MS || 25000));
  let current = sandbox;
  if (String(current.state || "").toLowerCase() !== "started") {
    const waited = await waitForSandboxStarted(env, sandbox.id, { maxWaitMs: syncWaitMs, pollMs: 1000 }).catch(() => ({
      started: false,
      sandbox: current,
    }));
    if (waited.started) {
      current = waited.sandbox;
    }
  }

  let launched = false;
  if (String(current.state || "").toLowerCase() === "started") {
    try {
      await bootstrapAndLaunchTraining(env, current, jobPayload);
      launched = true;
    } catch (err) {
      return {
        ok: false,
        configured: true,
        dispatched: false,
        launched: false,
        provider: "daytona",
        providerJobId: sandbox.id,
        gpu: chosenGpu,
        error: err?.message || "Daytona training bootstrap failed",
      };
    }
  } else if (ctx && typeof ctx.waitUntil === "function") {
    // Continue waiting & bootstrapping in the background so training NEVER stalls in 'queued'
    // even if the user closes /app or stops polling GET /v1/voices/:id.
    const bgSandboxId = sandbox.id;
    const bgPromise = (async () => {
      try {
        const waitedBg = await waitForSandboxStarted(env, bgSandboxId, { maxWaitMs: 90000, pollMs: 1500 });
        if (waitedBg.started) {
          await bootstrapAndLaunchTraining(env, waitedBg.sandbox, jobPayload);
          if (typeof onBootstrapped === "function") {
            await onBootstrapped({ ok: true, sandboxId: bgSandboxId });
          }
        }
      } catch (err) {
        if (typeof onBootstrapped === "function") {
          await onBootstrapped({
            ok: false,
            sandboxId: bgSandboxId,
            error: err?.message || "Background training bootstrap failed",
          }).catch(() => {});
        }
      }
    })();
    ctx.waitUntil(bgPromise);
  }

  return {
    ok: true,
    configured: true,
    dispatched: true,
    launched,
    provider: "daytona",
    providerJobId: sandbox.id,
    sandboxId: sandbox.id,
    gpu: chosenGpu,
    state: current.state || "creating",
  };
}

/**
 * Idempotent poll-driven bootstrap for queued Daytona training sandboxes.
 * Called on `GET /v1/voices/:id` / MCP `get_voice_status` when a job is still `queued`.
 */
export async function pollAndBootstrapTrainingSandbox(env, sandboxId, fallbackManifest = null) {
  if (!isDaytonaConfigured(env) || !sandboxId) {
    return { ok: false, launched: false, failed: false, state: "unknown" };
  }
  try {
    const sbx = await getSandbox(env, sandboxId);
    const state = String(sbx?.state || "").toLowerCase();
    if (state === "error" || state === "build_failed" || state === "destroyed" || state === "destroying") {
      return {
        ok: false,
        launched: false,
        failed: true,
        state,
        error: `Daytona training sandbox entered state '${state}' before launch.`,
      };
    }
    if (state !== "started") {
      return { ok: true, launched: false, failed: false, state };
    }

    let manifest = fallbackManifest;
    const jobId = fallbackManifest?.job_id;
    if (jobId && env.ADAPTERS && typeof env.ADAPTERS.get === "function") {
      try {
        const obj = await env.ADAPTERS.get(`jobs/${jobId}/manifest.json`);
        if (obj) {
          manifest = JSON.parse(await obj.text());
        }
      } catch {
        // Fallback to reconstructed manifest
      }
    }
    if (!manifest) {
      return { ok: false, launched: false, failed: true, state, error: "Missing training job manifest." };
    }

    await bootstrapAndLaunchTraining(env, sbx, manifest);
    return { ok: true, launched: true, failed: false, state: "started" };
  } catch (err) {
    return {
      ok: false,
      launched: false,
      failed: false,
      state: "error",
      error: err?.message || "Transient error checking Daytona training sandbox",
    };
  }
}

// ============================================================================
// 2. COLD-ON-DEMAND DAYTONA MULTI-LORA INFERENCE (`POST /v1/draft`)
// ============================================================================

export function buildInferenceSandboxPayload(env, gpuType) {
  const warm = isWarmInferenceEnabled(env);
  const autoStopInterval = warm ? 0 : Math.max(1, Number(env.DAYTONA_INFER_AUTO_STOP_MIN || 10));
  // Daytona enforces ephemeral GPU sandboxes: autoDeleteInterval MUST be 0
  const autoDeleteInterval = 0;
  const snapshot = String(env.DAYTONA_INFER_SNAPSHOT || "").trim();
  const isHeavy = normalizeTier(env._PROSODE_INFER_TIER) === "heavy";

  const sandboxEnv = buildCommonSandboxEnv(env, {
    WARM_INFERENCE: warm ? "true" : "false",
    DAYTONA_AUTO_STOP_INTERVAL: String(autoStopInterval),
    PORT: String(INFER_PORT),
    PROSODE_EAGER_LOAD: "true",
    ...(isHeavy
      ? {
          PROSODE_HEAVY_MODE: "true",
          PROSODE_TIER: "heavy",
          HF_XET_HIGH_PERFORMANCE: "1",
        }
      : {}),
  });
  // Standard pre-baked snapshots (prosode-infer-v5/v6/v7) auto-launch stale baked uvicorn at t=0.2s
  // if PROSODE_INTERNAL_SECRET is present at container creation, bypassing R2 runtime script sync!
  // Omit PROSODE_INTERNAL_SECRET at create time for those snapshots so launchInferServerInSandbox
  // always syncs fresh R2 runtime scripts + clears __pycache__ before exporting the secret and starting uvicorn.
  const explicitAutoBoot = String(env.DAYTONA_INFER_AUTOBOOT || "false").trim().toLowerCase() === "true";
  if (snapshot && !explicitAutoBoot && !snapshotHasEntrypointR2Sync(snapshot)) {
    delete sandboxEnv.PROSODE_INTERNAL_SECRET;
  }

  const payload = {
    name: `${isHeavy ? "prosode-heavy" : "prosode-infer"}-${Date.now().toString(36).slice(-6)}-${Math.random().toString(36).slice(2, 6)}`,
    env: sandboxEnv,
    labels: {
      project: getProsodeProjectLabel(env),
      role: isHeavy ? "infer-heavy" : "infer",
      tier: isHeavy ? "heavy" : "standard",
      voice_id: isHeavy ? "multi-lora-heavy" : "multi-lora",
      "code-toolbox-language": "python",
    },
    public: false,
    spot: parseSpotFlag(env.DAYTONA_INFER_SPOT, true),
    autoStopInterval,
    autoDeleteInterval,
  };

  if (env.DAYTONA_TARGET) {
    payload.target = String(env.DAYTONA_TARGET).trim();
  }
  // Daytona's shared mountpoint-s3 FUSE volume (`prosode-hf-cache`) slows sandbox boot (14-26s vs 1.4s)
  // and throttles 19GB safetensors reads (120-240s vs 10s via direct hf-xet at 1.89 GB/s).
  // Skip mounting the FUSE volume on inference sandboxes by default unless DAYTONA_INFER_USE_VOLUME="true".
  const useInferVolume = String(env.DAYTONA_INFER_USE_VOLUME || "false").trim().toLowerCase() === "true";
  if (useInferVolume && env.DAYTONA_HF_VOLUME_ID) {
    payload.volumes = [
      { volumeId: String(env.DAYTONA_HF_VOLUME_ID).trim(), mountPath: "/mnt/prosode_models" },
    ];
    if (sandboxEnv.PROSODE_BASE_MODEL === "Qwen/Qwen3.5-9B-Base") {
      sandboxEnv.HF_HUB_OFFLINE = "1";
      sandboxEnv.TRANSFORMERS_OFFLINE = "1";
    }
  } else if (String(env.HF_HUB_DISABLE_XET || "").trim() === "1") {
    sandboxEnv.HF_HUB_DISABLE_XET = "1";
  } else {
    sandboxEnv.HF_XET_HIGH_PERFORMANCE = "1";
  }
  if (snapshot) {
    // Daytona rejects explicit cpu/memory/disk/gpu/gpuType when creating from a snapshot
    payload.snapshot = snapshot;
  } else {
    payload.cpu = Number(env.DAYTONA_INFER_CPU || 4);
    payload.memory = Number(env.DAYTONA_INFER_MEMORY || 24);
    payload.disk = Number(env.DAYTONA_INFER_DISK || 60);
    payload.gpu = 1;
    payload.gpuType = [gpuType];
    payload.buildInfo = {
      dockerfileContent: `FROM ${env.DAYTONA_GPU_IMAGE || DAYTONA_GPU_IMAGE}\n`,
    };
  }
  return payload;
}

function formatUpstreamError(raw, fallback) {
  if (raw == null) return fallback;
  if (typeof raw === "string") {
    const trimmed = raw.trim();
    return trimmed || fallback;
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
    if (nested && nested !== raw) return formatUpstreamError(nested, fallback);
    try {
      const s = JSON.stringify(raw);
      return s && s !== "{}" ? s : fallback;
    } catch {
      return fallback;
    }
  }
  return String(raw) || fallback;
}

function buildInferAuthHeaders(env, previewToken = "") {
  const headers = { "Content-Type": "application/json" };
  if (previewToken) {
    headers["X-Daytona-Preview-Token"] = previewToken;
  }
  const secret = String(env.PROSODE_INTERNAL_SECRET || "").trim();
  if (secret) {
    headers.Authorization = `Bearer ${secret}`;
    headers["X-Prosode-Secret"] = secret;
  }
  return headers;
}

async function checkInferServerHealth(env, previewUrl, previewToken, { timeoutMs = 5000 } = {}) {
  if (!previewUrl) return { healthy: false };
  const effectiveTimeoutMs = Math.max(
    1,
    Math.min(5000, Number.isFinite(timeoutMs) ? Math.floor(timeoutMs) : 5000)
  );
  let controller = null;
  let timer = null;
  try {
    const fetchOpts = {
      method: "GET",
      headers: buildInferAuthHeaders(env, previewToken),
    };
    if (typeof AbortController !== "undefined") {
      controller = new AbortController();
      timer = setTimeout(() => controller.abort(new Error("health check timeout")), effectiveTimeoutMs);
      fetchOpts.signal = controller.signal;
    }
    const res = await fetch(`${previewUrl.replace(/\/+$/, "")}/health`, fetchOpts);
    if (!res.ok) {
      return { healthy: false, fatal: res.status === 500, status: res.status };
    }
    const data = await res.json().catch(() => ({}));
    const fatal = Boolean(data?.engine_restarting) || Boolean(data?.engine_dead) || Boolean(data?.startup_error);
    return {
      healthy: Boolean(data?.ok) && !fatal,
      ready: Boolean(data?.ready) && !fatal,
      fatal,
      status: res.status,
      data,
    };
  } catch {
    return { healthy: false };
  } finally {
    if (timer !== null) clearTimeout(timer);
  }
}

async function launchInferServerInSandbox(env, sandbox, opts = {}) {
  const sandboxId = sandbox.id;
  const deadlineMs = opts?.deadlineMs;
  const rem = () => (Number.isFinite(deadlineMs) ? deadlineMs - Date.now() : undefined);
  const warm = isWarmInferenceEnabled(env);
  const autoStopInterval = warm ? 0 : Math.max(1, Number(env.DAYTONA_INFER_AUTO_STOP_MIN || 10));
  const toolboxUrl =
    String(sandbox.toolboxProxyUrl || sandbox.toolbox_proxy_url || "").replace(/\/+$/, "") ||
    (await getToolboxProxyUrl(env, sandboxId, { timeoutMs: rem() }));

  const scripts = ["cleanroom.py", "daytona_infer_server.py"];
  const sessionId = "prosode-infer-srv";
  const toolboxRetries = Math.max(1, Number(env?.DAYTONA_TOOLBOX_RETRIES ?? 4));
  const toolboxRetryDelayMs = Math.max(0, Number(env?.DAYTONA_TOOLBOX_RETRY_DELAY_MS ?? 750));
  // Run parallel R2 runtime script uploads and session creation concurrently (~1-2s faster cold boot)
  const [uploadedInferScripts] = await Promise.all([
    uploadRuntimeScriptsFromR2(env, sandboxId, toolboxUrl, scripts, { deadlineMs }),
    toolboxCreateSession(env, sandboxId, toolboxUrl, sessionId, {
      timeoutMs: rem(),
      retries: toolboxRetries,
      retryDelayMs: toolboxRetryDelayMs,
    }),
  ]);

  const fetchSnippet = buildScriptFetchSnippet(env, scripts);
  const r2FallbackSync =
    uploadedInferScripts.length < scripts.length ? buildR2BotoRuntimeSyncSnippet(scripts) : "";
  const internalSecretVal = String(env.PROSODE_INTERNAL_SECRET || "").trim();
  const internalSecretExport = internalSecretVal
    ? ` PROSODE_INTERNAL_SECRET="$(printf '%s' '${encodeBase64Utf8(internalSecretVal)}' | base64 -d)"`
    : "";
  const pipArgs = INFER_PIP_PACKAGES.map((p) => `'${p}'`).join(" ");
  const inferBackend = String(env.PROSODE_INFER_BACKEND || "auto").trim() || "auto";
  const enableNli = String(env.PROSODE_ENABLE_NLI_GUARD || "true").trim() || "true";
  const vllmGpuMemUtil = String(env.VLLM_GPU_MEM_UTIL || "0.84").trim() || "0.84";
  const snapshotName = String(sandbox.snapshot || env.DAYTONA_INFER_SNAPSHOT || "").trim();
  const isFastPrebakedV4Plus = /^(?:prosode-infer-v(?:[4-9]|[1-9]\d)|prosode-heavy-infer-v\d+)/i.test(snapshotName);
  const isHeavy = normalizeTier(env._PROSODE_INFER_TIER) === "heavy";
  const v1MpEnv = String(env.VLLM_ENABLE_V1_MULTIPROCESSING || "").trim();
  const v1MpExport = v1MpEnv ? ` VLLM_ENABLE_V1_MULTIPROCESSING='${v1MpEnv}'` : "";
  const extraVllmExports = [
    ["PROSODE_HEAVY_MODE", isHeavy ? "true" : ""],
    ["VLLM_MAX_NUM_BATCHED_TOKENS", String(env.VLLM_MAX_NUM_BATCHED_TOKENS || "").trim()],
    ["VLLM_MAX_LORAS", String(env.VLLM_MAX_LORAS || "").trim()],
    ["VLLM_MAX_LORA_RANK", String(env.VLLM_MAX_LORA_RANK || "").trim()],
    ["VLLM_QUANTIZATION", String(env.VLLM_QUANTIZATION || "").trim()],
    ["VLLM_ENFORCE_EAGER", String(env.VLLM_ENFORCE_EAGER || "").trim()],
    ["PROSODE_MAX_CACHED_ADAPTERS", String(env.PROSODE_MAX_CACHED_ADAPTERS || "").trim()],
    ["HF_HUB_DISABLE_XET", isHeavy ? "" : String(env.HF_HUB_DISABLE_XET || "").trim()],
  ]
    .filter(([, val]) => Boolean(val))
    .map(([k, val]) => ` ${k}='${val.replace(/'/g, "")}'`)
    .join("");
  // Fast <50ms spec check avoids double-importing torch/transformers before uvicorn when using a pre-baked snapshot
  const depCheckCmd =
    `(python3 -c "import importlib.util as u, jinja2; assert all(u.find_spec(m) for m in ('fastapi','uvicorn','transformers','peft','accelerate','boto3')) and tuple(int(x) for x in jinja2.__version__.split('.')[:3]) >= (3,1,6)" 2>/dev/null || ` +
    `pip install -q -U ${pipArgs} || pip install -q --break-system-packages -U ${pipArgs})`;
  // Ensure vLLM 0.21 (cu13 wheel) finds libcudart.so.13 on cu128 base snapshots (~1s one-time install)
  const cu13Dir = "/usr/local/lib/python3.12/dist-packages/nvidia/cu13/lib";
  const vllmCu13Cmd =
    `([ -f ${cu13Dir}/libcudart.so.13 ] || ! python3 -c "import importlib.util as u; assert u.find_spec('vllm')" 2>/dev/null || ` +
    `(pip install -q --no-cache-dir --break-system-packages nvidia-cuda-runtime || true)) && ` +
    `([ -d ${cu13Dir} ] && echo ${cu13Dir} > /etc/ld.so.conf.d/nvidia-cu13.conf && ldconfig || true)`;
  const vllmMpMethod = String(env.VLLM_WORKER_MULTIPROC_METHOD || "spawn").trim() || "spawn";
  const preUvicornSetup = isFastPrebakedV4Plus
    ? ""
    : `${depCheckCmd} >> /tmp/prosode_infer.log 2>&1 && ${vllmCu13Cmd} >> /tmp/prosode_infer.log 2>&1 && `;
  // Check actual running uvicorn process (never `echo $$` bash session PID, which outlives crashed uvicorn!)
  const isUvicornAliveCmd =
    `( (command -v pgrep >/dev/null 2>&1 && pgrep -f "^[^ ]*python.*daytona_infer_server:app" >/dev/null 2>&1) || ` +
    `( ! command -v pgrep >/dev/null 2>&1 && [ -f /tmp/prosode_infer.booting ] && kill -0 "$(cat /tmp/prosode_infer.booting 2>/dev/null)" 2>/dev/null ) )`;
  const startUvicornCmd =
    `{ nohup uvicorn daytona_infer_server:app --host 0.0.0.0 --port ${INFER_PORT} </dev/null >> /tmp/prosode_infer.log 2>&1 & echo $! > /tmp/prosode_infer.booting; }`;
  const launchGuardCmd = preUvicornSetup
    ? `${isUvicornAliveCmd} || ( [ -f /tmp/prosode_infer.setup.pid ] && kill -0 "$(cat /tmp/prosode_infer.setup.pid 2>/dev/null)" 2>/dev/null ) || { ( trap 'rm -f /tmp/prosode_infer.setup.pid' EXIT; ${preUvicornSetup}${isUvicornAliveCmd} || ${startUvicornCmd} ) </dev/null >> /tmp/prosode_infer.log 2>&1 & echo $! > /tmp/prosode_infer.setup.pid; }`
    : `${isUvicornAliveCmd} || ${startUvicornCmd}`;
  const parts = [
    "mkdir -p /workspace",
    "cd /workspace",
    "rm -rf /workspace/__pycache__",
    r2FallbackSync || null,
    fetchSnippet || null,
    `export DAYTONA_SANDBOX_ID='${sandboxId}' WARM_INFERENCE='${warm ? "true" : "false"}' DAYTONA_AUTO_STOP_INTERVAL='${autoStopInterval}' PORT='${INFER_PORT}' PROSODE_EAGER_LOAD='true' PROSODE_INFER_BACKEND='${inferBackend}' PROSODE_ENABLE_NLI_GUARD='${enableNli}' VLLM_GPU_MEM_UTIL='${vllmGpuMemUtil}' VLLM_USE_FLASHINFER_SAMPLER='0' VLLM_USE_DEEP_GEMM='0' VLLM_WORKER_MULTIPROC_METHOD='${vllmMpMethod.replace(/'/g, "")}'${v1MpExport}${extraVllmExports}${internalSecretExport} HF_XET_HIGH_PERFORMANCE='1' LD_LIBRARY_PATH="${cu13Dir}:\${LD_LIBRARY_PATH:-}"`,
    launchGuardCmd,
  ].filter(Boolean);

  await toolboxExecAsync(env, sandboxId, toolboxUrl, sessionId, parts.join(" && "), {
    timeoutMs: rem(),
    retries: toolboxRetries,
    retryDelayMs: toolboxRetryDelayMs,
  });
}

async function readCachedInferSandbox(env, tier = "standard") {
  const kv = getKvBinding(env);
  if (!kv) return null;
  try {
    const raw = await kv.get(getInferKvKey(tier));
    return raw ? JSON.parse(raw) : null;
  } catch {
    return null;
  }
}

async function writeCachedInferSandbox(env, record, tier = "standard") {
  const kv = getKvBinding(env);
  if (!kv) return;
  try {
    await kv.put(getInferKvKey(tier), JSON.stringify({ ...record, tier: normalizeTier(tier), updated_at: new Date().toISOString() }));
  } catch {
    // Non-fatal
  }
}

async function clearCachedInferSandbox(env, tier = "standard") {
  const kv = getKvBinding(env);
  if (!kv) return;
  try {
    const k = getInferKvKey(tier);
    if (typeof kv.delete === "function") {
      await kv.delete(k);
    } else {
      await kv.put(k, "");
    }
  } catch {
    // Non-fatal
  }
}

async function readPrimarySnapshotCooldown(env, tier = "standard") {
  const kv = getKvBinding(env);
  if (!kv) return null;
  try {
    const raw = await kv.get(getPrimaryCooldownKvKey(tier));
    if (!raw) return null;
    const parsed = JSON.parse(raw);
    const nowMs = Date.now();
    const activeCooldowns = {};
    if (parsed?.cooldowns && typeof parsed.cooldowns === "object") {
      for (const [snap, entry] of Object.entries(parsed.cooldowns)) {
        const uMs = entry?.until ? Date.parse(entry.until) : NaN;
        if (snap && Number.isFinite(uMs) && nowMs < uMs) {
          activeCooldowns[snap] = entry;
        }
      }
    }
    const untilMs = parsed?.until ? Date.parse(parsed.until) : NaN;
    const topValid = Boolean(parsed?.primary && Number.isFinite(untilMs) && nowMs < untilMs);
    if (topValid && !activeCooldowns[parsed.primary]) {
      activeCooldowns[parsed.primary] = {
        reason: parsed.reason || "post_alloc_failure",
        fallback: parsed.fallback || "",
        tripped_at: parsed.tripped_at || "",
        until: parsed.until,
      };
    }
    if (!topValid && Object.keys(activeCooldowns).length === 0) {
      return null;
    }
    return {
      ...parsed,
      cooldowns: activeCooldowns,
    };
  } catch {
    return null;
  }
}

async function tripPrimarySnapshotCooldown(env, tier = "standard", { primary, fallback, reason = "post_alloc_failure" } = {}) {
  const kv = getKvBinding(env);
  if (!kv || !primary || !fallback || primary === fallback) return;
  const cooldownSec = Math.max(60, Number(env.DAYTONA_PRIMARY_COOLDOWN_SEC || 600));
  const nowIso = new Date().toISOString();
  const untilIso = new Date(Date.now() + cooldownSec * 1000).toISOString();
  const existing = await readPrimarySnapshotCooldown(env, tier);
  const mergedCooldowns = {
    ...(existing?.cooldowns || {}),
    [primary]: {
      reason,
      fallback,
      tripped_at: nowIso,
      until: untilIso,
    },
  };
  const record = {
    primary,
    fallback,
    reason,
    tier: normalizeTier(tier),
    tripped_at: nowIso,
    until: untilIso,
    cooldowns: mergedCooldowns,
  };
  try {
    await kv.put(getPrimaryCooldownKvKey(tier), JSON.stringify(record), { expirationTtl: cooldownSec });
  } catch {
    try {
      await kv.put(getPrimaryCooldownKvKey(tier), JSON.stringify(record));
    } catch {
      // Non-fatal
    }
  }
}

const DEAD_SANDBOX_STATES = new Set([
  "",
  "unknown",
  "error",
  "build_failed",
  "destroyed",
  "destroying",
  "stopping",
  "archiving",
]);
const STALE_UNHEALTHY_BOOT_MS = 5 * 60 * 1000;
export const DEAD_STARTED_SANDBOX_MS = 45 * 1000;
export const DEFAULT_PRIMARY_BOOT_FAIL_MS = 35000;
export const HEAVY_AUTOBOOT_GRACE_MS = 6000;
const DEFAULT_STALE_TRANSITIONAL_BOOT_MS = 60 * 1000;

function isStaleTransitionalSandbox(cached, existing, env = {}) {
  const maxMs = Math.max(
    45 * 1000,
    Number(env.DAYTONA_STALE_CREATING_MS || DEFAULT_STALE_TRANSITIONAL_BOOT_MS)
  );
  const oldestMs = getOldestSandboxTimestampMs(cached, existing);
  if (!Number.isFinite(oldestMs)) return true;
  return Date.now() - oldestMs >= maxMs;
}

const WARMING_USER_MESSAGE =
  "Prosode's inference engine is starting up from cold start (typically 30-55s; up to 180s on cold fallback; ~2-5s once warm). Poll/retry every 15 seconds.";

/**
 * Ensure an active, healthy `prosode-prod` (`role: infer`) Daytona GPU sandbox is running
 * and return its port-8000 preview URL + preview token.
 * Cold by default (`WARM_INFERENCE=false` -> `autoStopInterval=10`), or warm (`0`) with 1 flag.
 */
export const PENDING_404_GRACE_MS = 15000;

export async function ensureInferenceSandbox(
  baseEnv,
  { tier = "standard", ensureBudgetMs = null, skipWarmPendingCheck = false } = {}
) {
  const fnStartedAt = Date.now();
  const normTier = normalizeTier(tier);
  const env = getInferPoolEnv(baseEnv, normTier);
  const warm = isWarmInferenceEnabled(env);
  const desiredAutoStop = warm ? 0 : Math.max(1, Number(env.DAYTONA_INFER_AUTO_STOP_MIN || 10));
  const snapshotLadder = getSnapshotLadder(env);
  const primarySnap = snapshotLadder[0] || "";
  const fallbackSnap = snapshotLadder[1] || "";
  const hasFallbackSnap = snapshotLadder.length > 1;
  const tripSnapCooldownIfNext = async (snapName, reason) => {
    const nextSnap = getNextFallbackSnapshot(snapshotLadder, snapName);
    if (nextSnap) {
      await tripPrimarySnapshotCooldown(env, normTier, {
        primary: snapName,
        fallback: nextSnap,
        reason,
      });
    }
  };
  const rawHealthWaitMs = Math.max(2000, Number(env.DAYTONA_HEALTH_WAIT_MS || 65000));
  const defaultEnsureBudgetMs = Math.max(rawHealthWaitMs, Number(env.DAYTONA_ENSURE_BUDGET_MS || 72000));
  const parsedBudgetOverride = ensureBudgetMs === null || ensureBudgetMs === undefined ? NaN : Number(ensureBudgetMs);
  const totalEnsureBudgetMs =
    Number.isFinite(parsedBudgetOverride) && parsedBudgetOverride > 0
      ? Math.min(defaultEnsureBudgetMs, Math.max(5000, parsedBudgetOverride))
      : defaultEnsureBudgetMs;
  const healthWaitMs = Math.min(rawHealthWaitMs, totalEnsureBudgetMs);
  const pollMs = Math.max(50, Number(env.DAYTONA_HEALTH_POLL_MS || 1000));
  const autoBootGraceMs = Math.max(50, Number(env.DAYTONA_AUTOBOOT_GRACE_MS ?? 2000));
  const pending404GraceMs = Math.max(1000, Number(env.DAYTONA_PENDING_404_GRACE_MS ?? PENDING_404_GRACE_MS));
  const primaryBootFailMs = Math.min(
    healthWaitMs,
    Math.max(500, Number(env.DAYTONA_PRIMARY_BOOT_FAIL_MS || DEFAULT_PRIMARY_BOOT_FAIL_MS))
  );
  const warmingPollWaitMs = Math.min(
    healthWaitMs,
    Math.max(0, Number(env.DAYTONA_WARMING_POLL_WAIT_MS ?? Math.min(25000, healthWaitMs)))
  );
  const ensureDeadline = fnStartedAt + totalEnsureBudgetMs;
  const remainingBudgetMs = () => Math.max(0, ensureDeadline - Date.now());
  let cached = await readCachedInferSandbox(env, normTier);

  // If `POST /v1/warm` just claimed a cold wake in KV (before `POST /sandbox` returned a sandbox_id),
  // wait briefly for the background wake to publish sandbox_id/pending_name instead of spawning a duplicate GPU!
  if (!skipWarmPendingCheck && cached?.warm_pending && !cached.sandbox_id && !cached.pending_name) {
    const claimTs = getOldestSandboxTimestampMs(cached, null);
    if (Number.isFinite(claimTs) && Date.now() - claimTs < pending404GraceMs) {
      const waitUntil = Date.now() + Math.min(8000, remainingBudgetMs());
      while (Date.now() < waitUntil && remainingBudgetMs() > 0) {
        const sleepMs = Math.min(500, Math.max(50, waitUntil - Date.now()));
        await sleep(sleepMs);
        const latest = await readCachedInferSandbox(env, normTier);
        cached = latest;
        if (!latest || latest.sandbox_id || latest.pending_name || !latest.warm_pending) {
          break;
        }
      }
      if (cached?.warm_pending && !cached.sandbox_id && !cached.pending_name) {
        const refreshedClaimTs = getOldestSandboxTimestampMs(cached, null);
        if (Number.isFinite(refreshedClaimTs) && Date.now() - refreshedClaimTs < pending404GraceMs) {
          return {
            ok: false,
            warming: true,
            warmingCause: "pending_alloc_in_flight",
            status: 503,
            snapshot: primarySnap,
            error: WARMING_USER_MESSAGE,
          };
        }
      }
    }
  }

  // Bounded poll helper when a cached started sandbox is healthy but vLLM is still loading weights:
  // prevents MCP clients (ChatGPT/Claude) from bouncing back in 0.5-1.2s 10-17 times during a single cold boot.
  const pollUnreadyStartedHealth = async (targetUrl, targetToken, existingSb) => {
    const waitCap = Math.min(warmingPollWaitMs, remainingBudgetMs());
    if (waitCap <= pollMs) {
      return { ready: false, fatal: false, stale: false };
    }
    const pollUntil = Date.now() + waitCap;
    while (Date.now() < pollUntil && remainingBudgetMs() > 0) {
      await sleep(Math.min(pollMs, Math.max(50, pollUntil - Date.now())));
      if (isStaleUnreadyBoot(cached, cachedSnapshot, env, existingSb)) {
        return { ready: false, fatal: false, stale: true };
      }
      const nextH = await checkInferServerHealth(env, targetUrl, targetToken, {
        timeoutMs: Math.max(1, remainingBudgetMs()),
      });
      if (nextH.fatal) {
        return { ready: false, fatal: true, stale: false };
      }
      if (nextH.healthy && nextH.ready) {
        return { ready: true, fatal: false, stale: false };
      }
      if (!nextH.healthy) {
        return { ready: false, fatal: false, stale: false };
      }
    }
    return {
      ready: false,
      fatal: false,
      stale: isStaleUnreadyBoot(cached, cachedSnapshot, env, existingSb),
    };
  };

  let sandbox = null;
  let cachedPreview = null;
  let cachedSnapshot = String(cached?.snapshot || "").trim();
  let reusedExisting = false;
  let needsLaunch = false;

  const cachedLookupId = String(cached?.sandbox_id || cached?.pending_name || "").trim();
  if (cachedLookupId) {
    try {
      const existing = await getSandbox(env, cachedLookupId, { timeoutMs: Math.max(1, remainingBudgetMs()) });
      const state = String(existing?.state || "").toLowerCase();
      cachedSnapshot = String(existing?.snapshot || cached?.snapshot || "").trim();
      if (!cached.sandbox_id && cached.pending_name && existing?.id) {
        await writeCachedInferSandbox(
          env,
          {
            sandbox_id: existing.id,
            snapshot: cachedSnapshot,
            preview_url: "",
            preview_token: "",
            warm_inference: warm,
            boot_started_at: cached.boot_started_at || existing.createdAt || existing.created_at || new Date().toISOString(),
          },
          normTier
        );
      }
      // Safety check: only manage sandboxes explicitly tagged with this environment's project label
      const expectedProject = getProsodeProjectLabel(env);
      const isProsode =
        !existing?.labels?.project || existing.labels.project === expectedProject;

      if (!isProsode || DEAD_SANDBOX_STATES.has(state)) {
        // Dead, errored, destroyed, or foreign sandbox: clear KV cleanly and provision a fresh one
        await clearCachedInferSandbox(env, normTier);
        if (state === "error" || state === "build_failed") {
          await tripSnapCooldownIfNext(cachedSnapshot, `cached_state_${state}`);
        }
        sandbox = null;
      } else if (state === "started") {
        // Fast path: check cached preview URL health first
        let evictedFatal = false;
        if (cached.preview_url) {
          const h = await checkInferServerHealth(env, cached.preview_url, cached.preview_token, { timeoutMs: Math.max(1, remainingBudgetMs()) });
          if (h.fatal) {
            await clearCachedInferSandbox(env, normTier);
            deleteSandboxById(env, existing.id, { timeoutMs: Math.min(5000, Math.max(1, remainingBudgetMs())) }).catch(() => {});
            await tripSnapCooldownIfNext(cachedSnapshot, "cached_health_fatal");
            sandbox = null;
            evictedFatal = true;
          } else if (h.healthy) {
            if (!h.ready) {
              const polled = isStaleUnreadyBoot(cached, cachedSnapshot, env, existing)
                ? { ready: false, fatal: false, stale: true }
                : await pollUnreadyStartedHealth(cached.preview_url, cached.preview_token, existing);
              if (polled.fatal || polled.stale) {
                await deleteSandboxById(env, existing.id, { timeoutMs: Math.min(5000, Math.max(1, remainingBudgetMs())) }).catch(() => {});
                await clearCachedInferSandbox(env, normTier);
                await tripSnapCooldownIfNext(cachedSnapshot, polled.fatal ? "cached_health_fatal" : "primary_ready_timeout");
                sandbox = null;
                evictedFatal = true;
              } else if (!polled.ready) {
                return {
                  ok: false,
                  warming: true,
                  warmingCause: "boot_in_progress",
                  status: 503,
                  sandboxId: existing.id,
                  snapshot: cachedSnapshot,
                  error: WARMING_USER_MESSAGE,
                };
              } else {
                if (cached.warm_inference !== warm) {
                  await setAutoStopInterval(env, existing.id, desiredAutoStop, { timeoutMs: Math.min(5000, Math.max(1, remainingBudgetMs())) }).catch(() => {});
                  await writeCachedInferSandbox(
                    env,
                    { ...cached, snapshot: cachedSnapshot, warm_inference: warm, boot_autostop_raised: false },
                    normTier
                  );
                }
                return {
                  ok: true,
                  sandboxId: existing.id,
                  previewUrl: cached.preview_url,
                  previewToken: cached.preview_token || "",
                  coldStart: true,
                  snapshot: cachedSnapshot,
                  restoreAutoStop: Boolean(cached.boot_autostop_raised),
                  desiredAutoStop,
                };
              }
            } else {
              if (cached.warm_inference !== warm) {
                await setAutoStopInterval(env, existing.id, desiredAutoStop, { timeoutMs: Math.min(5000, Math.max(1, remainingBudgetMs())) }).catch(() => {});
                await writeCachedInferSandbox(
                  env,
                  { ...cached, snapshot: cachedSnapshot, warm_inference: warm, boot_autostop_raised: false },
                  normTier
                );
              }
              return {
                ok: true,
                sandboxId: existing.id,
                previewUrl: cached.preview_url,
                previewToken: cached.preview_token || "",
                coldStart: false,
                snapshot: cachedSnapshot,
                restoreAutoStop: Boolean(cached.boot_autostop_raised),
                desiredAutoStop,
              };
            }
          }
        }

        // Cached preview URL failed (e.g. 404/502 or rotated preview token): refresh preview URL and re-check /health once
        if (!evictedFatal) {
          const refreshed = await getPortPreviewUrl(env, existing.id, INFER_PORT, { timeoutMs: Math.max(1, remainingBudgetMs()) });
          if (refreshed?.url) {
            const h2 = await checkInferServerHealth(env, refreshed.url, refreshed.token, { timeoutMs: Math.max(1, remainingBudgetMs()) });
            if (h2.fatal) {
              await clearCachedInferSandbox(env, normTier);
              deleteSandboxById(env, existing.id, { timeoutMs: Math.min(5000, Math.max(1, remainingBudgetMs())) }).catch(() => {});
              await tripSnapCooldownIfNext(cachedSnapshot, "cached_refreshed_health_fatal");
              sandbox = null;
            } else if (h2.healthy) {
              if (!h2.ready && isStaleUnreadyBoot(cached, cachedSnapshot, env, existing)) {
                const delBudget = Math.min(5000, remainingBudgetMs());
                if (delBudget > 500) {
                  await deleteSandboxById(env, existing.id, { timeoutMs: delBudget }).catch(() => {});
                } else {
                  deleteSandboxById(env, existing.id, { timeoutMs: 3000 }).catch(() => {});
                }
                await clearCachedInferSandbox(env, normTier);
                await tripSnapCooldownIfNext(cachedSnapshot, "primary_ready_timeout");
                sandbox = null;
                evictedFatal = true;
              } else {
                await writeCachedInferSandbox(
                  env,
                  {
                    sandbox_id: existing.id,
                    snapshot: cachedSnapshot,
                    preview_url: refreshed.url,
                    preview_token: refreshed.token,
                    warm_inference: warm,
                    boot_autostop_raised: Boolean(cached.boot_autostop_raised),
                    boot_started_at: cached.boot_started_at || new Date().toISOString(),
                  },
                  normTier
                );
                if (!h2.ready) {
                  const polled2 = await pollUnreadyStartedHealth(refreshed.url, refreshed.token, existing);
                  if (polled2.fatal || polled2.stale) {
                    const delBudget = Math.min(5000, remainingBudgetMs());
                    if (delBudget > 500) {
                      await deleteSandboxById(env, existing.id, { timeoutMs: delBudget }).catch(() => {});
                    } else {
                      deleteSandboxById(env, existing.id, { timeoutMs: 3000 }).catch(() => {});
                    }
                    await clearCachedInferSandbox(env, normTier);
                    await tripSnapCooldownIfNext(cachedSnapshot, polled2.fatal ? "cached_refreshed_health_fatal" : "primary_ready_timeout");
                    sandbox = null;
                    evictedFatal = true;
                  } else if (!polled2.ready) {
                    return {
                      ok: false,
                      warming: true,
                      warmingCause: "boot_in_progress",
                      status: 503,
                      sandboxId: existing.id,
                      snapshot: cachedSnapshot,
                      error: WARMING_USER_MESSAGE,
                    };
                  } else {
                    return {
                      ok: true,
                      sandboxId: existing.id,
                      previewUrl: refreshed.url,
                      previewToken: refreshed.token || "",
                      coldStart: true,
                      snapshot: cachedSnapshot,
                      restoreAutoStop: Boolean(cached.boot_autostop_raised),
                      desiredAutoStop,
                    };
                  }
                }
                if (!evictedFatal) {
                  return {
                    ok: true,
                    sandboxId: existing.id,
                    previewUrl: refreshed.url,
                    previewToken: refreshed.token || "",
                    coldStart: false,
                    snapshot: cachedSnapshot,
                    restoreAutoStop: Boolean(cached.boot_autostop_raised),
                    desiredAutoStop,
                  };
                }
              }
            }
          }

          // If a cached started sandbox fails BOTH cached and refreshed /health checks (404/502)
          // for >45s (or lacks timestamps), evict it cleanly and provision fresh instead of looping 5m.
          if (!evictedFatal) {
            const bootTs = getOldestSandboxTimestampMs(cached, existing);
            const deadStartedMs = Math.max(5000, Number(env.DAYTONA_DEAD_STARTED_MS || DEAD_STARTED_SANDBOX_MS));
            if (!Number.isFinite(bootTs) || Date.now() - bootTs > deadStartedMs) {
              await clearCachedInferSandbox(env, normTier);
              deleteSandboxById(env, existing.id, { timeoutMs: Math.min(5000, Math.max(1, remainingBudgetMs())) }).catch(() => {});
              await tripSnapCooldownIfNext(cachedSnapshot, "stale_unhealthy_boot");
              sandbox = null;
            } else {
              sandbox = existing;
              cachedPreview = refreshed;
              reusedExisting = true;
              needsLaunch = true;
            }
          }
        }
      } else if (state === "stopped" || state === "paused" || state === "archived") {
        // Ephemeral GPU sandboxes on Daytona take ~40s to resume via /start (or auto-delete on stop),
        // whereas provisioning a fresh sandbox from prosode-infer-v4 reaches `started` in ~3.5s!
        // Clear KV and reap the stopped sandbox cleanly so we boot fresh in ~3.5s instead of ~40s.
        await clearCachedInferSandbox(env, normTier);
        deleteSandboxById(env, existing.id, { timeoutMs: Math.min(5000, Math.max(1, remainingBudgetMs())) }).catch(() => {});
        sandbox = null;
      } else if (
        state === "creating" ||
        state === "starting" ||
        state === "restoring" ||
        state === "resuming" ||
        state === "pulling_snapshot" ||
        state === "pending_build" ||
        state === "building_snapshot"
      ) {
        if (isStaleTransitionalSandbox(cached, existing, env)) {
          await clearCachedInferSandbox(env, normTier);
          deleteSandboxById(env, existing.id, { timeoutMs: Math.min(5000, Math.max(1, remainingBudgetMs())) }).catch(() => {});
          await tripSnapCooldownIfNext(cachedSnapshot, `stale_${state}`);
          sandbox = null;
        } else {
          const waitBudget = Math.min(20000, remainingBudgetMs());
          const waited = waitBudget > 0
            ? await waitForSandboxStarted(env, existing.id, { maxWaitMs: waitBudget, pollMs: 800, deadlineMs: ensureDeadline })
            : { started: false, sandbox: existing };
          if (!waited.started) {
            if (isStaleTransitionalSandbox(cached, waited.sandbox || existing, env)) {
              await clearCachedInferSandbox(env, normTier);
              deleteSandboxById(env, existing.id, { timeoutMs: Math.min(5000, Math.max(1, remainingBudgetMs())) }).catch(() => {});
              await tripSnapCooldownIfNext(cachedSnapshot, `stale_${state}_post_wait`);
              sandbox = null;
            } else {
              return {
                ok: false,
                warming: true,
                warmingCause: "cached_wait_starting",
                status: 503,
                sandboxId: existing.id,
                snapshot: cachedSnapshot,
                error: WARMING_USER_MESSAGE,
              };
            }
          } else {
            sandbox = waited.sandbox;
            reusedExisting = true;
            needsLaunch = true;
          }
        }
      } else {
        // Unknown unrecognized state: clear KV and provision fresh
        await clearCachedInferSandbox(env, normTier);
        sandbox = null;
      }
    } catch (err) {
      if (err?.timedOut) {
        return {
          ok: false,
          warming: true,
          warmingCause: "cached_lookup_timeout",
          status: 503,
          ...(cached.sandbox_id ? { sandboxId: cached.sandbox_id } : {}),
          ...(cached.pending_name ? { pendingName: cached.pending_name } : {}),
          snapshot: cachedSnapshot,
          error: WARMING_USER_MESSAGE,
        };
      }
      if (!cached.sandbox_id && cached.pending_name && !isStaleTransitionalSandbox(cached, null, env)) {
        const pendingBootTs = getOldestSandboxTimestampMs(cached, null);
        const pendingAgeMs = Number.isFinite(pendingBootTs) ? Date.now() - pendingBootTs : Infinity;
        if (Number(err?.status) !== 404 || pendingAgeMs < pending404GraceMs) {
          return {
            ok: false,
            warming: true,
            warmingCause: "pending_alloc_in_flight",
            status: 503,
            pendingName: cached.pending_name,
            snapshot: cachedSnapshot,
            error: WARMING_USER_MESSAGE,
          };
        }
      }
      // Cached sandbox deleted, errored on wake, or pending allocation never landed (404): clear KV and provision fresh
      await clearCachedInferSandbox(env, normTier);
      sandbox = null;
      cachedPreview = null;
      reusedExisting = false;
      needsLaunch = false;
    }
  }

  // If reusing an existing cached sandbox that needs launch, verify preview + launch succeed;
  // if the cached sandbox's toolbox/port is dead (404/502/500), clear KV (and trip cooldown if primary)
  // and fall through to provision fresh.
  if (sandbox && reusedExisting && needsLaunch) {
    const reuseSnap = String(sandbox.snapshot || cachedSnapshot || "").trim();
    const reuseNextSnap = getNextFallbackSnapshot(snapshotLadder, reuseSnap);
    const canFailoverReuse = Boolean(reuseNextSnap);
    const reuseBootGuarded = Boolean(cached?.boot_autostop_raised);
    try {
      const preview = cachedPreview?.url ? cachedPreview : await getPortPreviewUrl(env, sandbox.id, INFER_PORT, { timeoutMs: Math.max(1, remainingBudgetMs()) });
      await writeCachedInferSandbox(
        env,
        {
          sandbox_id: sandbox.id,
          snapshot: reuseSnap,
          preview_url: preview.url,
          preview_token: preview.token,
          warm_inference: warm,
          boot_autostop_raised: reuseBootGuarded,
          boot_started_at: cached?.boot_started_at || new Date().toISOString(),
        },
        normTier
      );
      await launchInferServerInSandbox(env, sandbox, { deadlineMs: ensureDeadline });
      const pollStartedAt = Date.now();
      const healthDeadline = Math.min(pollStartedAt + healthWaitMs, ensureDeadline);
      let everHealthy = false;
      let failedOver = false;
      while (Date.now() < healthDeadline) {
        const healthRem = healthDeadline - Date.now();
        if (healthRem <= 0) break;
        const h = await checkInferServerHealth(env, preview.url, preview.token, { timeoutMs: healthRem });
        if (h.healthy && h.ready) {
          return {
            ok: true,
            sandboxId: sandbox.id,
            previewUrl: preview.url,
            previewToken: preview.token,
            coldStart: true,
            snapshot: reuseSnap,
            restoreAutoStop: reuseBootGuarded,
            desiredAutoStop,
          };
        }
        if (h.healthy) everHealthy = true;
        if (h.fatal || (canFailoverReuse && !everHealthy && Date.now() - pollStartedAt >= primaryBootFailMs)) {
          deleteSandboxById(env, sandbox.id, { timeoutMs: Math.min(5000, Math.max(1, remainingBudgetMs())) }).catch(() => {});
          await clearCachedInferSandbox(env, normTier);
          if (canFailoverReuse) {
            await tripSnapCooldownIfNext(reuseSnap, h.fatal ? "reuse_health_fatal" : "reuse_never_healthy");
          }
          sandbox = null;
          cachedPreview = null;
          reusedExisting = false;
          needsLaunch = false;
          failedOver = true;
          break;
        }
        const sleepMs = Math.min(pollMs, Math.max(0, healthDeadline - Date.now()));
        if (sleepMs <= 0) break;
        await sleep(sleepMs);
      }
      if (!failedOver) {
        return {
          ok: false,
          warming: true,
          warmingCause: "reuse_health_timeout",
          status: 503,
          sandboxId: sandbox.id,
          snapshot: reuseSnap,
          error: WARMING_USER_MESSAGE,
        };
      }
    } catch (err) {
      if (err?.timedOut) {
        return {
          ok: false,
          warming: true,
          warmingCause: "reuse_launch_timeout",
          status: 503,
          sandboxId: sandbox.id,
          snapshot: reuseSnap,
          error: WARMING_USER_MESSAGE,
        };
      }
      deleteSandboxById(env, sandbox.id, { timeoutMs: Math.min(5000, Math.max(1, remainingBudgetMs())) }).catch(() => {});
      await clearCachedInferSandbox(env, normTier);
      if (canFailoverReuse) {
        await tripSnapCooldownIfNext(reuseSnap, "reuse_launch_failed");
      }
      sandbox = null;
      cachedPreview = null;
      reusedExisting = false;
      needsLaunch = false;
    }
  }

  // Provision a fresh cold-on-demand inference sandbox across the ordered zero-download snapshot ladder:
  // If any non-final snapshot fails allocation or post-allocation startup/health, reap it, trip a
  // per-snapshot cooldown, and fail over immediately to the next zero-download GPU pool.
  if (!sandbox) {
    const wantSpot = parseSpotFlag(env.DAYTONA_INFER_SPOT, true);
    const spotFirstLadder = wantSpot && parseSpotFlag(env.DAYTONA_INFER_SPOT_FIRST_LADDER, false);
    const gpuOrder = parseGpuList(env.DAYTONA_INFER_GPUS, DEFAULT_INFER_GPUS);
    const cooldown = hasFallbackSnap ? await readPrimarySnapshotCooldown(env, normTier) : null;
    let lastErr = null;

    // 1. Ordered snapshot passes (skipping individually cooled-down GPU fleets; always keeping the final snapshot)
    const eligiblePasses = snapshotLadder.filter((s) => !isSnapshotCoolingDown(cooldown, s));
    const snapshotPasses =
      eligiblePasses.length > 0
        ? eligiblePasses
        : snapshotLadder.length > 0
          ? [snapshotLadder[snapshotLadder.length - 1]]
          : [];

    // Build allocation attempts:
    // - When `spotFirstLadder` is enabled and >1 snapshot exists, try Spot across every zero-download GPU pool
    //   first (instant <0.5s jump to live Spot H100/L40S/RTX-5090), then On-Demand only if all Spot pools fail.
    // - Otherwise preserve per-snapshot Spot -> On-Demand order (still skipping On-Demand on "No available runners").
    const allocPassPlan =
      spotFirstLadder && snapshotPasses.length > 1
        ? [
            ...snapshotPasses.map((s) => ({ passSnap: s, spotModes: [true], isSpotOnlyPass: true })),
            ...snapshotPasses.map((s) => ({ passSnap: s, spotModes: [false], isSpotOnlyPass: false })),
          ]
        : snapshotPasses.map((s) => ({ passSnap: s, spotModes: wantSpot ? [true, false] : [false], isSpotOnlyPass: false }));
    const skippedDeadSnaps = new Set();

    for (let passIdx = 0; passIdx < allocPassPlan.length; passIdx++) {
      const { passSnap, spotModes, isSpotOnlyPass } = allocPassPlan[passIdx];
      if (skippedDeadSnaps.has(passSnap)) {
        continue;
      }
      const nextFallbackSnap = getNextFallbackSnapshot(snapshotLadder, passSnap);
      const hasRemainingPass = allocPassPlan
        .slice(passIdx + 1)
        .some((p) => !skippedDeadSnaps.has(p.passSnap) && p.passSnap !== passSnap);
      const canFailoverToFallback = Boolean(nextFallbackSnap && hasRemainingPass);

      // 1a. Allocate sandbox for this pass (strictly bounded by ensureDeadline)
      let allocated = null;
      let sawNoRunners = false;
      for (const useSpot of spotModes) {
        const budgetLeft = remainingBudgetMs();
        if (budgetLeft <= 1000) {
          return {
            ok: false,
            warming: true,
            warmingCause: "alloc_budget_exhausted",
            status: 503,
            snapshot: passSnap,
            error: WARMING_USER_MESSAGE,
          };
        }
        const attemptEnv = {
          ...env,
          DAYTONA_INFER_SNAPSHOT: passSnap,
          DAYTONA_INFER_SPOT: useSpot ? "true" : "false",
        };
        const payload = buildInferenceSandboxPayload(attemptEnv, gpuOrder[0]);
        await writeCachedInferSandbox(
          env,
          {
            pending_name: payload.name,
            sandbox_id: "",
            snapshot: passSnap,
            preview_url: "",
            preview_token: "",
            warm_inference: warm,
            boot_started_at: new Date().toISOString(),
          },
          normTier
        );
        const createBudgetLeft = remainingBudgetMs();
        if (createBudgetLeft <= 1000) {
          return {
            ok: false,
            warming: true,
            warmingCause: "alloc_budget_exhausted",
            status: 503,
            pendingName: payload.name,
            snapshot: passSnap,
            error: WARMING_USER_MESSAGE,
          };
        }
        try {
          const created = await createSandbox(attemptEnv, payload, { timeoutMs: createBudgetLeft });
          if (created?.id) {
            console.log(
              `[daytona:alloc] tier=${normTier} snapshot=${passSnap} spot=${useSpot} outcome=ok sandbox=${created.id}`
            );
            allocated = created;
            break;
          }
          await clearCachedInferSandbox(env, normTier);
        } catch (err) {
          lastErr = err;
          const noRunners = isNoAvailableRunnersError(err);
          console.warn(
            `[daytona:alloc] tier=${normTier} snapshot=${passSnap} spot=${useSpot} outcome=${err?.timedOut ? "timeout" : noRunners ? "no_runners" : "error"} detail=${String(err?.message || err).slice(0, 140)}`
          );
          if (err?.timedOut) {
            // Keep pending_name in KV so the client's retry reconciles/reuses this allocation via GET /sandbox/{name}
            return {
              ok: false,
              warming: true,
              warmingCause: "alloc_create_timeout",
              status: 503,
              pendingName: payload.name,
              snapshot: passSnap,
              error: WARMING_USER_MESSAGE,
            };
          }
          await clearCachedInferSandbox(env, normTier);
          if (noRunners) {
            sawNoRunners = true;
            skippedDeadSnaps.add(passSnap);
            break;
          }
        }
      }
      if (!allocated?.id) {
        if (canFailoverToFallback && (sawNoRunners || !isSpotOnlyPass || spotFirstLadder)) {
          await tripPrimarySnapshotCooldown(env, normTier, {
            primary: passSnap,
            fallback: nextFallbackSnap,
            reason: sawNoRunners ? "alloc_no_runners" : "alloc_unavailable",
          });
        }
        continue;
      }

      const failPrimaryAndAdvance = async (reason) => {
        skippedDeadSnaps.add(passSnap);
        const delBudget = Math.min(5000, remainingBudgetMs());
        if (delBudget > 500) {
          await deleteSandboxById(env, allocated.id, { timeoutMs: delBudget }).catch(() => {});
        } else {
          deleteSandboxById(env, allocated.id, { timeoutMs: 3000 }).catch(() => {});
        }
        await clearCachedInferSandbox(env, normTier);
        if (nextFallbackSnap) {
          await tripPrimarySnapshotCooldown(env, normTier, {
            primary: passSnap,
            fallback: nextFallbackSnap,
            reason,
          });
        }
      };

      const bootStartedAt = String(allocated.createdAt || allocated.created_at || new Date().toISOString());
      const allocState = String(allocated.state || "").toLowerCase();
      if (allocState !== "started" && isStaleTransitionalSandbox({ boot_started_at: bootStartedAt }, allocated, env)) {
        if (canFailoverToFallback) {
          await failPrimaryAndAdvance(`alloc_stale_${allocState || "transitional"}`);
          continue;
        }
        const delBudget = Math.min(5000, remainingBudgetMs());
        if (delBudget > 500) {
          await deleteSandboxById(env, allocated.id, { timeoutMs: delBudget }).catch(() => {});
        } else {
          deleteSandboxById(env, allocated.id, { timeoutMs: 3000 }).catch(() => {});
        }
        await clearCachedInferSandbox(env, normTier);
        return {
          ok: false,
          status: 502,
          error: "Inference engine timed out waiting for GPU capacity. Please retry.",
        };
      }
      await writeCachedInferSandbox(
        env,
        {
          sandbox_id: allocated.id,
          snapshot: passSnap,
          preview_url: "",
          preview_token: "",
          warm_inference: warm,
          boot_started_at: bootStartedAt,
        },
        normTier
      );

      // 1b. Wait for container `started`
      if (allocState !== "started") {
        const waitBudget = Math.min(22000, remainingBudgetMs());
        if (waitBudget <= 0) {
          return {
            ok: false,
            warming: true,
            warmingCause: "alloc_wait_budget",
            status: 503,
            sandboxId: allocated.id,
            snapshot: passSnap,
            error: WARMING_USER_MESSAGE,
          };
        }
        let waited;
        try {
          waited = await waitForSandboxStarted(env, allocated.id, { maxWaitMs: waitBudget, pollMs: 800, deadlineMs: ensureDeadline });
        } catch {
          if (canFailoverToFallback) {
            await failPrimaryAndAdvance("sandbox_start_failed");
            continue;
          }
          deleteSandboxById(env, allocated.id, { timeoutMs: Math.min(5000, Math.max(1, remainingBudgetMs())) }).catch(() => {});
          await clearCachedInferSandbox(env, normTier);
          return {
            ok: false,
            status: 502,
            error: "Inference engine failed while starting. Please retry.",
          };
        }
        if (!waited.started) {
          if (isStaleTransitionalSandbox({ boot_started_at: bootStartedAt }, waited.sandbox || allocated, env)) {
            if (canFailoverToFallback) {
              await failPrimaryAndAdvance(`wait_stale_${String(waited.sandbox?.state || allocState || "transitional").toLowerCase()}`);
              continue;
            }
            const delBudget = Math.min(5000, remainingBudgetMs());
            if (delBudget > 500) {
              await deleteSandboxById(env, allocated.id, { timeoutMs: delBudget }).catch(() => {});
            } else {
              deleteSandboxById(env, allocated.id, { timeoutMs: 3000 }).catch(() => {});
            }
            await clearCachedInferSandbox(env, normTier);
            return {
              ok: false,
              status: 502,
              error: "Inference engine timed out waiting for GPU capacity. Please retry.",
            };
          }
          return {
            ok: false,
            warming: true,
            warmingCause: "alloc_starting",
            status: 503,
            sandboxId: allocated.id,
            snapshot: passSnap,
            error: WARMING_USER_MESSAGE,
          };
        }
        allocated = waited.sandbox;
      }

      // 1c. Resolve port-8000 preview URL
      const bootAutoStopRaised = needsBootAutoStopGuard(passSnap, warm, desiredAutoStop);
      if (bootAutoStopRaised && remainingBudgetMs() > 500) {
        await setAutoStopInterval(env, allocated.id, Math.max(desiredAutoStop, 4), { timeoutMs: Math.min(5000, remainingBudgetMs()) }).catch(() => {});
      }
      if (remainingBudgetMs() <= 500) {
        return {
          ok: false,
          warming: true,
          warmingCause: "alloc_preview_budget",
          status: 503,
          sandboxId: allocated.id,
          snapshot: passSnap,
          error: WARMING_USER_MESSAGE,
        };
      }
      let preview;
      try {
        preview = await getPortPreviewUrl(env, allocated.id, INFER_PORT, { timeoutMs: remainingBudgetMs() });
        await writeCachedInferSandbox(
          env,
          {
            sandbox_id: allocated.id,
            snapshot: passSnap,
            preview_url: preview.url,
            preview_token: preview.token,
            warm_inference: warm,
            boot_autostop_raised: bootAutoStopRaised,
            boot_started_at: bootStartedAt,
          },
          normTier
        );
      } catch (err) {
        if (err?.timedOut) {
          return {
            ok: false,
            warming: true,
            warmingCause: "alloc_preview_timeout",
            status: 503,
            sandboxId: allocated.id,
            snapshot: passSnap,
            error: WARMING_USER_MESSAGE,
          };
        }
        if (canFailoverToFallback) {
          await failPrimaryAndAdvance("preview_url_failed");
          continue;
        }
        deleteSandboxById(env, allocated.id, { timeoutMs: Math.min(5000, Math.max(1, remainingBudgetMs())) }).catch(() => {});
        await clearCachedInferSandbox(env, normTier);
        return {
          ok: false,
          status: 502,
          error: "Could not obtain inference endpoint URL. Please retry.",
        };
      }

      // 1d. Check ENTRYPOINT autoboot (ONLY for snapshots that self-sync R2) or launch via toolbox with fresh R2 sync
      const effectiveSnap = String(allocated.snapshot || passSnap || "").trim();
      const autoBootSnapshot =
        String(env.DAYTONA_INFER_AUTOBOOT || "false").trim().toLowerCase() === "true" ||
        snapshotHasEntrypointR2Sync(effectiveSnap);
      let alreadyBooting = false;
      let preFatal = false;
      if (autoBootSnapshot && remainingBudgetMs() > 0) {
        let preH = await checkInferServerHealth(env, preview.url, preview.token, { timeoutMs: remainingBudgetMs() });
        if (!preH.healthy && !preH.fatal && /^(?:prosode-infer-v(?:[7-9]|[1-9]\d)|prosode-heavy-infer-v\d+)/i.test(effectiveSnap)) {
          // v7+ and heavy-v1+ ENTRYPOINT auto-launches uvicorn at t~0.2s (heavy also syncs R2 first);
          // poll every 500ms during grace so fast 1.5s boots don't wait the full heavy 6s grace window.
          const isHeavyOrR2Entrypoint =
            normTier === "heavy" || snapshotHasEntrypointR2Sync(effectiveSnap);
          const effectiveGraceMs = isHeavyOrR2Entrypoint
            ? Math.max(autoBootGraceMs, HEAVY_AUTOBOOT_GRACE_MS)
            : autoBootGraceMs;
          const graceMs = Math.min(effectiveGraceMs, remainingBudgetMs());
          const graceDeadline = Date.now() + graceMs;
          const gracePollMs = Math.min(500, Math.max(50, pollMs));
          while (!preH.healthy && !preH.fatal && Date.now() < graceDeadline && remainingBudgetMs() > 0) {
            const stepMs = Math.min(gracePollMs, Math.max(1, graceDeadline - Date.now()), remainingBudgetMs());
            if (stepMs > 0) {
              await sleep(stepMs);
            }
            if (remainingBudgetMs() <= 0) break;
            preH = await checkInferServerHealth(env, preview.url, preview.token, { timeoutMs: remainingBudgetMs() });
          }
        }
        if (preH.fatal) {
          preFatal = true;
        } else if (preH.healthy) {
          if (preH.ready) {
            return {
              ok: true,
              sandboxId: allocated.id,
              previewUrl: preview.url,
              previewToken: preview.token,
              coldStart: true,
              snapshot: passSnap,
              restoreAutoStop: Boolean(bootAutoStopRaised),
              desiredAutoStop,
            };
          }
          alreadyBooting = true;
        }
      }
      if (preFatal) {
        if (canFailoverToFallback) {
          await failPrimaryAndAdvance("autoboot_health_fatal");
          continue;
        }
        deleteSandboxById(env, allocated.id, { timeoutMs: Math.min(5000, Math.max(1, remainingBudgetMs())) }).catch(() => {});
        await clearCachedInferSandbox(env, normTier);
        return {
          ok: false,
          status: 502,
          error: "Inference server failed during startup. Please retry.",
        };
      }
      if (!alreadyBooting) {
        if (remainingBudgetMs() <= 0) {
          return {
            ok: false,
            warming: true,
            warmingCause: "alloc_launch_budget",
            status: 503,
            sandboxId: allocated.id,
            snapshot: passSnap,
            error: WARMING_USER_MESSAGE,
          };
        }
        try {
          await launchInferServerInSandbox(env, { ...allocated, snapshot: effectiveSnap }, { deadlineMs: ensureDeadline });
        } catch (err) {
          if (err?.timedOut) {
            return {
              ok: false,
              warming: true,
              warmingCause: "alloc_launch_timeout",
              status: 503,
              sandboxId: allocated.id,
              snapshot: passSnap,
              error: WARMING_USER_MESSAGE,
            };
          }
          if (canFailoverToFallback) {
            await failPrimaryAndAdvance("server_launch_failed");
            continue;
          }
          deleteSandboxById(env, allocated.id, { timeoutMs: Math.min(5000, Math.max(1, remainingBudgetMs())) }).catch(() => {});
          await clearCachedInferSandbox(env, normTier);
          return {
            ok: false,
            status: 502,
            error: "Could not launch inference server. Please retry.",
          };
        }
      }

      // 1e. Wait for /health ready=true with bounded post-allocation crash detection
      const pollStartedAt = Date.now();
      const healthDeadline = Math.min(pollStartedAt + healthWaitMs, ensureDeadline);
      let unhealthySince = alreadyBooting ? null : pollStartedAt;
      let failedOver = false;
      while (Date.now() < healthDeadline) {
        const healthRem = healthDeadline - Date.now();
        if (healthRem <= 0) break;
        const h = await checkInferServerHealth(env, preview.url, preview.token, { timeoutMs: healthRem });
        if (h.healthy && h.ready) {
          return {
            ok: true,
            sandboxId: allocated.id,
            previewUrl: preview.url,
            previewToken: preview.token,
            coldStart: true,
            snapshot: passSnap,
            restoreAutoStop: Boolean(bootAutoStopRaised),
            desiredAutoStop,
          };
        }
        if (h.healthy) {
          unhealthySince = null;
        } else if (unhealthySince === null) {
          unhealthySince = Date.now();
        }
        if (h.fatal) {
          if (canFailoverToFallback) {
            await failPrimaryAndAdvance("server_startup_error");
            failedOver = true;
            break;
          }
          deleteSandboxById(env, allocated.id, { timeoutMs: Math.min(5000, Math.max(1, remainingBudgetMs())) }).catch(() => {});
          await clearCachedInferSandbox(env, normTier);
          return {
            ok: false,
            status: 502,
            error: "Inference server failed during startup. Please retry.",
          };
        }
        if (canFailoverToFallback && unhealthySince !== null && Date.now() - unhealthySince >= primaryBootFailMs) {
          await failPrimaryAndAdvance("server_unhealthy_during_boot");
          failedOver = true;
          break;
        }
        const sleepMs = Math.min(pollMs, Math.max(0, healthDeadline - Date.now()));
        if (sleepMs <= 0) break;
        await sleep(sleepMs);
      }
      if (failedOver) {
        continue;
      }
      return {
        ok: false,
        warming: true,
        warmingCause: "fresh_boot_health_timeout",
        status: 503,
        sandboxId: allocated.id,
        snapshot: passSnap,
        error: WARMING_USER_MESSAGE,
      };
    }

    // 2. Non-snapshot GPU fallback chain (only if NO snapshot allocated at all; strictly bounded by ensureDeadline)
    if (!sandbox?.id) {
      const spotModes = wantSpot ? [true, false] : [false];
      outer: for (const useSpot of spotModes) {
        const fallbackEnv = {
          ...env,
          DAYTONA_INFER_SNAPSHOT: "",
          DAYTONA_INFER_SPOT: useSpot ? "true" : "false",
        };
        for (const gpu of gpuOrder) {
          const budgetLeft = remainingBudgetMs();
          if (budgetLeft <= 1000) {
            return {
              ok: false,
              warming: true,
              warmingCause: "fallback_budget_exhausted",
              status: 503,
              snapshot: "",
              error: WARMING_USER_MESSAGE,
            };
          }
          const payload = buildInferenceSandboxPayload(fallbackEnv, gpu);
          await writeCachedInferSandbox(
            env,
            {
              pending_name: payload.name,
              sandbox_id: "",
              snapshot: "",
              preview_url: "",
              preview_token: "",
              warm_inference: warm,
              boot_started_at: new Date().toISOString(),
            },
            normTier
          );
          const createBudgetLeft = remainingBudgetMs();
          if (createBudgetLeft <= 1000) {
            return {
              ok: false,
              warming: true,
              warmingCause: "fallback_budget_exhausted",
              status: 503,
              pendingName: payload.name,
              snapshot: "",
              error: WARMING_USER_MESSAGE,
            };
          }
          try {
            sandbox = await createSandbox(fallbackEnv, payload, { timeoutMs: createBudgetLeft });
            if (sandbox?.id) break outer;
            await clearCachedInferSandbox(env, normTier);
          } catch (err) {
            lastErr = err;
            if (err?.timedOut) {
              return {
                ok: false,
                warming: true,
                warmingCause: "fallback_create_timeout",
                status: 503,
                pendingName: payload.name,
                snapshot: "",
                error: WARMING_USER_MESSAGE,
              };
            }
            await clearCachedInferSandbox(env, normTier);
          }
        }
      }
    }
    if (!sandbox?.id) {
      return {
        ok: false,
        status: 502,
        error: lastErr?.message || "Failed to provision inference engine capacity. Please retry.",
      };
    }
    const bootStartedAt = new Date().toISOString();
    await writeCachedInferSandbox(
      env,
      {
        sandbox_id: sandbox.id,
        snapshot: "",
        preview_url: "",
        preview_token: "",
        warm_inference: warm,
        boot_started_at: bootStartedAt,
      },
      normTier
    );

    if (String(sandbox.state || "").toLowerCase() !== "started") {
      const waitBudget = Math.min(22000, remainingBudgetMs());
      if (waitBudget <= 0) {
        return {
          ok: false,
          warming: true,
          warmingCause: "fallback_wait_budget",
          status: 503,
          sandboxId: sandbox.id,
          snapshot: "",
          error: WARMING_USER_MESSAGE,
        };
      }
      let waited;
      try {
        waited = await waitForSandboxStarted(env, sandbox.id, { maxWaitMs: waitBudget, pollMs: 800, deadlineMs: ensureDeadline });
      } catch {
        deleteSandboxById(env, sandbox.id, { timeoutMs: Math.min(5000, Math.max(1, remainingBudgetMs())) }).catch(() => {});
        await clearCachedInferSandbox(env, normTier);
        return {
          ok: false,
          status: 502,
          error: "Inference engine failed while starting. Please retry.",
        };
      }
      if (!waited.started) {
        return {
          ok: false,
          warming: true,
          warmingCause: "fallback_starting",
          status: 503,
          sandboxId: sandbox.id,
          snapshot: "",
          error: WARMING_USER_MESSAGE,
        };
      }
      sandbox = waited.sandbox;
    }
    needsLaunch = true;
  }

  if (remainingBudgetMs() <= 500) {
    return {
      ok: false,
      warming: true,
      warmingCause: "fallback_preview_budget",
      status: 503,
      sandboxId: sandbox.id,
      snapshot: String(sandbox.snapshot || ""),
      error: WARMING_USER_MESSAGE,
    };
  }

  let preview;
  try {
    preview = await getPortPreviewUrl(env, sandbox.id, INFER_PORT, { timeoutMs: remainingBudgetMs() });
    await writeCachedInferSandbox(
      env,
      {
        sandbox_id: sandbox.id,
        snapshot: String(sandbox.snapshot || ""),
        preview_url: preview.url,
        preview_token: preview.token,
        warm_inference: warm,
        boot_started_at: new Date().toISOString(),
      },
      normTier
    );
  } catch (err) {
    if (err?.timedOut) {
      return {
        ok: false,
        warming: true,
        warmingCause: "fallback_preview_timeout",
        status: 503,
        sandboxId: sandbox.id,
        snapshot: String(sandbox.snapshot || ""),
        error: WARMING_USER_MESSAGE,
      };
    }
    deleteSandboxById(env, sandbox.id, { timeoutMs: Math.min(5000, Math.max(1, remainingBudgetMs())) }).catch(() => {});
    await clearCachedInferSandbox(env, normTier);
    return {
      ok: false,
      status: 502,
      error: "Could not obtain inference endpoint URL. Please retry.",
    };
  }

  if (needsLaunch) {
    if (remainingBudgetMs() <= 0) {
      return {
        ok: false,
        warming: true,
        warmingCause: "fallback_launch_budget",
        status: 503,
        sandboxId: sandbox.id,
        snapshot: String(sandbox.snapshot || ""),
        error: WARMING_USER_MESSAGE,
      };
    }
    try {
      await launchInferServerInSandbox(env, sandbox, { deadlineMs: ensureDeadline });
    } catch (err) {
      if (err?.timedOut) {
        return {
          ok: false,
          warming: true,
          warmingCause: "fallback_launch_timeout",
          status: 503,
          sandboxId: sandbox.id,
          snapshot: String(sandbox.snapshot || ""),
          error: WARMING_USER_MESSAGE,
        };
      }
      deleteSandboxById(env, sandbox.id, { timeoutMs: Math.min(5000, Math.max(1, remainingBudgetMs())) }).catch(() => {});
      await clearCachedInferSandbox(env, normTier);
      return {
        ok: false,
        status: 502,
        error: "Could not launch inference server. Please retry.",
      };
    }
    const healthDeadline = Math.min(Date.now() + healthWaitMs, ensureDeadline);
    while (Date.now() < healthDeadline) {
      const healthRem = healthDeadline - Date.now();
      if (healthRem <= 0) break;
      const h = await checkInferServerHealth(env, preview.url, preview.token, { timeoutMs: healthRem });
      if (h.healthy && h.ready) {
        return {
          ok: true,
          sandboxId: sandbox.id,
          previewUrl: preview.url,
          previewToken: preview.token,
          coldStart: true,
          snapshot: String(sandbox.snapshot || ""),
        };
      }
      const sleepMs = Math.min(pollMs, Math.max(0, healthDeadline - Date.now()));
      if (sleepMs <= 0) break;
      await sleep(sleepMs);
    }
    return {
      ok: false,
      warming: true,
      warmingCause: "fallback_health_timeout",
      status: 503,
      sandboxId: sandbox.id,
      snapshot: String(sandbox.snapshot || ""),
      error: WARMING_USER_MESSAGE,
    };
  }

  return {
    ok: true,
    sandboxId: sandbox.id,
    previewUrl: preview.url,
    previewToken: preview.token,
    coldStart: false,
    snapshot: String(sandbox.snapshot || ""),
  };
}

async function invokeDaytonaEndpoint(env, path, payload, options = {}) {
  const normTier = normalizeTier(options?.tier ?? payload?.tier);
  if (!isDaytonaConfigured(env)) {
    return {
      ok: false,
      configured: false,
      status: 503,
      error: "Inference backend is not configured yet.",
    };
  }

  const startedAt = Date.now();
  const parsedRequestBudget =
    options?.requestBudgetMs === null || options?.requestBudgetMs === undefined
      ? NaN
      : Number(options.requestBudgetMs);
  const requestDeadline =
    Number.isFinite(parsedRequestBudget) && parsedRequestBudget > 0
      ? startedAt + Math.max(5000, parsedRequestBudget)
      : null;
  const remainingRequestMs = () =>
    requestDeadline === null ? null : Math.max(0, requestDeadline - Date.now());
  const effectiveEnsureBudgetMs =
    options?.ensureBudgetMs
      ? requestDeadline === null
        ? options.ensureBudgetMs
        : Math.min(Number(options.ensureBudgetMs), Math.max(5000, parsedRequestBudget - 5000))
      : null;

  const ensured = await ensureInferenceSandbox(env, {
    tier: normTier,
    ...(effectiveEnsureBudgetMs ? { ensureBudgetMs: effectiveEnsureBudgetMs } : {}),
  });
  if (!ensured.ok) {
    return {
      ok: false,
      configured: true,
      warming: Boolean(ensured.warming),
      ...(ensured.warmingCause ? { warmingCause: ensured.warmingCause } : {}),
      tier: normTier,
      sandboxId: ensured.sandboxId || null,
      ...(ensured.snapshot ? { snapshot: ensured.snapshot } : {}),
      status: ensured.status || 503,
      error: ensured.error || "Inference engine temporarily unavailable. Please retry.",
    };
  }

  const url = `${ensured.previewUrl.replace(/\/+$/, "")}${path}`;
  let inferTimedOut = false;
  let inferTimer = null;
  try {
    // Only bound /infer against requestBudgetMs on cold starts (when boot wait ate into the client
    // deadline and a warm retry will immediately succeed). Never abort an already-warm generation
    // as "warming" or long-form Pro 35B / large rewrites (>55s) would loop infinitely without billing.
    const inferBudgetMs = ensured.coldStart ? remainingRequestMs() : null;
    if (inferBudgetMs !== null && inferBudgetMs <= 500) {
      // Sandbox is already warm and cached in KV; return warming cleanly before client deadline
      return {
        ok: false,
        configured: true,
        warming: true,
        warmingCause: "infer_budget_exhausted",
        tier: normTier,
        sandboxId: ensured.sandboxId,
        ...(ensured.snapshot ? { snapshot: ensured.snapshot } : {}),
        status: 503,
        error: WARMING_USER_MESSAGE,
      };
    }

    const controller =
      inferBudgetMs !== null && typeof AbortController !== "undefined"
        ? new AbortController()
        : null;
    let deadlinePromise = null;
    if (inferBudgetMs !== null) {
      deadlinePromise = new Promise((_, reject) => {
        inferTimer = setTimeout(() => {
          inferTimedOut = true;
          const err = new Error(`Inference ${path} exceeded ${inferBudgetMs}ms request deadline`);
          err.timedOut = true;
          try {
            controller?.abort(err);
          } catch {
            // ignore abort error
          }
          reject(err);
        }, inferBudgetMs);
      });
    }

    const runBounded = (p) => (deadlinePromise ? Promise.race([p, deadlinePromise]) : p);

    const res = await runBounded(
      fetch(url, {
        method: "POST",
        headers: buildInferAuthHeaders(env, ensured.previewToken),
        body: JSON.stringify(payload),
        ...(controller ? { signal: controller.signal } : {}),
      })
    );
    const elapsedMs = Date.now() - startedAt;
    const data = await runBounded(res.json().catch(() => ({})));
    if (inferTimer !== null) {
      clearTimeout(inferTimer);
      inferTimer = null;
    }

    if (!res.ok) {
      const isEngineRestart = Boolean(data?.engine_restarting) || res.status === 500;
      if (isEngineRestart) {
        // Dead vLLM engine / CUDA OOM / unhandled 500 on inference sandbox:
        // evict poisoned sandbox from KV, reap it asynchronously, and trip bounded primary cooldown
        // so the next retry immediately provisions DAYTONA_INFER_FALLBACK_SNAPSHOT instead of looping.
        const poolEnv = getInferPoolEnv(env, normTier);
        const ladder = getSnapshotLadder(poolEnv);
        const nextSnap = getNextFallbackSnapshot(ladder, ensured.snapshot);
        await clearCachedInferSandbox(env, normTier);
        deleteSandboxById(env, ensured.sandboxId).catch(() => {});
        if (ensured.snapshot && nextSnap) {
          await tripPrimarySnapshotCooldown(env, normTier, {
            primary: ensured.snapshot,
            fallback: nextSnap,
            reason: "runtime_engine_500",
          });
        }
        return {
          ok: false,
          configured: true,
          warming: true,
          warmingCause: "engine_restart_500",
          tier: normTier,
          status: 503,
          sandboxId: ensured.sandboxId,
          ...(ensured.snapshot ? { snapshot: ensured.snapshot } : {}),
          error: WARMING_USER_MESSAGE,
        };
      }
      const isWarming = res.status === 524 || res.status === 504 || res.status === 503 || Boolean(data?.warming);
      if (isWarming) {
        // Keep healthy warming sandbox in KV so retries reuse it instead of cold-provisioning a duplicate
        return {
          ok: false,
          configured: true,
          warming: true,
          warmingCause: `upstream_${res.status}`,
          tier: normTier,
          status: 503,
          sandboxId: ensured.sandboxId,
          ...(ensured.snapshot ? { snapshot: ensured.snapshot } : {}),
          error: WARMING_USER_MESSAGE,
        };
      }
      const isDeadProxy = res.status === 502 || (res.status === 404 && !data?.detail);
      if (isDeadProxy) {
        // Clear cached dead sandbox/preview so the retry cleanly recovers or replaces it
        await clearCachedInferSandbox(env, normTier);
        return {
          ok: false,
          configured: true,
          warming: true,
          warmingCause: `dead_proxy_${res.status}`,
          tier: normTier,
          sandboxId: ensured.sandboxId,
          ...(ensured.snapshot ? { snapshot: ensured.snapshot } : {}),
          status: 503,
          error: WARMING_USER_MESSAGE,
        };
      }
      return {
        ok: false,
        configured: true,
        sandboxId: ensured.sandboxId,
        status: res.status >= 400 && res.status < 600 ? res.status : 502,
        error: formatUpstreamError(
          data?.error ?? data?.detail,
          `Inference ${path} returned ${res.status}`
        ),
      };
    }

    if (ensured.restoreAutoStop && Number.isFinite(ensured.desiredAutoStop)) {
      // Restore 1m auto-stop ONLY AFTER the first real draft completes so Daytona never reaps
      // a slow-booting fallback sandbox immediately before serving its first request.
      const autoStopTimeout = Math.min(3000, Math.max(500, remainingRequestMs() ?? 3000));
      await setAutoStopInterval(env, ensured.sandboxId, ensured.desiredAutoStop, { timeoutMs: autoStopTimeout }).catch(() => {});
      const curKv = await readCachedInferSandbox(env, normTier);
      if (curKv && curKv.sandbox_id === ensured.sandboxId) {
        await writeCachedInferSandbox(env, { ...curKv, boot_autostop_raised: false }, normTier);
      }
    }

    return {
      ok: true,
      configured: true,
      sandboxId: data.sandbox_id || ensured.sandboxId,
      ...(ensured.snapshot ? { snapshot: ensured.snapshot } : {}),
      coldStart: Boolean(ensured.coldStart || data.cold_start),
      latencyMs: Number(data.latency_ms ?? elapsedMs),
      data,
    };
  } catch (err) {
    if (inferTimer !== null) {
      clearTimeout(inferTimer);
      inferTimer = null;
    }
    if (inferTimedOut || err?.timedOut) {
      // Keep the ready sandbox in KV so the client's immediate retry runs warm with 0 duplicate charges
      return {
        ok: false,
        configured: true,
        warming: true,
        warmingCause: "infer_deadline_timeout",
        tier: normTier,
        sandboxId: ensured.sandboxId,
        ...(ensured.snapshot ? { snapshot: ensured.snapshot } : {}),
        status: 503,
        error: WARMING_USER_MESSAGE,
      };
    }
    await clearCachedInferSandbox(env, normTier);
    return {
      ok: false,
      configured: true,
      warming: true,
      warmingCause: "fetch_exception",
      tier: normTier,
      sandboxId: ensured.sandboxId,
      ...(ensured.snapshot ? { snapshot: ensured.snapshot } : {}),
      status: 503,
      error: WARMING_USER_MESSAGE,
    };
  }
}

/**
 * Proxy `POST /infer` to the active (or freshly woken) Daytona GPU inference sandbox.
 */
export async function invokeDaytonaInference(env, payload, options = {}) {
  return invokeDaytonaEndpoint(env, "/infer", payload, options);
}

/**
 * Proxy `POST /revise` to the active (or freshly woken) Daytona GPU inference sandbox.
 */
export async function invokeDaytonaRevise(env, payload, options = {}) {
  return invokeDaytonaEndpoint(env, "/revise", payload, options);
}

/**
 * Normalize internal warming causes into calm, tier-accurate UI/API/MCP warming details.
 */
export function formatWarmingDetails(tier = "standard", warmingCause = "", { toolName = null } = {}) {
  const norm = normalizeTier(tier);
  const publicTier = norm === "heavy" ? "pro" : "standard";
  const cause = String(warmingCause || "").trim().toLowerCase();

  let warming_stage = "loading_weights";
  if (
    cause.startsWith("dead_proxy_") ||
    cause === "engine_restart_500" ||
    cause === "fetch_exception" ||
    cause === "cached_lookup_timeout"
  ) {
    warming_stage = "reconnecting";
  } else if (
    cause === "boot_in_progress" ||
    cause.endsWith("_health_timeout") ||
    cause.startsWith("reuse_") ||
    cause.startsWith("upstream_") ||
    cause === "infer_budget_exhausted" ||
    cause === "infer_deadline_timeout"
  ) {
    warming_stage = "loading_weights";
  } else if (
    cause.startsWith("alloc_") ||
    cause.startsWith("cached_wait_") ||
    cause.startsWith("pending_") ||
    cause.startsWith("fallback_")
  ) {
    warming_stage = "starting_gpu";
  }

  const isPro = publicTier === "pro";
  const estimated_wait_sec = isPro ? 120 : 45;
  const retry_after_sec = 15;
  const max_poll_sec = isPro ? 240 : 180;

  let user_message;
  if (warming_stage === "reconnecting") {
    user_message = isPro
      ? "Reconnecting to Prosode Pro 35B on a fresh GPU (~90-170s once, then 6-12s per draft)."
      : "Reconnecting to your private writing engine on a fresh GPU (~30-60s once, then 2-5s per draft).";
  } else if (warming_stage === "starting_gpu") {
    user_message = isPro
      ? "Waking Prosode Pro 35B from idle (~90-170s once, then 6-12s per draft)."
      : "Waking your private writing engine from idle (~30-60s once, then 2-5s per draft).";
  } else {
    user_message = isPro
      ? "Loading Prosode Pro 35B weights into GPU memory (~90-170s once, then 6-12s per draft)."
      : "Loading your private writing engine into GPU memory (~30-60s once, then 2-5s per draft).";
  }

  const retryAction = toolName ? `retry ${toolName}` : "retry this request";
  const message = `${user_message} Wait ~${retry_after_sec}s and ${retryAction} with the same parameters (up to ${max_poll_sec}s; no credits were charged).`;

  return {
    warming: true,
    tier: publicTier,
    ...(cause ? { warming_cause: cause } : {}),
    warming_stage,
    retry_after_sec,
    estimated_wait_sec,
    user_message,
    message,
  };
}

/**
 * Lightweight per-tier warm status check using KV + bounded fast /health check (<=1500ms, no slow Daytona calls).
 */
export async function getWarmInferenceStatus(env, { checkHealth = true, timeoutMs = 2000 } = {}) {
  const effectiveTimeout = Math.max(100, Math.min(2500, Number(timeoutMs) || 2000));
  const emptyStatus = () => ({ status: "sleeping", warm: false, ready: false, sandbox_id: null });
  if (!isDaytonaConfigured(env) || !getKvBinding(env)) {
    return {
      standard: emptyStatus(),
      pro: emptyStatus(),
      warm_standard: false,
      warm_pro: false,
    };
  }

  const probeTier = async (tierKey) => {
    const cached = await readCachedInferSandbox(env, tierKey);
    if (!cached || (!cached.sandbox_id && !cached.pending_name)) {
      return emptyStatus();
    }
    const bootTs = getOldestSandboxTimestampMs(cached, null);
    if (cached.preview_url && checkHealth) {
      const h = await checkInferServerHealth(env, cached.preview_url, cached.preview_token, {
        timeoutMs: effectiveTimeout,
      });
      if (h.healthy && h.ready) {
        return { status: "ready", warm: true, ready: true, sandbox_id: cached.sandbox_id || null };
      }
      if (h.healthy && !h.ready) {
        return { status: "warming", warm: false, ready: false, sandbox_id: cached.sandbox_id || null };
      }
      if (Number.isFinite(bootTs) && Date.now() - bootTs <= DEAD_STARTED_SANDBOX_MS) {
        return { status: "warming", warm: false, ready: false, sandbox_id: cached.sandbox_id || null };
      }
      return { status: "sleeping", warm: false, ready: false, sandbox_id: null };
    }
    if (Number.isFinite(bootTs) && Date.now() - bootTs <= DEFAULT_STALE_TRANSITIONAL_BOOT_MS) {
      return { status: "warming", warm: false, ready: false, sandbox_id: cached.sandbox_id || null };
    }
    return emptyStatus();
  };

  const [standard, pro] = await Promise.all([probeTier("standard"), probeTier("heavy")]);
  return {
    standard,
    pro,
    warm_standard: Boolean(standard.ready),
    warm_pro: Boolean(pro.ready),
  };
}

/**
 * Lightweight non-blocking pre-warm helper for `POST /v1/warm`.
 * Checks cached tier readiness in <=900ms; if sleeping, triggers bounded background wake via `ctx.waitUntil`.
 */
export async function warmInferenceSandbox(
  env,
  { tier = "standard", ctx = null, ensureBudgetMs = 12000, healthTimeoutMs = 900, awaitWake = false } = {}
) {
  const normTier = normalizeTier(tier);
  const publicTier = normTier === "heavy" ? "pro" : "standard";
  const estimatedWaitSec = publicTier === "pro" ? 120 : 45;

  if (!isDaytonaConfigured(env)) {
    return {
      ok: false,
      configured: false,
      status: 503,
      tier: publicTier,
      error: "Inference backend is not configured yet.",
    };
  }

  const poolEnv = getInferPoolEnv(env, normTier);
  const pending404GraceMs = Math.max(1000, Number(poolEnv.DAYTONA_PENDING_404_GRACE_MS ?? PENDING_404_GRACE_MS));
  const cached = await readCachedInferSandbox(env, normTier);
  if (cached?.preview_url) {
    const h = await checkInferServerHealth(env, cached.preview_url, cached.preview_token, {
      timeoutMs: Math.max(100, Math.min(1500, Number(healthTimeoutMs) || 900)),
    });
    if (h.healthy && h.ready) {
      return {
        ok: true,
        tier: publicTier,
        status: "ready",
        already_warm: true,
        estimated_wait_sec: 0,
        ...(cached.sandbox_id ? { sandbox_id: cached.sandbox_id } : {}),
      };
    }
    if (h.healthy && !h.ready) {
      return {
        ok: true,
        tier: publicTier,
        status: "warming",
        warming_stage: "loading_weights",
        already_warming: true,
        estimated_wait_sec: estimatedWaitSec,
        ...(cached.sandbox_id ? { sandbox_id: cached.sandbox_id } : {}),
      };
    }
  } else if (cached && !cached.sandbox_id && (cached.warm_pending || cached.pending_name)) {
    const claimTs = getOldestSandboxTimestampMs(cached, null);
    if (Number.isFinite(claimTs) && Date.now() - claimTs < pending404GraceMs) {
      return {
        ok: true,
        tier: publicTier,
        status: "warming",
        warming_stage: "starting_gpu",
        already_warming: true,
        estimated_wait_sec: estimatedWaitSec,
      };
    }
  }

  // Publish an immediate warm_pending claim in KV before returning HTTP 200 so a follow-up
  // /v1/draft or /v1/chat/completions arriving 300ms later joins this wake instead of spawning a 2nd GPU.
  await writeCachedInferSandbox(
    poolEnv,
    {
      warm_pending: true,
      pending_name: "",
      sandbox_id: "",
      snapshot: String(poolEnv.DAYTONA_INFER_SNAPSHOT || "").trim(),
      preview_url: "",
      preview_token: "",
      warm_inference: isWarmInferenceEnabled(poolEnv),
      boot_started_at: new Date().toISOString(),
    },
    normTier
  );

  const wakePromise = ensureInferenceSandbox(env, {
    tier: normTier,
    ensureBudgetMs: Math.max(5000, Number(ensureBudgetMs) || 20000),
    skipWarmPendingCheck: true,
  }).catch(() => {});

  if (ctx && typeof ctx.waitUntil === "function") {
    ctx.waitUntil(wakePromise);
  } else if (awaitWake) {
    await wakePromise;
  }

  return {
    ok: true,
    tier: publicTier,
    status: "warming",
    warming_stage: "starting_gpu",
    estimated_wait_sec: estimatedWaitSec,
    ...(cached?.sandbox_id ? { sandbox_id: cached.sandbox_id } : {}),
  };
}
