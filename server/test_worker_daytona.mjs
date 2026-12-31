/**
 * Unit tests for Prosode 100% Daytona Cloudflare Worker orchestration.
 * Run with: node --test prosode-site/test_worker_daytona.mjs
 */
import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import crypto from "node:crypto";
import { fileURLToPath } from "node:url";
import { DatabaseSync } from "node:sqlite";
import {
  DAYTONA_DEFAULT_API_URL,
  DEAD_STARTED_SANDBOX_MS,
  DEFAULT_PRIMARY_BOOT_FAIL_MS,
  HEAVY_AUTOBOOT_GRACE_MS,
  INFER_KV_KEY,
  INFER_KV_KEY_HEAVY,
  INFER_PRIMARY_COOLDOWN_KV_KEY,
  PROSODE_PROJECT_LABEL,
  buildInferenceSandboxPayload,
  buildTrainingSandboxPayload,
  deleteSandboxById,
  ensureInferenceSandbox,
  formatWarmingDetails,
  getProsodeProjectLabel,
  getRuntimeR2Prefix,
  getWarmInferenceStatus,
  invokeDaytonaInference,
  isDaytonaConfigured,
  isWarmInferenceEnabled,
  needsBootAutoStopGuard,
  spawnTrainingSandbox,
  warmInferenceSandbox,
} from "./src/daytona.js";
import worker from "./src/index.js";
import {
  calculateCostMicros,
  callInferenceEngine,
  getPricingConfig,
  getUserPricingTier,
  isGrandfatheredUser,
} from "./src/integrations.js";

function makeMemoryKv() {
  const store = new Map();
  return {
    async get(k) {
      return store.has(k) ? store.get(k) : null;
    },
    async put(k, v) {
      store.set(k, String(v));
    },
    async list() {
      return { keys: [...store.keys()].map((name) => ({ name })) };
    },
    _store: store,
  };
}

function makeMemoryR2(initial = {}) {
  const store = new Map(Object.entries(initial));
  return {
    async get(k) {
      if (!store.has(k)) return null;
      const val = store.get(k);
      return { async text() { return val; } };
    },
    async put(k, v) {
      store.set(k, String(v));
    },
    async delete(k) {
      store.delete(k);
    },
    async list() {
      return { objects: [...store.keys()].map((key) => ({ key })) };
    },
    _store: store,
  };
}

test("training sandbox payload enforces prosode-prod labels, ephemeral autoDeleteInterval=0, and camelCase Daytona schema", () => {
  const env = {
    DAYTONA_API_KEY: "dtn_test_key",
    PROSODE_INTERNAL_SECRET: "sec_internal",
    R2_ACCOUNT_ID: "acct123",
    R2_ACCESS_KEY_ID: "ak",
    R2_SECRET_ACCESS_KEY: "sk",
    R2_BUCKET: "prosode-adapters",
  };
  const payload = buildTrainingSandboxPayload(
    env,
    {
      job_id: "job_abc123",
      voice_id: "voc_founder",
      voice_description: "Direct founder voice",
      samples_r2_key: "samples/u1/voc_founder/train.jsonl",
      base_model: "Qwen/Qwen3.5-9B-Base",
      adapter_key: "adapters/u1/voc_founder/adapter.tar.gz",
      callback_url: "https://prosode.dev/internal/jobs/job_abc123/webhook",
      format: "cold_email",
    },
    "H200"
  );

  assert.equal(payload.labels.project, PROSODE_PROJECT_LABEL);
  assert.equal(payload.labels.role, "train");
  assert.equal(payload.labels.voice_id, "voc_founder");
  assert.equal(payload.spot, true);
  assert.equal(payload.gpu, 1);
  assert.deepEqual(payload.gpuType, ["H200"]);
  assert.equal(payload.autoDeleteInterval, 0);
  assert.equal(payload.ttlMinutes, 60);
  assert.match(payload.buildInfo.dockerfileContent, /pytorch\/pytorch:2\.6\.0-cuda12\.4-cudnn9-runtime/);
  assert.equal(payload.env.PROSODE_VOICE_ID, "voc_founder");
  assert.equal(payload.env.R2_BUCKET, "prosode-adapters");
});

test("inference sandbox payload is cold by default (autoStopInterval=10) and warm (0) with 1 flag flip", () => {
  const coldPayload = buildInferenceSandboxPayload({ WARM_INFERENCE: "false" }, "L40S");
  assert.equal(isWarmInferenceEnabled({ WARM_INFERENCE: "false" }), false);
  assert.equal(coldPayload.labels.project, "prosode-prod");
  assert.equal(coldPayload.labels.role, "infer");
  assert.equal(coldPayload.spot, true);
  assert.equal(coldPayload.autoStopInterval, 10);
  assert.deepEqual(coldPayload.gpuType, ["L40S"]);

  const warmPayload = buildInferenceSandboxPayload({ WARM_INFERENCE: "true" }, "H100");
  assert.equal(isWarmInferenceEnabled({ WARM_INFERENCE: "true" }), true);
  assert.equal(warmPayload.autoStopInterval, 0);
  assert.equal(warmPayload.env.WARM_INFERENCE, "true");

  // Snapshot payload must omit cpu/memory/disk/gpu/gpuType/buildInfo (Daytona rejects resources with snapshot)
  const snapPayload = buildInferenceSandboxPayload(
    { WARM_INFERENCE: "false", DAYTONA_INFER_SNAPSHOT: "prosode-infer-v3" },
    "H100"
  );
  assert.equal(snapPayload.snapshot, "prosode-infer-v3");
  assert.equal(snapPayload.env.HF_XET_HIGH_PERFORMANCE, "1");
  assert.equal("buildInfo" in snapPayload, false);
  assert.equal("cpu" in snapPayload, false);
  assert.equal("memory" in snapPayload, false);
  assert.equal("disk" in snapPayload, false);
  assert.equal("gpu" in snapPayload, false);
  assert.equal("gpuType" in snapPayload, false);
});

test("invokeDaytonaInference provisions from DAYTONA_INFER_SNAPSHOT cleanly and uses fast find_spec pip skip", async () => {
  const inferKv = makeMemoryKv();
  let createPayload = null;
  let execCommand = "";
  const origFetch = globalThis.fetch;
  globalThis.fetch = async (url, init = {}) => {
    const u = String(url);
    if (u === `${DAYTONA_DEFAULT_API_URL}/sandbox` && init.method === "POST") {
      createPayload = JSON.parse(init.body);
      return new Response(
        JSON.stringify({
          id: "sbx_snap_v3_1",
          state: "started",
          toolboxProxyUrl: "https://proxy.daytona.io/toolbox",
          labels: createPayload.labels,
        }),
        { status: 200 }
      );
    }
    if (u === `${DAYTONA_DEFAULT_API_URL}/sandbox/sbx_snap_v3_1/ports/8000/preview-url`) {
      return new Response(
        JSON.stringify({
          url: "https://8000-sbx-snap-v3-1.proxy.daytona.works",
          token: "tok_snap_v3",
        }),
        { status: 200 }
      );
    }
    if (u.startsWith("https://proxy.daytona.io/toolbox/sbx_snap_v3_1/files/upload-v2")) {
      return new Response(JSON.stringify({ ok: true }), { status: 200 });
    }
    if (u === "https://proxy.daytona.io/toolbox/sbx_snap_v3_1/process/session") {
      return new Response(JSON.stringify({ ok: true }), { status: 201 });
    }
    if (u.endsWith("/process/session/prosode-infer-srv/exec")) {
      execCommand = JSON.parse(init.body).command;
      return new Response(JSON.stringify({ cmdId: "cmd_snap_1" }), { status: 200 });
    }
    if (u === "https://8000-sbx-snap-v3-1.proxy.daytona.works/health") {
      return new Response(JSON.stringify({ ok: true, ready: true }), { status: 200 });
    }
    if (u === "https://8000-sbx-snap-v3-1.proxy.daytona.works/infer") {
      return new Response(
        JSON.stringify({
          text: "Woke from prosode-infer-v3 snapshot cleanly.",
          usage: { prompt_tokens: 20, completion_tokens: 10, total_tokens: 30 },
          sandbox_id: "sbx_snap_v3_1",
        }),
        { status: 200 }
      );
    }
    throw new Error(`Unexpected fetch: ${init.method || "GET"} ${u}`);
  };

  try {
    const env = {
      DAYTONA_API_KEY: "dtn_live_key",
      DAYTONA_INFER_SNAPSHOT: "prosode-infer-v3",
      PROSODE_INTERNAL_SECRET: "prosode_secret_xyz",
      WARM_INFERENCE: "false",
      INFER_SANDBOX: inferKv,
      ADAPTERS: makeMemoryR2({
        "runtime/cleanroom.py": "# cleanroom",
        "runtime/daytona_infer_server.py": "# infer server",
      }),
    };
    const res = await invokeDaytonaInference(env, {
      voice_id: "voc_1",
      facts: "- woke from snapshot",
    });

    assert.equal(res.ok, true);
    assert.equal(res.sandboxId, "sbx_snap_v3_1");
    assert.equal(createPayload.snapshot, "prosode-infer-v3");
    assert.equal("gpuType" in createPayload, false);
    assert.equal("cpu" in createPayload, false);
    assert.ok(execCommand.includes("importlib.util as u"));
    assert.ok(execCommand.includes("HF_XET_HIGH_PERFORMANCE='1'"));
  } finally {
    globalThis.fetch = origFetch;
  }
});

test("spawnTrainingSandbox provisions Daytona sandbox, uploads R2 runtime + job.json, and starts async session", async () => {
  const calls = [];
  const origFetch = globalThis.fetch;
  globalThis.fetch = async (url, init = {}) => {
    const u = String(url);
    calls.push({ url: u, method: init.method || "GET", headers: init.headers || {}, body: init.body });

    if (u === `${DAYTONA_DEFAULT_API_URL}/sandbox` && init.method === "POST") {
      const parsed = JSON.parse(init.body);
      // Simulate H200 unavailable, fallback to H100
      if (parsed.gpuType[0] === "H200") {
        return new Response(JSON.stringify({ message: "No H200 capacity" }), { status: 503 });
      }
      return new Response(
        JSON.stringify({
          id: "sbx_train_001",
          state: "started",
          toolboxProxyUrl: "https://proxy.daytona.io/toolbox",
          labels: parsed.labels,
        }),
        { status: 200 }
      );
    }
    if (u.startsWith("https://proxy.daytona.io/toolbox/sbx_train_001/files/upload-v2")) {
      return new Response(JSON.stringify({ ok: true }), { status: 200 });
    }
    if (u === "https://proxy.daytona.io/toolbox/sbx_train_001/process/session") {
      return new Response(JSON.stringify({ ok: true }), { status: 201 });
    }
    if (u.endsWith("/exec")) {
      return new Response(JSON.stringify({ cmdId: "cmd_1" }), { status: 200 });
    }
    throw new Error(`Unexpected fetch: ${init.method} ${u}`);
  };

  try {
    const env = {
      DAYTONA_API_KEY: "dtn_test_secret",
      ADAPTERS: makeMemoryR2({
        "runtime/cleanroom.py": "# cleanroom",
        "runtime/daytona_train_job.py": "# train job",
      }),
    };
    const res = await spawnTrainingSandbox(env, {
      job_id: "job_999",
      voice_id: "voc_999",
      voice_description: "Crisp founder voice",
      samples_r2_key: "samples/u1/voc_999/train.jsonl",
      base_model: "Qwen/Qwen3.5-9B-Base",
      adapter_key: "adapters/u1/voc_999/adapter.tar.gz",
      callback_url: "https://prosode.dev/internal/jobs/job_999/webhook",
    });

    assert.equal(res.ok, true);
    assert.equal(res.provider, "daytona");
    assert.equal(res.providerJobId, "sbx_train_001");
    assert.equal(res.gpu, "H100");
    assert.ok(calls.some((c) => c.url.includes("files/upload-v2?path=%2Fworkspace%2Fjob.json")));
    assert.ok(calls.some((c) => c.url.includes("files/upload-v2?path=%2Fworkspace%2Fdaytona_train_job.py")));
    assert.ok(calls.some((c) => c.url.includes("/process/session/prosode-tr-job_999/exec")));
  } finally {
    globalThis.fetch = origFetch;
  }
});

test("invokeDaytonaInference reuses healthy cached sandbox from INFER_SANDBOX KV with X-Daytona-Preview-Token + Bearer", async () => {
  const inferKv = makeMemoryKv();
  await inferKv.put(
    INFER_KV_KEY,
    JSON.stringify({
      sandbox_id: "sbx_infer_warm_1",
      preview_url: "https://8000-sbx-infer-warm-1.proxy.daytona.works",
      preview_token: "dtn_preview_tok_abc",
      warm_inference: false,
    })
  );

  const seenHeaders = [];
  const origFetch = globalThis.fetch;
  globalThis.fetch = async (url, init = {}) => {
    const u = String(url);
    if (u === `${DAYTONA_DEFAULT_API_URL}/sandbox/sbx_infer_warm_1`) {
      return new Response(
        JSON.stringify({
          id: "sbx_infer_warm_1",
          state: "started",
          labels: { project: "prosode-prod", role: "infer" },
        }),
        { status: 200 }
      );
    }
    if (u === "https://8000-sbx-infer-warm-1.proxy.daytona.works/health") {
      seenHeaders.push(init.headers);
      return new Response(JSON.stringify({ ok: true, ready: true }), { status: 200 });
    }
    if (u === "https://8000-sbx-infer-warm-1.proxy.daytona.works/infer") {
      seenHeaders.push(init.headers);
      return new Response(
        JSON.stringify({
          text: "Shipped our 100% Daytona cold GPU inference stack today.",
          usage: { prompt_tokens: 42, completion_tokens: 18, total_tokens: 60 },
          model: "Qwen/Qwen3.5-9B-Base",
          adapter_load_ms: 8.5,
          sandbox_id: "sbx_infer_warm_1",
        }),
        { status: 200 }
      );
    }
    throw new Error(`Unexpected fetch: ${u}`);
  };

  try {
    const env = {
      DAYTONA_API_KEY: "dtn_live_key",
      PROSODE_INTERNAL_SECRET: "prosode_secret_xyz",
      WARM_INFERENCE: "false",
      INFER_SANDBOX: inferKv,
    };
    const res = await invokeDaytonaInference(env, {
      voice_id: "voc_1",
      adapter_key: "adapters/u1/voc_1/adapter.tar.gz",
      facts: "- shipped 100% Daytona cold GPU",
    });

    assert.equal(res.ok, true);
    assert.equal(res.sandboxId, "sbx_infer_warm_1");
    assert.equal(res.data.usage.total_tokens, 60);
    assert.equal(seenHeaders.length, 2);
    assert.equal(seenHeaders[1]["X-Daytona-Preview-Token"], "dtn_preview_tok_abc");
    assert.equal(seenHeaders[1].Authorization, "Bearer prosode_secret_xyz");
  } finally {
    globalThis.fetch = origFetch;
  }
});

test("GET /api/health reports daytona_configured, warm_inference, and gpu_provider=daytona", async () => {
  const env = {
    DB: {
      prepare() {
        return {
          async first() {
            return { ok: 1 };
          },
        };
      },
    },
    ADAPTERS: makeMemoryR2(),
    WAITLIST: makeMemoryKv(),
    INFER_SANDBOX: makeMemoryKv(),
    DAYTONA_API_KEY: "dtn_key",
    WARM_INFERENCE: "false",
  };
  assert.equal(isDaytonaConfigured(env), true);

  const resp = await worker.fetch(new Request("https://prosode.dev/api/health"), env, {});
  assert.equal(resp.status, 200);
  const body = await resp.json();
  assert.equal(body.ok, true);
  assert.equal(body.gpu_provider, "daytona");
  assert.equal(body.daytona_configured, true);
  assert.equal(body.warm_inference, false);
  assert.equal(body.infer_kv, true);
  assert.equal("gpu_train_configured" in body, false);
  assert.equal("gpu_infer_configured" in body, false);
});

test("callInferenceEngine forwards source_text + K=4 and extracts faithfulness telemetry", async () => {
  const inferKv = makeMemoryKv();
  await inferKv.put(
    INFER_KV_KEY,
    JSON.stringify({
      sandbox_id: "sbx_infer_faith",
      preview_url: "https://8000-sbx-infer-faith.proxy.daytona.works",
      preview_token: "dtn_preview_tok_faith",
      warm_inference: false,
    })
  );

  let sentBody = null;
  const origFetch = globalThis.fetch;
  globalThis.fetch = async (url, init = {}) => {
    const u = String(url);
    if (u === `${DAYTONA_DEFAULT_API_URL}/sandbox/sbx_infer_faith`) {
      return new Response(
        JSON.stringify({
          id: "sbx_infer_faith",
          state: "started",
          labels: { project: "prosode-prod", role: "infer" },
        }),
        { status: 200 }
      );
    }
    if (u === "https://8000-sbx-infer-faith.proxy.daytona.works/health") {
      return new Response(JSON.stringify({ ok: true, ready: true }), { status: 200 });
    }
    if (u === "https://8000-sbx-infer-faith.proxy.daytona.works/infer") {
      sentBody = JSON.parse(init.body);
      return new Response(
        JSON.stringify({
          text: "Shipped v2.4 on Daytona H200 — latency down 38% to 410ms. Benchmarks at https://prosode.dev.",
          usage: { prompt_tokens: 48, completion_tokens: 24, total_tokens: 72 },
          faithfulness: {
            anchor_recall: 1.0,
            zero_hallucination: true,
            copy_4gram: 0.12,
            missing_anchors: [],
            hallucinated_tokens: [],
            len_ratio: 0.96,
          },
          sandbox_id: "sbx_infer_faith",
        }),
        { status: 200 }
      );
    }
    throw new Error(`Unexpected fetch: ${u}`);
  };

  try {
    const env = {
      DAYTONA_API_KEY: "dtn_live_key",
      PROSODE_INTERNAL_SECRET: "prosode_secret_xyz",
      WARM_INFERENCE: "false",
      INFER_SANDBOX: inferKv,
    };
    const res = await callInferenceEngine(env, {
      voice_id: "voc_1",
      adapter_key: "adapters/u1/voc_1/adapter.tar.gz",
      source_text: "We shipped v2.4 on Daytona H200 and cut latency 38% to 410ms. See https://prosode.dev.",
      facts: "We shipped v2.4 on Daytona H200 and cut latency 38% to 410ms. See https://prosode.dev.",
      mode: "auto",
      num_candidates: 4,
      temperature: 0.82,
    });

    assert.equal(res.ok, true);
    assert.equal(sentBody.mode, "auto");
    assert.equal(sentBody.num_candidates, 4);
    assert.equal(sentBody.temperature, 0.82);
    assert.ok(sentBody.source_text.includes("https://prosode.dev"));
    assert.equal(res.faithfulness.anchor_recall, 1.0);
    assert.equal(res.faithfulness.zero_hallucination, true);
    assert.equal(res.faithfulness.copy_4gram, 0.12);
    assert.deepEqual(res.faithfulness.missing_anchors, []);
    assert.deepEqual(res.faithfulness.hallucinated_tokens, []);
    assert.equal(res.faithfulness.len_ratio, 0.96);
  } finally {
    globalThis.fetch = origFetch;
  }
});

test("GET /llms.txt and /SKILL.md advertise the Pure Prose Renderer + Cloud Style Playbook workflow", async () => {
  const env = { PUBLIC_BASE_URL: "https://prosode.dev" };
  const llmsRes = await worker.fetch(new Request("https://prosode.dev/llms.txt"), env, {});
  assert.equal(llmsRes.status, 200);
  const llmsText = await llmsRes.text();
  assert.ok(llmsText.includes("Pure Prose Renderer") || llmsText.includes("1-to-1 Faithful Voice Translator"));
  assert.ok(llmsText.includes("Cloud Style Playbook"));
  assert.ok(llmsText.includes("source_text"));
  assert.ok(llmsText.includes("revise_in_voice"));
  assert.ok(llmsText.includes("glossary"));

  const skillRes = await worker.fetch(new Request("https://prosode.dev/SKILL.md"), env, {});
  assert.equal(skillRes.status, 200);
  const skillText = await skillRes.text();
  assert.ok(skillText.includes("Pre-Delivery Editorial QA"));
  assert.ok(skillText.includes("Pure Prose Renderer") || skillText.includes("Pure Voice Renderer"));
  assert.ok(skillText.includes("source_text"));
  assert.ok(skillText.includes("revise_in_voice"));
  assert.ok(skillText.includes("replacement_facts"));
  assert.ok(skillText.includes("reroll_full"));
  assert.ok(skillText.includes("180 seconds"));
  assert.ok(skillText.includes("save_voice_edit"));
});

test("ensureInferenceSandbox replaces dead/error/404/502 cached sandboxes in KV cleanly without getting stuck", async () => {
  for (const scenario of ["error_state", "destroyed_state", "archived_start_fails", "started_health_502_toolbox_404"]) {
    const inferKv = makeMemoryKv();
    await inferKv.put(
      INFER_KV_KEY,
      JSON.stringify({
        sandbox_id: "sbx_dead_old",
        preview_url: "https://8000-sbx-dead-old.proxy.daytona.works",
        preview_token: "tok_old",
        warm_inference: false,
      })
    );

    const origFetch = globalThis.fetch;
    globalThis.fetch = async (url, init = {}) => {
      const u = String(url);
      if (u === `${DAYTONA_DEFAULT_API_URL}/sandbox/sbx_dead_old`) {
        if (scenario === "error_state") {
          return new Response(JSON.stringify({ id: "sbx_dead_old", state: "error", labels: { project: "prosode-prod" } }), { status: 200 });
        }
        if (scenario === "destroyed_state") {
          return new Response(JSON.stringify({ id: "sbx_dead_old", state: "destroyed", labels: { project: "prosode-prod" } }), { status: 200 });
        }
        if (scenario === "archived_start_fails") {
          return new Response(JSON.stringify({ id: "sbx_dead_old", state: "archived", labels: { project: "prosode-prod" } }), { status: 200 });
        }
        return new Response(
          JSON.stringify({
            id: "sbx_dead_old",
            state: "started",
            toolboxProxyUrl: "https://proxy.daytona.io/toolbox",
            labels: { project: "prosode-prod" },
          }),
          { status: 200 }
        );
      }
      if (u === `${DAYTONA_DEFAULT_API_URL}/sandbox/sbx_dead_old/start`) {
        return new Response(JSON.stringify({ message: "Cannot start archived sandbox" }), { status: 400 });
      }
      if (u === "https://8000-sbx-dead-old.proxy.daytona.works/health") {
        return new Response("Bad Gateway", { status: 502 });
      }
      if (u === `${DAYTONA_DEFAULT_API_URL}/sandbox/sbx_dead_old/ports/8000/preview-url`) {
        return new Response(JSON.stringify({ url: "https://8000-sbx-dead-old.proxy.daytona.works", token: "tok_old_2" }), { status: 200 });
      }
      if (u.startsWith("https://proxy.daytona.io/toolbox/sbx_dead_old/")) {
        return new Response("Sandbox not found", { status: 404 });
      }
      if (u === `${DAYTONA_DEFAULT_API_URL}/sandbox` && init.method === "POST") {
        return new Response(
          JSON.stringify({
            id: "sbx_fresh_new",
            state: "started",
            toolboxProxyUrl: "https://proxy.daytona.io/toolbox",
            labels: { project: "prosode-prod", role: "infer" },
          }),
          { status: 200 }
        );
      }
      if (u === `${DAYTONA_DEFAULT_API_URL}/sandbox/sbx_fresh_new/ports/8000/preview-url`) {
        return new Response(JSON.stringify({ url: "https://8000-sbx-fresh-new.proxy.daytona.works", token: "tok_new" }), { status: 200 });
      }
      if (u.startsWith("https://proxy.daytona.io/toolbox/sbx_fresh_new/")) {
        return new Response(JSON.stringify({ ok: true }), { status: 200 });
      }
      if (u === "https://8000-sbx-fresh-new.proxy.daytona.works/health") {
        return new Response(JSON.stringify({ ok: true, ready: true }), { status: 200 });
      }
      if (u === "https://8000-sbx-fresh-new.proxy.daytona.works/infer") {
        return new Response(JSON.stringify({ text: "Recovered cleanly.", usage: { prompt_tokens: 10, completion_tokens: 4 } }), { status: 200 });
      }
      throw new Error(`Unexpected fetch (${scenario}): ${init.method || "GET"} ${u}`);
    };

    try {
      const env = {
        DAYTONA_API_KEY: "dtn_live_key",
        PROSODE_INTERNAL_SECRET: "sec_1",
        WARM_INFERENCE: "false",
        INFER_SANDBOX: inferKv,
        ADAPTERS: makeMemoryR2(),
      };
      const res = await invokeDaytonaInference(env, { voice_id: "voc_1", facts: "- recover" });
      assert.equal(res.ok, true, `scenario ${scenario} should recover cleanly`);
      assert.equal(res.sandboxId, "sbx_fresh_new", `scenario ${scenario} should replace dead sandbox`);
      const kvAfter = JSON.parse(await inferKv.get(INFER_KV_KEY));
      assert.equal(kvAfter.sandbox_id, "sbx_fresh_new");
    } finally {
      globalThis.fetch = origFetch;
    }
  }
});

test("OPTIONS /v1/revise returns 204 CORS headers including Retry-After and malformed URLs return clean JSON", async () => {
  const optRes = await worker.fetch(new Request("https://prosode.dev/v1/revise", { method: "OPTIONS" }), {}, {});
  assert.equal(optRes.status, 204);
  assert.equal(optRes.headers.get("Access-Control-Allow-Origin"), "*");
  assert.ok(optRes.headers.get("Access-Control-Allow-Methods").includes("POST"));
  assert.ok(optRes.headers.get("Access-Control-Expose-Headers").includes("Retry-After"));
});

test("BUG-09: POST /v1/cleanroom/preview alias matches POST /api/cleanroom/preview", async () => {
  const body = JSON.stringify({
    samples: [
      "We moved twelve production services onto bare metal servers and cut our monthly cloud spend in half.",
      "Look at this screenshot above for the funnel numbers:",
    ],
  });
  const rApi = await worker.fetch(
    new Request("https://prosode.dev/api/cleanroom/preview", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body,
    }),
    {},
    {}
  );
  const rV1 = await worker.fetch(
    new Request("https://prosode.dev/v1/cleanroom/preview", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body,
    }),
    {},
    {}
  );
  assert.equal(rApi.status, 200);
  assert.equal(rV1.status, 200);
  const dApi = await rApi.json();
  const dV1 = await rV1.json();
  assert.equal(dV1.ok, true);
  assert.equal(dV1.input_count, dApi.input_count);
  assert.equal(dV1.kept_count, 1);
  assert.equal(dV1.dropped_count, 1);
  assert.deepEqual(dV1.drop_reasons, dApi.drop_reasons);
});

test("BUG-05: invokeDaytonaInference preserves healthy warming sandbox in KV on 503 warming and 524 timeout", async () => {
  for (const status of [503, 524]) {
    const inferKv = makeMemoryKv();
    await inferKv.put(
      INFER_KV_KEY,
      JSON.stringify({
        sandbox_id: "sbx_warming_ok",
        preview_url: "https://8000-sbx-warming-ok.proxy.daytona.works",
        preview_token: "tok_warm",
        warm_inference: false,
      })
    );

    const origFetch = globalThis.fetch;
    globalThis.fetch = async (url) => {
      const u = String(url);
      if (u === `${DAYTONA_DEFAULT_API_URL}/sandbox/sbx_warming_ok`) {
        return new Response(
          JSON.stringify({ id: "sbx_warming_ok", state: "started", labels: { project: "prosode-prod" } }),
          { status: 200 }
        );
      }
      if (u === "https://8000-sbx-warming-ok.proxy.daytona.works/health") {
        return new Response(JSON.stringify({ ok: true, ready: true }), { status: 200 });
      }
      if (u === "https://8000-sbx-warming-ok.proxy.daytona.works/infer") {
        if (status === 503) {
          return new Response(
            JSON.stringify({ warming: true, detail: "Model weights are still loading. Retry in ~15 seconds." }),
            { status: 503 }
          );
        }
        return new Response("Cloudflare 524 Origin Timeout", { status: 524 });
      }
      throw new Error(`Unexpected fetch (${status}): ${u}`);
    };

    try {
      const env = {
        DAYTONA_API_KEY: "dtn_live_key",
        PROSODE_INTERNAL_SECRET: "sec_1",
        WARM_INFERENCE: "false",
        INFER_SANDBOX: inferKv,
      };
      const res = await invokeDaytonaInference(env, { voice_id: "voc_1", source_text: "Shipped v2." });
      assert.equal(res.ok, false);
      assert.equal(res.warming, true);
      assert.equal(res.status, 503);
      assert.equal(res.sandboxId, "sbx_warming_ok");
      assert.ok(!/daytona/i.test(res.error), "User-facing warming error must not leak internal provider name");
      // Healthy warming sandbox MUST remain cached in KV!
      const kvAfter = JSON.parse(await inferKv.get(INFER_KV_KEY));
      assert.equal(kvAfter.sandbox_id, "sbx_warming_ok");
    } finally {
      globalThis.fetch = origFetch;
    }
  }
});

test("staging isolation: DAYTONA_PROJECT_LABEL & R2_RUNTIME_PREFIX isolate staging sandboxes and R2 runtime scripts from prod", async () => {
  assert.equal(getProsodeProjectLabel({}), "prosode-prod");
  assert.equal(getProsodeProjectLabel({ DAYTONA_PROJECT_LABEL: "prosode-staging" }), "prosode-staging");
  assert.equal(getRuntimeR2Prefix({}), "runtime");
  assert.equal(getRuntimeR2Prefix({ R2_RUNTIME_PREFIX: "/runtime-staging/" }), "runtime-staging");

  const stagingEnvBase = {
    DAYTONA_API_KEY: "dtn_staging_key",
    DAYTONA_PROJECT_LABEL: "prosode-staging",
    R2_RUNTIME_PREFIX: "runtime-staging",
    PROSODE_INTERNAL_SECRET: "sec_staging",
  };

  const trainPayload = buildTrainingSandboxPayload(
    stagingEnvBase,
    { job_id: "job_stg_1", voice_id: "voc_stg_1", samples_r2_key: "samples/stg/train.jsonl" },
    "H100"
  );
  assert.equal(trainPayload.labels.project, "prosode-staging");

  const inferPayload = buildInferenceSandboxPayload(stagingEnvBase, "L40S");
  assert.equal(inferPayload.labels.project, "prosode-staging");

  // Staging deleteSandboxById MUST refuse to delete a prosode-prod sandbox, and allow deleting prosode-staging
  const deletedIds = [];
  const uploadedR2Keys = [];
  const origFetch = globalThis.fetch;
  globalThis.fetch = async (url, init = {}) => {
    const u = String(url);
    if (u === `${DAYTONA_DEFAULT_API_URL}/sandbox/sbx_prod_1` && (!init.method || init.method === "GET")) {
      return new Response(
        JSON.stringify({ id: "sbx_prod_1", state: "started", labels: { project: "prosode-prod", role: "infer" } }),
        { status: 200 }
      );
    }
    if (u === `${DAYTONA_DEFAULT_API_URL}/sandbox/sbx_stg_1` && (!init.method || init.method === "GET")) {
      return new Response(
        JSON.stringify({ id: "sbx_stg_1", state: "started", labels: { project: "prosode-staging", role: "train" } }),
        { status: 200 }
      );
    }
    if (u.startsWith(`${DAYTONA_DEFAULT_API_URL}/sandbox/`) && init.method === "DELETE") {
      deletedIds.push(u.split("/").pop());
      return new Response(null, { status: 204 });
    }
    if (u === `${DAYTONA_DEFAULT_API_URL}/sandbox` && init.method === "POST") {
      const parsed = JSON.parse(init.body);
      assert.equal(parsed.labels.project, "prosode-staging");
      return new Response(
        JSON.stringify({
          id: "sbx_stg_infer_new",
          state: "started",
          toolboxProxyUrl: "https://proxy.daytona.io/toolbox",
          labels: parsed.labels,
        }),
        { status: 200 }
      );
    }
    if (u === `${DAYTONA_DEFAULT_API_URL}/sandbox/sbx_stg_infer_new/ports/8000/preview-url`) {
      return new Response(
        JSON.stringify({ url: "https://8000-sbx-stg-infer.proxy.daytona.works", token: "tok_stg" }),
        { status: 200 }
      );
    }
    if (u.startsWith("https://proxy.daytona.io/toolbox/sbx_stg_infer_new/files/upload-v2")) {
      return new Response(JSON.stringify({ ok: true }), { status: 200 });
    }
    if (u.startsWith("https://proxy.daytona.io/toolbox/sbx_stg_infer_new/process/session")) {
      return new Response(JSON.stringify({ ok: true }), { status: 200 });
    }
    if (u === "https://8000-sbx-stg-infer.proxy.daytona.works/health") {
      return new Response(JSON.stringify({ ok: true, ready: true }), { status: 200 });
    }
    if (u === "https://8000-sbx-stg-infer.proxy.daytona.works/infer") {
      return new Response(JSON.stringify({ text: "Staging reply.", usage: { prompt_tokens: 10, completion_tokens: 4 } }), { status: 200 });
    }
    throw new Error(`Unexpected fetch in staging isolation test: ${init.method || "GET"} ${u}`);
  };

  try {
    const skipProd = await deleteSandboxById(stagingEnvBase, "sbx_prod_1");
    assert.equal(skipProd.ok, false);
    assert.equal(skipProd.skipped, "foreign_project");
    assert.deepEqual(deletedIds, []);

    const delStaging = await deleteSandboxById(stagingEnvBase, "sbx_stg_1");
    assert.equal(delStaging.ok, true);
    assert.deepEqual(deletedIds, ["sbx_stg_1"]);

    // Staging ensureInferenceSandbox MUST ignore a prosode-prod cached sandbox in KV and pull scripts from runtime-staging/
    const inferKv = makeMemoryKv();
    await inferKv.put(
      INFER_KV_KEY,
      JSON.stringify({
        sandbox_id: "sbx_prod_1",
        preview_url: "https://8000-sbx-prod-1.proxy.daytona.works",
        preview_token: "tok_prod",
        warm_inference: false,
      })
    );
    const baseR2 = makeMemoryR2({
      "runtime/cleanroom.py": "# prod cleanroom",
      "runtime/daytona_infer_server.py": "# prod infer",
      "runtime-staging/cleanroom.py": "# staging cleanroom",
      "runtime-staging/daytona_infer_server.py": "# staging infer",
    });
    const trackedR2 = {
      ...baseR2,
      async get(k) {
        uploadedR2Keys.push(k);
        return baseR2.get(k);
      },
    };
    const res = await invokeDaytonaInference(
      { ...stagingEnvBase, INFER_SANDBOX: inferKv, ADAPTERS: trackedR2 },
      { voice_id: "voc_stg_1", facts: "- staging check" }
    );
    assert.equal(res.ok, true);
    assert.equal(res.sandboxId, "sbx_stg_infer_new");
    assert.ok(uploadedR2Keys.includes("runtime-staging/cleanroom.py"));
    assert.ok(uploadedR2Keys.includes("runtime-staging/daytona_infer_server.py"));
    assert.ok(!uploadedR2Keys.some((k) => k.startsWith("runtime/")));
  } finally {
    globalThis.fetch = origFetch;
  }
});

test("FastAPI 422 detail array errors format cleanly (never '[object Object]')", async () => {
  const inferKv = makeMemoryKv();
  await inferKv.put(
    INFER_KV_KEY,
    JSON.stringify({
      sandbox_id: "sbx_422_test",
      preview_url: "https://8000-sbx-422.proxy.daytona.works",
      preview_token: "tok_422",
      warm_inference: false,
    })
  );
  const origFetch = globalThis.fetch;
  globalThis.fetch = async (url) => {
    const u = String(url);
    if (u === `${DAYTONA_DEFAULT_API_URL}/sandbox/sbx_422_test`) {
      return new Response(
        JSON.stringify({ id: "sbx_422_test", state: "started", labels: { project: "prosode-prod" } }),
        { status: 200 }
      );
    }
    if (u === "https://8000-sbx-422.proxy.daytona.works/health") {
      return new Response(JSON.stringify({ ok: true, ready: true }), { status: 200 });
    }
    if (u === "https://8000-sbx-422.proxy.daytona.works/infer") {
      return new Response(
        JSON.stringify({
          detail: [
            {
              type: "string_too_long",
              loc: ["body", "voice_description"],
              msg: "String should have at most 2000 characters",
            },
          ],
        }),
        { status: 422 }
      );
    }
    throw new Error(`Unexpected fetch: ${u}`);
  };
  try {
    const res = await invokeDaytonaInference(
      { DAYTONA_API_KEY: "dtn_key", PROSODE_INTERNAL_SECRET: "sec_1", INFER_SANDBOX: inferKv },
      { voice_id: "voc_1", source_text: "Test." }
    );
    assert.equal(res.ok, false);
    assert.equal(res.status, 422);
    assert.ok(!String(res.error).includes("[object Object]"));
    assert.match(res.error, /voice_description: String should have at most 2000 characters/);
  } finally {
    globalThis.fetch = origFetch;
  }
});

test("Long-form article rules in /SKILL.md, /llms.txt, and MCP instructions + markdown table warning on /v1/draft", async () => {
  const envBase = { PUBLIC_BASE_URL: "https://prosode.dev" };
  const llmsText = await (await worker.fetch(new Request("https://prosode.dev/llms.txt"), envBase, {})).text();
  assert.ok(llmsText.includes("markdown tables"));
  assert.ok(llmsText.includes("return_candidates: 4"));

  const skillText = await (await worker.fetch(new Request("https://prosode.dev/SKILL.md"), envBase, {})).text();
  assert.ok(skillText.includes("Long-form articles"));
  assert.ok(skillText.includes("markdown tables"));
  assert.ok(skillText.includes("duplicate parallel retries"));

  const { MCP_SERVER_INSTRUCTIONS } = await import("./src/mcp.js");
  assert.ok(MCP_SERVER_INSTRUCTIONS.includes("markdown tables"));
  assert.ok(MCP_SERVER_INSTRUCTIONS.includes("duplicate parallel"));

  // Verify POST /v1/draft emits markdown_table_or_code_detected warning when a pipe table is sent
  const origFetch = globalThis.fetch;
  const inferKv = makeMemoryKv();
  await inferKv.put(
    INFER_KV_KEY,
    JSON.stringify({
      sandbox_id: "sbx_tbl_warn",
      preview_url: "https://8000-sbx-tbl.proxy.daytona.works",
      preview_token: "tok_tbl",
      warm_inference: false,
    })
  );
  globalThis.fetch = async (url) => {
    const u = String(url);
    if (u === `${DAYTONA_DEFAULT_API_URL}/sandbox/sbx_tbl_warn`) {
      return new Response(
        JSON.stringify({ id: "sbx_tbl_warn", state: "started", labels: { project: "prosode-prod" } }),
        { status: 200 }
      );
    }
    if (u === "https://8000-sbx-tbl.proxy.daytona.works/health") {
      return new Response(JSON.stringify({ ok: true, ready: true }), { status: 200 });
    }
    if (u === "https://8000-sbx-tbl.proxy.daytona.works/infer") {
      return new Response(
        JSON.stringify({
          text: "Free costs $0 and Pro costs $10.",
          usage: { prompt_tokens: 40, completion_tokens: 15, total_tokens: 55 },
          faithfulness: { anchor_recall: 1.0, zero_hallucination: true, issues: [] },
        }),
        { status: 200, headers: { "Content-Type": "application/json" } }
      );
    }
    throw new Error(`Unexpected fetch: ${u}`);
  };
  try {
    const { sha256Hex } = await import("./src/auth.js");
    const rawKey = "prs_live_table_warn_test_key_000001";
    const keyHash = await sha256Hex(rawKey);
    const db = {
      prepare(sql) {
        return {
          bind(...params) {
            return {
              async first() {
                if (sql.includes("FROM api_keys")) {
                  return {
                    key_id: "key_tbl",
                    key_name: "test",
                    revoked_at: null,
                    user_id: "usr_tbl",
                    clerk_user_id: "clerk_tbl",
                    email: "tbl@test.dev",
                    stripe_customer_id: null,
                    free_voice_used: 1,
                    credit_balance_micros: 1000000,
                    user_created_at: "2026-12-18 00:00:00",
                  };
                }
                if (sql.includes("FROM voices")) {
                  return {
                    id: "voc_tbl",
                    user_id: "usr_tbl",
                    slug: "type_blog",
                    display_name: "Type Blog",
                    context_type: "article",
                    status: "ready",
                    generation: 2,
                    r2_adapter_key: "adapters/usr_tbl/voc_tbl/adapter_gen2.tar.gz",
                    voice_description: "Direct B2B blog.",
                  };
                }
                if (sql.includes("FROM users")) {
                  return { id: "usr_tbl", email: "tbl@test.dev", credit_balance_micros: 1000000, created_at: "2026-12-18 00:00:00" };
                }
                return null;
              },
              async run() {
                return { meta: { changes: 1 } };
              },
            };
          },
        };
      },
      async batch() {
        return [{ meta: { changes: 1 } }, { meta: { changes: 1 } }];
      },
    };
    const env = {
      DB: db,
      INFER_SANDBOX: inferKv,
      DAYTONA_API_KEY: "dtn_key",
      PROSODE_INTERNAL_SECRET: "sec_tbl",
      PUBLIC_BASE_URL: "https://prosode.dev",
    };

    const tableRes = await worker.fetch(
      new Request("https://prosode.dev/v1/draft", {
        method: "POST",
        headers: { Authorization: `Bearer ${rawKey}`, "Content-Type": "application/json" },
        body: JSON.stringify({
          model: "type_blog",
          source_text: "| Plan | Price |\n|---|---|\n| Free | $0 |\n| Pro | $10 |",
        }),
      }),
      env,
      { waitUntil() {} }
    );
    assert.equal(tableRes.status, 200);
    const tableBody = await tableRes.json();
    assert.ok(
      Array.isArray(tableBody.warnings) &&
        tableBody.warnings.some((w) => w.includes("markdown_table_or_code_detected")),
      `Expected markdown_table_or_code_detected warning, got ${JSON.stringify(tableBody.warnings)}`
    );

    const proseRes = await worker.fetch(
      new Request("https://prosode.dev/v1/draft", {
        method: "POST",
        headers: { Authorization: `Bearer ${rawKey}`, "Content-Type": "application/json" },
        body: JSON.stringify({
          model: "type_blog",
          source_text: "Free costs $0 and Pro costs $10.",
        }),
      }),
      env,
      { waitUntil() {} }
    );
    assert.equal(proseRes.status, 200);
    const proseBody = await proseRes.json();
    assert.equal(proseBody.warnings, undefined, "Clean prose must not emit markdown table warning");
    assert.ok(keyHash.length === 64);
  } finally {
    globalThis.fetch = origFetch;
  }
});

test("Spot -> On-Demand -> fallback snapshot failover ladder & 1m auto-stop + vLLM env forwarding", async () => {
  const origFetch = globalThis.fetch;
  const createBodies = [];
  let execCmd = "";
  globalThis.fetch = async (url, opts = {}) => {
    const u = String(url);
    if (u.endsWith("/sandbox") && opts.method === "POST") {
      const body = JSON.parse(opts.body);
      createBodies.push({ snapshot: body.snapshot || null, spot: body.spot, autoStop: body.autoStopInterval });
      // Fail attempt 1 (primary Spot) and attempt 2 (primary OD) -> succeed on attempt 3 (fallback Spot)!
      if (createBodies.length <= 2) {
        return new Response(JSON.stringify({ message: "No GPU capacity" }), { status: 503 });
      }
      return new Response(
        JSON.stringify({
          id: "sbx_fb_spot",
          state: "started",
          snapshot: body.snapshot,
          toolboxProxyUrl: "https://tb.daytona.test",
        }),
        { status: 200 }
      );
    }
    if (u.includes("/ports/8000/preview-url")) {
      return new Response(JSON.stringify({ url: "https://prev.daytona.test", token: "tok_fb" }), { status: 200 });
    }
    if (u.includes("/files/upload-v2") || u.includes("/process/session")) {
      if (u.endsWith("/exec")) {
        execCmd = JSON.parse(opts.body).command || "";
      }
      return new Response(JSON.stringify({ ok: true }), { status: 200 });
    }
    if (u.startsWith("https://prev.daytona.test/health")) {
      if (!execCmd) return new Response("starting", { status: 502 });
      return new Response(JSON.stringify({ ok: true, ready: true, backend: "vllm" }), { status: 200 });
    }
    if (u.startsWith("https://prev.daytona.test/infer")) {
      return new Response(JSON.stringify({ text: "Clean fallback draft.", usage: { input_tokens: 10, output_tokens: 20 } }), { status: 200 });
    }
    return new Response("not found", { status: 404 });
  };

  try {
    const env = {
      DAYTONA_API_KEY: "dtn_key",
      PROSODE_INTERNAL_SECRET: "sec_fb",
      DAYTONA_INFER_SNAPSHOT: "prosode-infer-v6-l40s",
      DAYTONA_INFER_FALLBACK_SNAPSHOT: "prosode-infer-v5",
      DAYTONA_INFER_SPOT: "true",
      DAYTONA_INFER_AUTO_STOP_MIN: "1",
      VLLM_MAX_NUM_BATCHED_TOKENS: "4096",
      INFER_SANDBOX: makeMemoryKv(),
      ADAPTERS: makeMemoryR2({
        "runtime/cleanroom.py": "# cr",
        "runtime/daytona_infer_server.py": "# srv",
      }),
    };
    const res = await invokeDaytonaInference(env, { voice_id: "voc_fb", facts: "test" });
    assert.equal(res.ok, true);
    assert.equal(res.data?.text, "Clean fallback draft.");
    assert.deepEqual(createBodies, [
      { snapshot: "prosode-infer-v6-l40s", spot: true, autoStop: 1 },
      { snapshot: "prosode-infer-v6-l40s", spot: false, autoStop: 1 },
      { snapshot: "prosode-infer-v5", spot: true, autoStop: 1 },
    ]);
    assert.match(execCmd, /DAYTONA_AUTO_STOP_INTERVAL='1'/);
    assert.match(execCmd, /VLLM_MAX_NUM_BATCHED_TOKENS='4096'/);
  } finally {
    globalThis.fetch = origFetch;
  }
});

test("3-tier grandfather pricing ($0.40/$1.50 -> $1.20/$4.50 -> $3.00/$10.00) & $3.00 starter credits", async () => {
  const env = {
    INPUT_PRICE_PER_M_CENTS: "300",
    OUTPUT_PRICE_PER_M_CENTS: "1000",
    STARTER_CREDIT_MICROS: "3000000",
    LEGACY_V2_PRICING_CUTOFF: "2026-12-25 07:00:00",
    LEGACY_V2_INPUT_PRICE_PER_M_CENTS: "120",
    LEGACY_V2_OUTPUT_PRICE_PER_M_CENTS: "450",
    LEGACY_PRICING_CUTOFF: "2026-12-09 22:45:00",
    LEGACY_INPUT_PRICE_PER_M_CENTS: "40",
    LEGACY_OUTPUT_PRICE_PER_M_CENTS: "150",
  };

  // Public /api/config reflects new standard $3/$10 and $3 starter credits
  const cfgRes = await worker.fetch(new Request("https://prosode.dev/api/config"), env, { waitUntil() {} });
  assert.equal(cfgRes.status, 200);
  const cfg = await cfgRes.json();
  assert.equal(cfg.input_price_per_m_cents, 300);
  assert.equal(cfg.output_price_per_m_cents, 1000);
  assert.equal(cfg.starter_credit_cents, 300);
  assert.equal(cfg.starter_credit_micros, 3000000);

  // Cohort 0: pre-Dec 9 user stays on $0.40 / $1.50
  const uLegacy1 = { id: "u1", created_at: "2026-12-08 12:00:00" };
  assert.equal(getUserPricingTier(uLegacy1, env), "legacy");
  assert.equal(isGrandfatheredUser(uLegacy1, env), true);
  assert.equal(getPricingConfig(env, uLegacy1).inputPricePerMCents, 40);
  assert.equal(getPricingConfig(env, uLegacy1).outputPricePerMCents, 150);
  assert.equal(calculateCostMicros(1_000_000, 1_000_000, env, uLegacy1), 1_900_000);

  // Cohort 1: Dec 9 - Dec 25 user stays grandfathered on $1.20 / $4.50
  const uLegacy2 = { id: "u2", created_at: "2026-12-20 18:30:00" };
  assert.equal(getUserPricingTier(uLegacy2, env), "legacy_v2");
  assert.equal(isGrandfatheredUser(uLegacy2, env), true);
  assert.equal(getPricingConfig(env, uLegacy2).inputPricePerMCents, 120);
  assert.equal(getPricingConfig(env, uLegacy2).outputPricePerMCents, 450);
  assert.equal(calculateCostMicros(1_000_000, 1_000_000, env, uLegacy2), 5_700_000);

  // New user post-cutoff gets $3.00 / $10.00
  const uNew = { id: "u3", created_at: "2026-12-25 07:05:00" };
  assert.equal(getUserPricingTier(uNew, env), "standard");
  assert.equal(isGrandfatheredUser(uNew, env), false);
  assert.equal(getPricingConfig(env, uNew).inputPricePerMCents, 300);
  assert.equal(getPricingConfig(env, uNew).outputPricePerMCents, 1000);
  assert.equal(calculateCostMicros(1_000_000, 1_000_000, env, uNew), 13_000_000);

  // Explicit STARTER_CREDIT_MICROS="0" still yields 0 (not overwritten by default)
  assert.equal(getPricingConfig({ STARTER_CREDIT_MICROS: "0" }).starterCreditMicros, 0);
  assert.equal(getPricingConfig({}).starterCreditMicros, 3_000_000);

  // Exact boundary check: cutoff - 1s -> legacy_v2 ($1.20/$4.50), exact cutoff -> standard ($3/$10), cutoff + 1s -> standard ($3/$10)
  const uBefore = { id: "u_bef", created_at: "2026-12-25 06:59:59" };
  const uExact = { id: "u_at", created_at: "2026-12-25 07:00:00" };
  const uAfter = { id: "u_aft", created_at: "2026-12-25 07:00:01" };
  assert.equal(getUserPricingTier(uBefore, env), "legacy_v2");
  assert.equal(calculateCostMicros(100_000, 100_000, env, uBefore), 570_000);
  assert.equal(getUserPricingTier(uExact, env), "standard");
  assert.equal(calculateCostMicros(100_000, 100_000, env, uExact), 1_300_000);
  assert.equal(getUserPricingTier(uAfter, env), "standard");
  assert.equal(calculateCostMicros(100_000, 100_000, env, uAfter), 1_300_000);

  // Authenticated /api/me boundary check through Worker fetch across cutoff - 1s, exact cutoff, and cutoff + 1s
  const boundaryUsers = [
    { key: "prs_live_b1", id: "u_bef", email: "bef@test.dev", created_at: "2026-12-25 06:59:59", expTier: "legacy_v2", expIn: 120, expOut: 450, expLeg: true },
    { key: "prs_live_b2", id: "u_at", email: "at@test.dev", created_at: "2026-12-25 07:00:00", expTier: "standard", expIn: 300, expOut: 1000, expLeg: false },
    { key: "prs_live_b3", id: "u_aft", email: "aft@test.dev", created_at: "2026-12-25 07:00:01", expTier: "standard", expIn: 300, expOut: 1000, expLeg: false },
  ];
  const hashToUser = new Map();
  for (const bu of boundaryUsers) {
    const dig = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(bu.key));
    const h = [...new Uint8Array(dig)].map((b) => b.toString(16).padStart(2, "0")).join("");
    hashToUser.set(h, bu);
  }
  const boundaryEnv = {
    ...env,
    DB: {
      prepare(sql) {
        return {
          bind(...args) {
            return {
              async first() {
                if (sql.includes("FROM api_keys")) {
                  const u = hashToUser.get(args[0]);
                  if (!u) return null;
                  return {
                    key_id: `k_${u.id}`,
                    user_id: u.id,
                    email: u.email,
                    free_voice_used: 0,
                    credit_balance_micros: 3_000_000,
                    created_at: u.created_at,
                  };
                }
                if (sql.includes("FROM voices")) return { total: 0, ready: 0 };
                if (sql.includes("FROM usage_events")) return { requests: 0, input_tokens: 0, output_tokens: 0, cost_micros: 0 };
                return null;
              },
              async run() {
                return { success: true, meta: { changes: 1 } };
              },
              async all() {
                return { results: [] };
              },
            };
          },
        };
      },
    },
  };
  for (const bu of boundaryUsers) {
    const r = await worker.fetch(
      new Request("https://prosode.dev/api/me", { headers: { Authorization: `Bearer ${bu.key}` } }),
      boundaryEnv,
      { waitUntil() {} }
    );
    assert.equal(r.status, 200);
    const body = await r.json();
    assert.equal(body.pricing.tier, bu.expTier, `Wrong tier for ${bu.created_at}`);
    assert.equal(body.pricing.legacy_grandfathered, bu.expLeg);
    assert.equal(body.pricing.input_price_per_m_cents, bu.expIn);
    assert.equal(body.pricing.output_price_per_m_cents, bu.expOut);
  }

  // Programmatic sync check: published terms.html cutoff MUST match wrangler config & integrations.js default
  const siteDir = path.dirname(fileURLToPath(import.meta.url));
  const wranglerPath = fs.existsSync(path.join(siteDir, "wrangler.jsonc"))
    ? path.join(siteDir, "wrangler.jsonc")
    : path.join(siteDir, "wrangler.example.jsonc");
  const wranglerCfg = JSON.parse(fs.readFileSync(wranglerPath, "utf8"));
  const termsHtml = fs.readFileSync(path.join(siteDir, "public", "terms.html"), "utf8");
  const prodCutoff = wranglerCfg.vars.LEGACY_V2_PRICING_CUTOFF;
  assert.equal(prodCutoff, "2026-12-25 07:00:00");
  assert.equal(wranglerCfg.vars.INPUT_PRICE_PER_M_CENTS, "300");
  assert.equal(wranglerCfg.vars.OUTPUT_PRICE_PER_M_CENTS, "1000");
  assert.equal(wranglerCfg.vars.STARTER_CREDIT_MICROS, "3000000");
  assert.equal(wranglerCfg.vars.DAYTONA_INFER_SNAPSHOT, "prosode-infer-v8-l40s-fp8");
  assert.equal(wranglerCfg.vars.DAYTONA_INFER_FALLBACK_SNAPSHOT, "prosode-infer-v8-h100-fp8");
  assert.equal(
    wranglerCfg.vars.DAYTONA_INFER_FALLBACK_SNAPSHOTS,
    "prosode-infer-v8-h100-fp8,prosode-infer-v7-l40s-fp8,prosode-infer-v5"
  );
  assert.equal(wranglerCfg.vars.DAYTONA_INFER_SPOT_FIRST_LADDER, "true");
  assert.equal(wranglerCfg.vars.DAYTONA_HEAVY_INFER_SNAPSHOT, "prosode-heavy-infer-v3-pro6000");
  assert.equal(wranglerCfg.vars.DAYTONA_HEAVY_INFER_FALLBACK_SNAPSHOT, "prosode-heavy-infer-v2-h100");
  assert.equal(wranglerCfg.vars.DAYTONA_HEAVY_INFER_SPOT_FIRST_LADDER, "true");
  assert.equal(wranglerCfg.observability?.enabled, true);
  assert.equal(wranglerCfg.vars.DAYTONA_INFER_SPOT, "true");
  assert.equal(wranglerCfg.vars.DAYTONA_TRAIN_SPOT, "true");
  assert.equal(wranglerCfg.vars.DAYTONA_HEAVY_INFER_SPOT, "true");
  assert.equal(wranglerCfg.vars.DAYTONA_INFER_AUTO_STOP_MIN, "5");
  assert.equal(wranglerCfg.vars.DAYTONA_HEAVY_AUTO_STOP_MIN, "5");
  assert.equal(wranglerCfg.vars.VLLM_ENABLE_V1_MULTIPROCESSING, "0");
  assert.ok(!wranglerCfg.vars.HF_HUB_DISABLE_XET || wranglerCfg.vars.HF_HUB_DISABLE_XET === "0");
  if (wranglerCfg.env?.staging) {
    assert.equal(wranglerCfg.env.staging.vars.LEGACY_V2_PRICING_CUTOFF, prodCutoff);
    assert.equal(wranglerCfg.env.staging.observability?.enabled, true);
    assert.equal(wranglerCfg.env.staging.vars.DAYTONA_INFER_SNAPSHOT, "prosode-infer-v8-l40s-fp8");
    assert.equal(wranglerCfg.env.staging.vars.DAYTONA_INFER_FALLBACK_SNAPSHOT, "prosode-infer-v8-h100-fp8");
    assert.equal(
      wranglerCfg.env.staging.vars.DAYTONA_INFER_FALLBACK_SNAPSHOTS,
      "prosode-infer-v8-h100-fp8,prosode-infer-v7-l40s-fp8,prosode-infer-v5"
    );
    assert.equal(wranglerCfg.env.staging.vars.DAYTONA_INFER_SPOT_FIRST_LADDER, "true");
    assert.equal(wranglerCfg.env.staging.vars.DAYTONA_HEAVY_INFER_SNAPSHOT, "prosode-heavy-infer-v3-pro6000");
    assert.equal(wranglerCfg.env.staging.vars.DAYTONA_HEAVY_INFER_FALLBACK_SNAPSHOT, "prosode-heavy-infer-v2-h100");
    assert.equal(wranglerCfg.env.staging.vars.DAYTONA_HEAVY_INFER_SPOT_FIRST_LADDER, "true");
    assert.equal(wranglerCfg.env.staging.vars.DAYTONA_INFER_SPOT, "true");
    assert.equal(wranglerCfg.env.staging.vars.DAYTONA_TRAIN_SPOT, "true");
    assert.equal(wranglerCfg.env.staging.vars.DAYTONA_HEAVY_INFER_SPOT, "true");
    assert.equal(wranglerCfg.env.staging.vars.DAYTONA_INFER_AUTO_STOP_MIN, "5");
    assert.equal(wranglerCfg.env.staging.vars.DAYTONA_HEAVY_AUTO_STOP_MIN, "5");
    assert.ok(!wranglerCfg.env.staging.vars.HF_HUB_DISABLE_XET || wranglerCfg.env.staging.vars.HF_HUB_DISABLE_XET === "0");
  }
  assert.ok(
    termsHtml.includes("December 25, 2026 07:00 UTC"),
    "terms.html must match LEGACY_V2_PRICING_CUTOFF (2026-12-25 07:00:00 UTC)"
  );
});

test("Bounded post-allocation recovery: v7 startup_error reaps v7, trips cooldown, and completes draft via v6", async () => {
  const origFetch = globalThis.fetch;
  const created = [];
  const deleted = [];
  let seq = 0;

  globalThis.fetch = async (url, init = {}) => {
    const u = String(url);
    const m = String(init.method || "GET").toUpperCase();
    if (u === `${DAYTONA_DEFAULT_API_URL}/sandbox` && m === "POST") {
      const body = JSON.parse(init.body || "{}");
      seq += 1;
      const id = body.snapshot === "prosode-infer-v7-l40s-fp8" ? `sbx_v7_${seq}` : `sbx_v6_${seq}`;
      created.push({ id, snapshot: body.snapshot, spot: body.spot });
      return new Response(
        JSON.stringify({ id, state: "started", snapshot: body.snapshot, toolboxProxyUrl: "https://tb.test" }),
        { status: 200 }
      );
    }
    if (u.startsWith(`${DAYTONA_DEFAULT_API_URL}/sandbox/`) && m === "GET" && !u.includes("/ports/")) {
      const sid = u.split("/").pop();
      return new Response(
        JSON.stringify({ id: sid, state: "started", labels: { project: "prosode-prod" } }),
        { status: 200 }
      );
    }
    if (u.startsWith(`${DAYTONA_DEFAULT_API_URL}/sandbox/`) && m === "DELETE") {
      deleted.push(u.split("/").pop());
      return new Response(JSON.stringify({ ok: true }), { status: 200 });
    }
    if (u.includes("/ports/8000/preview-url")) {
      const sid = u.split("/sandbox/")[1].split("/")[0];
      return new Response(JSON.stringify({ url: `https://${sid}.preview.test`, token: "tok" }), { status: 200 });
    }
    if (u.startsWith("https://sbx_v7_") && u.endsWith("/health")) {
      return new Response(
        JSON.stringify({ ok: true, ready: false, startup_error: "RuntimeError: FP8 kernel init failed" }),
        { status: 200 }
      );
    }
    if (u.startsWith("https://sbx_v6_") && u.endsWith("/health")) {
      return new Response(JSON.stringify({ ok: true, ready: true }), { status: 200 });
    }
    if (u.startsWith("https://tb.test/")) {
      return new Response(JSON.stringify({ ok: true }), { status: 200 });
    }
    if (u.startsWith("https://sbx_v6_") && u.endsWith("/infer")) {
      return new Response(
        JSON.stringify({ text: "Recovered cleanly on v6-l40s.", usage: { input_tokens: 12, output_tokens: 18 } }),
        { status: 200 }
      );
    }
    return new Response("not found", { status: 404 });
  };

  try {
    const kv = makeMemoryKv();
    const env = {
      DAYTONA_API_KEY: "dtn_key",
      PROSODE_INTERNAL_SECRET: "sec_recover",
      DAYTONA_INFER_SNAPSHOT: "prosode-infer-v7-l40s-fp8",
      DAYTONA_INFER_FALLBACK_SNAPSHOT: "prosode-infer-v6-l40s",
      DAYTONA_INFER_SPOT: "true",
      DAYTONA_INFER_AUTO_STOP_MIN: "1",
      DAYTONA_AUTOBOOT_GRACE_MS: "50",
      DAYTONA_HEALTH_POLL_MS: "50",
      DAYTONA_PRIMARY_BOOT_FAIL_MS: "500",
      DAYTONA_PRIMARY_COOLDOWN_SEC: "600",
      INFER_SANDBOX: kv,
      ADAPTERS: makeMemoryR2({
        "runtime/cleanroom.py": "# cr",
        "runtime/daytona_infer_server.py": "# srv",
      }),
    };

    const res1 = await invokeDaytonaInference(env, { voice_id: "voc_rec", facts: "test" });
    assert.equal(res1.ok, true);
    assert.equal(res1.data?.text, "Recovered cleanly on v6-l40s.");
    assert.deepEqual(created.map((c) => c.snapshot), ["prosode-infer-v7-l40s-fp8", "prosode-infer-v6-l40s"]);
    assert.ok(deleted.includes("sbx_v7_1"), "Broken v7 sandbox must be reaped");
    const cd = JSON.parse(await kv.get(INFER_PRIMARY_COOLDOWN_KV_KEY));
    assert.equal(cd.primary, "prosode-infer-v7-l40s-fp8");
    assert.equal(cd.fallback, "prosode-infer-v6-l40s");
    assert.equal(cd.reason, "server_startup_error");

    await kv.put(INFER_KV_KEY, "");
    const res2 = await invokeDaytonaInference(env, { voice_id: "voc_rec", facts: "test 2" });
    assert.equal(res2.ok, true);
    assert.equal(created.length, 3);
    assert.equal(created[2].snapshot, "prosode-infer-v6-l40s");
  } finally {
    globalThis.fetch = origFetch;
  }
});

test("Bounded post-allocation recovery: v7 toolbox launch exception trips cooldown and fails over immediately to v6", async () => {
  const origFetch = globalThis.fetch;
  const created = [];
  const deleted = [];
  let seq = 0;

  globalThis.fetch = async (url, init = {}) => {
    const u = String(url);
    const m = String(init.method || "GET").toUpperCase();
    if (u === `${DAYTONA_DEFAULT_API_URL}/sandbox` && m === "POST") {
      const body = JSON.parse(init.body || "{}");
      seq += 1;
      const id = body.snapshot === "prosode-infer-v7-l40s-fp8" ? `sbx_v7l_${seq}` : `sbx_v6l_${seq}`;
      created.push({ id, snapshot: body.snapshot });
      return new Response(
        JSON.stringify({ id, state: "started", snapshot: body.snapshot, toolboxProxyUrl: "https://tb.test" }),
        { status: 200 }
      );
    }
    if (u.startsWith(`${DAYTONA_DEFAULT_API_URL}/sandbox/`) && m === "GET" && !u.includes("/ports/")) {
      const sid = u.split("/").pop();
      return new Response(
        JSON.stringify({ id: sid, state: "started", labels: { project: "prosode-prod" } }),
        { status: 200 }
      );
    }
    if (u.startsWith(`${DAYTONA_DEFAULT_API_URL}/sandbox/`) && m === "DELETE") {
      deleted.push(u.split("/").pop());
      return new Response(JSON.stringify({ ok: true }), { status: 200 });
    }
    if (u.includes("/ports/8000/preview-url")) {
      const sid = u.split("/sandbox/")[1].split("/")[0];
      return new Response(JSON.stringify({ url: `https://${sid}.preview.test`, token: "tok" }), { status: 200 });
    }
    if (u.startsWith("https://sbx_v7l_") && u.endsWith("/health")) {
      return new Response("502 bad gateway", { status: 502 });
    }
    if (u.startsWith("https://tb.test/sbx_v7l_")) {
      return new Response("toolbox crashed", { status: 500 });
    }
    if (u.startsWith("https://tb.test/sbx_v6l_")) {
      return new Response(JSON.stringify({ ok: true }), { status: 200 });
    }
    if (u.startsWith("https://sbx_v6l_") && u.endsWith("/health")) {
      return new Response(JSON.stringify({ ok: true, ready: true }), { status: 200 });
    }
    if (u.startsWith("https://sbx_v6l_") && u.endsWith("/infer")) {
      return new Response(JSON.stringify({ text: "Recovered after v7 launch crash.", usage: { input_tokens: 8, output_tokens: 12 } }), { status: 200 });
    }
    return new Response("not found", { status: 404 });
  };

  try {
    const kv = makeMemoryKv();
    const env = {
      DAYTONA_API_KEY: "dtn_key",
      PROSODE_INTERNAL_SECRET: "sec_recover2",
      DAYTONA_INFER_SNAPSHOT: "prosode-infer-v7-l40s-fp8",
      DAYTONA_INFER_FALLBACK_SNAPSHOT: "prosode-infer-v6-l40s",
      DAYTONA_INFER_SPOT: "true",
      DAYTONA_INFER_AUTO_STOP_MIN: "1",
      DAYTONA_AUTOBOOT_GRACE_MS: "50",
      DAYTONA_HEALTH_POLL_MS: "50",
      INFER_SANDBOX: kv,
      ADAPTERS: makeMemoryR2({
        "runtime/cleanroom.py": "# cr",
        "runtime/daytona_infer_server.py": "# srv",
      }),
    };
    const res = await invokeDaytonaInference(env, { voice_id: "voc_rec2", facts: "test" });
    assert.equal(res.ok, true);
    assert.equal(res.data?.text, "Recovered after v7 launch crash.");
    assert.deepEqual(created.map((c) => c.snapshot), ["prosode-infer-v7-l40s-fp8", "prosode-infer-v6-l40s"]);
    assert.ok(deleted.includes("sbx_v7l_1"));
    const cd = JSON.parse(await kv.get(INFER_PRIMARY_COOLDOWN_KV_KEY));
    assert.equal(cd.reason, "server_launch_failed");
  } finally {
    globalThis.fetch = origFetch;
  }
});

test("Bounded post-allocation recovery: silently hung v7 (ok=true, ready=false past timeout) reaps v7 and recovers via v6", async () => {
  const origFetch = globalThis.fetch;
  const created = [];
  const deleted = [];
  const events = [];

  globalThis.fetch = async (url, init = {}) => {
    const u = String(url);
    const m = String(init.method || "GET").toUpperCase();
    if (u === `${DAYTONA_DEFAULT_API_URL}/sandbox/sbx_v7_hung` && m === "GET") {
      return new Response(
        JSON.stringify({ id: "sbx_v7_hung", state: "started", snapshot: "prosode-infer-v7-l40s-fp8", labels: { project: "prosode-prod" } }),
        { status: 200 }
      );
    }
    if (u.startsWith(`${DAYTONA_DEFAULT_API_URL}/sandbox/`) && m === "DELETE") {
      deleted.push(u.split("/").pop());
      return new Response(JSON.stringify({ ok: true }), { status: 200 });
    }
    if (u.includes("/autostop/") && m === "POST") {
      events.push(`autostop:${u.split("/autostop/").pop()}`);
      return new Response(JSON.stringify({ ok: true }), { status: 200 });
    }
    if (u === `${DAYTONA_DEFAULT_API_URL}/sandbox` && m === "POST") {
      const body = JSON.parse(init.body || "{}");
      created.push(body.snapshot);
      return new Response(
        JSON.stringify({ id: "sbx_v6_recovered", state: "started", snapshot: body.snapshot, toolboxProxyUrl: "https://tb.test" }),
        { status: 200 }
      );
    }
    if (u.includes("/ports/8000/preview-url")) {
      return new Response(JSON.stringify({ url: "https://sbx_v6_recovered.preview.test", token: "tok" }), { status: 200 });
    }
    if (u === "https://sbx_v7_hung.preview.test/health") {
      // Silent hang: ok=true, ready=false, NO startup_error
      return new Response(JSON.stringify({ ok: true, ready: false }), { status: 200 });
    }
    if (u === "https://sbx_v6_recovered.preview.test/health") {
      return new Response(JSON.stringify({ ok: true, ready: true }), { status: 200 });
    }
    if (u === "https://sbx_v6_recovered.preview.test/infer") {
      events.push("infer:200");
      return new Response(JSON.stringify({ text: "Recovered from silent v7 hang via v6.", usage: { input_tokens: 10, output_tokens: 14 } }), { status: 200 });
    }
    if (u.startsWith("https://tb.test/")) {
      return new Response(JSON.stringify({ ok: true }), { status: 200 });
    }
    return new Response("not found", { status: 404 });
  };

  try {
    const kv = makeMemoryKv();
    // Seed cached v7 sandbox that has been silently hung in ready=false for >120s
    await kv.put(
      INFER_KV_KEY,
      JSON.stringify({
        sandbox_id: "sbx_v7_hung",
        snapshot: "prosode-infer-v7-l40s-fp8",
        preview_url: "https://sbx_v7_hung.preview.test",
        preview_token: "tok",
        warm_inference: false,
        boot_started_at: new Date(Date.now() - 180_000).toISOString(),
      })
    );
    const env = {
      DAYTONA_API_KEY: "dtn_key",
      PROSODE_INTERNAL_SECRET: "sec_hang",
      DAYTONA_INFER_SNAPSHOT: "prosode-infer-v7-l40s-fp8",
      DAYTONA_INFER_FALLBACK_SNAPSHOT: "prosode-infer-v6-l40s",
      DAYTONA_INFER_SPOT: "true",
      DAYTONA_INFER_AUTO_STOP_MIN: "1",
      DAYTONA_PRIMARY_READY_TIMEOUT_MS: "120000",
      DAYTONA_HEALTH_POLL_MS: "50",
      INFER_SANDBOX: kv,
      ADAPTERS: makeMemoryR2({
        "runtime/cleanroom.py": "# cr",
        "runtime/daytona_infer_server.py": "# srv",
      }),
    };

    const res = await invokeDaytonaInference(env, { voice_id: "voc_hang", facts: "test" });
    assert.equal(res.ok, true);
    assert.equal(res.data?.text, "Recovered from silent v7 hang via v6.");
    assert.ok(deleted.includes("sbx_v7_hung"), "Silently hung v7 sandbox must be reaped");
    assert.deepEqual(created, ["prosode-infer-v6-l40s"]);
    const cd = JSON.parse(await kv.get(INFER_PRIMARY_COOLDOWN_KV_KEY));
    assert.equal(cd.reason, "primary_ready_timeout");
    // Ordered trace proves 4m boot guard -> /infer 200 -> restore 1m auto-stop -> KV guard cleared
    assert.deepEqual(events, ["autostop:4", "infer:200", "autostop:1"]);
    const kvAfter = JSON.parse(await kv.get(INFER_KV_KEY));
    assert.equal(kvAfter.boot_autostop_raised, false);
  } finally {
    globalThis.fetch = origFetch;
  }
});

test("Fallback relaunch preserves boot_autostop_raised and restores auto-stop 1m strictly AFTER /infer succeeds", async () => {
  const origFetch = globalThis.fetch;
  const events = [];
  let relaunched = false;

  globalThis.fetch = async (url, init = {}) => {
    const u = String(url);
    const m = String(init.method || "GET").toUpperCase();
    if (u === `${DAYTONA_DEFAULT_API_URL}/sandbox/sbx_v6_guarded` && m === "GET") {
      return new Response(
        JSON.stringify({
          id: "sbx_v6_guarded",
          state: "started",
          snapshot: "prosode-infer-v6-l40s",
          toolboxProxyUrl: "https://tb.test",
          labels: { project: "prosode-prod" },
        }),
        { status: 200 }
      );
    }
    if (u === `${DAYTONA_DEFAULT_API_URL}/sandbox/sbx_v6_guarded/ports/8000/preview-url`) {
      return new Response(JSON.stringify({ url: "https://v6-refreshed.preview.test", token: "tok_new" }), { status: 200 });
    }
    if (u === "https://v6-cached.preview.test/health") {
      events.push("health_cached:502");
      return new Response("502 bad gateway", { status: 502 });
    }
    if (u === "https://v6-refreshed.preview.test/health") {
      if (!relaunched) {
        events.push("health_refreshed:502");
        return new Response("502 bad gateway", { status: 502 });
      }
      events.push("health_post_relaunch:ready");
      return new Response(JSON.stringify({ ok: true, ready: true }), { status: 200 });
    }
    if (u.startsWith("https://tb.test/sbx_v6_guarded/process/session/") && u.endsWith("/exec")) {
      relaunched = true;
      events.push("relaunch:exec");
      return new Response(JSON.stringify({ ok: true }), { status: 200 });
    }
    if (u.startsWith("https://tb.test/")) {
      return new Response(JSON.stringify({ ok: true }), { status: 200 });
    }
    if (u === "https://v6-refreshed.preview.test/infer") {
      events.push("infer:200");
      return new Response(
        JSON.stringify({ text: "Draft after guarded v6 relaunch.", usage: { input_tokens: 9, output_tokens: 13 } }),
        { status: 200 }
      );
    }
    if (u === `${DAYTONA_DEFAULT_API_URL}/sandbox/sbx_v6_guarded/autostop/1` && m === "POST") {
      events.push("autostop:1");
      return new Response(JSON.stringify({ ok: true }), { status: 200 });
    }
    return new Response("not found", { status: 404 });
  };

  try {
    const kv = makeMemoryKv();
    await kv.put(
      INFER_KV_KEY,
      JSON.stringify({
        sandbox_id: "sbx_v6_guarded",
        snapshot: "prosode-infer-v6-l40s",
        preview_url: "https://v6-cached.preview.test",
        preview_token: "tok_old",
        warm_inference: false,
        boot_autostop_raised: true,
        boot_started_at: new Date().toISOString(),
      })
    );
    const env = {
      DAYTONA_API_KEY: "dtn_key",
      PROSODE_INTERNAL_SECRET: "sec_relaunch",
      DAYTONA_INFER_SNAPSHOT: "prosode-infer-v7-l40s-fp8",
      DAYTONA_INFER_FALLBACK_SNAPSHOT: "prosode-infer-v6-l40s",
      DAYTONA_INFER_SPOT: "true",
      DAYTONA_INFER_AUTO_STOP_MIN: "1",
      DAYTONA_HEALTH_POLL_MS: "50",
      INFER_SANDBOX: kv,
      ADAPTERS: makeMemoryR2({
        "runtime/cleanroom.py": "# cr",
        "runtime/daytona_infer_server.py": "# srv",
      }),
    };

    const res = await invokeDaytonaInference(env, { voice_id: "voc_rel", facts: "test" });
    assert.equal(res.ok, true);
    assert.equal(res.data?.text, "Draft after guarded v6 relaunch.");
    assert.deepEqual(events, [
      "health_cached:502",
      "health_refreshed:502",
      "relaunch:exec",
      "health_post_relaunch:ready",
      "infer:200",
      "autostop:1",
    ]);
    const kvAfter = JSON.parse(await kv.get(INFER_KV_KEY));
    assert.equal(kvAfter.boot_autostop_raised, false);
  } finally {
    globalThis.fetch = origFetch;
  }
});

function installDeterministicFakeClock(startMs = Date.parse("2026-12-28T06:00:00.000Z")) {
  let now = startMs;
  let nextId = 1;
  const timers = new Map();
  const OrigDate = globalThis.Date;
  const origSetTimeout = globalThis.setTimeout;
  const origClearTimeout = globalThis.clearTimeout;

  class FakeDate extends OrigDate {
    constructor(...args) {
      if (args.length === 0) super(now);
      else super(...args);
    }
    static now() {
      return now;
    }
  }
  globalThis.Date = FakeDate;
  globalThis.setTimeout = (fn, delay = 0, ...args) => {
    const id = nextId++;
    timers.set(id, { at: now + Math.max(0, Number(delay) || 0), fn, args });
    return id;
  };
  globalThis.clearTimeout = (id) => {
    timers.delete(id);
  };

  async function flushAsync() {
    for (let i = 0; i < 4; i++) {
      await new Promise((r) => origSetTimeout(r, 0));
    }
  }
  async function advanceBy(ms) {
    const targetMs = now + ms;
    while (true) {
      await flushAsync();
      let earliestId = null;
      let earliestAt = Infinity;
      for (const [id, t] of timers.entries()) {
        if (t.at < earliestAt) {
          earliestAt = t.at;
          earliestId = id;
        }
      }
      if (earliestId === null || earliestAt > targetMs) {
        now = Math.max(now, targetMs);
        await flushAsync();
        break;
      }
      now = Math.max(now, earliestAt);
      const t = timers.get(earliestId);
      timers.delete(earliestId);
      t.fn(...t.args);
    }
  }
  async function runUntilSettled(promise, maxAdvanceMs = 200000) {
    let settled = false;
    let value;
    let err;
    let failed = false;
    promise.then(
      (v) => {
        settled = true;
        value = v;
      },
      (e) => {
        settled = true;
        err = e;
        failed = true;
      }
    );
    const limit = now + maxAdvanceMs;
    while (!settled) {
      await flushAsync();
      if (settled) break;
      let earliestId = null;
      let earliestAt = Infinity;
      for (const [id, t] of timers.entries()) {
        if (t.at < earliestAt) {
          earliestAt = t.at;
          earliestId = id;
        }
      }
      if (earliestId === null || earliestAt > limit) {
        throw new Error(`Fake clock stalled before promise settled (elapsed=${now - startMs}ms, timers=${timers.size})`);
      }
      now = Math.max(now, earliestAt);
      const t = timers.get(earliestId);
      timers.delete(earliestId);
      t.fn(...t.args);
    }
    if (failed) throw err;
    return value;
  }
  function restore() {
    globalThis.Date = OrigDate;
    globalThis.setTimeout = origSetTimeout;
    globalThis.clearTimeout = origClearTimeout;
  }
  return {
    get now() {
      return now;
    },
    elapsed: () => now - startMs,
    advanceBy,
    runUntilSettled,
    restore,
  };
}

test("Single 72s deadline: 60s stale primary + 35s fallback returns retryable 503 by 72s, stalled 95s retry GET returns 503 within 72s preserving pending_name, and next retry reconciles", async () => {
  const origFetch = globalThis.fetch;
  const clock = installDeterministicFakeClock();
  const postSnaps = [];
  const deleted = [];
  const sandboxesByIdOrName = new Map();
  let stallNextPendingGetMs = 0;

  globalThis.fetch = (url, init = {}) =>
    new Promise((resolve, reject) => {
      const u = String(url);
      const m = String(init.method || "GET").toUpperCase();
      const signal = init.signal;

      if (u === `${DAYTONA_DEFAULT_API_URL}/sandbox` && m === "POST") {
        const body = JSON.parse(init.body || "{}");
        postSnaps.push(body.snapshot);
        const createdAt = new Date().toISOString();
        if (body.snapshot === "prosode-infer-v7-l40s-fp8") {
          const rec = {
            id: "sbx_primary_60s",
            name: body.name,
            snapshot: body.snapshot,
            state: "pulling_snapshot",
            createdAt,
            labels: { project: "prosode-prod" },
          };
          sandboxesByIdOrName.set(rec.id, rec);
          sandboxesByIdOrName.set(rec.name, rec);
          const tid = setTimeout(() => resolve(new Response(JSON.stringify(rec), { status: 200 })), 60000);
          signal?.addEventListener("abort", () => {
            clearTimeout(tid);
            reject(signal.reason || new Error("aborted"));
          });
          return;
        }
        const fbRec = {
          id: "sbx_fallback_35s",
          name: body.name,
          snapshot: body.snapshot,
          state: "pulling_snapshot",
          createdAt,
          labels: { project: "prosode-prod" },
        };
        sandboxesByIdOrName.set(fbRec.id, fbRec);
        sandboxesByIdOrName.set(fbRec.name, fbRec);
        // Daytona finishes provisioning in the background at +35s even if request 1 aborts at 72s
        setTimeout(() => {
          fbRec.state = "started";
        }, 35000);
        const tid = setTimeout(() => resolve(new Response(JSON.stringify(fbRec), { status: 200 })), 35000);
        signal?.addEventListener("abort", () => {
          clearTimeout(tid);
          reject(signal.reason || new Error("aborted"));
        });
        return;
      }

      if (u.startsWith(`${DAYTONA_DEFAULT_API_URL}/sandbox/`) && m === "GET" && !u.includes("/ports/") && !u.includes("/toolbox-proxy-url")) {
        const key = decodeURIComponent(u.slice(`${DAYTONA_DEFAULT_API_URL}/sandbox/`.length));
        const rec = sandboxesByIdOrName.get(key);
        if (stallNextPendingGetMs > 0) {
          const delayMs = stallNextPendingGetMs;
          stallNextPendingGetMs = 0;
          const tid = setTimeout(() => {
            if (!rec) return resolve(new Response(JSON.stringify({ message: "not found" }), { status: 404 }));
            return resolve(new Response(JSON.stringify({ ...rec }), { status: 200 }));
          }, delayMs);
          signal?.addEventListener("abort", () => {
            clearTimeout(tid);
            reject(signal.reason || new Error("aborted"));
          });
          return;
        }
        if (!rec) return resolve(new Response(JSON.stringify({ message: "not found" }), { status: 404 }));
        return resolve(new Response(JSON.stringify({ ...rec }), { status: 200 }));
      }
      if (u.startsWith(`${DAYTONA_DEFAULT_API_URL}/sandbox/`) && m === "DELETE") {
        const sid = decodeURIComponent(u.slice(`${DAYTONA_DEFAULT_API_URL}/sandbox/`.length));
        deleted.push(sid);
        sandboxesByIdOrName.delete(sid);
        return resolve(new Response(JSON.stringify({ ok: true }), { status: 200 }));
      }
      if (u.includes("/autostop/") && m === "POST") {
        return resolve(new Response(JSON.stringify({ ok: true }), { status: 200 }));
      }
      if (u.includes("/ports/8000/preview-url")) {
        return resolve(new Response(JSON.stringify({ url: "https://fb35.preview.test", token: "tok35" }), { status: 200 }));
      }
      if (u === "https://fb35.preview.test/health") {
        return resolve(new Response(JSON.stringify({ ok: true, ready: true }), { status: 200 }));
      }
      if (u.includes("/toolbox-proxy-url")) {
        return resolve(new Response(JSON.stringify({ url: "https://tb.test" }), { status: 200 }));
      }
      if (u.startsWith("https://tb.test/")) {
        return resolve(new Response(JSON.stringify({ ok: true }), { status: 200 }));
      }
      reject(new Error(`Unexpected fetch ${m} ${u}`));
    });

  try {
    const kv = makeMemoryKv();
    const env = {
      DAYTONA_API_KEY: "dtn_key",
      DAYTONA_INFER_SNAPSHOT: "prosode-infer-v7-l40s-fp8",
      DAYTONA_INFER_FALLBACK_SNAPSHOT: "prosode-infer-v5",
      DAYTONA_INFER_SPOT: "false",
      DAYTONA_INFER_AUTO_STOP_MIN: "1",
      DAYTONA_ENSURE_BUDGET_MS: "72000",
      INFER_SANDBOX: kv,
    };

    const r1 = await clock.runUntilSettled(ensureInferenceSandbox(env, { tier: "standard" }));
    const req1Elapsed = clock.elapsed();
    assert.equal(r1.ok, false);
    assert.equal(r1.warming, true);
    assert.equal(r1.status, 503);
    assert.equal(r1.snapshot, "prosode-infer-v5");
    assert.ok(r1.pendingName, "First request must record pendingName for retry reconciliation");
    assert.ok(req1Elapsed <= 72000, `Expected Req 1 <= 72000ms, got ${req1Elapsed}ms`);
    assert.deepEqual(deleted, ["sbx_primary_60s"]);
    assert.deepEqual(postSnaps, ["prosode-infer-v7-l40s-fp8", "prosode-infer-v5"]);

    // Retry 1 (t=87s): GET /sandbox/{pendingName} stalls for 95s -> MUST return 503 within 72s of retry entry,
    // preserve pending_name in KV, and perform ZERO additional POST /sandbox allocations!
    await clock.advanceBy(15000);
    stallNextPendingGetMs = 95000;
    const retry1Start = clock.now;
    const r2Stalled = await clock.runUntilSettled(ensureInferenceSandbox(env, { tier: "standard" }));
    const retry1Elapsed = clock.now - retry1Start;
    assert.equal(r2Stalled.ok, false);
    assert.equal(r2Stalled.warming, true);
    assert.equal(r2Stalled.status, 503);
    assert.equal(r2Stalled.pendingName, r1.pendingName);
    assert.ok(retry1Elapsed <= 72000, `Expected stalled retry GET <= 72000ms, got ${retry1Elapsed}ms`);
    assert.deepEqual(postSnaps, ["prosode-infer-v7-l40s-fp8", "prosode-infer-v5"]);
    const kvStillPending = JSON.parse(await kv.get(INFER_KV_KEY));
    assert.equal(kvStillPending.pending_name, r1.pendingName);

    // Retry 2: GET succeeds cleanly and reconciles/reuses sbx_fallback_35s with STILL 0 duplicate POSTs!
    const r3 = await clock.runUntilSettled(ensureInferenceSandbox(env, { tier: "standard" }));
    assert.equal(r3.ok, true);
    assert.equal(r3.sandboxId, "sbx_fallback_35s");
    assert.equal(r3.snapshot, "prosode-infer-v5");
    assert.deepEqual(postSnaps, ["prosode-infer-v7-l40s-fp8", "prosode-infer-v5"]);
    const kvAfter = JSON.parse(await kv.get(INFER_KV_KEY));
    assert.equal(kvAfter.sandbox_id, "sbx_fallback_35s");
    assert.equal(kvAfter.pending_name, undefined);
  } finally {
    clock.restore();
    globalThis.fetch = origFetch;
  }
});

test("Single 72s deadline: 55s primary failure + transitional fallback returns retryable 503 by 72s", async () => {
  const origFetch = globalThis.fetch;
  const clock = installDeterministicFakeClock();
  const postSnaps = [];
  const deleted = [];
  const sandboxesById = new Map();

  globalThis.fetch = (url, init = {}) =>
    new Promise((resolve, reject) => {
      const u = String(url);
      const m = String(init.method || "GET").toUpperCase();
      const signal = init.signal;

      if (u === `${DAYTONA_DEFAULT_API_URL}/sandbox` && m === "POST") {
        const body = JSON.parse(init.body || "{}");
        postSnaps.push(body.snapshot);
        const createdAt = new Date().toISOString();
        if (body.snapshot === "prosode-infer-v7-l40s-fp8") {
          const rec = {
            id: "sbx_primary_55s",
            name: body.name,
            snapshot: body.snapshot,
            state: "error",
            createdAt,
            labels: { project: "prosode-prod" },
          };
          sandboxesById.set(rec.id, rec);
          // Primary takes 55s to fail during creation/start
          const tid = setTimeout(() => resolve(new Response(JSON.stringify(rec), { status: 200 })), 55000);
          signal?.addEventListener("abort", () => {
            clearTimeout(tid);
            reject(signal.reason || new Error("aborted"));
          });
          return;
        }
        // Fallback allocates quickly (1s) but remains transitional (pulling_snapshot) beyond 72s
        const fbRec = {
          id: "sbx_fallback_trans",
          name: body.name,
          snapshot: body.snapshot,
          state: "pulling_snapshot",
          createdAt,
          labels: { project: "prosode-prod" },
        };
        sandboxesById.set(fbRec.id, fbRec);
        const tid = setTimeout(() => resolve(new Response(JSON.stringify(fbRec), { status: 200 })), 1000);
        signal?.addEventListener("abort", () => {
          clearTimeout(tid);
          reject(signal.reason || new Error("aborted"));
        });
        return;
      }

      if (u.startsWith(`${DAYTONA_DEFAULT_API_URL}/sandbox/`) && m === "GET" && !u.includes("/ports/") && !u.includes("/toolbox-proxy-url")) {
        const key = decodeURIComponent(u.slice(`${DAYTONA_DEFAULT_API_URL}/sandbox/`.length));
        const rec = sandboxesById.get(key);
        if (!rec) return resolve(new Response(JSON.stringify({ message: "not found" }), { status: 404 }));
        // Even with slow poll responses (1s each), single 72s deadline must hold
        const tid = setTimeout(() => resolve(new Response(JSON.stringify({ ...rec }), { status: 200 })), 1000);
        signal?.addEventListener("abort", () => {
          clearTimeout(tid);
          reject(signal.reason || new Error("aborted"));
        });
        return;
      }
      if (u.startsWith(`${DAYTONA_DEFAULT_API_URL}/sandbox/`) && m === "DELETE") {
        const sid = decodeURIComponent(u.slice(`${DAYTONA_DEFAULT_API_URL}/sandbox/`.length));
        deleted.push(sid);
        // Simulate a slow 2s delete on primary cleanup
        const tid = setTimeout(() => resolve(new Response(JSON.stringify({ ok: true }), { status: 200 })), 2000);
        signal?.addEventListener("abort", () => {
          clearTimeout(tid);
          reject(signal.reason || new Error("aborted"));
        });
        return;
      }
      reject(new Error(`Unexpected fetch ${m} ${u}`));
    });

  try {
    const kv = makeMemoryKv();
    const env = {
      DAYTONA_API_KEY: "dtn_key",
      DAYTONA_INFER_SNAPSHOT: "prosode-infer-v7-l40s-fp8",
      DAYTONA_INFER_FALLBACK_SNAPSHOT: "prosode-infer-v5",
      DAYTONA_INFER_SPOT: "false",
      DAYTONA_INFER_AUTO_STOP_MIN: "1",
      DAYTONA_ENSURE_BUDGET_MS: "72000",
      INFER_SANDBOX: kv,
    };

    const res = await clock.runUntilSettled(ensureInferenceSandbox(env, { tier: "standard" }));
    const elapsed = clock.elapsed();
    assert.equal(res.ok, false);
    assert.equal(res.warming, true);
    assert.equal(res.status, 503);
    assert.equal(res.sandboxId, "sbx_fallback_trans");
    assert.equal(res.snapshot, "prosode-infer-v5");
    assert.ok(elapsed <= 72000, `Expected <= 72000ms for 55s primary fail + transitional fallback, got ${elapsed}ms`);
    assert.deepEqual(deleted, ["sbx_primary_55s"]);
    assert.deepEqual(postSnaps, ["prosode-infer-v7-l40s-fp8", "prosode-infer-v5"]);
  } finally {
    clock.restore();
    globalThis.fetch = origFetch;
  }
});

test("Single 72s deadline: stalled server launch and stalled refreshed-health delete are bounded and preserve/evict cleanly", async () => {
  const origFetch = globalThis.fetch;
  const clock = installDeterministicFakeClock();
  const deleted = [];
  const postSnaps = [];

  globalThis.fetch = (url, init = {}) =>
    new Promise((resolve, reject) => {
      const u = String(url);
      const m = String(init.method || "GET").toUpperCase();
      const signal = init.signal;

      if (u === `${DAYTONA_DEFAULT_API_URL}/sandbox/sbx_launch_stall` && m === "GET") {
        return resolve(
          new Response(
            JSON.stringify({
              id: "sbx_launch_stall",
              state: "started",
              snapshot: "prosode-infer-v5",
              toolboxProxyUrl: "https://tb.stall",
              labels: { project: "prosode-prod" },
            }),
            { status: 200 }
          )
        );
      }
      if (u === `${DAYTONA_DEFAULT_API_URL}/sandbox/sbx_launch_stall/ports/8000/preview-url`) {
        return resolve(new Response(JSON.stringify({ url: "https://launch-stall.test", token: "tok" }), { status: 200 }));
      }
      if (u === "https://launch-stall.test/health") {
        return resolve(new Response("502", { status: 502 }));
      }
      if (u.startsWith("https://tb.stall/")) {
        // Stall toolbox exec/session for 95s unless aborted by the shared 72s deadline
        const tid = setTimeout(() => resolve(new Response(JSON.stringify({ ok: true }), { status: 200 })), 95000);
        signal?.addEventListener("abort", () => {
          clearTimeout(tid);
          reject(signal.reason || new Error("aborted"));
        });
        return;
      }

      // Case B: refreshed health is ok=true, ready=false past stale unready timeout, and DELETE stalls 95s
      if (u === `${DAYTONA_DEFAULT_API_URL}/sandbox/sbx_stale_del` && m === "GET") {
        return resolve(
          new Response(
            JSON.stringify({
              id: "sbx_stale_del",
              state: "started",
              snapshot: "prosode-infer-v7-l40s-fp8",
              createdAt: new Date(clock.now - 180000).toISOString(),
              labels: { project: "prosode-prod" },
            }),
            { status: 200 }
          )
        );
      }
      if (u === `${DAYTONA_DEFAULT_API_URL}/sandbox/sbx_stale_del/ports/8000/preview-url`) {
        return resolve(new Response(JSON.stringify({ url: "https://stale-del.test", token: "tok" }), { status: 200 }));
      }
      if (u === "https://stale-del.test/health") {
        return resolve(new Response(JSON.stringify({ ok: true, ready: false }), { status: 200 }));
      }
      if (u === `${DAYTONA_DEFAULT_API_URL}/sandbox/sbx_stale_del` && m === "DELETE") {
        deleted.push("sbx_stale_del");
        const tid = setTimeout(() => resolve(new Response(JSON.stringify({ ok: true }), { status: 200 })), 95000);
        signal?.addEventListener("abort", () => {
          clearTimeout(tid);
          reject(signal.reason || new Error("aborted"));
        });
        return;
      }
      if (u === `${DAYTONA_DEFAULT_API_URL}/sandbox` && m === "POST") {
        const body = JSON.parse(init.body || "{}");
        postSnaps.push(body.snapshot);
        return resolve(
          new Response(
            JSON.stringify({
              id: "sbx_recovered_h100",
              name: body.name,
              state: "started",
              snapshot: body.snapshot,
              toolboxProxyUrl: "https://tb-h100.test",
              labels: { project: "prosode-prod" },
            }),
            { status: 200 }
          )
        );
      }
      if (u.startsWith("https://tb-h100.test/")) {
        return resolve(new Response(JSON.stringify({ ok: true }), { status: 200 }));
      }
      if (u.includes("/autostop/") && m === "POST") {
        return resolve(new Response(JSON.stringify({ ok: true }), { status: 200 }));
      }
      if (u === `${DAYTONA_DEFAULT_API_URL}/sandbox/sbx_recovered_h100/ports/8000/preview-url`) {
        return resolve(new Response(JSON.stringify({ url: "https://h100-ok.test", token: "tok2" }), { status: 200 }));
      }
      if (u === "https://h100-ok.test/health") {
        return resolve(new Response(JSON.stringify({ ok: true, ready: true }), { status: 200 }));
      }
      reject(new Error(`Unexpected fetch ${m} ${u}`));
    });

  try {
    // Subcase A: stalled toolbox launch after successful cached lookup returns 503 <= 72s and preserves KV
    const kvA = makeMemoryKv();
    await kvA.put(
      INFER_KV_KEY,
      JSON.stringify({
        sandbox_id: "sbx_launch_stall",
        snapshot: "prosode-infer-v5",
        preview_url: "",
        preview_token: "",
        warm_inference: false,
        boot_started_at: new Date().toISOString(),
      })
    );
    const envA = {
      DAYTONA_API_KEY: "dtn_key",
      DAYTONA_INFER_SNAPSHOT: "prosode-infer-v7-l40s-fp8",
      DAYTONA_INFER_FALLBACK_SNAPSHOT: "prosode-infer-v5",
      DAYTONA_INFER_SPOT: "false",
      DAYTONA_INFER_AUTO_STOP_MIN: "1",
      DAYTONA_ENSURE_BUDGET_MS: "72000",
      INFER_SANDBOX: kvA,
    };
    const tA0 = clock.now;
    const resA = await clock.runUntilSettled(ensureInferenceSandbox(envA, { tier: "standard" }));
    const elapsedA = clock.now - tA0;
    assert.equal(resA.ok, false);
    assert.equal(resA.warming, true);
    assert.equal(resA.status, 503);
    assert.equal(resA.sandboxId, "sbx_launch_stall");
    assert.ok(elapsedA <= 72000, `Expected stalled server launch <= 72000ms, got ${elapsedA}ms`);
    assert.equal(deleted.length, 0, "Stalled launch must not delete the started sandbox");
    assert.equal(postSnaps.length, 0, "Stalled launch must not allocate a duplicate sandbox");
    assert.equal(JSON.parse(await kvA.get(INFER_KV_KEY)).sandbox_id, "sbx_launch_stall");

    // Subcase B: stalled DELETE on refreshed-health stale-unready eviction aborts at <=5s and recovers on H100
    const kvB = makeMemoryKv();
    await kvB.put(
      INFER_KV_KEY,
      JSON.stringify({
        sandbox_id: "sbx_stale_del",
        snapshot: "prosode-infer-v7-l40s-fp8",
        preview_url: "",
        preview_token: "",
        warm_inference: false,
        boot_started_at: new Date(clock.now - 180000).toISOString(),
      })
    );
    const envB = { ...envA, INFER_SANDBOX: kvB };
    const tB0 = clock.now;
    const resB = await clock.runUntilSettled(ensureInferenceSandbox(envB, { tier: "standard" }));
    const elapsedB = clock.now - tB0;
    assert.equal(resB.ok, true);
    assert.equal(resB.sandboxId, "sbx_recovered_h100");
    assert.equal(resB.snapshot, "prosode-infer-v5");
    assert.ok(elapsedB <= 10000, `Expected bounded delete (<=5s) + fast H100 recovery <= 10000ms, got ${elapsedB}ms`);
    assert.deepEqual(deleted, ["sbx_stale_del"]);
    assert.deepEqual(postSnaps, ["prosode-infer-v5"]);
  } finally {
    clock.restore();
    globalThis.fetch = origFetch;
  }
});

test("Single 72s deadline: stalled toolbox session creation or async exec aborts by 72s and returns retryable 503 preserving sandbox in KV", async () => {
  const origFetch = globalThis.fetch;
  const clock = installDeterministicFakeClock();
  let postCount = 0;
  let stallMode = "session";

  globalThis.fetch = (url, init = {}) =>
    new Promise((resolve, reject) => {
      const u = String(url);
      const m = String(init.method || "GET").toUpperCase();
      const signal = init.signal;

      if (u === `${DAYTONA_DEFAULT_API_URL}/sandbox` && m === "POST") {
        postCount += 1;
        const body = JSON.parse(init.body || "{}");
        const rec = {
          id: "sbx_tb_stall",
          name: body.name,
          snapshot: body.snapshot,
          state: "started",
          toolboxProxyUrl: "https://tb-stall.test",
          createdAt: new Date().toISOString(),
          labels: { project: "prosode-prod" },
        };
        return resolve(new Response(JSON.stringify(rec), { status: 200 }));
      }
      if (u === `${DAYTONA_DEFAULT_API_URL}/sandbox/sbx_tb_stall` && m === "GET") {
        return resolve(
          new Response(
            JSON.stringify({
              id: "sbx_tb_stall",
              snapshot: "prosode-infer-v5",
              state: "started",
              toolboxProxyUrl: "https://tb-stall.test",
              createdAt: new Date().toISOString(),
              labels: { project: "prosode-prod" },
            }),
            { status: 200 }
          )
        );
      }
      if (u.includes("/autostop/") && m === "POST") {
        return resolve(new Response(JSON.stringify({ ok: true }), { status: 200 }));
      }
      if (u.includes("/ports/8000/preview-url")) {
        return resolve(new Response(JSON.stringify({ url: "https://tbstall.preview.test", token: "tok_tb" }), { status: 200 }));
      }
      if (u === "https://tbstall.preview.test/health") {
        return resolve(new Response("502 bad gateway", { status: 502 }));
      }
      if (u === "https://tb-stall.test/sbx_tb_stall/process/session" && m === "POST") {
        if (stallMode !== "session") {
          return resolve(new Response(JSON.stringify({ ok: true }), { status: 200 }));
        }
        // Stall toolbox session creation for 95s unless aborted by the unified 72s deadline
        const tid = setTimeout(() => resolve(new Response(JSON.stringify({ ok: true }), { status: 200 })), 95000);
        signal?.addEventListener("abort", () => {
          clearTimeout(tid);
          reject(signal.reason || new Error("aborted"));
        });
        return;
      }
      if (u.startsWith("https://tb-stall.test/sbx_tb_stall/files/upload-v2")) {
        return resolve(new Response(JSON.stringify({ ok: true }), { status: 200 }));
      }
      if (u.startsWith("https://tb-stall.test/sbx_tb_stall/process/session/") && u.endsWith("/exec")) {
        // Stall async exec for 95s unless aborted by the unified 72s deadline
        const tid = setTimeout(() => resolve(new Response(JSON.stringify({ ok: true }), { status: 200 })), 95000);
        signal?.addEventListener("abort", () => {
          clearTimeout(tid);
          reject(signal.reason || new Error("aborted"));
        });
        return;
      }
      reject(new Error(`Unexpected fetch ${m} ${u}`));
    });

  try {
    const kv = makeMemoryKv();
    const env = {
      DAYTONA_API_KEY: "dtn_key",
      DAYTONA_INFER_SNAPSHOT: "prosode-infer-v5",
      DAYTONA_INFER_SPOT: "false",
      DAYTONA_INFER_AUTO_STOP_MIN: "1",
      DAYTONA_ENSURE_BUDGET_MS: "72000",
      INFER_SANDBOX: kv,
      ADAPTERS: makeMemoryR2({
        "runtime/cleanroom.py": "# cr",
        "runtime/daytona_infer_server.py": "# srv",
      }),
    };

    // Case 1: Fresh cold provision stalls on toolboxCreateSession -> returns 503 warming by 72s, preserves sandbox in KV
    const r1 = await clock.runUntilSettled(ensureInferenceSandbox(env, { tier: "standard" }));
    const elapsed1 = clock.elapsed();
    assert.equal(r1.ok, false);
    assert.equal(r1.warming, true);
    assert.equal(r1.status, 503);
    assert.equal(r1.sandboxId, "sbx_tb_stall");
    assert.ok(elapsed1 <= 72000, `Expected toolbox session stall <= 72000ms, got ${elapsed1}ms`);
    assert.equal(postCount, 1);
    const kvAfter1 = JSON.parse(await kv.get(INFER_KV_KEY));
    assert.equal(kvAfter1.sandbox_id, "sbx_tb_stall");

    // Case 2: Reuse path (<45s old cached started sandbox) passes session creation and stalls on toolboxExecAsync -> still returns 503 warming within 72s, 0 extra POST /sandbox
    stallMode = "exec";
    await kv.put(
      INFER_KV_KEY,
      JSON.stringify({
        ...kvAfter1,
        boot_started_at: new Date().toISOString(),
        updated_at: new Date().toISOString(),
      })
    );
    const retryStart = clock.now;
    const r2 = await clock.runUntilSettled(ensureInferenceSandbox(env, { tier: "standard" }));
    const elapsed2 = clock.now - retryStart;
    assert.equal(r2.ok, false);
    assert.equal(r2.warming, true);
    assert.equal(r2.status, 503);
    assert.equal(r2.sandboxId, "sbx_tb_stall");
    assert.ok(elapsed2 <= 72000, `Expected reuse toolbox exec stall <= 72000ms, got ${elapsed2}ms`);
    assert.equal(postCount, 1);
  } finally {
    clock.restore();
    globalThis.fetch = origFetch;
  }
});

test("Single 72s deadline: 95s R2 ADAPTERS.get() or obj.text() stall returns warming 503 by 72s, preserves sandbox ID, and triggers no late launch", async () => {
  const origFetch = globalThis.fetch;
  const clock = installDeterministicFakeClock();
  let uploadCalls = 0;
  let execCalls = 0;
  let postCount = 0;

  globalThis.fetch = (url, init = {}) =>
    new Promise((resolve, reject) => {
      const u = String(url);
      const m = String(init.method || "GET").toUpperCase();
      if (u === `${DAYTONA_DEFAULT_API_URL}/sandbox` && m === "POST") {
        postCount += 1;
        return resolve(
          new Response(
            JSON.stringify({
              id: `sbx_r2_${postCount}`,
              state: "started",
              snapshot: "prosode-infer-v5",
              toolboxProxyUrl: "https://tb.r2stall",
              labels: { project: "prosode-prod" },
            }),
            { status: 200 }
          )
        );
      }
      if (u.includes("/autostop/") && m === "POST") {
        return resolve(new Response(JSON.stringify({ ok: true }), { status: 200 }));
      }
      if (u.includes("/ports/8000/preview-url")) {
        return resolve(new Response(JSON.stringify({ url: "https://r2stall.preview.test", token: "tok" }), { status: 200 }));
      }
      if (u === "https://r2stall.preview.test/health") {
        return resolve(new Response("502", { status: 502 }));
      }
      if (u.startsWith("https://tb.r2stall/") && u.endsWith("/process/session")) {
        // Toolbox session responds immediately so ONLY R2 stalls
        return resolve(new Response(JSON.stringify({ ok: true }), { status: 200 }));
      }
      if (u.startsWith("https://tb.r2stall/") && u.includes("/files/upload-v2")) {
        uploadCalls += 1;
        return resolve(new Response(JSON.stringify({ ok: true }), { status: 200 }));
      }
      if (u.startsWith("https://tb.r2stall/") && u.endsWith("/exec")) {
        execCalls += 1;
        return resolve(new Response(JSON.stringify({ ok: true }), { status: 200 }));
      }
      reject(new Error(`Unexpected fetch ${m} ${u}`));
    });

  try {
    // Subcase 1: ADAPTERS.get() stalls for 95s
    const kv1 = makeMemoryKv();
    const slowGetR2 = {
      get: () =>
        new Promise((resolve) => {
          setTimeout(() => resolve({ text: async () => "# late script" }), 95000);
        }),
    };
    const env1 = {
      DAYTONA_API_KEY: "dtn_key",
      DAYTONA_INFER_SNAPSHOT: "prosode-infer-v5",
      DAYTONA_INFER_SPOT: "false",
      DAYTONA_INFER_AUTO_STOP_MIN: "1",
      DAYTONA_ENSURE_BUDGET_MS: "72000",
      INFER_SANDBOX: kv1,
      ADAPTERS: slowGetR2,
    };
    const t1 = clock.now;
    const r1 = await clock.runUntilSettled(ensureInferenceSandbox(env1, { tier: "standard" }));
    const elapsed1 = clock.now - t1;
    assert.equal(r1.ok, false);
    assert.equal(r1.warming, true);
    assert.equal(r1.status, 503);
    assert.equal(r1.sandboxId, "sbx_r2_1");
    assert.ok(elapsed1 <= 72000, `Expected ADAPTERS.get() stall <= 72000ms, got ${elapsed1}ms`);
    assert.equal(JSON.parse(await kv1.get(INFER_KV_KEY)).sandbox_id, "sbx_r2_1");
    assert.equal(execCalls, 0);
    // Advance clock past 95s to verify late R2 resolution does NOT trigger late uploads or launch
    await clock.advanceBy(30000);
    assert.equal(uploadCalls, 0, "Late ADAPTERS.get() resolution must not trigger late toolbox upload");
    assert.equal(execCalls, 0, "Late ADAPTERS.get() resolution must not trigger late toolboxExecAsync");

    // Subcase 2: ADAPTERS.get() returns immediately, obj.text() stalls for 95s
    const kv2 = makeMemoryKv();
    const slowTextR2 = {
      get: async () => ({
        text: () =>
          new Promise((resolve) => {
            setTimeout(() => resolve("# late body"), 95000);
          }),
      }),
    };
    const env2 = {
      ...env1,
      INFER_SANDBOX: kv2,
      ADAPTERS: slowTextR2,
    };
    const t2 = clock.now;
    const r2 = await clock.runUntilSettled(ensureInferenceSandbox(env2, { tier: "standard" }));
    const elapsed2 = clock.now - t2;
    assert.equal(r2.ok, false);
    assert.equal(r2.warming, true);
    assert.equal(r2.status, 503);
    assert.equal(r2.sandboxId, "sbx_r2_2");
    assert.ok(elapsed2 <= 72000, `Expected obj.text() stall <= 72000ms, got ${elapsed2}ms`);
    assert.equal(JSON.parse(await kv2.get(INFER_KV_KEY)).sandbox_id, "sbx_r2_2");
    assert.equal(execCalls, 0);
    // Advance clock past 95s to verify late obj.text() resolution does NOT trigger late uploads or launch
    await clock.advanceBy(30000);
    assert.equal(uploadCalls, 0, "Late obj.text() resolution must not trigger late toolbox upload");
    assert.equal(execCalls, 0, "Late obj.text() resolution must not trigger late toolboxExecAsync");
  } finally {
    clock.restore();
    globalThis.fetch = origFetch;
  }
});

test("Prosode Pro 35B cross-GPU failover: RTX-PRO-6000 stale pull trips heavy cooldown and fails over to H100 fallback", async () => {
  const origFetch = globalThis.fetch;
  const clock = installDeterministicFakeClock();
  const postCalls = [];
  const deleted = [];

  globalThis.fetch = (url, init = {}) =>
    new Promise((resolve, reject) => {
      const u = String(url);
      const m = String(init.method || "GET").toUpperCase();
      const signal = init.signal;

      if (u === `${DAYTONA_DEFAULT_API_URL}/sandbox` && m === "POST") {
        const body = JSON.parse(init.body || "{}");
        postCalls.push({ snapshot: body.snapshot, spot: body.spot, tier: body.labels?.tier });
        const createdAt = new Date().toISOString();
        if (body.snapshot === "prosode-heavy-infer-v2-pro6000" && body.spot) {
          return resolve(new Response(JSON.stringify({ message: "No spot GPU capacity" }), { status: 503 }));
        }
        if (body.snapshot === "prosode-heavy-infer-v2-pro6000" && !body.spot) {
          const rec = {
            id: "sbx_pro6000_hung",
            name: body.name,
            snapshot: body.snapshot,
            state: "pulling_snapshot",
            createdAt,
            labels: { project: "prosode-prod", tier: "heavy" },
          };
          const tid = setTimeout(() => resolve(new Response(JSON.stringify(rec), { status: 200 })), 60000);
          signal?.addEventListener("abort", () => {
            clearTimeout(tid);
            reject(signal.reason || new Error("aborted"));
          });
          return;
        }
        if (body.snapshot === "prosode-heavy-infer-v2-h100") {
          return resolve(
            new Response(
              JSON.stringify({
                id: "sbx_pro_h100_ok",
                name: body.name,
                snapshot: body.snapshot,
                state: "started",
                createdAt,
                labels: { project: "prosode-prod", tier: "heavy" },
              }),
              { status: 200 }
            )
          );
        }
      }
      if (u === `${DAYTONA_DEFAULT_API_URL}/sandbox/sbx_pro6000_hung` && m === "GET") {
        return resolve(new Response(JSON.stringify({ id: "sbx_pro6000_hung", labels: { project: "prosode-prod" } }), { status: 200 }));
      }
      if (u === `${DAYTONA_DEFAULT_API_URL}/sandbox/sbx_pro6000_hung` && m === "DELETE") {
        deleted.push("sbx_pro6000_hung");
        return resolve(new Response(JSON.stringify({ ok: true }), { status: 200 }));
      }
      if (u.includes("/autostop/") && m === "POST") {
        return resolve(new Response(JSON.stringify({ ok: true }), { status: 200 }));
      }
      if (u === `${DAYTONA_DEFAULT_API_URL}/sandbox/sbx_pro_h100_ok/ports/8000/preview-url`) {
        return resolve(new Response(JSON.stringify({ url: "https://pro-h100.preview.test", token: "tokh100" }), { status: 200 }));
      }
      if (u === "https://pro-h100.preview.test/health") {
        return resolve(new Response(JSON.stringify({ ok: true, ready: true }), { status: 200 }));
      }
      reject(new Error(`Unexpected fetch ${m} ${u}`));
    });

  try {
    const kv = makeMemoryKv();
    const env = {
      DAYTONA_API_KEY: "dtn_key",
      DAYTONA_HEAVY_INFER_SNAPSHOT: "prosode-heavy-infer-v2-pro6000",
      DAYTONA_HEAVY_INFER_FALLBACK_SNAPSHOT: "prosode-heavy-infer-v2-h100",
      DAYTONA_HEAVY_INFER_SPOT: "true",
      DAYTONA_HEAVY_AUTO_STOP_MIN: "2",
      DAYTONA_ENSURE_BUDGET_MS: "72000",
      INFER_SANDBOX: kv,
    };

    const res = await clock.runUntilSettled(ensureInferenceSandbox(env, { tier: "pro" }));
    assert.equal(res.ok, true);
    assert.equal(res.sandboxId, "sbx_pro_h100_ok");
    assert.equal(res.snapshot, "prosode-heavy-infer-v2-h100");
    assert.equal(res.restoreAutoStop, true, "H100 Pro fallback should raise auto-stop guard during boot");
    assert.equal(res.desiredAutoStop, 2);
    assert.ok(clock.elapsed() <= 72000);
    assert.deepEqual(deleted, ["sbx_pro6000_hung"]);
    assert.deepEqual(postCalls, [
      { snapshot: "prosode-heavy-infer-v2-pro6000", spot: true, tier: "heavy" },
      { snapshot: "prosode-heavy-infer-v2-pro6000", spot: false, tier: "heavy" },
      { snapshot: "prosode-heavy-infer-v2-h100", spot: true, tier: "heavy" },
    ]);
    const cd = JSON.parse(await kv.get("prosode:infer:heavy:primary_cooldown"));
    assert.equal(cd.primary, "prosode-heavy-infer-v2-pro6000");
    assert.equal(cd.fallback, "prosode-heavy-infer-v2-h100");
  } finally {
    clock.restore();
    globalThis.fetch = origFetch;
  }
});

test("cached started unready sandbox polls briefly until ready instead of bouncing in <1s, and tags warmingCause when still booting", async () => {
  const origFetch = globalThis.fetch;
  let healthCalls = 0;
  const nowIso = new Date().toISOString();

  globalThis.fetch = async (url) => {
    const u = String(url);
    if (u === `${DAYTONA_DEFAULT_API_URL}/sandbox/sbx_booting_ok`) {
      return new Response(
        JSON.stringify({
          id: "sbx_booting_ok",
          state: "started",
          snapshot: "prosode-infer-v7-l40s-fp8",
          labels: { project: "prosode-prod" },
          createdAt: nowIso,
        }),
        { status: 200 }
      );
    }
    if (u === "https://booting.preview.test/health") {
      healthCalls += 1;
      const ready = healthCalls >= 3;
      return new Response(JSON.stringify({ ok: true, ready }), { status: 200 });
    }
    throw new Error(`Unexpected fetch ${u}`);
  };

  try {
    const kv = makeMemoryKv();
    await kv.put(
      INFER_KV_KEY,
      JSON.stringify({
        sandbox_id: "sbx_booting_ok",
        snapshot: "prosode-infer-v7-l40s-fp8",
        preview_url: "https://booting.preview.test",
        preview_token: "tok_boot",
        warm_inference: false,
        boot_started_at: nowIso,
      })
    );
    const env = {
      DAYTONA_API_KEY: "dtn_key",
      DAYTONA_INFER_SNAPSHOT: "prosode-infer-v7-l40s-fp8",
      DAYTONA_HEALTH_POLL_MS: "50",
      DAYTONA_WARMING_POLL_WAIT_MS: "250",
      DAYTONA_ENSURE_BUDGET_MS: "5000",
      INFER_SANDBOX: kv,
    };

    const res = await ensureInferenceSandbox(env);
    assert.equal(res.ok, true, "Retry should wait briefly and succeed once /health flips ready=true");
    assert.equal(res.sandboxId, "sbx_booting_ok");
    assert.equal(healthCalls, 3);

    healthCalls = -999; // keep ready=false past warming poll window
    const res2 = await ensureInferenceSandbox(env);
    assert.equal(res2.ok, false);
    assert.equal(res2.warming, true);
    assert.equal(res2.warmingCause, "boot_in_progress");
    assert.equal(res2.sandboxId, "sbx_booting_ok");
  } finally {
    globalThis.fetch = origFetch;
  }
});

test("P0 stale-baked-runtime fix: v7 omits PROSODE_INTERNAL_SECRET at create, syncs R2 runtime + clears __pycache__ before uvicorn", async () => {
  const origFetch = globalThis.fetch;
  let createPayload = null;
  const uploadedPaths = [];
  let launchCmd = "";

  globalThis.fetch = async (url, init = {}) => {
    const u = String(url);
    const m = String(init.method || "GET").toUpperCase();
    if (u === `${DAYTONA_DEFAULT_API_URL}/sandbox` && m === "POST") {
      createPayload = JSON.parse(init.body || "{}");
      return new Response(
        JSON.stringify({
          id: "sbx_v7_fresh",
          state: "started",
          snapshot: "prosode-infer-v7-l40s-fp8",
          toolboxProxyUrl: "https://tb-v7.test",
        }),
        { status: 200 }
      );
    }
    if (u.includes("/ports/8000/preview-url")) {
      return new Response(JSON.stringify({ url: "https://v7-fresh.preview.test", token: "tok_v7" }), { status: 200 });
    }
    if (u.startsWith("https://tb-v7.test/sbx_v7_fresh/files/upload-v2")) {
      uploadedPaths.push(decodeURIComponent(u.split("path=")[1] || ""));
      return new Response(JSON.stringify({ ok: true }), { status: 200 });
    }
    if (u === "https://tb-v7.test/sbx_v7_fresh/process/session") {
      return new Response(JSON.stringify({ ok: true }), { status: 201 });
    }
    if (u.startsWith("https://tb-v7.test/sbx_v7_fresh/process/session/") && u.endsWith("/exec")) {
      launchCmd = JSON.parse(init.body || "{}").command || "";
      return new Response(JSON.stringify({ ok: true }), { status: 200 });
    }
    if (u === "https://v7-fresh.preview.test/health") {
      return new Response(JSON.stringify({ ok: true, ready: true }), { status: 200 });
    }
    return new Response("not found", { status: 404 });
  };

  try {
    const kv = makeMemoryKv();
    const env = {
      DAYTONA_API_KEY: "dtn_key",
      PROSODE_INTERNAL_SECRET: "top_secret_v7_check",
      DAYTONA_INFER_SNAPSHOT: "prosode-infer-v7-l40s-fp8",
      R2_RUNTIME_PREFIX: "runtime-staging",
      DAYTONA_INFER_SPOT: "false",
      DAYTONA_HEALTH_POLL_MS: "20",
      INFER_SANDBOX: kv,
      ADAPTERS: makeMemoryR2({
        "runtime-staging/cleanroom.py": "# fresh staging cleanroom",
        "runtime-staging/daytona_infer_server.py": "# fresh staging infer server",
      }),
    };
    const res = await ensureInferenceSandbox(env);
    assert.equal(res.ok, true);
    assert.ok(createPayload && !("PROSODE_INTERNAL_SECRET" in (createPayload.env || {})), "v7 createSandbox must omit PROSODE_INTERNAL_SECRET so stale baked uvicorn never auto-launches");
    assert.ok(uploadedPaths.includes("/workspace/cleanroom.py"), "Must upload fresh cleanroom.py from R2");
    assert.ok(uploadedPaths.includes("/workspace/daytona_infer_server.py"), "Must upload fresh daytona_infer_server.py from R2");
    assert.ok(launchCmd.includes("rm -rf /workspace/__pycache__"), "Must clear stale /workspace/__pycache__ before uvicorn");
    assert.ok(launchCmd.includes("PROSODE_INTERNAL_SECRET="), "Must export PROSODE_INTERNAL_SECRET in launchInferServerInSandbox");
  } finally {
    globalThis.fetch = origFetch;
  }
});

test("Single 72s deadline: non-snapshot GPU fallback bounds createSandbox, waitForSandboxStarted, preview lookup, and health wait", async () => {
  const origFetch = globalThis.fetch;

  // Subcase 1: non-snapshot createSandbox stalls for 95s -> returns retryable 503 by 72s preserving pending_name
  {
    const clock = installDeterministicFakeClock();
    globalThis.fetch = (url, init = {}) =>
      new Promise((resolve, reject) => {
        const u = String(url);
        const m = String(init.method || "GET").toUpperCase();
        const signal = init.signal;
        if (u === `${DAYTONA_DEFAULT_API_URL}/sandbox` && m === "POST") {
          const tid = setTimeout(() => resolve(new Response(JSON.stringify({ id: "sbx_fb_slow_create", state: "started" }), { status: 200 })), 95000);
          signal?.addEventListener("abort", () => {
            clearTimeout(tid);
            reject(signal.reason || new Error("aborted"));
          });
          return;
        }
        reject(new Error(`Unexpected fetch ${m} ${u}`));
      });
    try {
      const kv = makeMemoryKv();
      const env = {
        DAYTONA_API_KEY: "dtn_key",
        DAYTONA_INFER_SNAPSHOT: "",
        DAYTONA_INFER_FALLBACK_SNAPSHOT: "",
        DAYTONA_INFER_SPOT: "false",
        DAYTONA_INFER_GPUS: "L40S",
        INFER_SANDBOX: kv,
      };
      const res = await clock.runUntilSettled(ensureInferenceSandbox(env, { tier: "standard" }));
      assert.equal(res.ok, false);
      assert.equal(res.warming, true);
      assert.equal(res.status, 503);
      assert.equal(res.warmingCause, "fallback_create_timeout");
      assert.ok(res.pendingName, "Must preserve pendingName on fallback create timeout");
      assert.ok(clock.elapsed() <= 72000, `Expected <= 72000ms, got ${clock.elapsed()}ms`);
      const cached = JSON.parse(await kv.get(INFER_KV_KEY));
      assert.equal(cached.pending_name, res.pendingName);
    } finally {
      clock.restore();
      globalThis.fetch = origFetch;
    }
  }

  // Subcase 2: 55s fallback create (state='creating') + endless transitional poll -> waitForSandboxStarted clamped to <=72s
  {
    const clock = installDeterministicFakeClock();
    globalThis.fetch = (url, init = {}) =>
      new Promise((resolve, reject) => {
        const u = String(url);
        const m = String(init.method || "GET").toUpperCase();
        const signal = init.signal;
        if (u === `${DAYTONA_DEFAULT_API_URL}/sandbox` && m === "POST") {
          const tid = setTimeout(() => resolve(new Response(JSON.stringify({ id: "sbx_fb_wait", state: "creating" }), { status: 200 })), 55000);
          signal?.addEventListener("abort", () => { clearTimeout(tid); reject(signal.reason || new Error("aborted")); });
          return;
        }
        if (u === `${DAYTONA_DEFAULT_API_URL}/sandbox/sbx_fb_wait` && m === "GET") {
          const tid = setTimeout(() => resolve(new Response(JSON.stringify({ id: "sbx_fb_wait", state: "creating" }), { status: 200 })), 1000);
          signal?.addEventListener("abort", () => { clearTimeout(tid); reject(signal.reason || new Error("aborted")); });
          return;
        }
        reject(new Error(`Unexpected fetch ${m} ${u}`));
      });
    try {
      const kv = makeMemoryKv();
      const env = {
        DAYTONA_API_KEY: "dtn_key",
        DAYTONA_INFER_SNAPSHOT: "",
        DAYTONA_INFER_FALLBACK_SNAPSHOT: "",
        DAYTONA_INFER_SPOT: "false",
        DAYTONA_INFER_GPUS: "L40S",
        INFER_SANDBOX: kv,
      };
      const res = await clock.runUntilSettled(ensureInferenceSandbox(env, { tier: "standard" }));
      assert.equal(res.ok, false);
      assert.equal(res.warming, true);
      assert.equal(res.status, 503);
      assert.equal(res.warmingCause, "fallback_starting");
      assert.equal(res.sandboxId, "sbx_fb_wait");
      assert.ok(clock.elapsed() <= 72000, `Expected <= 72000ms, got ${clock.elapsed()}ms`);
    } finally {
      clock.restore();
      globalThis.fetch = origFetch;
    }
  }

  // Subcase 3: 55s fallback create (started) + stalled preview lookup (50s) -> returns retryable 503 by 72s preserving sandbox in KV
  {
    const clock = installDeterministicFakeClock();
    globalThis.fetch = (url, init = {}) =>
      new Promise((resolve, reject) => {
        const u = String(url);
        const m = String(init.method || "GET").toUpperCase();
        const signal = init.signal;
        if (u === `${DAYTONA_DEFAULT_API_URL}/sandbox` && m === "POST") {
          const tid = setTimeout(() => resolve(new Response(JSON.stringify({ id: "sbx_fb_prev", state: "started" }), { status: 200 })), 55000);
          signal?.addEventListener("abort", () => { clearTimeout(tid); reject(signal.reason || new Error("aborted")); });
          return;
        }
        if (u.includes("/ports/8000/preview-url")) {
          const tid = setTimeout(() => resolve(new Response(JSON.stringify({ url: "https://fb-prev.test", token: "tok" }), { status: 200 })), 50000);
          signal?.addEventListener("abort", () => { clearTimeout(tid); reject(signal.reason || new Error("aborted")); });
          return;
        }
        reject(new Error(`Unexpected fetch ${m} ${u}`));
      });
    try {
      const kv = makeMemoryKv();
      const env = {
        DAYTONA_API_KEY: "dtn_key",
        DAYTONA_INFER_SNAPSHOT: "",
        DAYTONA_INFER_FALLBACK_SNAPSHOT: "",
        DAYTONA_INFER_SPOT: "false",
        DAYTONA_INFER_GPUS: "L40S",
        INFER_SANDBOX: kv,
      };
      const res = await clock.runUntilSettled(ensureInferenceSandbox(env, { tier: "standard" }));
      assert.equal(res.ok, false);
      assert.equal(res.warming, true);
      assert.equal(res.status, 503);
      assert.equal(res.warmingCause, "fallback_preview_timeout");
      assert.equal(res.sandboxId, "sbx_fb_prev");
      assert.ok(clock.elapsed() <= 72000, `Expected <= 72000ms, got ${clock.elapsed()}ms`);
      const cached = JSON.parse(await kv.get(INFER_KV_KEY));
      assert.equal(cached.sandbox_id, "sbx_fb_prev");
    } finally {
      clock.restore();
      globalThis.fetch = origFetch;
    }
  }

  // Subcase 4: 55s fallback create + fast preview & launch + unready health with healthWaitMs=45s -> clamped to 72s (not 100s)
  {
    const clock = installDeterministicFakeClock();
    globalThis.fetch = (url, init = {}) =>
      new Promise((resolve, reject) => {
        const u = String(url);
        const m = String(init.method || "GET").toUpperCase();
        const signal = init.signal;
        if (u === `${DAYTONA_DEFAULT_API_URL}/sandbox` && m === "POST") {
          const tid = setTimeout(() => resolve(new Response(JSON.stringify({ id: "sbx_fb_hlth", state: "started", toolboxProxyUrl: "https://tb-fb.test" }), { status: 200 })), 55000);
          signal?.addEventListener("abort", () => { clearTimeout(tid); reject(signal.reason || new Error("aborted")); });
          return;
        }
        if (u.includes("/ports/8000/preview-url")) {
          return resolve(new Response(JSON.stringify({ url: "https://fb-hlth.test", token: "tok" }), { status: 200 }));
        }
        if (u.startsWith("https://tb-fb.test/sbx_fb_hlth/files/upload-v2") || u.startsWith("https://tb-fb.test/sbx_fb_hlth/process/session")) {
          return resolve(new Response(JSON.stringify({ ok: true }), { status: 200 }));
        }
        if (u === "https://fb-hlth.test/health") {
          const tid = setTimeout(() => resolve(new Response(JSON.stringify({ ok: true, ready: false }), { status: 200 })), 2000);
          signal?.addEventListener("abort", () => { clearTimeout(tid); reject(signal.reason || new Error("aborted")); });
          return;
        }
        reject(new Error(`Unexpected fetch ${m} ${u}`));
      });
    try {
      const kv = makeMemoryKv();
      const env = {
        DAYTONA_API_KEY: "dtn_key",
        DAYTONA_INFER_SNAPSHOT: "",
        DAYTONA_INFER_FALLBACK_SNAPSHOT: "",
        DAYTONA_INFER_SPOT: "false",
        DAYTONA_INFER_GPUS: "L40S",
        DAYTONA_HEALTH_WAIT_MS: "45000",
        DAYTONA_HEALTH_POLL_MS: "1500",
        INFER_SANDBOX: kv,
      };
      const res = await clock.runUntilSettled(ensureInferenceSandbox(env, { tier: "standard" }));
      assert.equal(res.ok, false);
      assert.equal(res.warming, true);
      assert.equal(res.status, 503);
      assert.equal(res.warmingCause, "fallback_health_timeout");
      assert.equal(res.sandboxId, "sbx_fb_hlth");
      assert.ok(clock.elapsed() <= 72000, `Expected <= 72000ms (clamped healthWaitMs), got ${clock.elapsed()}ms`);
    } finally {
      clock.restore();
      globalThis.fetch = origFetch;
    }
  }
});

test("Solo MCP 45s cold-boot budget: slow 75s boot returns warming by 45s (before 60s client timeout) and Retry #1 after 15s returns completed draft with 0 extra bounces", async () => {
  const origFetch = globalThis.fetch;
  const clock = installDeterministicFakeClock();
  let sandboxCreateCount = 0;
  let bootStartMs = null;

  globalThis.fetch = (url, init = {}) =>
    new Promise((resolve, reject) => {
      const u = String(url);
      const m = String(init.method || "GET").toUpperCase();
      if (u === `${DAYTONA_DEFAULT_API_URL}/sandbox` && m === "POST") {
        sandboxCreateCount += 1;
        bootStartMs = clock.now;
        return resolve(
          new Response(
            JSON.stringify({
              id: "sbx_solo_mcp_75s",
              state: "started",
              snapshot: "prosode-infer-v7-l40s-fp8",
              toolboxProxyUrl: "https://tb-solo75.test",
            }),
            { status: 200 }
          )
        );
      }
      if (u === `${DAYTONA_DEFAULT_API_URL}/sandbox/sbx_solo_mcp_75s` && m === "GET") {
        return resolve(
          new Response(
            JSON.stringify({
              id: "sbx_solo_mcp_75s",
              state: "started",
              snapshot: "prosode-infer-v7-l40s-fp8",
              toolboxProxyUrl: "https://tb-solo75.test",
            }),
            { status: 200 }
          )
        );
      }
      if (u.includes("/ports/8000/preview-url")) {
        return resolve(new Response(JSON.stringify({ url: "https://solo75.preview.test", token: "tok_solo75" }), { status: 200 }));
      }
      if (u.startsWith("https://tb-solo75.test/sbx_solo_mcp_75s/")) {
        return resolve(new Response(JSON.stringify({ ok: true }), { status: 200 }));
      }
      if (u === "https://solo75.preview.test/health") {
        // Sandbox becomes ready 75s after allocation (longer than 45s MCP budget AND 60s client timeout)
        const ready = bootStartMs !== null && clock.now - bootStartMs >= 75000;
        return resolve(new Response(JSON.stringify({ ok: true, ready }), { status: 200 }));
      }
      if (u === "https://solo75.preview.test/infer" && m === "POST") {
        return resolve(
          new Response(
            JSON.stringify({
              draft: "PgBouncer 1.23 held 4,000 sockets at 18ms p99 on our 16-core box.",
              usage: { prompt_tokens: 80, completion_tokens: 24 },
              faithfulness: { anchor_recall: 1.0, zero_hallucination: true, issues: [] },
            }),
            { status: 200 }
          )
        );
      }
      reject(new Error(`Unexpected fetch ${m} ${u}`));
    });

  try {
    const kv = makeMemoryKv();
    const env = {
      DAYTONA_API_KEY: "dtn_key",
      PROSODE_INTERNAL_SECRET: "sec_solo75",
      DAYTONA_INFER_SNAPSHOT: "prosode-infer-v7-l40s-fp8",
      DAYTONA_INFER_SPOT: "false",
      DAYTONA_HEALTH_POLL_MS: "1000",
      INFER_SANDBOX: kv,
      ADAPTERS: makeMemoryR2({
        "runtime/cleanroom.py": "# cr",
        "runtime/daytona_infer_server.py": "# is",
      }),
    };

    // Attempt 1 (solo MCP client with 45s ensureBudgetMs inside a 60s client deadline):
    // MUST return warming=true by 45s so the 60s client never hits a raw socket ReadTimeout.
    const a1 = await clock.runUntilSettled(
      invokeDaytonaInference(env, { adapter_key: "a.tar.gz", notes: "test" }, { tier: "standard", ensureBudgetMs: 45000 })
    );
    const a1Elapsed = clock.elapsed();
    assert.equal(a1.ok, false);
    assert.equal(a1.warming, true);
    assert.equal(a1.status, 503);
    assert.equal(a1.warmingCause, "fresh_boot_health_timeout");
    assert.ok(a1Elapsed <= 46000, `Expected Attempt 1 warming <= 46000ms (well before 60s client timeout), got ${a1Elapsed}ms`);
    assert.equal(sandboxCreateCount, 1);

    // Solo client follows retry_after_sec=15s schedule -> sends Retry #1 at t=60s (15s before ready=true at t=75s)
    await clock.advanceBy(15000);
    const retryStart = clock.now;
    const retry1 = await clock.runUntilSettled(
      invokeDaytonaInference(env, { adapter_key: "a.tar.gz", notes: "test" }, { tier: "standard", ensureBudgetMs: 45000 })
    );
    const retry1Elapsed = clock.now - retryStart;
    assert.equal(retry1.ok, true, "Retry #1 after 15s must hold in pollUnreadyStartedHealth and return the completed draft");
    assert.equal(retry1.warming, undefined);
    assert.ok(String(retry1.data?.draft || "").includes("PgBouncer 1.23"));
    assert.ok(retry1Elapsed <= 20000, `Expected Retry #1 <= 20000ms (well within 60s client deadline), got ${retry1Elapsed}ms`);
    assert.equal(sandboxCreateCount, 1, "Retry #1 must reuse the exact same booting sandbox with 0 duplicate allocations");
  } finally {
    clock.restore();
    globalThis.fetch = origFetch;
  }
});

test("Full MCP 55s request deadline: 44s readiness + 17s /infer returns structured warming before 60s and Retry #1 completes warm with 0 duplicate charges", async () => {
  const origFetch = globalThis.fetch;
  const clock = installDeterministicFakeClock();
  const __dir = path.dirname(fileURLToPath(import.meta.url));
  const db = new DatabaseSync(":memory:");
  db.exec("PRAGMA foreign_keys = ON;");
  const migDir = path.join(__dir, "migrations");
  for (const mig of fs.readdirSync(migDir).filter((f) => f.endsWith(".sql")).sort()) {
    db.exec(fs.readFileSync(path.join(migDir, mig), "utf8"));
  }
  function makeStmt(sql, params = []) {
    return {
      bind(...args) { return makeStmt(sql, args); },
      async first() { const row = db.prepare(sql).get(...params); return row === undefined ? null : row; },
      async all() { return { results: db.prepare(sql).all(...params) }; },
      async run() { const res = db.prepare(sql).run(...params); return { meta: { changes: Number(res.changes || 0) } }; },
    };
  }
  const D1 = {
    prepare(sql) { return makeStmt(sql, []); },
    async batch(stmts) { const out = []; for (const s of stmts) out.push(await s.run()); return out; },
  };

  const userId = "usr_mcp_deadline_44_17";
  const voiceId = "voc_mcp_deadline_44_17";
  const rawKey = "prs_test_mcp_deadline_44_17_secret";
  const keyHash = crypto.createHash("sha256").update(rawKey).digest("hex");
  const initialCreditsMicros = 3_000_000;
  await D1.prepare(`INSERT INTO users (id, email, credit_balance_micros) VALUES (?, ?, ?)`)
    .bind(userId, "solo-mcp-user@example.com", initialCreditsMicros)
    .run();
  await D1.prepare(`INSERT INTO api_keys (id, user_id, name, key_prefix, key_hash) VALUES (?, ?, ?, ?, ?)`)
    .bind("key_mcp_44_17", userId, "test", rawKey.slice(0, 12), keyHash)
    .run();
  await D1.prepare(
    `INSERT INTO voices (id, user_id, slug, display_name, context_type, status, generation, sample_count, r2_adapter_key, base_model)
     VALUES (?, ?, 'solo_mcp_voice', 'Solo MCP Voice', 'essay', 'ready', 1, 30, ?, 'Qwen/Qwen3.5-9B-Base')`
  )
    .bind(voiceId, userId, `adapters/${userId}/${voiceId}/adapter.tar.gz`)
    .run();

  let sandboxCreateCount = 0;
  let inferCalls = 0;
  let bootStartMs = null;

  globalThis.fetch = (url, init = {}) =>
    new Promise((resolve, reject) => {
      const u = String(url);
      const m = String(init.method || "GET").toUpperCase();
      const signal = init.signal;
      if (u === `${DAYTONA_DEFAULT_API_URL}/sandbox` && m === "POST") {
        sandboxCreateCount += 1;
        bootStartMs = clock.now;
        return resolve(
          new Response(
            JSON.stringify({
              id: "sbx_mcp_44_17",
              state: "started",
              snapshot: "prosode-infer-v7-l40s-fp8",
              toolboxProxyUrl: "https://tb-4417.test",
            }),
            { status: 200 }
          )
        );
      }
      if (u === `${DAYTONA_DEFAULT_API_URL}/sandbox/sbx_mcp_44_17` && m === "GET") {
        return resolve(
          new Response(
            JSON.stringify({
              id: "sbx_mcp_44_17",
              state: "started",
              snapshot: "prosode-infer-v7-l40s-fp8",
              toolboxProxyUrl: "https://tb-4417.test",
            }),
            { status: 200 }
          )
        );
      }
      if (u.includes("/ports/8000/preview-url")) {
        return resolve(new Response(JSON.stringify({ url: "https://mcp4417.preview.test", token: "tok_4417" }), { status: 200 }));
      }
      if (u.startsWith("https://tb-4417.test/sbx_mcp_44_17/")) {
        return resolve(new Response(JSON.stringify({ ok: true }), { status: 200 }));
      }
      if (u === "https://mcp4417.preview.test/health") {
        // Readiness flips true at exactly 44s after sandbox allocation!
        const ready = bootStartMs !== null && clock.now - bootStartMs >= 44000;
        return resolve(new Response(JSON.stringify({ ok: true, ready }), { status: 200 }));
      }
      if (u === "https://mcp4417.preview.test/infer" && m === "POST") {
        inferCalls += 1;
        const body = JSON.parse(init.body || "{}");
        // Calls 1 & 2 take 17s (cold 44s+17s=61s -> bounded at 55s; warm retry -> 17s);
        // Call 3 simulates a 62s warm long-form Pro/Standard rewrite (>55s) that MUST NOT loop as "warming"!
        const delayMs = JSON.stringify(body).includes("LONG_WARM_62S") ? 62000 : 17000;
        const tid = setTimeout(() => {
          resolve(
            new Response(
              JSON.stringify({
                draft: delayMs === 62000
                  ? "Long-form warm rewrite completed without false warming loop."
                  : "PgBouncer 1.23 held 4,000 sockets at 18ms p99 on our 16-core box.",
                input_tokens: 180,
                output_tokens: 45,
                faithfulness: { anchor_recall: 1.0, zero_hallucination: true, issues: [] },
              }),
              { status: 200 }
            )
          );
        }, delayMs);
        signal?.addEventListener("abort", () => {
          clearTimeout(tid);
          reject(signal.reason || new Error("aborted"));
        });
        return;
      }
      reject(new Error(`Unexpected fetch ${m} ${u}`));
    });

  try {
    const kv = makeMemoryKv();
    const env = {
      DB: D1,
      INFER_SANDBOX: kv,
      ADAPTERS: makeMemoryR2({
        "runtime/cleanroom.py": "# cr",
        "runtime/daytona_infer_server.py": "# is",
      }),
      DAYTONA_API_KEY: "dtn_key",
      PROSODE_INTERNAL_SECRET: "sec_4417",
      DAYTONA_INFER_SNAPSHOT: "prosode-infer-v7-l40s-fp8",
      DAYTONA_INFER_SPOT: "false",
      DAYTONA_HEALTH_POLL_MS: "1000",
      INPUT_PRICE_PER_M_CENTS: "300",
      OUTPUT_PRICE_PER_M_CENTS: "1000",
    };

    const makeMcpReq = (id) =>
      new Request("https://prosode.dev/v1/mcp", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${rawKey}`,
          "Content-Type": "application/json",
          "User-Agent": "ChatGPT-MCP/1.0",
        },
        body: JSON.stringify({
          jsonrpc: "2.0",
          id,
          method: "tools/call",
          params: {
            name: "draft_in_voice",
            arguments: {
              model: "solo_mcp_voice",
              tier: "standard",
              notes: "- PgBouncer 1.23 held 4,000 sockets at 18ms p99 on a 16-core box",
            },
          },
        }),
      });

    // Attempt 1 through real MCP handler: 44s readiness + 17s /infer MUST NOT hit 60s!
    // Must return structured MCP warming response <= 55s with ZERO credit charge and sandbox preserved in KV.
    const r1Start = clock.now;
    const r1Resp = await clock.runUntilSettled(worker.fetch(makeMcpReq(1), env, {}));
    const r1Elapsed = clock.now - r1Start;
    assert.equal(r1Resp.status, 200);
    const r1Json = await r1Resp.json();
    const r1Sc = r1Json.result.structuredContent;
    assert.equal(r1Sc.warming, true, "Attempt 1 must return structured warming=true before 60s");
    assert.equal(r1Sc.warming_cause, "infer_deadline_timeout");
    assert.equal(r1Sc.retry_after_sec, 15);
    assert.ok(r1Elapsed <= 56000 && r1Elapsed < 60000, `Expected Attempt 1 < 60000ms (<=55s budget), got ${r1Elapsed}ms`);
    assert.equal(sandboxCreateCount, 1);
    assert.equal(inferCalls, 1);

    // Verify ZERO credits deducted and ZERO usage_events recorded on Attempt 1!
    const userAfter1 = await D1.prepare(`SELECT credit_balance_micros FROM users WHERE id = ?`).bind(userId).first();
    const usageAfter1 = await D1.prepare(`SELECT COUNT(*) AS cnt FROM usage_events WHERE user_id = ?`).bind(userId).first();
    assert.equal(userAfter1.credit_balance_micros, initialCreditsMicros, "Timed-out Attempt 1 must deduct 0 credits");
    assert.equal(usageAfter1.cnt, 0, "Timed-out Attempt 1 must record 0 usage_events");

    // Verify warm ready sandbox is STILL cached in KV (NOT evicted!)
    const cachedAfter1 = JSON.parse(await kv.get(INFER_KV_KEY));
    assert.equal(cachedAfter1.sandbox_id, "sbx_mcp_44_17");

    // Retry #1 after 15s: reuses the ALREADY-READY sandbox, completes 17s /infer cleanly in ~17s (< 60s),
    // and deducts credits EXACTLY ONCE (zero duplicate charges)!
    await clock.advanceBy(15000);
    const r2Start = clock.now;
    const r2Resp = await clock.runUntilSettled(worker.fetch(makeMcpReq(2), env, {}));
    const r2Elapsed = clock.now - r2Start;
    assert.equal(r2Resp.status, 200);
    const r2Json = await r2Resp.json();
    const r2Sc = r2Json.result.structuredContent;
    assert.equal(Boolean(r2Sc.warming), false, "Retry #1 must return completed draft, not warming");
    assert.ok(String(r2Sc.draft || "").includes("PgBouncer 1.23"));
    assert.ok(r2Elapsed <= 20000 && r2Elapsed < 60000, `Expected Retry #1 ~17s (< 60s), got ${r2Elapsed}ms`);
    assert.equal(sandboxCreateCount, 1, "Retry #1 must reuse warm sandbox without cold-creating another");

    const userAfter2 = await D1.prepare(`SELECT credit_balance_micros FROM users WHERE id = ?`).bind(userId).first();
    const usageAfter2 = await D1.prepare(`SELECT COUNT(*) AS cnt, SUM(cost_micros) AS total_cost FROM usage_events WHERE user_id = ?`).bind(userId).first();
    assert.equal(usageAfter2.cnt, 1, "Exactly 1 usage_event must be recorded across Attempt 1 + Retry #1 (0 duplicate charges)");
    assert.ok(usageAfter2.total_cost > 0, "Retry #1 must charge positive cost");
    assert.equal(
      userAfter2.credit_balance_micros,
      initialCreditsMicros - usageAfter2.total_cost,
      "User balance must reflect exactly 1 charge"
    );

    // Warm 62s long-form generation (>55s) on the already-ready sandbox MUST NOT be aborted as "warming"!
    const makeWarmLongReq = () =>
      new Request("https://prosode.dev/v1/mcp", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${rawKey}`,
          "Content-Type": "application/json",
          "User-Agent": "ClaudeCode-MCP/1.0",
        },
        body: JSON.stringify({
          jsonrpc: "2.0",
          id: 3,
          method: "tools/call",
          params: {
            name: "draft_in_voice",
            arguments: {
              model: "solo_mcp_voice",
              tier: "standard",
              notes: "- LONG_WARM_62S full long-form rewrite taking 62s on a warm GPU",
            },
          },
        }),
      });
    const r3Start = clock.now;
    const r3Resp = await clock.runUntilSettled(worker.fetch(makeWarmLongReq(), env, {}));
    const r3Elapsed = clock.now - r3Start;
    assert.equal(r3Resp.status, 200);
    const r3Json = await r3Resp.json();
    const r3Sc = r3Json.result.structuredContent;
    assert.equal(Boolean(r3Sc.warming), false, "Warm 62s long-form generation must NOT falsely return warming");
    assert.ok(String(r3Sc.draft || "").includes("without false warming loop"));
    assert.ok(r3Elapsed >= 62000, `Expected warm 62s draft to run to completion, got ${r3Elapsed}ms`);
    const usageAfter3 = await D1.prepare(`SELECT COUNT(*) AS cnt FROM usage_events WHERE user_id = ?`).bind(userId).first();
    assert.equal(usageAfter3.cnt, 2, "Warm 62s draft must bill cleanly once (total 2 across Retry #1 + Warm 62s)");

    // Also verify audience/tense/goal/register validation & atomic POV/audience/tense micro-patches via real /v1/revise & /v1/draft
    const badTense = await worker.fetch(
      new Request("https://prosode.dev/v1/draft", {
        method: "POST",
        headers: { Authorization: `Bearer ${rawKey}`, "Content-Type": "application/json" },
        body: JSON.stringify({ model: "solo_mcp_voice", notes: ["test"], tense: "pluperfect" }),
      }),
      env,
      {}
    );
    assert.equal(badTense.status, 400);
    const badReg = await worker.fetch(
      new Request("https://prosode.dev/v1/draft", {
        method: "POST",
        headers: { Authorization: `Bearer ${rawKey}`, "Content-Type": "application/json" },
        body: JSON.stringify({ model: "solo_mcp_voice", notes: ["test"], register: "academic" }),
      }),
      env,
      {}
    );
    assert.equal(badReg.status, 400);
    const atomicMicro = await worker.fetch(
      new Request("https://prosode.dev/v1/revise", {
        method: "POST",
        headers: { Authorization: `Bearer ${rawKey}`, "Content-Type": "application/json" },
        body: JSON.stringify({
          model: "solo_mcp_voice",
          mode: "atomic",
          draft: "I've moved your billing webhooks. Your staff checked it. I've bought a $40 pan 6 years ago. We're seeing 19ms p99.",
          replacements: [
            { find: "I've moved your", replace: "I moved the" },
            { find: "Your staff", replace: "Staff" },
            { find: "I've bought", replace: "I bought" },
            { find: "We're seeing", replace: "I'm seeing" },
          ],
        }),
      }),
      env,
      {}
    );
    assert.equal(atomicMicro.status, 200);
    const atomicOut = await atomicMicro.json();
    assert.equal(atomicOut.revise_mode, "atomic");
    assert.equal(atomicOut.draft, "I moved the billing webhooks. Staff checked it. I bought a $40 pan 6 years ago. I'm seeing 19ms p99.");

    // Verify atomic replace: "" cleanly strips zero-substance slop lead-ins/clauses and tidies spacing + sentence-start case
    const atomicPrune = await worker.fetch(
      new Request("https://prosode.dev/v1/revise", {
        method: "POST",
        headers: { Authorization: `Bearer ${rawKey}`, "Content-Type": "application/json" },
        body: JSON.stringify({
          model: "solo_mcp_voice",
          mode: "atomic",
          draft: "Here's the latest migration! Best of all, latency dropped to 12ms, resulting in a massive reduction. The most embarrassing part? The bug sat for 6 months.",
          replacements: [
            { find: "Here's the latest migration! ", replace: "" },
            { find: "Best of all, ", replace: "" },
            { find: ", resulting in a massive reduction", replace: "" },
            { find: "The most embarrassing part? ", replace: "" },
          ],
        }),
      }),
      env,
      {}
    );
    assert.equal(atomicPrune.status, 200);
    const pruneOut = await atomicPrune.json();
    assert.equal(pruneOut.revise_mode, "atomic");
    assert.equal(pruneOut.draft, "Latency dropped to 12ms. The bug sat for 6 months.");

    // Scoped capitalization regression (Trueground rev 51): deleting 'The best part?' must preserve
    // untouched lowercase author styling byte-for-byte on BOTH replacements(replace:'') and deletions[]!
    const lowercaseAuthor = "i write in lowercase. my pen works. The best part? it costs less.";
    const scopedRep = await worker.fetch(
      new Request("https://prosode.dev/v1/revise", {
        method: "POST",
        headers: { Authorization: `Bearer ${rawKey}`, "Content-Type": "application/json" },
        body: JSON.stringify({
          model: "solo_mcp_voice",
          mode: "atomic",
          draft: lowercaseAuthor,
          replacements: [{ find: "The best part?", replace: "" }],
        }),
      }),
      env,
      {}
    );
    assert.equal(scopedRep.status, 200);
    const scopedRepOut = await scopedRep.json();
    assert.equal(scopedRepOut.draft, "i write in lowercase. my pen works. It costs less.");

    const scopedDel = await worker.fetch(
      new Request("https://prosode.dev/v1/revise", {
        method: "POST",
        headers: { Authorization: `Bearer ${rawKey}`, "Content-Type": "application/json" },
        body: JSON.stringify({
          model: "solo_mcp_voice",
          mode: "atomic",
          draft: lowercaseAuthor,
          deletions: ["The best part?"],
        }),
      }),
      env,
      {}
    );
    assert.equal(scopedDel.status, 200);
    const scopedDelOut = await scopedDel.json();
    assert.equal(scopedDelOut.draft, "i write in lowercase. my pen works. It costs less.");
  } finally {
    clock.restore();
    globalThis.fetch = origFetch;
  }
});

test("Single 72s deadline: slow INFER_SANDBOX KV write recomputes remainingBudgetMs before createSandbox (snapshot + fallback)", async () => {
  const origFetch = globalThis.fetch;
  for (const snapshotMode of ["prosode-infer-v7-l40s-fp8", ""]) {
    const clock = installDeterministicFakeClock();
    let createCalls = 0;
    globalThis.fetch = async (url, init = {}) => {
      if (String(url) === `${DAYTONA_DEFAULT_API_URL}/sandbox` && init.method === "POST") {
        createCalls += 1;
        return new Response(JSON.stringify({ id: "sbx_should_not_run", state: "started" }), { status: 200 });
      }
      throw new Error(`Unexpected fetch ${init.method || "GET"} ${url}`);
    };
    const slowKvStore = new Map();
    const slowKv = {
      async get(k) { return slowKvStore.has(k) ? slowKvStore.get(k) : null; },
      async put(k, v) {
        // Simulate a 71.5s KV write leaving only 500ms (< 1000ms) before the 72s deadline!
        await new Promise((r) => setTimeout(r, 71500));
        slowKvStore.set(k, String(v));
      },
    };
    try {
      const env = {
        DAYTONA_API_KEY: "dtn_key",
        DAYTONA_INFER_SNAPSHOT: snapshotMode,
        DAYTONA_INFER_FALLBACK_SNAPSHOT: "",
        DAYTONA_INFER_SPOT: "false",
        DAYTONA_INFER_GPUS: "L40S",
        INFER_SANDBOX: slowKv,
      };
      const res = await clock.runUntilSettled(ensureInferenceSandbox(env, { tier: "standard" }));
      assert.equal(res.ok, false);
      assert.equal(res.warming, true);
      assert.equal(res.status, 503);
      assert.equal(res.warmingCause, snapshotMode ? "alloc_budget_exhausted" : "fallback_budget_exhausted");
      assert.equal(createCalls, 0, "Must NOT call createSandbox with stale pre-KV budget when <=1000ms remains");
      assert.ok(clock.elapsed() <= 72000, `Expected <=72000ms, got ${clock.elapsed()}ms`);
    } finally {
      clock.restore();
      globalThis.fetch = origFetch;
    }
  }
});

test("spawnTrainingSandbox falls back from spot:false HTTP 400 GPU-credit error to spot:true cleanly", async () => {
  const origFetch = globalThis.fetch;
  const createPayloads = [];
  globalThis.fetch = async (url, init = {}) => {
    const u = String(url);
    const method = String(init.method || "GET").toUpperCase();
    if (u === `${DAYTONA_DEFAULT_API_URL}/sandbox` && method === "POST") {
      const body = JSON.parse(String(init.body || "{}"));
      createPayloads.push(body);
      if (body.spot === false) {
        return new Response(
          JSON.stringify({ message: "Organization doesn't have GPU credits. Add more by visiting the Wallet page" }),
          { status: 400, headers: { "Content-Type": "application/json" } }
        );
      }
      return new Response(
        JSON.stringify({
          id: "sbx_train_spot_ok",
          state: "started",
          toolboxProxyUrl: "https://tb-spot-ok.test",
        }),
        { status: 200, headers: { "Content-Type": "application/json" } }
      );
    }
    if (u.startsWith("https://tb-spot-ok.test/")) {
      return new Response(JSON.stringify({ ok: true }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    }
    throw new Error(`Unexpected fetch ${method} ${u}`);
  };
  try {
    const env = {
      DAYTONA_API_KEY: "dtn_spot_fallback_test",
      DAYTONA_TRAIN_SPOT: "false",
      DAYTONA_TRAIN_GPUS: "H200",
    };
    const res = await spawnTrainingSandbox(env, {
      job_id: "job_spot_fb_1",
      voice_id: "voc_spot_fb_1",
      samples_r2_key: "samples/u/v/train.jsonl",
      adapter_key: "adapters/u/v/adapter.tar.gz",
      callback_url: "https://prosode-staging.jordan-624.workers.dev/internal/jobs/job_spot_fb_1/webhook",
    });
    assert.equal(res.ok, true);
    assert.equal(res.dispatched, true);
    assert.equal(res.providerJobId, "sbx_train_spot_ok");
    assert.equal(createPayloads.length, 2, "Expected spot:false attempt followed by automatic spot:true fallback");
    assert.equal(createPayloads[0].spot, false);
    assert.equal(createPayloads[1].spot, true);
  } finally {
    globalThis.fetch = origFetch;
  }
});

test("P0 /tmp/prosode_infer.booting PID fix: never writes bash session PID ($$), checks live uvicorn via pgrep and stores $!", async () => {
  const origFetch = globalThis.fetch;
  for (const snap of ["prosode-infer-v7-l40s-fp8", "prosode-infer-v3"]) {
    let launchCmd = "";
    globalThis.fetch = async (url, init = {}) => {
      const u = String(url);
      const m = String(init.method || "GET").toUpperCase();
      if (u === `${DAYTONA_DEFAULT_API_URL}/sandbox` && m === "POST") {
        return new Response(
          JSON.stringify({
            id: `sbx_pid_${snap}`,
            state: "started",
            snapshot: snap,
            toolboxProxyUrl: "https://tb-pid.test",
          }),
          { status: 200 }
        );
      }
      if (u.includes("/ports/8000/preview-url")) {
        return new Response(JSON.stringify({ url: `https://pid-${snap}.preview.test`, token: "tok_pid" }), { status: 200 });
      }
      if (u.endsWith("/exec")) {
        launchCmd = JSON.parse(init.body || "{}").command || "";
        return new Response(JSON.stringify({ ok: true }), { status: 200 });
      }
      if (u.startsWith("https://tb-pid.test/")) {
        return new Response(JSON.stringify({ ok: true }), { status: 200 });
      }
      if (u.endsWith("/health")) {
        return new Response(JSON.stringify({ ok: true, ready: true }), { status: 200 });
      }
      return new Response("not found", { status: 404 });
    };

    try {
      const env = {
        DAYTONA_API_KEY: "dtn_key",
        PROSODE_INTERNAL_SECRET: "sec_pid",
        DAYTONA_INFER_SNAPSHOT: snap,
        DAYTONA_INFER_SPOT: "false",
        DAYTONA_INFER_AUTO_STOP_MIN: "5",
        DAYTONA_HEALTH_POLL_MS: "20",
        INFER_SANDBOX: makeMemoryKv(),
        ADAPTERS: makeMemoryR2({
          "runtime/cleanroom.py": "# cr",
          "runtime/daytona_infer_server.py": "# srv",
        }),
      };
      const res = await ensureInferenceSandbox(env);
      assert.equal(res.ok, true);
      assert.ok(!launchCmd.includes("echo $$"), `${snap}: launch command must NEVER write bash session PID (echo $$)`);
      assert.ok(launchCmd.includes("pgrep -f"), `${snap}: launch command must check actual uvicorn process with pgrep -f`);
      assert.ok(launchCmd.includes("daytona_infer_server:app"), `${snap}: launch command must match daytona_infer_server:app`);
      assert.ok(
        launchCmd.includes("nohup uvicorn daytona_infer_server:app") && launchCmd.includes("echo $! > /tmp/prosode_infer.booting"),
        `${snap}: launch command must background uvicorn with nohup and write child PID ($!) to /tmp/prosode_infer.booting`
      );
      if (snap === "prosode-infer-v3") {
        assert.ok(
          launchCmd.includes("/tmp/prosode_infer.setup.pid") && launchCmd.includes("trap 'rm -f /tmp/prosode_infer.setup.pid' EXIT"),
          "Unbaked snapshot must guard concurrent pip setup with a child-PID setup lock cleaned up on EXIT"
        );
      }
    } finally {
      globalThis.fetch = origFetch;
    }
  }
});

test("P0 needsBootAutoStopGuard guards ALL non-warm snapshots (including v7+) whenever desiredAutoStop < 4", () => {
  assert.equal(needsBootAutoStopGuard("prosode-infer-v7-l40s-fp8", false, 1), true);
  assert.equal(needsBootAutoStopGuard("prosode-infer-v7-l40s-fp8", false, 2), true);
  assert.equal(needsBootAutoStopGuard("prosode-infer-v7-l40s-fp8", false, 3), true);
  assert.equal(needsBootAutoStopGuard("prosode-infer-v8-b200", false, 3), true);
  assert.equal(needsBootAutoStopGuard("prosode-infer-v5", false, 1), true);
  assert.equal(needsBootAutoStopGuard("prosode-heavy-infer-v2-pro6000", false, 2), true);
  assert.equal(needsBootAutoStopGuard("", false, 1), true);
  // Not needed when warm=true or desiredAutoStop >= 4
  assert.equal(needsBootAutoStopGuard("prosode-infer-v7-l40s-fp8", true, 0), false);
  assert.equal(needsBootAutoStopGuard("prosode-infer-v7-l40s-fp8", false, 4), false);
  assert.equal(needsBootAutoStopGuard("prosode-infer-v7-l40s-fp8", false, 5), false);
  assert.equal(needsBootAutoStopGuard("prosode-heavy-infer-v2-pro6000", false, 5), false);
});

test("P0 primaryBootFailMs defaults to 35000ms so a 28s slow v7 boot succeeds without falsely tripping v5 cooldown", async () => {
  assert.equal(DEFAULT_PRIMARY_BOOT_FAIL_MS, 35000);
  const origFetch = globalThis.fetch;
  const clock = installDeterministicFakeClock();
  const createdSnaps = [];
  let bootAt = null;

  globalThis.fetch = async (url, init = {}) => {
    const u = String(url);
    const m = String(init.method || "GET").toUpperCase();
    if (u === `${DAYTONA_DEFAULT_API_URL}/sandbox` && m === "POST") {
      const body = JSON.parse(init.body || "{}");
      createdSnaps.push(body.snapshot);
      bootAt = clock.now;
      return new Response(
        JSON.stringify({
          id: "sbx_v7_28s",
          state: "started",
          snapshot: body.snapshot,
          toolboxProxyUrl: "https://tb-28s.test",
        }),
        { status: 200 }
      );
    }
    if (u.includes("/ports/8000/preview-url")) {
      return new Response(JSON.stringify({ url: "https://v7-28s.preview.test", token: "tok_28s" }), { status: 200 });
    }
    if (u.startsWith("https://tb-28s.test/")) {
      return new Response(JSON.stringify({ ok: true }), { status: 200 });
    }
    if (u === "https://v7-28s.preview.test/health") {
      const age = clock.now - bootAt;
      // Unhealthy (502) for 28s (> old 22s default, < new 35s default), then ready at 29s!
      if (age < 28000) return new Response("502 starting", { status: 502 });
      return new Response(JSON.stringify({ ok: true, ready: age >= 29000 }), { status: 200 });
    }
    throw new Error(`Unexpected fetch ${m} ${u}`);
  };

  try {
    const kv = makeMemoryKv();
    const env = {
      DAYTONA_API_KEY: "dtn_key",
      PROSODE_INTERNAL_SECRET: "sec_28s",
      DAYTONA_INFER_SNAPSHOT: "prosode-infer-v7-l40s-fp8",
      DAYTONA_INFER_FALLBACK_SNAPSHOT: "prosode-infer-v5",
      DAYTONA_INFER_SPOT: "false",
      DAYTONA_INFER_AUTO_STOP_MIN: "5",
      DAYTONA_HEALTH_POLL_MS: "1000",
      INFER_SANDBOX: kv,
      ADAPTERS: makeMemoryR2({
        "runtime/cleanroom.py": "# cr",
        "runtime/daytona_infer_server.py": "# srv",
      }),
    };
    const res = await clock.runUntilSettled(ensureInferenceSandbox(env, { tier: "standard" }));
    assert.equal(res.ok, true);
    assert.equal(res.sandboxId, "sbx_v7_28s");
    assert.deepEqual(createdSnaps, ["prosode-infer-v7-l40s-fp8"], "28s v7 boot must NOT trip cooldown onto v5");
    assert.equal(await kv.get(INFER_PRIMARY_COOLDOWN_KV_KEY), null);
  } finally {
    clock.restore();
    globalThis.fetch = origFetch;
  }
});

test("P0 Heavy autoBootGraceMs=6000 polls every 500ms so R2-syncing entrypoint avoids duplicate toolbox launch and fast 1.5s boots don't wait 6s", async () => {
  assert.equal(HEAVY_AUTOBOOT_GRACE_MS, 6000);
  const origFetch = globalThis.fetch;

  for (const bindDelayMs of [1500, 3500]) {
    const clock = installDeterministicFakeClock();
    let allocAt = null;
    let toolboxCalls = 0;

    globalThis.fetch = async (url, init = {}) => {
      const u = String(url);
      const m = String(init.method || "GET").toUpperCase();
      if (u === `${DAYTONA_DEFAULT_API_URL}/sandbox` && m === "POST") {
        const body = JSON.parse(init.body || "{}");
        allocAt = clock.now;
        return new Response(
          JSON.stringify({
            id: `sbx_hv_${bindDelayMs}`,
            state: "started",
            snapshot: body.snapshot,
            toolboxProxyUrl: "https://tb-hv.test",
          }),
          { status: 200 }
        );
      }
      if (u.includes("/ports/8000/preview-url")) {
        return new Response(JSON.stringify({ url: `https://hv-${bindDelayMs}.preview.test`, token: "tok_hv" }), { status: 200 });
      }
      if (u.startsWith("https://tb-hv.test/")) {
        toolboxCalls += 1;
        return new Response(JSON.stringify({ ok: true }), { status: 200 });
      }
      if (u === `https://hv-${bindDelayMs}.preview.test/health`) {
        const age = clock.now - allocAt;
        if (age < bindDelayMs) return new Response("502 syncing R2", { status: 502 });
        return new Response(JSON.stringify({ ok: true, ready: true }), { status: 200 });
      }
      throw new Error(`Unexpected fetch ${m} ${u}`);
    };

    try {
      const env = {
        DAYTONA_API_KEY: "dtn_key",
        PROSODE_INTERNAL_SECRET: "sec_hv",
        DAYTONA_HEAVY_INFER_SNAPSHOT: "prosode-heavy-infer-v2-pro6000",
        DAYTONA_HEAVY_INFER_SPOT: "false",
        DAYTONA_HEAVY_AUTO_STOP_MIN: "5",
        DAYTONA_HEALTH_POLL_MS: "1000",
        INFER_SANDBOX: makeMemoryKv(),
      };
      const t0 = clock.now;
      const res = await clock.runUntilSettled(ensureInferenceSandbox(env, { tier: "pro" }));
      const elapsed = clock.now - t0;
      assert.equal(res.ok, true);
      assert.equal(toolboxCalls, 0, `Heavy entrypoint binding at ${bindDelayMs}ms must NOT trigger duplicate toolbox upload/exec`);
      assert.ok(
        elapsed >= bindDelayMs && elapsed <= bindDelayMs + 500,
        `Heavy grace polling (500ms) should finish right around ${bindDelayMs}ms (got ${elapsed}ms, not full 6000ms)`
      );
    } finally {
      clock.restore();
      globalThis.fetch = origFetch;
    }
  }
});

test("P0 dead started sandbox failing cached+refreshed /health past 45s is evicted immediately instead of looping 5 minutes", async () => {
  assert.equal(DEAD_STARTED_SANDBOX_MS, 45000);
  const origFetch = globalThis.fetch;
  const clock = installDeterministicFakeClock();
  const deletedIds = [];
  const createdSnaps = [];
  let relaunchCalls = 0;

  globalThis.fetch = async (url, init = {}) => {
    const u = String(url);
    const m = String(init.method || "GET").toUpperCase();
    if (u === `${DAYTONA_DEFAULT_API_URL}/sandbox/sbx_dead_50s` && m === "GET") {
      return new Response(
        JSON.stringify({
          id: "sbx_dead_50s",
          state: "started",
          snapshot: "prosode-infer-v7-l40s-fp8",
          toolboxProxyUrl: "https://tb-dead50.test",
          labels: { project: "prosode-prod" },
        }),
        { status: 200 }
      );
    }
    if (u === `${DAYTONA_DEFAULT_API_URL}/sandbox/sbx_dead_50s` && m === "DELETE") {
      deletedIds.push("sbx_dead_50s");
      return new Response(JSON.stringify({ ok: true }), { status: 200 });
    }
    if (u === `${DAYTONA_DEFAULT_API_URL}/sandbox/sbx_dead_50s/ports/8000/preview-url`) {
      return new Response(JSON.stringify({ url: "https://dead50-refreshed.preview.test", token: "tok2" }), { status: 200 });
    }
    if (u.startsWith("https://dead50") && u.endsWith("/health")) {
      return new Response("502 dead uvicorn", { status: 502 });
    }
    if (u.startsWith("https://tb-dead50.test/")) {
      relaunchCalls += 1;
      return new Response(JSON.stringify({ ok: true }), { status: 200 });
    }
    if (u === `${DAYTONA_DEFAULT_API_URL}/sandbox` && m === "POST") {
      const body = JSON.parse(init.body || "{}");
      createdSnaps.push(body.snapshot);
      return new Response(
        JSON.stringify({
          id: "sbx_fresh_after_45s",
          state: "started",
          snapshot: body.snapshot,
          toolboxProxyUrl: "https://tb-fresh45.test",
          labels: { project: "prosode-prod" },
        }),
        { status: 200 }
      );
    }
    if (u === `${DAYTONA_DEFAULT_API_URL}/sandbox/sbx_fresh_after_45s/ports/8000/preview-url`) {
      return new Response(JSON.stringify({ url: "https://fresh45.preview.test", token: "tok_new" }), { status: 200 });
    }
    if (u.startsWith("https://tb-fresh45.test/")) {
      return new Response(JSON.stringify({ ok: true }), { status: 200 });
    }
    if (u === "https://fresh45.preview.test/health") {
      return new Response(JSON.stringify({ ok: true, ready: true }), { status: 200 });
    }
    throw new Error(`Unexpected fetch ${m} ${u}`);
  };

  try {
    const kv = makeMemoryKv();
    await kv.put(
      INFER_KV_KEY,
      JSON.stringify({
        sandbox_id: "sbx_dead_50s",
        snapshot: "prosode-infer-v7-l40s-fp8",
        preview_url: "https://dead50-cached.preview.test",
        preview_token: "tok1",
        warm_inference: false,
        // 50s old (> 45s DEAD_STARTED_SANDBOX_MS, well under old 5 min threshold!)
        boot_started_at: new Date(clock.now - 50000).toISOString(),
      })
    );
    const env = {
      DAYTONA_API_KEY: "dtn_key",
      PROSODE_INTERNAL_SECRET: "sec_45s",
      DAYTONA_INFER_SNAPSHOT: "prosode-infer-v7-l40s-fp8",
      DAYTONA_INFER_FALLBACK_SNAPSHOT: "prosode-infer-v5",
      DAYTONA_INFER_SPOT: "false",
      DAYTONA_INFER_AUTO_STOP_MIN: "5",
      INFER_SANDBOX: kv,
      ADAPTERS: makeMemoryR2({
        "runtime/cleanroom.py": "# cr",
        "runtime/daytona_infer_server.py": "# srv",
      }),
    };
    const res = await clock.runUntilSettled(ensureInferenceSandbox(env, { tier: "standard" }));
    assert.equal(res.ok, true);
    assert.equal(res.sandboxId, "sbx_fresh_after_45s");
    assert.equal(relaunchCalls, 0, "Dead >45s started sandbox must be evicted immediately without looping relaunch");
    assert.ok(deletedIds.includes("sbx_dead_50s"), "Dead >45s started sandbox must be deleted");
    assert.deepEqual(createdSnaps, ["prosode-infer-v5"], "Primary cooldown tripped -> fresh fallback provisioned immediately");
    const cd = JSON.parse(await kv.get(INFER_PRIMARY_COOLDOWN_KV_KEY));
    assert.equal(cd.primary, "prosode-infer-v7-l40s-fp8");
  } finally {
    clock.restore();
    globalThis.fetch = origFetch;
  }
});

test("formatWarmingDetails maps warming_stage, tier-accurate estimated_wait_sec, and calm user/MCP copy", () => {
  // Starting GPU stages
  for (const cause of ["alloc_starting", "alloc_create_timeout", "cached_wait_starting", "pending_alloc_in_flight"]) {
    const std = formatWarmingDetails("standard", cause, { toolName: "draft_in_voice" });
    assert.equal(std.warming, true);
    assert.equal(std.tier, "standard");
    assert.equal(std.warming_cause, cause);
    assert.equal(std.warming_stage, "starting_gpu");
    assert.equal(std.estimated_wait_sec, 45);
    assert.equal(std.retry_after_sec, 15);
    assert.match(std.user_message, /private writing engine/i);
    assert.ok(!/daytona/i.test(std.user_message) && !/daytona/i.test(std.message));
    assert.match(std.message, /draft_in_voice/);
  }

  // Loading weights stages
  for (const cause of ["boot_in_progress", "fresh_boot_health_timeout", "fallback_health_timeout", "reuse_launch_timeout", "reuse_health_timeout"]) {
    const pro = formatWarmingDetails("pro", cause, { toolName: "revise_in_voice" });
    assert.equal(pro.tier, "pro");
    assert.equal(pro.warming_stage, "loading_weights");
    assert.equal(pro.estimated_wait_sec, 120);
    assert.match(pro.user_message, /Prosode Pro 35B/i);
    assert.match(pro.message, /revise_in_voice/);
  }

  // Reconnecting stages (including heavy alias -> pro)
  for (const cause of ["dead_proxy_502", "dead_proxy_404"]) {
    const hv = formatWarmingDetails("heavy", cause);
    assert.equal(hv.tier, "pro");
    assert.equal(hv.warming_stage, "reconnecting");
    assert.equal(hv.estimated_wait_sec, 120);
    assert.match(hv.user_message, /Reconnecting/i);
  }
});

test("POST /v1/warm, GET /api/health warm_standard/warm_pro, /v1/chat/completions 503 server_warming, and GET /v1/voices latest_job", async () => {
  const origFetch = globalThis.fetch;
  const __dir = path.dirname(fileURLToPath(import.meta.url));
  const db = new DatabaseSync(":memory:");
  db.exec("PRAGMA foreign_keys = ON;");
  const migDir = path.join(__dir, "migrations");
  for (const mig of fs.readdirSync(migDir).filter((f) => f.endsWith(".sql")).sort()) {
    db.exec(fs.readFileSync(path.join(migDir, mig), "utf8"));
  }
  function makeStmt(sql, params = []) {
    return {
      bind(...args) { return makeStmt(sql, args); },
      async first() { const row = db.prepare(sql).get(...params); return row === undefined ? null : row; },
      async all() { return { results: db.prepare(sql).all(...params) }; },
      async run() { const res = db.prepare(sql).run(...params); return { meta: { changes: Number(res.changes || 0) } }; },
    };
  }
  const D1 = {
    prepare(sql) { return makeStmt(sql, []); },
    async batch(stmts) { const out = []; for (const s of stmts) out.push(await s.run()); return out; },
  };

  const userId = "usr_warm_ux_1";
  const voiceId = "voc_warm_ux_1";
  const rawKey = "prs_test_warm_ux_secret_key";
  const keyHash = crypto.createHash("sha256").update(rawKey).digest("hex");
  await D1.prepare(`INSERT INTO users (id, email, credit_balance_micros) VALUES (?, ?, ?)`)
    .bind(userId, "warm-ux@example.com", 3_000_000)
    .run();
  await D1.prepare(`INSERT INTO api_keys (id, user_id, name, key_prefix, key_hash) VALUES (?, ?, ?, ?, ?)`)
    .bind("key_warm_ux_1", userId, "test", rawKey.slice(0, 12), keyHash)
    .run();
  await D1.prepare(
    `INSERT INTO voices (id, user_id, slug, display_name, context_type, status, generation, sample_count, r2_adapter_key, base_model)
     VALUES (?, ?, 'warm_ux_voice', 'Warm UX Voice', 'post', 'ready', 1, 30, ?, 'Qwen/Qwen3.5-9B-Base')`
  )
    .bind(voiceId, userId, `adapters/${userId}/${voiceId}/adapter.tar.gz`)
    .run();
  await D1.prepare(
    `INSERT INTO training_jobs (id, voice_id, user_id, provider, status, progress_pct, created_at)
     VALUES ('job_old_1', ?, ?, 'daytona', 'ready', 100, '2026-12-28 01:00:00')`
  )
    .bind(voiceId, userId)
    .run();
  await D1.prepare(
    `INSERT INTO training_jobs (id, voice_id, user_id, provider, status, progress_pct, created_at)
     VALUES ('job_new_2', ?, ?, 'daytona', 'training', 65, '2026-12-30 02:00:00')`
  )
    .bind(voiceId, userId)
    .run();

  const kv = makeMemoryKv();
  const waitUntilPromises = [];
  const ctx = { waitUntil(p) { waitUntilPromises.push(p); } };
  let wakeCreateCount = 0;

  globalThis.fetch = async (url, init = {}) => {
    const u = String(url);
    const m = String(init.method || "GET").toUpperCase();
    if (u === "https://std-ready.preview.test/health") {
      return new Response(JSON.stringify({ ok: true, ready: true }), { status: 200 });
    }
    if (u === "https://pro-booting.preview.test/health") {
      return new Response(JSON.stringify({ ok: true, ready: false }), { status: 200 });
    }
    if (u === `${DAYTONA_DEFAULT_API_URL}/sandbox/sbx_pro_booting`) {
      return new Response(
        JSON.stringify({
          id: "sbx_pro_booting",
          state: "started",
          snapshot: "prosode-heavy-infer-v2-pro6000",
          createdAt: new Date().toISOString(),
          labels: { project: "prosode-prod" },
        }),
        { status: 200 }
      );
    }
    if (u === `${DAYTONA_DEFAULT_API_URL}/sandbox` && m === "POST") {
      wakeCreateCount += 1;
      return new Response(
        JSON.stringify({
          id: "sbx_woken_bg",
          state: "started",
          snapshot: "prosode-infer-v7-l40s-fp8",
          toolboxProxyUrl: "https://tb-bg.test",
          labels: { project: "prosode-prod" },
        }),
        { status: 200 }
      );
    }
    if (u.includes("/ports/8000/preview-url")) {
      return new Response(JSON.stringify({ url: "https://std-ready.preview.test", token: "tok_bg" }), { status: 200 });
    }
    if (u.startsWith("https://tb-bg.test/")) {
      return new Response(JSON.stringify({ ok: true }), { status: 200 });
    }
    throw new Error(`Unexpected fetch ${m} ${u}`);
  };

  try {
    const env = {
      DB: D1,
      ADAPTERS: makeMemoryR2({
        "runtime/cleanroom.py": "# cr",
        "runtime/daytona_infer_server.py": "# srv",
      }),
      WAITLIST: makeMemoryKv(),
      INFER_SANDBOX: kv,
      DAYTONA_API_KEY: "dtn_key",
      PROSODE_INTERNAL_SECRET: "sec_warm_ux",
      WARM_INFERENCE: "false",
      DAYTONA_INFER_SNAPSHOT: "prosode-infer-v7-l40s-fp8",
      DAYTONA_INFER_SPOT: "false",
      DAYTONA_INFER_AUTO_STOP_MIN: "5",
      DAYTONA_WARMING_POLL_WAIT_MS: "0",
      DAYTONA_HEALTH_POLL_MS: "20",
    };

    // 1. GET /v1/voices populates latest_job ({ status, progress_pct, created_at })
    const voicesResp = await worker.fetch(
      new Request("https://prosode.dev/v1/voices", {
        headers: { Authorization: `Bearer ${rawKey}` },
      }),
      env,
      ctx
    );
    assert.equal(voicesResp.status, 200);
    const voicesBody = await voicesResp.json();
    assert.equal(voicesBody.voices.length, 1);
    assert.equal(voicesBody.voices[0].latest_job_status, "training");
    assert.deepEqual(voicesBody.voices[0].latest_job, {
      status: "training",
      progress_pct: 65,
      created_at: "2026-12-30 02:00:00",
    });

    // 2. POST /v1/warm when sleeping returns immediately with warming + enqueues background wake in ctx.waitUntil
    const warmSleepResp = await worker.fetch(
      new Request("https://prosode.dev/v1/warm", {
        method: "POST",
        headers: { Authorization: `Bearer ${rawKey}`, "Content-Type": "application/json" },
        body: JSON.stringify({ tier: "standard" }),
      }),
      env,
      ctx
    );
    assert.equal(warmSleepResp.status, 200);
    const warmSleepBody = await warmSleepResp.json();
    assert.equal(warmSleepBody.ok, true);
    assert.equal(warmSleepBody.tier, "standard");
    assert.equal(warmSleepBody.status, "warming");
    assert.equal(warmSleepBody.estimated_wait_sec, 45);
    assert.ok(waitUntilPromises.length >= 1, "POST /v1/warm must schedule background ensure via ctx.waitUntil");
    await Promise.all(waitUntilPromises);
    assert.equal(wakeCreateCount, 1);

    // 3. GET /api/health reports warm_standard=true (ready) and warm_pro=false (booting) while preserving warm_inference=false
    await kv.put(
      INFER_KV_KEY,
      JSON.stringify({
        sandbox_id: "sbx_std_ready",
        preview_url: "https://std-ready.preview.test",
        preview_token: "tok_std",
        boot_started_at: new Date().toISOString(),
      })
    );
    await kv.put(
      INFER_KV_KEY_HEAVY,
      JSON.stringify({
        sandbox_id: "sbx_pro_booting",
        preview_url: "https://pro-booting.preview.test",
        preview_token: "tok_pro",
        boot_started_at: new Date().toISOString(),
      })
    );
    const healthResp = await worker.fetch(new Request("https://prosode.dev/api/health"), env, ctx);
    assert.equal(healthResp.status, 200);
    const healthBody = await healthResp.json();
    assert.equal(healthBody.warm_inference, false);
    assert.equal(healthBody.warm_standard, true);
    assert.equal(healthBody.warm_pro, false);

    // 4. POST /v1/warm when already ready returns status='ready' immediately with 0 extra sandbox creates
    const warmReadyResp = await worker.fetch(
      new Request("https://prosode.dev/v1/warm", {
        method: "POST",
        headers: { Authorization: `Bearer ${rawKey}`, "Content-Type": "application/json" },
        body: JSON.stringify({ tier: "standard" }),
      }),
      env,
      ctx
    );
    assert.equal(warmReadyResp.status, 200);
    const warmReadyBody = await warmReadyResp.json();
    assert.equal(warmReadyBody.status, "ready");
    assert.equal(warmReadyBody.estimated_wait_sec, 0);
    assert.equal(wakeCreateCount, 1);

    // 5. POST /v1/chat/completions returns structured 503 type='server_warming', code='engine_warming' when warming
    await D1.prepare(`UPDATE voices SET heavy_status = 'ready', r2_heavy_adapter_key = 'adapters/u/v/heavy.tar.gz' WHERE id = ?`)
      .bind(voiceId)
      .run();
    const chatWarmResp = await worker.fetch(
      new Request("https://prosode.dev/v1/chat/completions", {
        method: "POST",
        headers: { Authorization: `Bearer ${rawKey}`, "Content-Type": "application/json" },
        body: JSON.stringify({
          model: "warm_ux_voice",
          tier: "pro",
          messages: [{ role: "user", content: "- Shipped warming UX fixes today" }],
        }),
      }),
      env,
      ctx
    );
    assert.equal(chatWarmResp.status, 503);
    assert.equal(chatWarmResp.headers.get("Retry-After"), "15");
    const chatWarmBody = await chatWarmResp.json();
    assert.equal(chatWarmBody.error.type, "server_warming");
    assert.equal(chatWarmBody.error.code, "engine_warming");
    assert.equal(chatWarmBody.error.warming, true);
    assert.equal(chatWarmBody.error.warming_stage, "loading_weights");
    assert.equal(chatWarmBody.error.tier, "pro");
    assert.equal(chatWarmBody.error.retry_after_sec, 15);
    assert.equal(chatWarmBody.error.estimated_wait_sec, 120);
  } finally {
    globalThis.fetch = origFetch;
  }
});

test("v7 transient toolbox 502/503 right after started retries cleanly without false v5 failover or cooldown", async () => {
  const origFetch = globalThis.fetch;
  const createdSnaps = [];
  let sessionAttempts = 0;
  let execAttempts = 0;
  globalThis.fetch = async (url, init = {}) => {
    const u = String(url);
    const m = String(init.method || "GET").toUpperCase();
    if (u === "https://app.daytona.io/api/sandbox" && m === "POST") {
      const body = JSON.parse(init.body || "{}");
      createdSnaps.push(body.snapshot);
      return new Response(
        JSON.stringify({ id: "sbx_v7_tbretry", state: "started", snapshot: body.snapshot, toolboxProxyUrl: "https://tb.v7retry.test" }),
        { status: 200 }
      );
    }
    if (u.includes("/ports/8000/preview-url")) {
      return new Response(JSON.stringify({ url: "https://v7retry.preview.test", token: "tok" }), { status: 200 });
    }
    if (u.includes("/files/upload-v2")) {
      return new Response(JSON.stringify({ ok: true }), { status: 200 });
    }
    if (u === "https://tb.v7retry.test/sbx_v7_tbretry/process/session") {
      sessionAttempts += 1;
      if (sessionAttempts <= 2) {
        return new Response("502 toolbox binding", { status: 502 });
      }
      return new Response(JSON.stringify({ ok: true }), { status: 200 });
    }
    if (u.endsWith("/process/session/prosode-infer-srv/exec")) {
      execAttempts += 1;
      if (execAttempts === 1) {
        return new Response("503 toolbox busy", { status: 503 });
      }
      return new Response(JSON.stringify({ ok: true }), { status: 200 });
    }
    if (u === "https://v7retry.preview.test/health") {
      return new Response(JSON.stringify({ ok: true, ready: true }), { status: 200 });
    }
    return new Response("not found", { status: 404 });
  };

  try {
    const kv = makeMemoryKv();
    const env = {
      DAYTONA_API_KEY: "dtn_key",
      PROSODE_INTERNAL_SECRET: "sec_tbretry",
      DAYTONA_INFER_SNAPSHOT: "prosode-infer-v7-l40s-fp8",
      DAYTONA_INFER_FALLBACK_SNAPSHOT: "prosode-infer-v5",
      DAYTONA_INFER_SPOT: "true",
      DAYTONA_INFER_AUTO_STOP_MIN: "5",
      DAYTONA_TOOLBOX_RETRIES: "4",
      DAYTONA_TOOLBOX_RETRY_DELAY_MS: "10",
      DAYTONA_HEALTH_POLL_MS: "20",
      INFER_SANDBOX: kv,
      ADAPTERS: makeMemoryR2({ "runtime/cleanroom.py": "# cr", "runtime/daytona_infer_server.py": "# srv" }),
    };
    const res = await ensureInferenceSandbox(env, { tier: "standard" });
    assert.equal(res.ok, true);
    assert.equal(res.snapshot, "prosode-infer-v7-l40s-fp8");
    assert.deepEqual(createdSnaps, ["prosode-infer-v7-l40s-fp8"]);
    assert.equal(sessionAttempts, 3);
    assert.equal(execAttempts, 2);
    assert.equal(await kv.get(INFER_PRIMARY_COOLDOWN_KV_KEY), null);
  } finally {
    globalThis.fetch = origFetch;
  }
});

test("POST /v1/warm followed immediately by ensureInferenceSandbox spawns 0 duplicate sandboxes (warm_pending + fresh pending_name 404 guard)", async () => {
  const origFetch = globalThis.fetch;
  let createCalls = 0;
  let pendingNameCreated = null;
  let sandboxReadyInApi = false;
  globalThis.fetch = async (url, init = {}) => {
    const u = String(url);
    const m = String(init.method || "GET").toUpperCase();
    if (u === "https://app.daytona.io/api/sandbox" && m === "POST") {
      createCalls += 1;
      const body = JSON.parse(init.body || "{}");
      pendingNameCreated = body.name;
      await new Promise((r) => setTimeout(r, 80));
      sandboxReadyInApi = true;
      return new Response(
        JSON.stringify({ id: "sbx_single_warm", state: "started", snapshot: body.snapshot, toolboxProxyUrl: "https://tb.single.test" }),
        { status: 200 }
      );
    }
    if (u.startsWith("https://app.daytona.io/api/sandbox/") && m === "GET") {
      if (!sandboxReadyInApi) {
        return new Response("not found", { status: 404 });
      }
      return new Response(
        JSON.stringify({ id: "sbx_single_warm", state: "started", snapshot: "prosode-infer-v7-l40s-fp8", toolboxProxyUrl: "https://tb.single.test" }),
        { status: 200 }
      );
    }
    if (u.includes("/ports/8000/preview-url")) {
      return new Response(JSON.stringify({ url: "https://single.preview.test", token: "tok" }), { status: 200 });
    }
    if (u.includes("/files/upload-v2") || u.includes("/process/session")) {
      return new Response(JSON.stringify({ ok: true }), { status: 200 });
    }
    if (u === "https://single.preview.test/health") {
      return new Response(JSON.stringify({ ok: true, ready: false }), { status: 200 });
    }
    return new Response("not found", { status: 404 });
  };

  try {
    const kv = makeMemoryKv();
    const waitPromises = [];
    const ctx = { waitUntil: (p) => waitPromises.push(p) };
    const env = {
      DAYTONA_API_KEY: "dtn_key",
      PROSODE_INTERNAL_SECRET: "sec_single",
      DAYTONA_INFER_SNAPSHOT: "prosode-infer-v7-l40s-fp8",
      DAYTONA_INFER_FALLBACK_SNAPSHOT: "prosode-infer-v5",
      DAYTONA_INFER_AUTO_STOP_MIN: "5",
      DAYTONA_HEALTH_WAIT_MS: "200",
      DAYTONA_ENSURE_BUDGET_MS: "500",
      DAYTONA_WARMING_POLL_WAIT_MS: "80",
      DAYTONA_HEALTH_POLL_MS: "20",
      INFER_SANDBOX: kv,
      ADAPTERS: makeMemoryR2({ "runtime/cleanroom.py": "# cr", "runtime/daytona_infer_server.py": "# srv" }),
    };
    const warmRes = await warmInferenceSandbox(env, { tier: "standard", ctx, ensureBudgetMs: 400 });
    assert.equal(warmRes.ok, true);
    assert.equal(warmRes.status, "warming");
    // Immediate concurrent request while POST /sandbox is still in flight (GET returns 404!)
    const concurrentRes = await ensureInferenceSandbox(env, { tier: "standard", ensureBudgetMs: 400 });
    assert.equal(concurrentRes.ok, false);
    assert.equal(concurrentRes.warming, true);
    await Promise.all(waitPromises);
    assert.equal(createCalls, 1, `Expected exactly 1 POST /sandbox allocation, got ${createCalls} (${pendingNameCreated})`);
  } finally {
    globalThis.fetch = origFetch;
  }
});

test("Multi-GPU zero-download snapshot ladder (spot-first + per-snapshot cooldown + instant skip on dead runner)", async () => {
  const origFetch = globalThis.fetch;
  const attempts = [];
  globalThis.fetch = async (url, init = {}) => {
    const u = String(url);
    const m = String(init.method || "GET").toUpperCase();
    if (u === "https://app.daytona.io/api/sandbox" && m === "POST") {
      const body = JSON.parse(init.body || "{}");
      attempts.push({ snapshot: body.snapshot, spot: body.spot, hasSecret: Boolean(body.env?.PROSODE_INTERNAL_SECRET) });
      if (body.snapshot === "prosode-infer-v8-rtx5090-fp8") {
        return new Response(JSON.stringify({ message: "No available runners with GPU type: RTX-5090." }), { status: 400 });
      }
      if (body.snapshot === "prosode-infer-v8-h100-fp8") {
        return new Response(JSON.stringify({ message: "No spot GPU capacity is available for this request." }), { status: 503 });
      }
      return new Response(
        JSON.stringify({ id: "sbx_l40s_zd", state: "started", snapshot: body.snapshot, toolboxProxyUrl: "https://tb.l40s.test" }),
        { status: 200 }
      );
    }
    if (u.includes("/ports/8000/preview-url")) {
      return new Response(JSON.stringify({ url: "https://l40s.preview.test", token: "tok" }), { status: 200 });
    }
    if (u.includes("/files/upload-v2") || u.includes("/process/session")) {
      return new Response(JSON.stringify({ ok: true }), { status: 200 });
    }
    if (u === "https://l40s.preview.test/health") {
      return new Response(JSON.stringify({ ok: true, ready: true }), { status: 200 });
    }
    return new Response("not found", { status: 404 });
  };

  try {
    const kv = makeMemoryKv();
    const env = {
      DAYTONA_API_KEY: "dtn_key",
      PROSODE_INTERNAL_SECRET: "sec_ladder",
      DAYTONA_INFER_SNAPSHOT: "prosode-infer-v8-rtx5090-fp8",
      DAYTONA_INFER_FALLBACK_SNAPSHOTS: "prosode-infer-v8-h100-fp8,prosode-infer-v7-l40s-fp8,prosode-infer-v5",
      DAYTONA_INFER_SPOT: "true",
      DAYTONA_INFER_SPOT_FIRST_LADDER: "true",
      DAYTONA_INFER_AUTO_STOP_MIN: "5",
      DAYTONA_HEALTH_POLL_MS: "10",
      INFER_SANDBOX: kv,
      ADAPTERS: makeMemoryR2({ "runtime/cleanroom.py": "# cr", "runtime/daytona_infer_server.py": "# srv" }),
    };

    const res = await ensureInferenceSandbox(env, { tier: "standard" });
    assert.equal(res.ok, true);
    assert.equal(res.snapshot, "prosode-infer-v7-l40s-fp8");
    // Must try Spot across zero-download fleets first (v8-rtx5090 -> v8-h100 -> v7-l40s), ZERO on-demand hangs & ZERO v5 download!
    // Also confirms v8 snapshots keep PROSODE_INTERNAL_SECRET at create (ENTRYPOINT R2 sync), while v7 omits it!
    assert.deepEqual(attempts, [
      { snapshot: "prosode-infer-v8-rtx5090-fp8", spot: true, hasSecret: true },
      { snapshot: "prosode-infer-v8-h100-fp8", spot: true, hasSecret: true },
      { snapshot: "prosode-infer-v7-l40s-fp8", spot: true, hasSecret: false },
    ]);
    const cd = JSON.parse(await kv.get(INFER_PRIMARY_COOLDOWN_KV_KEY));
    assert.equal(cd.cooldowns["prosode-infer-v8-rtx5090-fp8"]?.reason, "alloc_no_runners");
    assert.equal(cd.cooldowns["prosode-infer-v8-h100-fp8"]?.reason, "alloc_unavailable");

    // Next cold boot must skip BOTH cooled-down pools in 0ms and start directly on prosode-infer-v7-l40s-fp8!
    await kv.put(INFER_KV_KEY, "");
    attempts.length = 0;
    const res2 = await ensureInferenceSandbox(env, { tier: "standard" });
    assert.equal(res2.ok, true);
    assert.equal(res2.snapshot, "prosode-infer-v7-l40s-fp8");
    assert.deepEqual(attempts, [
      { snapshot: "prosode-infer-v7-l40s-fp8", spot: true, hasSecret: false },
    ]);
  } finally {
    globalThis.fetch = origFetch;
  }
});

test("Pro 35B heavy tier never inherits Standard DAYTONA_INFER_FALLBACK_SNAPSHOTS and fails over strictly heavy-v3 -> heavy-v2", async () => {
  const origFetch = globalThis.fetch;
  const attempts = [];
  globalThis.fetch = async (url, init = {}) => {
    const u = String(url);
    const m = String(init.method || "GET").toUpperCase();
    if (u === "https://app.daytona.io/api/sandbox" && m === "POST") {
      const body = JSON.parse(init.body || "{}");
      attempts.push({ snapshot: body.snapshot, spot: body.spot, hasSecret: Boolean(body.env?.PROSODE_INTERNAL_SECRET) });
      if (body.snapshot === "prosode-heavy-infer-v3-pro6000") {
        return new Response(JSON.stringify({ message: "No available runners with GPU type: RTX-PRO-6000." }), { status: 400 });
      }
      return new Response(
        JSON.stringify({ id: "sbx_heavy_h100", state: "started", snapshot: body.snapshot, toolboxProxyUrl: "https://tb.heavy.test" }),
        { status: 200 }
      );
    }
    if (u.includes("/ports/8000/preview-url")) {
      return new Response(JSON.stringify({ url: "https://heavy.preview.test", token: "tok" }), { status: 200 });
    }
    if (u === "https://heavy.preview.test/health") {
      return new Response(JSON.stringify({ ok: true, ready: true }), { status: 200 });
    }
    return new Response("not found", { status: 404 });
  };

  try {
    const kv = makeMemoryKv();
    const env = {
      DAYTONA_API_KEY: "dtn_key",
      PROSODE_INTERNAL_SECRET: "sec_heavy",
      DAYTONA_INFER_SNAPSHOT: "prosode-infer-v8-l40s-fp8",
      DAYTONA_INFER_FALLBACK_SNAPSHOT: "prosode-infer-v8-h100-fp8",
      DAYTONA_INFER_FALLBACK_SNAPSHOTS: "prosode-infer-v8-h100-fp8,prosode-infer-v7-l40s-fp8,prosode-infer-v5",
      DAYTONA_INFER_SPOT_FIRST_LADDER: "true",
      DAYTONA_HEAVY_INFER_SNAPSHOT: "prosode-heavy-infer-v3-pro6000",
      DAYTONA_HEAVY_INFER_FALLBACK_SNAPSHOT: "prosode-heavy-infer-v2-h100",
      DAYTONA_HEAVY_INFER_SPOT: "true",
      DAYTONA_HEAVY_INFER_SPOT_FIRST_LADDER: "true",
      DAYTONA_HEAVY_AUTO_STOP_MIN: "5",
      DAYTONA_HEALTH_POLL_MS: "10",
      INFER_SANDBOX: kv,
    };

    const res = await ensureInferenceSandbox(env, { tier: "heavy" });
    assert.equal(res.ok, true);
    assert.equal(res.snapshot, "prosode-heavy-infer-v2-h100");
    assert.deepEqual(attempts, [
      { snapshot: "prosode-heavy-infer-v3-pro6000", spot: true, hasSecret: true },
      { snapshot: "prosode-heavy-infer-v2-h100", spot: true, hasSecret: true },
    ]);
  } finally {
    globalThis.fetch = origFetch;
  }
});

test("D1 mcp_calls persists warming_cause, sandbox_id, snapshot, and tier on both warming and ok MCP drafts", async () => {
  const { DatabaseSync } = await import("node:sqlite");
  const origFetch = globalThis.fetch;
  let inferCalls = 0;

  globalThis.fetch = async (url, init = {}) => {
    const u = String(url);
    const m = String(init.method || "GET").toUpperCase();
    if (u === "https://app.daytona.io/api/sandbox" && m === "POST") {
      return new Response(
        JSON.stringify({ id: "sbx_tel_1", state: "started", snapshot: "prosode-infer-v8-h100-fp8", toolboxProxyUrl: "https://tb.tel.test" }),
        { status: 200 }
      );
    }
    if (u.startsWith("https://app.daytona.io/api/sandbox/sbx_tel_1") && m === "GET" && !u.includes("/ports/")) {
      return new Response(
        JSON.stringify({ id: "sbx_tel_1", state: "started", snapshot: "prosode-infer-v8-h100-fp8", labels: { project: "prosode-prod" } }),
        { status: 200 }
      );
    }
    if (u.includes("/ports/8000/preview-url")) {
      return new Response(JSON.stringify({ url: "https://tel.preview.test", token: "tok_tel" }), { status: 200 });
    }
    if (u === "https://tel.preview.test/health") {
      return new Response(JSON.stringify({ ok: true, ready: true }), { status: 200 });
    }
    if (u === "https://tel.preview.test/infer") {
      inferCalls += 1;
      if (inferCalls === 1) {
        return new Response("Bad Gateway", { status: 502 });
      }
      return new Response(
        JSON.stringify({ ok: true, text: "Telemetry persisted cleanly.", input_tokens: 20, output_tokens: 10, latency_ms: 42 }),
        { status: 200 }
      );
    }
    return new Response("not found", { status: 404 });
  };

  try {
    const db = new DatabaseSync(":memory:");
    db.exec("PRAGMA foreign_keys = ON;");
    const migDir = path.join(path.dirname(fileURLToPath(import.meta.url)), "migrations");
    for (const mig of fs.readdirSync(migDir).filter((f) => f.endsWith(".sql")).sort()) {
      db.exec(fs.readFileSync(path.join(migDir, mig), "utf8"));
    }
    const d1 = {
      prepare(sql) {
        let params = [];
        return {
          bind(...args) { params = args; return this; },
          async first() { return db.prepare(sql).get(...params) ?? null; },
          async all() { return { results: db.prepare(sql).all(...params) }; },
          async run() { db.prepare(sql).run(...params); return { success: true }; },
        };
      },
      async batch(stmts) {
        const out = [];
        for (const s of stmts) out.push(await s.run());
        return out;
      },
    };
    const kv = makeMemoryKv();
    const waitPromises = [];
    const ctx = { waitUntil: (p) => waitPromises.push(p) };
    const keyPlain = "prs_live_telemetrytestkey000000000000000000000000";
    const hashBuf = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(keyPlain));
    const keyHash = Array.from(new Uint8Array(hashBuf)).map((b) => b.toString(16).padStart(2, "0")).join("");
    db.prepare("INSERT INTO users (id, email, credit_balance_micros) VALUES (?, ?, ?)").run("usr_tel", "tel@example.com", 5000000);
    db.prepare("INSERT INTO api_keys (id, user_id, name, key_prefix, key_hash) VALUES (?, ?, ?, ?, ?)").run("key_tel", "usr_tel", "tel", keyPlain.slice(0, 16), keyHash);
    db.prepare("INSERT INTO voices (id, user_id, slug, display_name, status, r2_adapter_key) VALUES (?, ?, ?, ?, ?, ?)").run(
      "voc_tel", "usr_tel", "tel_voice", "Tel Voice", "ready", "adapters/usr_tel/voc_tel/adapter.tar.gz"
    );

    const env = {
      DB: d1,
      INFER_SANDBOX: kv,
      ADAPTERS: makeMemoryR2({ "runtime/cleanroom.py": "# cr", "runtime/daytona_infer_server.py": "# srv" }),
      DAYTONA_API_KEY: "dtn_key",
      PROSODE_INTERNAL_SECRET: "sec_tel",
      DAYTONA_INFER_SNAPSHOT: "prosode-infer-v8-h100-fp8",
      DAYTONA_INFER_AUTO_STOP_MIN: "5",
      DAYTONA_HEALTH_POLL_MS: "10",
    };

    const callDraft = async (rpcId) => {
      const req = new Request("https://prosode.dev/v1/mcp", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${keyPlain}`,
          "Content-Type": "application/json",
          "MCP-Protocol-Version": "2025-11-25",
        },
        body: JSON.stringify({
          jsonrpc: "2.0",
          id: rpcId,
          method: "tools/call",
          params: {
            name: "draft_in_voice",
            arguments: { model: "tel_voice", notes: ["Telemetry check"] },
          },
        }),
      });
      const res = await worker.fetch(req, env, ctx);
      assert.equal(res.status, 200);
      return res.json();
    };

    const r1 = await callDraft(1);
    const out1 = JSON.parse(r1.result.content[0].text);
    assert.equal(out1.warming, true);
    assert.equal(out1.warming_cause, "dead_proxy_502");
    assert.equal(out1.sandbox_id, undefined, "Client MCP payload must stay clean without leaking internal sandbox_id");

    const r2 = await callDraft(2);
    const out2 = JSON.parse(r2.result.content[0].text);
    assert.equal(out2.draft, "Telemetry persisted cleanly.");
    assert.equal(out2._telemetry, undefined);

    await Promise.all(waitPromises);
    const rows = db.prepare("SELECT outcome, warming_cause, sandbox_id, snapshot, tier FROM mcp_calls ORDER BY rowid ASC").all();
    assert.equal(rows.length, 2);
    assert.deepEqual(
      { outcome: rows[0].outcome, warming_cause: rows[0].warming_cause, sandbox_id: rows[0].sandbox_id, snapshot: rows[0].snapshot, tier: rows[0].tier },
      { outcome: "warming", warming_cause: "dead_proxy_502", sandbox_id: "sbx_tel_1", snapshot: "prosode-infer-v8-h100-fp8", tier: "standard" }
    );
    assert.deepEqual(
      { outcome: rows[1].outcome, warming_cause: rows[1].warming_cause, sandbox_id: rows[1].sandbox_id, snapshot: rows[1].snapshot, tier: rows[1].tier },
      { outcome: "ok", warming_cause: null, sandbox_id: "sbx_tel_1", snapshot: "prosode-infer-v8-h100-fp8", tier: "standard" }
    );
  } finally {
    globalThis.fetch = origFetch;
  }
});

test("REST POST /v1/draft and POST /v1/revise retain sandbox_id and snapshot in warming logs while omitting both from HTTP response bodies", async () => {
  const { DatabaseSync } = await import("node:sqlite");
  const origFetch = globalThis.fetch;
  const origWarn = console.warn;
  const warnLogs = [];
  console.warn = (...args) => warnLogs.push(args.join(" "));

  globalThis.fetch = async (url, init = {}) => {
    const u = String(url);
    const m = String(init.method || "GET").toUpperCase();
    if (u.startsWith("https://app.daytona.io/api/sandbox/sbx_rest_secret_99") && m === "GET" && !u.includes("/ports/")) {
      return new Response(
        JSON.stringify({ id: "sbx_rest_secret_99", state: "started", snapshot: "prosode-infer-v8-h100-fp8", labels: { project: "prosode-prod" } }),
        { status: 200 }
      );
    }
    if (u === "https://rest-warm.preview.test/health") {
      return new Response(JSON.stringify({ ok: true, ready: false }), { status: 200 });
    }
    return new Response("not found", { status: 404 });
  };

  try {
    const db = new DatabaseSync(":memory:");
    db.exec("PRAGMA foreign_keys = ON;");
    const migDir = path.join(path.dirname(fileURLToPath(import.meta.url)), "migrations");
    for (const mig of fs.readdirSync(migDir).filter((f) => f.endsWith(".sql")).sort()) {
      db.exec(fs.readFileSync(path.join(migDir, mig), "utf8"));
    }
    const d1 = {
      prepare(sql) {
        let params = [];
        return {
          bind(...args) { params = args; return this; },
          async first() { return db.prepare(sql).get(...params) ?? null; },
          async all() { return { results: db.prepare(sql).all(...params) }; },
          async run() { db.prepare(sql).run(...params); return { success: true }; },
        };
      },
      async batch(stmts) {
        const out = [];
        for (const s of stmts) out.push(await s.run());
        return out;
      },
    };
    const kv = makeMemoryKv();
    await kv.put(
      INFER_KV_KEY,
      JSON.stringify({
        sandbox_id: "sbx_rest_secret_99",
        snapshot: "prosode-infer-v8-h100-fp8",
        preview_url: "https://rest-warm.preview.test",
        preview_token: "tok_rest",
        boot_started_at: new Date().toISOString(),
        tier: "standard",
      })
    );
    const keyPlain = "prs_live_restwarmtestkey0000000000000000000000000";
    const hashBuf = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(keyPlain));
    const keyHash = Array.from(new Uint8Array(hashBuf)).map((b) => b.toString(16).padStart(2, "0")).join("");
    db.prepare("INSERT INTO users (id, email, credit_balance_micros) VALUES (?, ?, ?)").run("usr_rest_w", "restw@example.com", 5000000);
    db.prepare("INSERT INTO api_keys (id, user_id, name, key_prefix, key_hash) VALUES (?, ?, ?, ?, ?)").run("key_rest_w", "usr_rest_w", "rw", keyPlain.slice(0, 16), keyHash);
    db.prepare("INSERT INTO voices (id, user_id, slug, display_name, status, r2_adapter_key) VALUES (?, ?, ?, ?, ?, ?)").run(
      "voc_rest_w", "usr_rest_w", "rest_voice", "Rest Voice", "ready", "adapters/usr_rest_w/voc_rest_w/adapter.tar.gz"
    );

    const env = {
      DB: d1,
      INFER_SANDBOX: kv,
      DAYTONA_API_KEY: "dtn_key",
      PROSODE_INTERNAL_SECRET: "sec_rest",
      DAYTONA_INFER_SNAPSHOT: "prosode-infer-v8-h100-fp8",
      DAYTONA_INFER_AUTO_STOP_MIN: "5",
      DAYTONA_WARMING_POLL_WAIT_MS: "20",
      DAYTONA_HEALTH_POLL_MS: "10",
    };

    const draftRes = await worker.fetch(
      new Request("https://prosode.dev/v1/draft", {
        method: "POST",
        headers: { Authorization: `Bearer ${keyPlain}`, "Content-Type": "application/json" },
        body: JSON.stringify({ model: "rest_voice", notes: ["Checking warming body cleanliness"] }),
      }),
      env,
      { waitUntil: () => {} }
    );
    assert.equal(draftRes.status, 503);
    const draftBody = await draftRes.json();
    assert.equal(draftBody.warming, true);
    assert.equal(draftBody.warming_cause, "boot_in_progress");
    assert.equal("sandbox_id" in draftBody, false, "POST /v1/draft must omit internal sandbox_id");
    assert.equal("snapshot" in draftBody, false, "POST /v1/draft must omit internal snapshot");
    assert.equal("_telemetry" in draftBody, false, "POST /v1/draft must omit _telemetry");

    const reviseRes = await worker.fetch(
      new Request("https://prosode.dev/v1/revise", {
        method: "POST",
        headers: { Authorization: `Bearer ${keyPlain}`, "Content-Type": "application/json" },
        body: JSON.stringify({
          model: "rest_voice",
          mode: "reroll_full",
          draft: "Existing draft paragraph.",
          replacement_facts: "Updated draft paragraph.",
        }),
      }),
      env,
      { waitUntil: () => {} }
    );
    assert.equal(reviseRes.status, 503);
    const reviseBody = await reviseRes.json();
    assert.equal(reviseBody.warming, true);
    assert.equal(reviseBody.warming_cause, "boot_in_progress");
    assert.equal("sandbox_id" in reviseBody, false, "POST /v1/revise must omit internal sandbox_id");
    assert.equal("snapshot" in reviseBody, false, "POST /v1/revise must omit internal snapshot");
    assert.equal("_telemetry" in reviseBody, false, "POST /v1/revise must omit _telemetry");

    assert.ok(
      warnLogs.some((l) => l.includes("[rest:warming] route=/v1/draft") && l.includes("sandbox=sbx_rest_secret_99") && l.includes("snapshot=prosode-infer-v8-h100-fp8")),
      `Expected /v1/draft warming log with sandbox_id & snapshot, got: ${JSON.stringify(warnLogs)}`
    );
    assert.ok(
      warnLogs.some((l) => l.includes("[rest:warming] route=/v1/revise") && l.includes("sandbox=sbx_rest_secret_99") && l.includes("snapshot=prosode-infer-v8-h100-fp8")),
      `Expected /v1/revise warming log with sandbox_id & snapshot, got: ${JSON.stringify(warnLogs)}`
    );
  } finally {
    console.warn = origWarn;
    globalThis.fetch = origFetch;
  }
});
