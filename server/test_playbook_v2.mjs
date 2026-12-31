/**
 * Comprehensive Prosode V2 Cloud Voice Playbook ("Living Agent Writing Skill") Test Suite
 *
 * Covers:
 *  1. src/playbook.js normalization, markdown rendering, fallback generation,
 *     merge updates (add/remove rules, interview_context, recommended_params, markdown override),
 *     compact summaries, and retrain distillation merge preserving custom_rules & interview_context.
 *  2. Worker REST API:
 *     - GET/PATCH /v1/voices/:idOrSlug/playbook (legacy fallback + stored updates)
 *     - POST /v1/voices & POST /v1/voices/train with interview_context + custom_rules forwarded to Daytona
 *     - POST /internal/jobs/:id/webhook ingesting GPU distilled playbook + recipe_version
 *       while preserving custom_rules & interview_context across Gen-1 -> Gen-2 retrains
 *     - POST /v1/voices/:id/edits with playbook_rule auto-appending to custom_rules
 *     - GET /v1/voices & GET /v1/voices/:id exposing has_playbook, playbook_updated_at,
 *       recipe_version, and compact playbook_summary
 *  3. MCP Server V2:
 *     - get_voice_playbook, update_voice_playbook
 *     - upgraded list_voices (workflow_hint + playbook_summary), train_voice (interview_context + custom_rules),
 *       save_voice_edit (playbook_rule), retrain_voice (interview_context + custom_rules)
 *     - onboard_voice prompt, prosode://voice-playbook-guide resource, OpenAI client safety
 *  4. Syntax validation of public/app.html inline JS
 *
 * Run with: node prosode-site/test_playbook_v2.mjs
 */
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";
import { fileURLToPath } from "node:url";
import { DatabaseSync } from "node:sqlite";

import worker from "./src/index.js";
import { DAYTONA_DEFAULT_API_URL, buildTrainingSandboxPayload } from "./src/daytona.js";
import {
  PLAYBOOK_VERSION,
  buildFallbackPlaybook,
  mergeDistilledPlaybook,
  mergePlaybookUpdate,
  normalizePlaybook,
  renderPlaybookMarkdown,
  resolveVoicePlaybook,
  summarizePlaybookCompact,
} from "./src/playbook.js";

const __dirname = path.dirname(fileURLToPath(import.meta.url));

function createSqliteD1() {
  const db = new DatabaseSync(":memory:");
  db.exec("PRAGMA foreign_keys = ON;");
  const migDir = path.join(__dirname, "migrations");
  for (const mig of fs.readdirSync(migDir).filter((f) => f.endsWith(".sql")).sort()) {
    const sql = fs.readFileSync(path.join(migDir, mig), "utf8");
    db.exec(sql);
  }

  let injectFaultOnce = null;

  function makeStmt(sql, params = []) {
    return {
      _sql: sql,
      bind(...args) {
        return makeStmt(sql, args);
      },
      async first() {
        const row = db.prepare(sql).get(...params);
        return row === undefined ? null : row;
      },
      async all() {
        return { results: db.prepare(sql).all(...params) };
      },
      async run() {
        if (typeof injectFaultOnce === "function" && injectFaultOnce(sql, params)) {
          injectFaultOnce = null;
          throw new Error("Simulated transient D1 user-update failure");
        }
        const res = db.prepare(sql).run(...params);
        return { meta: { changes: Number(res.changes || 0) } };
      },
    };
  }

  return {
    prepare(sql) {
      return makeStmt(sql, []);
    },
    async batch(stmts) {
      db.exec("BEGIN");
      try {
        const out = [];
        for (const s of stmts) out.push(await s.run());
        db.exec("COMMIT");
        return out;
      } catch (err) {
        db.exec("ROLLBACK");
        throw err;
      }
    },
    setNextFault(predicate) {
      injectFaultOnce = predicate;
    },
    _db: db,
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
    async head(k) {
      return store.has(k) ? { key: k } : null;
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
  };
}

async function sha256Hex(str) {
  const buf = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(str));
  return Array.from(new Uint8Array(buf))
    .map((b) => b.toString(16).padStart(2, "0"))
    .join("");
}

// ============================================================================
// PART 1: PLAYBOOK.JS PURE ENGINE UNIT TESTS
// ============================================================================
{
  // 1a. Fallback playbook for legacy Gen-1 voice with sample excerpts
  const legacyVoice = {
    id: "voc_legacy_1",
    slug: "founder_indie_x",
    display_name: "Founder Indie X",
    context_type: "x_post",
    voice_description: "Blunt indie founder posts on X with zero corporate filler.",
    generation: 1,
    fit: { register: "short_social", default_person: "I" },
  };
  const sampleExcerpts = [
    "Shipped our Qwen3.5-9B voice engine on Daytona H200 today. Median latency dropped 38% to 410ms. Benchmarks are live at prosode.dev.",
    "Prompting generic chat models to sound like you collapses by paragraph two. Fine-tuning a small pre-RLHF LoRA on 30 real posts fixes cadence permanently.",
    "Most AI humanizers just swap synonyms and still get flagged by Pangram 4.1. Train on your real posts instead.",
  ];
  const fb = buildFallbackPlaybook(legacyVoice, sampleExcerpts);
  assert.equal(fb.version, PLAYBOOK_VERSION);
  assert.equal(fb.channel, "x_post");
  assert.ok(fb.anatomy.length >= 3);
  assert.ok(fb.bullet_prep_rules.length >= 3);
  assert.equal(fb.exemplars.length, 3);
  assert.equal(fb.recommended_params.person, "I");
  assert.equal(fb.recommended_params.mode, "notes");
  assert.ok(fb.word_range.min >= 8);
  assert.ok(fb.word_range.max >= fb.word_range.min);
  assert.equal("temperature" in fb.recommended_params, false);
  assert.equal("target_words_min" in fb.recommended_params, false);
  assert.equal("target_words_max" in fb.recommended_params, false);

  // 1b. Markdown rendering includes all canonical sections and stays concise
  const md = renderPlaybookMarkdown(legacyVoice, fb);
  for (const heading of [
    "# Voice Playbook: founder_indie_x",
    "## How to Structure Notes",
    "## Post Anatomy",
    "## Signature Moves & Taboos",
    "## Structural Exemplars",
    "## Recommended draft_in_voice Params",
    "## Custom Rules",
  ]) {
    assert.ok(md.includes(heading), `Markdown missing heading: ${heading}`);
  }
  const mdWordCount = md.split(/\s+/).filter(Boolean).length;
  assert.ok(mdWordCount >= 120 && mdWordCount <= 600, `Expected crisp skill markdown, got ${mdWordCount} words`);

  // 1c. Normalization enforces bounds and deduplication
  const noisy = normalizePlaybook({
    channel: "email_reply",
    purpose: "Fast inbound founder replies.",
    anatomy: Array.from({ length: 12 }, (_, i) => ({ beat: `Beat ${i + 1}`, goal: "Goal", typical_length: "1 line" })),
    bullet_prep_rules: ["Rule A", "rule a", "Rule B"],
    exemplars: Array.from({ length: 6 }, (_, i) => ({
      label: `Ex ${i + 1}`,
      beat_breakdown: "Hook -> Answer",
      excerpt: "x".repeat(500),
    })),
    recommended_params: { mode: "notes", person: "I", return_candidates: 99, temperature: 5.0 },
    custom_rules: ["Never pitch on first touch", "never pitch on first touch", "Sign off with - Jordan"],
  });
  assert.equal(noisy.anatomy.length, 8);
  assert.equal(noisy.bullet_prep_rules.length, 2);
  assert.equal(noisy.exemplars.length, 3);
  assert.ok(noisy.exemplars[0].excerpt.length <= 280);
  assert.equal(noisy.recommended_params.return_candidates, 4);
  assert.equal("temperature" in noisy.recommended_params, false);
  assert.deepEqual(noisy.custom_rules, ["Never pitch on first touch", "Sign off with - Jordan"]);

  // 1d. mergePlaybookUpdate supports add_rule, add_rules, remove_rule, interview_context, recommended_params, markdown override
  const step1 = mergePlaybookUpdate(
    fb,
    {
      add_rule: "Never use exclamation marks.",
      add_rules: ["Lead with the exact latency number.", "Never use exclamation marks."],
      interview_context: "Automated X technical reply drafts for AI builders.",
      recommended_params: { target_words_max: 55, temperature: 0.78 },
    },
    { voice: legacyVoice }
  );
  assert.deepEqual(step1.playbook.custom_rules, [
    "Never use exclamation marks.",
    "Lead with the exact latency number.",
  ]);
  assert.equal(step1.playbook.interview_context, "Automated X technical reply drafts for AI builders.");
  assert.equal(step1.playbook.word_range.max, 55);
  assert.equal("temperature" in step1.playbook.recommended_params, false);
  assert.equal(step1.custom_markdown_used, false);
  assert.ok(step1.playbook_markdown.includes("Never use exclamation marks."));

  const step2 = mergePlaybookUpdate(
    step1.playbook,
    { remove_rule: "never use exclamation marks." },
    { voice: legacyVoice }
  );
  assert.deepEqual(step2.playbook.custom_rules, ["Lead with the exact latency number."]);
  assert.ok(!step2.playbook_markdown.includes("Never use exclamation marks."));

  const step3 = mergePlaybookUpdate(
    step2.playbook,
    { playbook_markdown: "# Custom Skill Override\n\nKeep every post under 30 words." },
    { voice: legacyVoice }
  );
  assert.equal(step3.custom_markdown_used, true);
  assert.equal(step3.playbook_markdown, "# Custom Skill Override\n\nKeep every post under 30 words.");

  // 1e. mergeDistilledPlaybook strictly preserves user custom_rules and interview_context across retrains
  const distilled = {
    version: "v2",
    channel: "x_post",
    purpose: "Distilled GPU purpose for technical founder takes.",
    anatomy: [
      { beat: "Contrarian Hook", goal: "Open with sharp claim", typical_length: "8-14 words" },
      { beat: "Proof", goal: "Cite benchmark delta", typical_length: "12-20 words" },
      { beat: "Punchline", goal: "Dry one-line verdict", typical_length: "6-10 words" },
    ],
    bullet_prep_rules: ["Put the contrarian claim first.", "Supply one exact number."],
    signature_moves: ["Dry one-line verdict"],
    taboos: ["Never say 'game-changer'"],
    exemplars: [{ label: "Benchmark take", beat_breakdown: "Hook -> Proof -> Punchline", excerpt: "We tested 50 prompts..." }],
    recommended_params: { mode: "notes", format: "x_post", target_words_min: 20, target_words_max: 50, person: "I", return_candidates: 2, temperature: 0.85 },
    custom_rules: [],
    interview_context: null,
  };
  const mergedAfterRetrain = mergeDistilledPlaybook(step1.playbook, distilled, {
    voice: { ...legacyVoice, generation: 2 },
    distilledMarkdown: "# GPU Distilled Markdown Without User Rules",
  });
  assert.equal(mergedAfterRetrain.playbook.purpose, "Distilled GPU purpose for technical founder takes.");
  assert.deepEqual(mergedAfterRetrain.playbook.custom_rules, [
    "Never use exclamation marks.",
    "Lead with the exact latency number.",
  ]);
  assert.equal(mergedAfterRetrain.playbook.interview_context, "Automated X technical reply drafts for AI builders.");
  assert.ok(mergedAfterRetrain.playbook_markdown.includes("Never use exclamation marks."));
  assert.ok(mergedAfterRetrain.playbook_markdown.includes("Contrarian Hook"));

  // 1f. Compact summary stays tight for list_voices
  const compact = summarizePlaybookCompact(mergedAfterRetrain.playbook, { source: "stored" });
  assert.equal(compact.source, "stored");
  assert.deepEqual(compact.anatomy_beats, ["Contrarian Hook", "Proof", "Punchline"]);
  assert.equal(compact.custom_rules_count, 2);
  assert.equal(compact.has_interview_context, true);
  assert.ok(compact.top_rules.length <= 3);

  // 1g. Daytona training sandbox payload forwards PROSODE_INTERVIEW_CONTEXT cleanly
  const sbxPayload = buildTrainingSandboxPayload(
    { DAYTONA_API_KEY: "dtn_test" },
    {
      job_id: "job_pb_1",
      voice_id: "voc_pb_1",
      voice_description: "Support reply voice",
      samples_r2_key: "samples/u/v/train.jsonl",
      base_model: "Qwen/Qwen3.5-9B-Base",
      adapter_key: "adapters/u/v/adapter.tar.gz",
      callback_url: "https://prosode.dev/internal/jobs/job_pb_1/webhook",
      format: "email_reply",
      interview_context: "Automated inbound support replies; never pitch upsells.",
    },
    "H200"
  );
  assert.equal(
    sbxPayload.env.PROSODE_INTERVIEW_CONTEXT,
    "Automated inbound support replies; never pitch upsells."
  );
  assert.equal(
    JSON.parse(sbxPayload.env.PROSODE_JOB_JSON).interview_context,
    "Automated inbound support replies; never pitch upsells."
  );
}

// ============================================================================
// PART 2 & 3: WORKER REST API + WEBHOOK + DAYTONA + MCP SERVER V2 END-TO-END
// ============================================================================
const d1 = createSqliteD1();
const r2 = makeMemoryR2({
  "runtime/cleanroom.py": "# cleanroom",
  "runtime/daytona_train_job.py": "# train job",
});
const waitlistKv = makeMemoryKv();
const inferKv = makeMemoryKv();

// Seed user + Bearer API key + legacy Gen-1 voice (no playbook_json stored yet)
const userId = "usr_pb_1";
const apiKeyPlain = "prs_live_playbook_test_token_001";
const apiKeyHash = await sha256Hex(apiKeyPlain);
d1._db
  .prepare(
    `INSERT INTO users (id, email, free_voice_used, credit_balance_micros)
     VALUES (?, 'playbook@prosode.dev', 0, 50000000)`
  )
  .run(userId);
d1._db
  .prepare(
    `INSERT INTO api_keys (id, user_id, name, key_prefix, key_hash)
     VALUES ('key_pb_1', ?, 'Playbook Test Key', 'prs_live_play', ?)`
  )
  .run(userId, apiKeyHash);

const legacyVoiceId = "voc_legacy_gen1";
const legacySamplesKey = `samples/${userId}/${legacyVoiceId}/train.jsonl`;
await r2.put(
  legacySamplesKey,
  [
    JSON.stringify({ id: "l1", text: "Hey Sam, fixed the webhook bug and pushed the patch to staging. Try again and let me know if it clears. - Jordan" }),
    JSON.stringify({ id: "l2", text: "Hey Maya, yes SOC 2 Type II is ready to send over. Does Thursday at 2pm PT work for a quick walkthrough? - Jordan" }),
    JSON.stringify({ id: "l3", text: "Hey Alex, latency is down to 410ms after switching to hf-xet direct loads. Full numbers are in the dashboard. - Jordan" }),
  ].join("\n") + "\n"
);
d1._db
  .prepare(
    `INSERT INTO voices (id, user_id, slug, display_name, voice_description, context_type, base_model, status, generation, sample_count, dropped_count, r2_samples_key, r2_adapter_key)
     VALUES (?, ?, 'legacy_email_voice', 'Legacy Email Voice', 'Short direct founder email replies.', 'email_reply', 'Qwen/Qwen3.5-9B-Base', 'ready', 1, 30, 2, ?, 'adapters/usr_pb_1/voc_legacy_gen1/adapter.tar.gz')`
  )
  .run(legacyVoiceId, userId, legacySamplesKey);

const uploadedJobManifests = [];
const createdSandboxPayloads = [];
const origFetch = globalThis.fetch;

globalThis.fetch = async (url, init = {}) => {
  const u = String(url);
  if (u === `${DAYTONA_DEFAULT_API_URL}/sandbox` && init.method === "POST") {
    const parsed = JSON.parse(init.body);
    createdSandboxPayloads.push(parsed);
    return new Response(
      JSON.stringify({
        id: `sbx_pb_${createdSandboxPayloads.length}`,
        state: "started",
        toolboxProxyUrl: "https://proxy.daytona.io/toolbox",
        labels: parsed.labels,
      }),
      { status: 200 }
    );
  }
  if (u.includes("/files/upload-v2?path=%2Fworkspace%2Fjob.json")) {
    if (init.body && typeof init.body.get === "function") {
      const f = init.body.get("file");
      if (f && typeof f.text === "function") {
        uploadedJobManifests.push(JSON.parse(await f.text()));
      }
    }
    return new Response(JSON.stringify({ ok: true }), { status: 200 });
  }
  if (u.includes("/files/upload-v2")) {
    return new Response(JSON.stringify({ ok: true }), { status: 200 });
  }
  if (u.endsWith("/process/session")) {
    return new Response(JSON.stringify({ ok: true }), { status: 201 });
  }
  if (u.endsWith("/exec")) {
    return new Response(JSON.stringify({ cmdId: "cmd_pb_1" }), { status: 200 });
  }
  if (u.startsWith(`${DAYTONA_DEFAULT_API_URL}/sandbox/`) && init.method === "GET") {
    const id = u.split("/").pop();
    return new Response(JSON.stringify({ id, state: "started", labels: { project: "prosode-prod" } }), { status: 200 });
  }
  if (u.startsWith(`${DAYTONA_DEFAULT_API_URL}/sandbox/`) && init.method === "DELETE") {
    return new Response(null, { status: 204 });
  }
  throw new Error(`Unexpected fetch in test_playbook_v2: ${init.method || "GET"} ${u}`);
};

const env = {
  DB: d1,
  ADAPTERS: r2,
  WAITLIST: waitlistKv,
  INFER_SANDBOX: inferKv,
  PUBLIC_BASE_URL: "https://prosode.dev",
  PROSODE_INTERNAL_SECRET: "internal_pb_secret_999",
  DAYTONA_API_KEY: "dtn_pb_test_key",
  EXTRA_VOICE_PRICE_CENTS: "1000",
};

const authHeaders = {
  Authorization: `Bearer ${apiKeyPlain}`,
  "Content-Type": "application/json",
};

const cleanSamples = Array.from(
  { length: 24 },
  (_, i) =>
    `Sample email reply ${i + 1}: Hey Taylor, checked the deployment logs and confirmed the worker latency stays under 420ms after the cache fix. Let me know if you want staging access today. - Jordan`
);

try {
  // 2a. GET /v1/voices/:id/playbook works on legacy voice (fallback generated + sample excerpts)
  const legacyPbRes = await worker.fetch(
    new Request("https://prosode.dev/v1/voices/legacy_email_voice/playbook", {
      method: "GET",
      headers: authHeaders,
    }),
    env,
    {}
  );
  assert.equal(legacyPbRes.status, 200);
  const legacyPb = await legacyPbRes.json();
  assert.equal(legacyPb.ok, true);
  assert.equal(legacyPb.voice_id, legacyVoiceId);
  assert.equal(legacyPb.slug, "legacy_email_voice");
  assert.equal(legacyPb.has_custom_playbook, false);
  assert.equal(legacyPb.source, "fallback");
  assert.equal(legacyPb.playbook.channel, "email_reply");
  assert.equal(legacyPb.playbook.exemplars.length, 3);
  assert.ok(legacyPb.playbook_markdown.includes("## Post Anatomy"));
  assert.ok(legacyPb.recommended_params.format === "email");

  // 2b. PATCH /v1/voices/:id/playbook persists custom rules, interview_context, and recommended_params
  const patchPbRes = await worker.fetch(
    new Request("https://prosode.dev/v1/voices/legacy_email_voice/playbook", {
      method: "PATCH",
      headers: authHeaders,
      body: JSON.stringify({
        interview_context: "Automated inbound support replies for enterprise prospects.",
        add_rule: "Always sign off with '- Jordan'.",
        add_rules: ["Never open with 'Hope you are well'."],
        recommended_params: { target_words_max: 75 },
      }),
    }),
    env,
    {}
  );
  assert.equal(patchPbRes.status, 200);
  const patchedPb = await patchPbRes.json();
  assert.equal(patchedPb.ok, true);
  assert.equal(patchedPb.has_custom_playbook, true);
  assert.equal(patchedPb.source, "stored");
  assert.ok(patchedPb.playbook_updated_at);
  assert.deepEqual(patchedPb.playbook.custom_rules, [
    "Always sign off with '- Jordan'.",
    "Never open with 'Hope you are well'.",
  ]);
  assert.equal(patchedPb.word_range.max, 75);
  assert.equal("temperature" in patchedPb.recommended_params, false);
  assert.ok(patchedPb.playbook_markdown.includes("Always sign off with '- Jordan'."));

  // 2c. GET /v1/voices & GET /v1/voices/:id include has_playbook, playbook_updated_at, recipe_version, playbook_summary
  const listRes = await worker.fetch(
    new Request("https://prosode.dev/v1/voices", { method: "GET", headers: authHeaders }),
    env,
    {}
  );
  assert.equal(listRes.status, 200);
  const listData = await listRes.json();
  const listedLegacy = listData.voices.find((v) => v.slug === "legacy_email_voice");
  assert.equal(listedLegacy.has_playbook, true);
  assert.ok(listedLegacy.playbook_updated_at);
  assert.equal(listedLegacy.playbook_summary.custom_rules_count, 2);
  assert.equal(listedLegacy.playbook_summary.has_interview_context, true);

  // 2d. POST /v1/voices/:id/edits with playbook_rule automatically appends rule to Cloud Playbook
  const editRuleRes = await worker.fetch(
    new Request("https://prosode.dev/v1/voices/legacy_email_voice/edits", {
      method: "POST",
      headers: authHeaders,
      body: JSON.stringify({
        original_draft: "Hey Sam, I hope this email finds you well. Fixed the bug.",
        edited_text: "Hey Sam, fixed the bug and deployed to staging. - Jordan",
        edit_note: "Cut polite filler",
        playbook_rule: "Answer the technical question in the first 10 words.",
      }),
    }),
    env,
    {}
  );
  assert.equal(editRuleRes.status, 201);
  const editRuleData = await editRuleRes.json();
  assert.equal(editRuleData.ok, true);
  assert.equal(editRuleData.playbook_updated, true);
  assert.equal(editRuleData.custom_rules_count, 3);

  // 2e. POST /v1/voices/train accepts interview_context & custom_rules and forwards interview_context to Daytona!
  const trainRes = await worker.fetch(
    new Request("https://prosode.dev/v1/voices/train", {
      method: "POST",
      headers: authHeaders,
      body: JSON.stringify({
        slug: "founder_v2_support",
        context_type: "email_reply",
        voice_description: "Direct founder customer support emails.",
        interview_context: "Automated inbound support replies; never pitch upgrades.",
        custom_rules: ["Always include a direct next step."],
        samples: cleanSamples,
      }),
    }),
    env,
    {}
  );
  assert.equal(trainRes.status, 202);
  const trainData = await trainRes.json();
  assert.equal(trainData.ok, true);
  assert.equal(trainData.voice.has_playbook, true);
  assert.equal(trainData.voice.playbook_summary.custom_rules_count, 1);
  assert.equal(trainData.voice.playbook_summary.has_interview_context, true);

  // Verify Daytona sandbox env + job.json received interview_context
  assert.equal(uploadedJobManifests.length, 1);
  assert.equal(
    uploadedJobManifests[0].interview_context,
    "Automated inbound support replies; never pitch upgrades."
  );
  assert.equal(
    createdSandboxPayloads[0].env.PROSODE_INTERVIEW_CONTEXT,
    "Automated inbound support replies; never pitch upgrades."
  );

  // 2f. Webhook ready ingests GPU distilled playbook_json + recipe_version AND preserves user custom_rules + interview_context!
  const gen1WebhookRes = await worker.fetch(
    new Request(`https://prosode.dev/internal/jobs/${trainData.job_id}/webhook`, {
      method: "POST",
      headers: {
        Authorization: `Bearer ${env.PROSODE_INTERNAL_SECRET}`,
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        status: "ready",
        progress_pct: 100,
        r2_adapter_key: `adapters/${userId}/${trainData.voice.id}/adapter.tar.gz`,
        recipe_version: "v2.0-pre-rlhf-distill",
        playbook_json: {
          version: "v2",
          channel: "email_reply",
          purpose: "GPU-distilled concise founder support replies.",
          anatomy: [
            { beat: "Name Greeting", goal: "Hey <FirstName>,", typical_length: "2 words" },
            { beat: "Status + Fix", goal: "Confirm exact fix or status immediately", typical_length: "1-2 sentences" },
            { beat: "Handoff", goal: "Offer next step and sign '- Jordan'", typical_length: "1 line" },
          ],
          bullet_prep_rules: ["Lead with fix status.", "Keep under 50 words."],
          signature_moves: ["Names exact latency or deploy target"],
          taboos: ["Never say 'Please do not hesitate to reach out'"],
          exemplars: [{ label: "Staging fix", beat_breakdown: "Greeting -> Fix -> Handoff", excerpt: "Hey Taylor, worker latency stays under 420ms. - Jordan" }],
          recommended_params: { mode: "notes", format: "email", target_words_min: 20, target_words_max: 55, person: "I", return_candidates: 2, temperature: 0.82 },
        },
        metrics: { train_loss: 0.48, clean_samples: 24 },
        pre2022_samples: 0,
        epochs: 3,
        total_steps: 24,
        shuffled_pairs: 7,
        voice_edits_count: 0,
      }),
    }),
    env,
    {}
  );
  assert.equal(gen1WebhookRes.status, 200);
  const gen1Wh = await gen1WebhookRes.json();
  assert.equal(gen1Wh.ok, true);
  assert.equal(gen1Wh.playbook_updated, true);
  assert.equal(gen1Wh.recipe_version, "v2.0-pre-rlhf-distill");

  // Verify Fix 1 webhook metrics_json persists V2 schedule fields
  const gen1StatusData = await (
    await worker.fetch(
      new Request("https://prosode.dev/v1/voices/founder_v2_support", {
        method: "GET",
        headers: authHeaders,
      }),
      env,
      {}
    )
  ).json();
  assert.equal(gen1StatusData.voice.metrics.pre2022_samples, 0);
  assert.equal(gen1StatusData.voice.metrics.epochs, 3);
  assert.equal(gen1StatusData.voice.metrics.total_steps, 24);
  assert.equal(gen1StatusData.voice.metrics.shuffled_pairs, 7);
  assert.equal(gen1StatusData.voice.metrics.voice_edits_count, 0);

  const afterGen1Pb = await (
    await worker.fetch(
      new Request("https://prosode.dev/v1/voices/founder_v2_support/playbook", {
        method: "GET",
        headers: authHeaders,
      }),
      env,
      {}
    )
  ).json();
  assert.equal(afterGen1Pb.recipe_version, "v2.0-pre-rlhf-distill");
  assert.equal(afterGen1Pb.playbook.purpose, "GPU-distilled concise founder support replies.");
  // User's initial custom rule & interview_context MUST survive GPU distillation!
  assert.deepEqual(afterGen1Pb.playbook.custom_rules, ["Always include a direct next step."]);
  assert.equal(
    afterGen1Pb.playbook.interview_context,
    "Automated inbound support replies; never pitch upgrades."
  );
  assert.ok(afterGen1Pb.playbook_markdown.includes("Always include a direct next step."));

  // 2g. Save edit + Gen-2 retrain + Gen-2 ready webhook: custom_rules MUST survive Gen-2 retrain!
  await worker.fetch(
    new Request("https://prosode.dev/v1/voices/founder_v2_support/edits", {
      method: "POST",
      headers: authHeaders,
      body: JSON.stringify({
        original_draft: "Hey Taylor, we fixed it!",
        edited_text: "Hey Taylor, fixed the deploy cache and verified under 420ms. - Jordan",
        playbook_rule: "Never use exclamation marks in support replies.",
      }),
    }),
    env,
    {}
  );

  const retrainRes = await worker.fetch(
    new Request("https://prosode.dev/v1/voices/founder_v2_support/retrain", {
      method: "POST",
      headers: authHeaders,
      body: JSON.stringify({}),
    }),
    env,
    {}
  );
  assert.equal(retrainRes.status, 202);
  const retrainData = await retrainRes.json();
  assert.equal(retrainData.target_generation, 2);
  assert.ok(retrainData.polling_instructions.includes("voice.generation === 2"));
  assert.equal(
    uploadedJobManifests[1].interview_context,
    "Automated inbound support replies; never pitch upgrades."
  );

  const gen2WebhookRes = await worker.fetch(
    new Request(`https://prosode.dev/internal/jobs/${retrainData.job_id}/webhook`, {
      method: "POST",
      headers: {
        Authorization: `Bearer ${env.PROSODE_INTERNAL_SECRET}`,
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        status: "ready",
        progress_pct: 100,
        r2_adapter_key: `adapters/${userId}/${trainData.voice.id}/adapter_gen2.tar.gz`,
        recipe_version: "v2.1-gen2-distill",
        playbook: {
          version: "v2",
          channel: "email_reply",
          purpose: "Gen-2 refined founder support replies.",
          anatomy: [{ beat: "Direct Fix", goal: "State fix first", typical_length: "1-2 sentences" }],
          bullet_prep_rules: ["Put exact verification metric in bullet 1."],
          custom_rules: [],
        },
        metrics: { train_loss: 1.28, clean_samples: 26 },
      }),
    }),
    env,
    {}
  );
  assert.equal(gen2WebhookRes.status, 200);

  const afterGen2Pb = await (
    await worker.fetch(
      new Request("https://prosode.dev/v1/voices/founder_v2_support/playbook", {
        method: "GET",
        headers: authHeaders,
      }),
      env,
      {}
    )
  ).json();
  assert.equal(afterGen2Pb.generation, 2);
  assert.equal(afterGen2Pb.recipe_version, "v2.1-gen2-distill");
  assert.equal(afterGen2Pb.playbook.purpose, "Gen-2 refined founder support replies.");
  assert.deepEqual(afterGen2Pb.playbook.custom_rules, [
    "Always include a direct next step.",
    "Never use exclamation marks in support replies.",
  ]);
  assert.equal(
    afterGen2Pb.playbook.interview_context,
    "Automated inbound support replies; never pitch upgrades."
  );

  // =========================================================================
  // PART 3: MCP SERVER V2 LIVE OVER POST /v1/mcp
  // =========================================================================
  async function mcpCall(payload, extraHeaders = {}) {
    const res = await worker.fetch(
      new Request("https://prosode.dev/v1/mcp", {
        method: "POST",
        headers: { ...authHeaders, ...extraHeaders },
        body: JSON.stringify(payload),
      }),
      env,
      {}
    );
    assert.equal(res.status, 200);
    return res.json();
  }

  // 3a. list_voices includes workflow_hint + playbook_summary
  const mcpList = await mcpCall({
    jsonrpc: "2.0",
    id: 101,
    method: "tools/call",
    params: { name: "list_voices", arguments: {} },
  });
  const mcpListOut = mcpList.result.structuredContent;
  assert.ok(mcpListOut.workflow_hint.includes("get_voice_playbook"));
  const v2Voice = mcpListOut.voices.find((v) => v.slug === "founder_v2_support");
  assert.equal(v2Voice.has_playbook, true);
  assert.equal(v2Voice.recipe_version, "v2.1-gen2-distill");
  assert.equal(v2Voice.playbook_summary.custom_rules_count, 2);

  // 3b. get_voice_playbook returns full skill markdown + structured playbook
  const mcpGetPb = await mcpCall({
    jsonrpc: "2.0",
    id: 102,
    method: "tools/call",
    params: { name: "get_voice_playbook", arguments: { model: "founder_v2_support" } },
  });
  assert.equal(mcpGetPb.result.isError, undefined);
  assert.equal(mcpGetPb.result.structuredContent.slug, "founder_v2_support");
  assert.ok(mcpGetPb.result.structuredContent.playbook_markdown.includes("## Custom Rules"));
  assert.equal(mcpGetPb.result.structuredContent.playbook.custom_rules.length, 2);

  // 3c. update_voice_playbook adds and removes rules cleanly
  const mcpUpdPb = await mcpCall({
    jsonrpc: "2.0",
    id: 103,
    method: "tools/call",
    params: {
      name: "update_voice_playbook",
      arguments: {
        model: "founder_v2_support",
        add_rule: "Include staging URL when mentioning a fix.",
      },
    },
  });
  assert.equal(mcpUpdPb.result.isError, undefined);
  assert.equal(mcpUpdPb.result.structuredContent.playbook.custom_rules.length, 3);
  assert.ok(
    mcpUpdPb.result.structuredContent.playbook.custom_rules.includes(
      "Include staging URL when mentioning a fix."
    )
  );

  // 3d. save_voice_edit over MCP accepts playbook_rule and persists it immediately
  const mcpSaveEdit = await mcpCall({
    jsonrpc: "2.0",
    id: 104,
    method: "tools/call",
    params: {
      name: "save_voice_edit",
      arguments: {
        model: "founder_v2_support",
        original_draft: "Hey Taylor, please check the link.",
        edited_text: "Hey Taylor, staging is live at https://staging.prosode.dev. - Jordan",
        playbook_rule: "Use bare URLs instead of saying 'check the link'.",
      },
    },
  });
  assert.equal(mcpSaveEdit.result.isError, undefined);
  assert.equal(mcpSaveEdit.result.structuredContent.playbook_updated, true);
  assert.equal(mcpSaveEdit.result.structuredContent.custom_rules_count, 4);

  // 3d-bis. Pre-upgrade unmarked custom override under '# Voice Playbook:' is preserved,
  //         while an untouched historical Dec 17 auto-render refreshes with Dec 29 directness guardrails.
  const dec17Voice = {
    slug: "legacy_refresh_check",
    context_type: "reddit",
    generation: 1,
    voice_description: "Blunt technical Reddit comments.",
  };
  const dec17Pb = buildFallbackPlaybook(dec17Voice, []);
  const dec17HistoricalMd = renderPlaybookMarkdown(dec17Voice, dec17Pb)
    .split("\n")
    .filter((l) => !l.trim().startsWith("- **Zero-Fluff Naked Notes"))
    .join("\n");
  assert.ok(!dec17HistoricalMd.includes("Zero-Fluff Naked Notes"));

  const refreshedLegacy = resolveVoicePlaybook({
    ...dec17Voice,
    playbook_json: JSON.stringify(dec17Pb),
    playbook_markdown: dec17HistoricalMd,
  });
  assert.ok(
    refreshedLegacy.playbook_markdown.includes("Zero-Fluff Naked Notes & Directness Guardrails"),
    "Untouched historical Dec 17 auto-rendered playbook must refresh with updated platform guardrails"
  );

  // Pre-upgrade unmarked override (NO custom_markdown_override flag in playbook_json, retains '# Voice Playbook:' heading)
  const preUpgradeCustomMd = "# Voice Playbook: legacy_refresh_check\n\nKeep my custom opening.";
  const preservedPreUpgrade = resolveVoicePlaybook({
    ...dec17Voice,
    playbook_json: JSON.stringify(dec17Pb),
    playbook_markdown: preUpgradeCustomMd,
  });
  assert.equal(
    preservedPreUpgrade.playbook_markdown,
    preUpgradeCustomMd,
    "Pre-upgrade unmarked custom override under '# Voice Playbook:' heading must be preserved verbatim"
  );

  // Explicit Markdown override retaining '# Voice Playbook:' heading survives update_voice_playbook -> get_voice_playbook
  // AND survives subsequent save_voice_edit(playbook_rule) and update_voice_playbook(add_rule) calls!
  const customWithDefaultHeading = "# Voice Playbook: founder_v2_support\n\nKeep my custom opening.";
  const mcpOverridePb = await mcpCall({
    jsonrpc: "2.0",
    id: 1041,
    method: "tools/call",
    params: {
      name: "update_voice_playbook",
      arguments: {
        model: "founder_v2_support",
        playbook_markdown: customWithDefaultHeading,
      },
    },
  });
  assert.equal(mcpOverridePb.result.isError, undefined);
  assert.equal(mcpOverridePb.result.structuredContent.playbook.custom_markdown_override, true);
  assert.equal(mcpOverridePb.result.structuredContent.playbook_markdown, customWithDefaultHeading);

  const mcpReadOverridePb = await mcpCall({
    jsonrpc: "2.0",
    id: 1042,
    method: "tools/call",
    params: { name: "get_voice_playbook", arguments: { model: "founder_v2_support" } },
  });
  assert.equal(mcpReadOverridePb.result.isError, undefined);
  assert.equal(mcpReadOverridePb.result.structuredContent.playbook.custom_markdown_override, true);
  assert.ok(
    mcpReadOverridePb.result.structuredContent.playbook_markdown.includes("Keep my custom opening."),
    "Explicit custom markdown override retaining '# Voice Playbook:' heading must survive round-trip"
  );

  // Subsequent save_voice_edit with playbook_rule MUST preserve custom markdown override + append the new rule!
  const mcpEditAfterOverride = await mcpCall({
    jsonrpc: "2.0",
    id: 1043,
    method: "tools/call",
    params: {
      name: "save_voice_edit",
      arguments: {
        model: "founder_v2_support",
        original_draft: "Hey Sam, check the docs.",
        edited_text: "Hey Sam, link is https://prosode.dev/docs. - Jordan",
        playbook_rule: "Never write 'check the docs'.",
      },
    },
  });
  assert.equal(mcpEditAfterOverride.result.isError, undefined);
  assert.equal(mcpEditAfterOverride.result.structuredContent.playbook_updated, true);

  const mcpAfterEditRule = await mcpCall({
    jsonrpc: "2.0",
    id: 1044,
    method: "tools/call",
    params: { name: "get_voice_playbook", arguments: { model: "founder_v2_support" } },
  });
  assert.equal(mcpAfterEditRule.result.structuredContent.playbook.custom_markdown_override, true);
  assert.ok(
    mcpAfterEditRule.result.structuredContent.playbook_markdown.includes("Keep my custom opening."),
    "save_voice_edit(playbook_rule) must NOT wipe an existing custom markdown override"
  );
  assert.ok(
    mcpAfterEditRule.result.structuredContent.playbook_markdown.includes("Never write 'check the docs'."),
    "save_voice_edit(playbook_rule) must append the new rule to preserved custom markdown"
  );

  // Subsequent update_voice_playbook(add_rule) omitting playbook_markdown MUST ALSO preserve custom markdown!
  const mcpAddRuleAfterOverride = await mcpCall({
    jsonrpc: "2.0",
    id: 1045,
    method: "tools/call",
    params: {
      name: "update_voice_playbook",
      arguments: {
        model: "founder_v2_support",
        add_rule: "Keep replies under 45 words.",
      },
    },
  });
  assert.equal(mcpAddRuleAfterOverride.result.isError, undefined);
  assert.equal(mcpAddRuleAfterOverride.result.structuredContent.playbook.custom_markdown_override, true);
  assert.ok(mcpAddRuleAfterOverride.result.structuredContent.playbook_markdown.includes("Keep my custom opening."));
  assert.ok(mcpAddRuleAfterOverride.result.structuredContent.playbook_markdown.includes("Keep replies under 45 words."));

  // 3d-ter. Edited bullet with similar prefix ('- **Choppy Notes:** Keep my custom opening.') on an unmarked pre-upgrade
  //         document MUST survive both resolveVoicePlaybook (read) and mergePlaybookUpdate(add_rule) (write),
  //         AND custom markdown overrides MUST survive mergeDistilledPlaybook across retrains!
  const editedBulletMd = renderPlaybookMarkdown(dec17Voice, dec17Pb)
    .split("\n")
    .map((l) =>
      l.trim().startsWith("- **Zero-Fluff Naked Notes")
        ? "- **Choppy Notes:** Keep my custom opening."
        : l
    )
    .join("\n");
  const readEditedBullet = resolveVoicePlaybook({
    ...dec17Voice,
    playbook_json: JSON.stringify(dec17Pb),
    playbook_markdown: editedBulletMd,
  });
  assert.ok(
    readEditedBullet.playbook_markdown.includes("- **Choppy Notes:** Keep my custom opening."),
    "Edited bullet under '# Voice Playbook:' must survive resolveVoicePlaybook read"
  );
  const writeEditedBullet = mergePlaybookUpdate(
    readEditedBullet.playbook,
    { add_rule: "Never use corporate sign-offs." },
    { voice: dec17Voice, existingMarkdown: editedBulletMd }
  );
  assert.equal(writeEditedBullet.playbook.custom_markdown_override, true);
  assert.ok(
    writeEditedBullet.playbook_markdown.includes("- **Choppy Notes:** Keep my custom opening."),
    "Edited bullet must survive mergePlaybookUpdate(add_rule)"
  );
  assert.ok(writeEditedBullet.playbook_markdown.includes("Never use corporate sign-offs."));

  // Retrain distillation must preserve an explicit custom markdown override (even when rules/context are empty or present)
  const retrainPreserved = mergeDistilledPlaybook(
    { ...dec17Pb, custom_markdown_override: true, custom_rules: [] },
    { channel: "reddit", purpose: "Freshly distilled Gen-2 purpose." },
    {
      voice: { ...dec17Voice, generation: 2 },
      distilledMarkdown: "# Voice Playbook: legacy_refresh_check\n\nAuto distilled Gen-2 body.",
      existingMarkdown: preUpgradeCustomMd,
      prevGeneration: 1,
    }
  );
  assert.equal(retrainPreserved.playbook.custom_markdown_override, true);
  assert.equal(
    retrainPreserved.playbook_markdown,
    preUpgradeCustomMd,
    "Retrain webhook must preserve existing custom markdown override"
  );

  // End-to-end Worker + D1 round-trip: Gen-1 voice with marked custom Markdown override ->
  // POST /retrain with custom_rules -> verify opening + added rule -> Gen-2 ready webhook -> verify both survive!
  const e2eOverrideMd = "# Voice Playbook: founder_v2_support\n\nKeep my custom opening.";
  const patchOverrideRes = await worker.fetch(
    new Request("https://prosode.dev/v1/voices/founder_v2_support/playbook", {
      method: "PATCH",
      headers: authHeaders,
      body: JSON.stringify({ playbook_markdown: e2eOverrideMd }),
    }),
    env,
    {}
  );
  assert.equal(patchOverrideRes.status, 200);
  // Reset voice back to Gen-1 so free Gen-2 retrain runs cleanly through full Worker path
  await env.DB.prepare(`UPDATE voices SET generation = 1 WHERE id = ?`).bind(trainData.voice.id).run();
  const retrainWithRulesRes = await worker.fetch(
    new Request("https://prosode.dev/v1/voices/founder_v2_support/retrain", {
      method: "POST",
      headers: authHeaders,
      body: JSON.stringify({ custom_rules: ["Never hedge release dates."] }),
    }),
    env,
    {}
  );
  assert.equal(retrainWithRulesRes.status, 202);
  const retrainWithRulesData = await retrainWithRulesRes.json();

  const pbAfterRetrainDispatch = await (
    await worker.fetch(
      new Request("https://prosode.dev/v1/voices/founder_v2_support/playbook", {
        method: "GET",
        headers: authHeaders,
      }),
      env,
      {}
    )
  ).json();
  assert.equal(pbAfterRetrainDispatch.playbook.custom_markdown_override, true);
  assert.ok(
    pbAfterRetrainDispatch.playbook_markdown.includes("Keep my custom opening."),
    "Retrain dispatch with custom_rules must preserve custom markdown opening"
  );
  assert.ok(
    pbAfterRetrainDispatch.playbook_markdown.includes("Never hedge release dates."),
    "Retrain dispatch with custom_rules must append the new rule"
  );

  const gen2WebhookAfterOverride = await worker.fetch(
    new Request(`https://prosode.dev/internal/jobs/${retrainWithRulesData.job_id}/webhook`, {
      method: "POST",
      headers: {
        Authorization: `Bearer ${env.PROSODE_INTERNAL_SECRET}`,
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        status: "ready",
        progress_pct: 100,
        r2_adapter_key: `adapters/${userId}/${trainData.voice.id}/adapter_gen2.tar.gz`,
        recipe_version: "v2.1-gen2-distill",
        playbook: {
          version: "v2",
          channel: "email_reply",
          purpose: "Distilled Gen-2 overwrite attempt.",
          custom_rules: [],
        },
        playbook_markdown: "# Voice Playbook: founder_v2_support\n\nAuto distilled replacement.",
        metrics: { train_loss: 1.21, clean_samples: 26 },
      }),
    }),
    env,
    {}
  );
  assert.equal(gen2WebhookAfterOverride.status, 200);

  const pbAfterGen2Webhook = await (
    await worker.fetch(
      new Request("https://prosode.dev/v1/voices/founder_v2_support/playbook", {
        method: "GET",
        headers: authHeaders,
      }),
      env,
      {}
    )
  ).json();
  assert.equal(pbAfterGen2Webhook.playbook.custom_markdown_override, true);
  assert.ok(
    pbAfterGen2Webhook.playbook_markdown.includes("Keep my custom opening."),
    "Gen-2 ready webhook must preserve custom markdown opening"
  );
  assert.ok(
    pbAfterGen2Webhook.playbook_markdown.includes("Never hedge release dates."),
    "Gen-2 ready webhook must preserve custom_rules added on retrain"
  );

  // Untouched GPU-rendered legacy playbook (using daytona_train_job.py's exact '- **Pre-RLHF rendering guardrails:**'
  // line and voice.id heading) must NOT be frozen as a custom override on read, add_rule, or Gen-2 retrain!
  const gpuLegacyVoice = {
    id: "voc_gpu_legacy_01",
    slug: "gpu_legacy_slug",
    context_type: "reddit",
    generation: 1,
    voice_description: "Direct developer comments.",
  };
  const gpuLegacyPb = buildFallbackPlaybook(gpuLegacyVoice, []);
  const gpuLegacyMd = renderPlaybookMarkdown({ ...gpuLegacyVoice, slug: gpuLegacyVoice.id }, gpuLegacyPb)
    .split("\n")
    .map((l) =>
      l.trim().startsWith("- **Zero-Fluff Naked Notes")
        ? "- **Pre-RLHF rendering guardrails:** Write `notes` as choppy 5-12 word telegraphic fragments (never pre-written full sentences, which cause verbatim echoing); include an explicit subject (`I`, `you`, `they`, or exact name) on every bullet so POV never flips; define unfamiliar product/brand names or jargon in `glossary`; and inspect `faithfulness.issues` / `dropped_bullets` before delivering (use an alt candidate from `return_candidates` or `revise_in_voice` if anything dropped)."
        : l
    )
    .join("\n");
  const gpuRead = resolveVoicePlaybook({
    ...gpuLegacyVoice,
    playbook_json: JSON.stringify(gpuLegacyPb),
    playbook_markdown: gpuLegacyMd,
  });
  assert.ok(
    gpuRead.playbook_markdown.includes("Zero-Fluff Naked Notes & Directness Guardrails"),
    "Untouched GPU-rendered playbook must refresh on read"
  );
  const gpuAfterAddRule = mergePlaybookUpdate(
    gpuLegacyPb,
    { add_rule: "Lead with numbers." },
    { voice: gpuLegacyVoice, existingMarkdown: gpuLegacyMd }
  );
  assert.equal(gpuAfterAddRule.custom_markdown_used, false);
  assert.equal(Boolean(gpuAfterAddRule.playbook.custom_markdown_override), false);
  assert.ok(gpuAfterAddRule.playbook_markdown.includes("Zero-Fluff Naked Notes & Directness Guardrails"));
  assert.ok(gpuAfterAddRule.playbook_markdown.includes("Lead with numbers."));

  const gpuAfterRetrain = mergeDistilledPlaybook(
    gpuLegacyPb,
    { channel: "reddit", purpose: "Updated Gen-2 purpose." },
    {
      voice: { ...gpuLegacyVoice, generation: 2 },
      distilledMarkdown: "# Voice Playbook: voc_gpu_legacy_01\n\nOld GPU markdown.",
      existingMarkdown: gpuLegacyMd,
      prevGeneration: 1,
    }
  );
  assert.equal(Boolean(gpuAfterRetrain.playbook.custom_markdown_override), false);
  assert.ok(gpuAfterRetrain.playbook_markdown.includes("Updated Gen-2 purpose."));
  assert.ok(gpuAfterRetrain.playbook_markdown.includes("Zero-Fluff Naked Notes & Directness Guardrails"));

  // 3d-quater. Gen-1 dual retrain failure after 60% standard_ready callback:
  //            1) Standard adapter swap is deferred on existing live voices until both adapters succeed;
  //            2) Terminal failure keeps Gen-1 adapters, generation, r2_samples_key, and unconsumed edits intact;
  //            3) heavy_status exits 'training' back to 'ready';
  //            4) free_retrains_used is restored to 0 so a $0-credit user's retry succeeds for free!
  const dualFailVoiceId = "voc_dual_fail_test";
  const gen1StdKey = `adapters/${userId}/${dualFailVoiceId}/adapter_gen1.tar.gz`;
  const gen1HeavyKey = `adapters/${userId}/${dualFailVoiceId}/heavy_adapter_gen1.tar.gz`;
  const gen1SamplesKey = `samples/${userId}/${dualFailVoiceId}/train.jsonl`;
  await env.ADAPTERS.put(
    gen1SamplesKey,
    Array.from({ length: 22 }, (_, i) => JSON.stringify({ text: `Real support reply sample ${i + 1} with verified latency ${120 + i}ms and concrete next steps.` })).join("\n")
  );
  await env.DB.prepare(
    `INSERT INTO voices (id, user_id, slug, display_name, context_type, status, generation, free_retrains_used,
                         sample_count, r2_samples_key, r2_adapter_key, r2_heavy_adapter_key, heavy_status, tier)
     VALUES (?, ?, 'dual_fail_retrain', 'Dual Fail Retrain', 'email_reply', 'ready', 1, 0, 25, ?, ?, ?, 'ready', 'heavy')`
  )
    .bind(dualFailVoiceId, userId, gen1SamplesKey, gen1StdKey, gen1HeavyKey)
    .run();
  await env.DB.prepare(`UPDATE users SET credit_balance_micros = 0 WHERE id = ?`).bind(userId).run();
  // Seed a pending voice_edit that must remain unconsumed if retrain fails
  await env.DB.prepare(
    `INSERT INTO voice_edits (id, voice_id, user_id, original_draft, edited_text, verdict)
     VALUES ('edt_dual_fail_1', ?, ?, 'Orig draft.', 'Final edited draft.', 'edited')`
  )
    .bind(dualFailVoiceId, userId)
    .run();

  const dualRetrain1 = await worker.fetch(
    new Request("https://prosode.dev/v1/voices/dual_fail_retrain/retrain", {
      method: "POST",
      headers: authHeaders,
      body: JSON.stringify({}),
    }),
    env,
    {}
  );
  assert.equal(dualRetrain1.status, 202);
  const dualRetrain1Data = await dualRetrain1.json();
  assert.equal(dualRetrain1Data.paid_via, "free_retrain");
  assert.equal(dualRetrain1Data.is_free_retrain, true);

  // Mark heavy_status='training' as would happen during mid-dual or active heavy run, then send 60% standard_ready callback
  await env.DB.prepare(`UPDATE voices SET heavy_status = 'training' WHERE id = ?`).bind(dualFailVoiceId).run();
  const mid60Res = await worker.fetch(
    new Request(`https://prosode.dev/internal/jobs/${dualRetrain1Data.job_id}/webhook`, {
      method: "POST",
      headers: { Authorization: `Bearer ${env.PROSODE_INTERNAL_SECRET}`, "Content-Type": "application/json" },
      body: JSON.stringify({
        status: "training",
        progress_pct: 60,
        dual_engine: true,
        standard_ready: true,
        heavy_status: "training",
        r2_adapter_key: `adapters/${userId}/${dualFailVoiceId}/adapter_gen2.tar.gz`,
      }),
    }),
    env,
    {}
  );
  assert.equal(mid60Res.status, 200);
  const rowAfter60 = await env.DB.prepare(`SELECT * FROM voices WHERE id = ?`).bind(dualFailVoiceId).first();
  assert.equal(rowAfter60.r2_adapter_key, gen1StdKey, "Existing live voice must NOT swap to Gen-2 Standard at 60% before Heavy finishes");
  assert.equal(rowAfter60.generation, 1);

  // Now send terminal Heavy failure webhook
  const failRes = await worker.fetch(
    new Request(`https://prosode.dev/internal/jobs/${dualRetrain1Data.job_id}/webhook`, {
      method: "POST",
      headers: { Authorization: `Bearer ${env.PROSODE_INTERNAL_SECRET}`, "Content-Type": "application/json" },
      body: JSON.stringify({
        status: "failed",
        progress_pct: 80,
        error_message: "Simulated Heavy OOM failure",
      }),
    }),
    env,
    {}
  );
  assert.equal(failRes.status, 200);

  const rowAfterFail = await env.DB.prepare(`SELECT * FROM voices WHERE id = ?`).bind(dualFailVoiceId).first();
  const editAfterFail = await env.DB.prepare(`SELECT consumed_in_generation FROM voice_edits WHERE id = 'edt_dual_fail_1'`).first();
  assert.equal(rowAfterFail.status, "ready");
  assert.equal(rowAfterFail.r2_adapter_key, gen1StdKey, "Gen-1 Standard adapter must remain intact after failed dual retrain");
  assert.equal(rowAfterFail.r2_heavy_adapter_key, gen1HeavyKey, "Gen-1 Heavy adapter must remain intact");
  assert.equal(rowAfterFail.r2_samples_key, gen1SamplesKey, "Gen-1 samples key must remain intact");
  assert.equal(rowAfterFail.generation, 1, "Generation must remain 1 after failed retrain");
  assert.equal(rowAfterFail.heavy_status, "ready", "heavy_status must exit 'training' back to 'ready' on failure");
  assert.equal(rowAfterFail.free_retrains_used, 0, "Failed free Gen-2 retrain must restore free_retrains_used=0");
  assert.equal(editAfterFail.consumed_in_generation, null, "Pending voice_edits must remain unconsumed after failed retrain");

  // Retry immediately on $0-credit non-unlimited account -> MUST succeed as free_retrain (202, not 402!)
  const dualRetry = await worker.fetch(
    new Request("https://prosode.dev/v1/voices/dual_fail_retrain/retrain", {
      method: "POST",
      headers: authHeaders,
      body: JSON.stringify({}),
    }),
    env,
    {}
  );
  assert.equal(dualRetry.status, 202, "Retry of failed free Gen-2 retrain must succeed with $0 credits");
  const dualRetryData = await dualRetry.json();
  assert.equal(dualRetryData.paid_via, "free_retrain");
  // Finish retry cleanly with Gen-2 terminal ready webhook
  const gen2FinalRes = await worker.fetch(
    new Request(`https://prosode.dev/internal/jobs/${dualRetryData.job_id}/webhook`, {
      method: "POST",
      headers: { Authorization: `Bearer ${env.PROSODE_INTERNAL_SECRET}`, "Content-Type": "application/json" },
      body: JSON.stringify({
        status: "ready",
        progress_pct: 100,
        dual_engine: true,
        r2_adapter_key: `adapters/${userId}/${dualFailVoiceId}/adapter_gen2.tar.gz`,
        r2_heavy_adapter_key: `adapters/${userId}/${dualFailVoiceId}/heavy_adapter_gen2.tar.gz`,
        heavy_status: "ready",
        metrics: { train_loss: 1.15, clean_samples: 25 },
      }),
    }),
    env,
    {}
  );
  assert.equal(gen2FinalRes.status, 200);
  const rowAfterSuccess = await env.DB.prepare(`SELECT * FROM voices WHERE id = ?`).bind(dualFailVoiceId).first();
  const editAfterSuccess = await env.DB.prepare(`SELECT consumed_in_generation FROM voice_edits WHERE id = 'edt_dual_fail_1'`).first();
  assert.equal(rowAfterSuccess.generation, 2);
  assert.equal(rowAfterSuccess.r2_adapter_key, `adapters/${userId}/${dualFailVoiceId}/adapter_gen2.tar.gz`);
  assert.equal(rowAfterSuccess.r2_heavy_adapter_key, `adapters/${userId}/${dualFailVoiceId}/heavy_adapter_gen2.tar.gz`);
  assert.equal(rowAfterSuccess.heavy_status, "ready");
  assert.equal(editAfterSuccess.consumed_in_generation, 2);

  // 3d-quinquies. Startup failure paths (`onBootstrapped` bootErr AND polled `boot.failed`) MUST:
  //               1) restore free_retrains_used=0 so a $0-credit user's immediate retry returns 202 with paid_via='free_retrain';
  //               2) restore heavy_status out of 'queued'/'training' so enable-pro is never stuck at 409!
  const bootErrVoiceId = "voc_boot_err_free";
  const bootErrSamplesKey = `samples/${userId}/${bootErrVoiceId}/train.jsonl`;
  await env.ADAPTERS.put(
    bootErrSamplesKey,
    Array.from({ length: 22 }, (_, i) => JSON.stringify({ text: `Boot failure test sample ${i + 1} with crisp numbers ${i + 50}.` })).join("\n")
  );
  await env.DB.prepare(
    `INSERT INTO voices (id, user_id, slug, display_name, context_type, status, generation, free_retrains_used,
                         sample_count, r2_samples_key, r2_adapter_key, heavy_status, tier)
     VALUES (?, ?, 'boot_err_retrain', 'Boot Err Retrain', 'email_reply', 'ready', 1, 0, 22, ?, ?, 'none', 'standard')`
  )
    .bind(bootErrVoiceId, userId, bootErrSamplesKey, `adapters/${userId}/${bootErrVoiceId}/adapter_gen1.tar.gz`)
    .run();
  await env.DB.prepare(
    `INSERT INTO voice_edits (id, voice_id, user_id, original_draft, edited_text, verdict)
     VALUES ('edt_boot_err_1', ?, ?, 'Orig boot draft.', 'Edited boot draft.', 'edited')`
  )
    .bind(bootErrVoiceId, userId)
    .run();

  // Case A: onBootstrapped failure (async waitUntil bootstrap throws because toolbox session creation fails with 500)
  const prevFetchForBoot = globalThis.fetch;
  let failSessionOnce = true;
  let pendingWaitUntils = [];
  const bootCtx = { waitUntil(p) { pendingWaitUntils.push(Promise.resolve(p)); } };
  globalThis.fetch = async (url, init = {}) => {
    const u = String(url);
    if (u === `${DAYTONA_DEFAULT_API_URL}/sandbox` && init.method === "POST") {
      return new Response(
        JSON.stringify({ id: "sbx_boot_fail_async", state: "started", toolboxProxyUrl: "https://tb-bootfail.test" }),
        { status: 200 }
      );
    }
    if (u.startsWith("https://tb-bootfail.test/") && u.includes("/files/upload-v2")) {
      return new Response(JSON.stringify({ ok: true }), { status: 200 });
    }
    if (u.startsWith("https://tb-bootfail.test/") && u.endsWith("/process/session") && failSessionOnce) {
      failSessionOnce = false;
      return new Response(JSON.stringify({ message: "Simulated toolbox session 500" }), { status: 500 });
    }
    return prevFetchForBoot(url, init);
  };
  try {
    // Also mark heavy_status='queued' to verify onBootstrapped failure clears it cleanly when voice stays live
    await env.DB.prepare(`UPDATE voices SET heavy_status = 'queued' WHERE id = ?`).bind(bootErrVoiceId).run();
    const rBootErr = await worker.fetch(
      new Request("https://prosode.dev/v1/voices/boot_err_retrain/retrain", {
        method: "POST",
        headers: authHeaders,
        body: JSON.stringify({}),
      }),
      env,
      bootCtx
    );
    assert.equal(rBootErr.status, 503);
    const rBootErrData = await rBootErr.json();
    assert.equal(rBootErrData.ok, false);
    assert.equal(rBootErrData.refunded, true);
    assert.equal(rBootErrData.paid_via, "free_retrain");
    await Promise.all(pendingWaitUntils);
    pendingWaitUntils = [];

    const afterBootErrRow = await env.DB.prepare(`SELECT * FROM voices WHERE id = ?`).bind(bootErrVoiceId).first();
    const afterBootErrJob = await env.DB.prepare(`SELECT * FROM training_jobs WHERE id = ?`).bind(rBootErrData.job_id).first();
    assert.equal(afterBootErrRow.free_retrains_used, 0, "onBootstrapped failure must restore free_retrains_used=0");
    assert.equal(afterBootErrRow.heavy_status, "failed", "onBootstrapped failure must clear stuck heavy_status='queued'");
    assert.equal(afterBootErrJob.paid_via, "free_retrain_refunded", "CAS must mark paid_via='free_retrain_refunded'");

    // Idempotency replay: duplicate failure webhook must NOT double-decrement or break state
    const dupFailA = await worker.fetch(
      new Request(`https://prosode.dev/internal/jobs/${rBootErrData.job_id}/webhook`, {
        method: "POST",
        headers: { Authorization: `Bearer ${env.PROSODE_INTERNAL_SECRET}`, "Content-Type": "application/json" },
        body: JSON.stringify({ status: "failed", error_message: "Duplicate failure replay" }),
      }),
      env,
      {}
    );
    assert.equal(dupFailA.status, 200);
    const afterDupFailARow = await env.DB.prepare(`SELECT free_retrains_used, heavy_status FROM voices WHERE id = ?`).bind(bootErrVoiceId).first();
    assert.equal(afterDupFailARow.free_retrains_used, 0);
    assert.equal(afterDupFailARow.heavy_status, "failed");

    // Immediate retry on $0-credit account must succeed with 202 + paid_via='free_retrain'
    const rRetryA = await worker.fetch(
      new Request("https://prosode.dev/v1/voices/boot_err_retrain/retrain", {
        method: "POST",
        headers: authHeaders,
        body: JSON.stringify({}),
      }),
      env,
      {}
    );
    assert.equal(rRetryA.status, 202, "Retry after onBootstrapped failure must succeed for free");
    const rRetryAData = await rRetryA.json();
    assert.equal(rRetryAData.paid_via, "free_retrain");
  } finally {
    globalThis.fetch = prevFetchForBoot;
  }

  // Case B: polled boot.failed during GET /v1/voices/:slug (sandbox enters state='error' before launch)
  const pollFailVoiceId = "voc_poll_fail_free";
  const pollFailSamplesKey = `samples/${userId}/${pollFailVoiceId}/train.jsonl`;
  await env.ADAPTERS.put(
    pollFailSamplesKey,
    Array.from({ length: 22 }, (_, i) => JSON.stringify({ text: `Poll failure test sample ${i + 1} with latency ${20 + i}ms.` })).join("\n")
  );
  await env.DB.prepare(
    `INSERT INTO voices (id, user_id, slug, display_name, context_type, status, generation, free_retrains_used,
                         sample_count, r2_samples_key, r2_adapter_key, heavy_status, tier)
     VALUES (?, ?, 'poll_fail_retrain', 'Poll Fail Retrain', 'email_reply', 'ready', 1, 0, 22, ?, ?, 'none', 'standard')`
  )
    .bind(pollFailVoiceId, userId, pollFailSamplesKey, `adapters/${userId}/${pollFailVoiceId}/adapter_gen1.tar.gz`)
    .run();
  await env.DB.prepare(
    `INSERT INTO voice_edits (id, voice_id, user_id, original_draft, edited_text, verdict)
     VALUES ('edt_poll_fail_1', ?, ?, 'Orig poll draft.', 'Edited poll draft.', 'edited')`
  )
    .bind(pollFailVoiceId, userId)
    .run();

  globalThis.fetch = async (url, init = {}) => {
    const u = String(url);
    if (u === `${DAYTONA_DEFAULT_API_URL}/sandbox` && init.method === "POST") {
      return new Response(
        JSON.stringify({ id: "sbx_poll_fail_err", state: "creating", toolboxProxyUrl: "https://tb-pollfail.test" }),
        { status: 200 }
      );
    }
    if (u === `${DAYTONA_DEFAULT_API_URL}/sandbox/sbx_poll_fail_err` && (!init.method || init.method === "GET")) {
      return new Response(JSON.stringify({ id: "sbx_poll_fail_err", state: "error" }), { status: 200 });
    }
    return prevFetchForBoot(url, init);
  };
  try {
    // Dispatch without ctx so sandbox stays in 'creating' -> queued, then GET /v1/voices/:slug polls it and hits boot.failed!
    await env.DB.prepare(`UPDATE voices SET heavy_status = 'queued' WHERE id = ?`).bind(pollFailVoiceId).run();
    const rQueue = await worker.fetch(
      new Request("https://prosode.dev/v1/voices/poll_fail_retrain/retrain", {
        method: "POST",
        headers: authHeaders,
        body: JSON.stringify({}),
      }),
      env,
      {}
    );
    assert.equal(rQueue.status, 202);
    const rQueueData = await rQueue.json();
    assert.equal(rQueueData.paid_via, "free_retrain");
    // Ensure queued job stays queued so GET polls pollAndBootstrapTrainingSandbox and hits state='error' -> boot.failed
    await env.DB.prepare(`UPDATE training_jobs SET status = 'queued', provider_job_id = 'sbx_poll_fail_err' WHERE id = ?`)
      .bind(rQueueData.job_id)
      .run();

    const rPoll = await worker.fetch(
      new Request("https://prosode.dev/v1/voices/poll_fail_retrain", { method: "GET", headers: authHeaders }),
      env,
      {}
    );
    assert.equal(rPoll.status, 200);
    const pollOut = await rPoll.json();
    const afterPollRow = await env.DB.prepare(`SELECT free_retrains_used, heavy_status FROM voices WHERE id = ?`).bind(pollFailVoiceId).first();
    const afterPollJob = await env.DB.prepare(`SELECT paid_via, status FROM training_jobs WHERE id = ?`).bind(rQueueData.job_id).first();
    assert.equal(afterPollRow.free_retrains_used, 0, "Polled boot.failed must restore free_retrains_used=0");
    assert.equal(afterPollRow.heavy_status, "failed", "Polled boot.failed must clear stuck heavy_status='queued'");
    assert.equal(pollOut.voice.pro_status, "failed", "GET /v1/voices/:slug response must reflect cleared pro_status='failed'");
    assert.equal(pollOut.voice.free_retrains_used, 0, "GET /v1/voices/:slug response must reflect restored free_retrains_used=0");
    assert.equal(pollOut.voice.free_retrain_available, true, "GET /v1/voices/:slug response must reflect free_retrain_available=true");
    assert.equal(afterPollJob.paid_via, "free_retrain_refunded");
    assert.equal(afterPollJob.status, "failed");

    // Idempotency replay: second GET poll + duplicate failure webhook must keep free_retrains_used=0
    const rPoll2 = await worker.fetch(
      new Request("https://prosode.dev/v1/voices/poll_fail_retrain", { method: "GET", headers: authHeaders }),
      env,
      {}
    );
    assert.equal(rPoll2.status, 200);
    const dupFailB = await worker.fetch(
      new Request(`https://prosode.dev/internal/jobs/${rQueueData.job_id}/webhook`, {
        method: "POST",
        headers: { Authorization: `Bearer ${env.PROSODE_INTERNAL_SECRET}`, "Content-Type": "application/json" },
        body: JSON.stringify({ status: "failed", error_message: "Duplicate failure replay" }),
      }),
      env,
      {}
    );
    assert.equal(dupFailB.status, 200);
    const afterDupPollRow = await env.DB.prepare(`SELECT free_retrains_used, heavy_status FROM voices WHERE id = ?`).bind(pollFailVoiceId).first();
    assert.equal(afterDupPollRow.free_retrains_used, 0);
    assert.equal(afterDupPollRow.heavy_status, "failed");

    // Restore normal fetch and verify immediate retry on $0-credit account returns 202 + paid_via='free_retrain'
    globalThis.fetch = prevFetchForBoot;
    const rRetryB = await worker.fetch(
      new Request("https://prosode.dev/v1/voices/poll_fail_retrain/retrain", {
        method: "POST",
        headers: authHeaders,
        body: JSON.stringify({}),
      }),
      env,
      {}
    );
    assert.equal(rRetryB.status, 202, "Retry after polled boot.failed must succeed for free");
    const rRetryBData = await rRetryB.json();
    assert.equal(rRetryBData.paid_via, "free_retrain");
  } finally {
    globalThis.fetch = prevFetchForBoot;
  }

  // 3e. onboard_voice prompt & prosode://voice-playbook-guide resource
  const onboardPrompt = await mcpCall({
    jsonrpc: "2.0",
    id: 105,
    method: "prompts/get",
    params: { name: "onboard_voice", arguments: { channel: "x_post", slug: "prosode_x_v2" } },
  });
  const onboardText = onboardPrompt.result.messages[0].content.text;
  assert.ok(onboardText.includes("interview_context"));
  assert.ok(onboardText.includes("get_voice_playbook"));
  assert.ok(onboardText.includes("update_voice_playbook"));

  const guideResource = await mcpCall({
    jsonrpc: "2.0",
    id: 106,
    method: "resources/read",
    params: { uri: "prosode://voice-playbook-guide" },
  });
  assert.ok(guideResource.result.contents[0].text.includes("Two-Layer Writing Architecture"));

  // 3f. OpenAI client safety: get_voice_playbook & update_voice_playbook return zero commerce/checkout fields
  const oaiGetPb = await mcpCall(
    {
      jsonrpc: "2.0",
      id: 107,
      method: "tools/call",
      params: { name: "get_voice_playbook", arguments: { model: "founder_v2_support" } },
    },
    { "User-Agent": "openai-mcp/1.0" }
  );
  const oaiText = oaiGetPb.result.content[0].text;
  assert.ok(!oaiText.includes("checkout_url"));
  assert.ok(!oaiText.includes("stripe.com"));

  // 3g. Fix 7 live over POST /v1/mcp: revise_in_voice with BOTH mode="atomic" + delete_sentences AND mode="delete_sentences" + delete_sentences
  const fourSentDraft = "Sentence zero drops. Sentence one stays. Sentence two stays too. Sentence three drops.";
  for (const revMode of ["atomic", "delete_sentences"]) {
    const mcpDel = await mcpCall({
      jsonrpc: "2.0",
      id: revMode === "atomic" ? 108 : 109,
      method: "tools/call",
      params: {
        name: "revise_in_voice",
        arguments: {
          model: "founder_v2_support",
          draft: fourSentDraft,
          mode: revMode,
          delete_sentences: [0, 3],
        },
      },
    });
    assert.equal(mcpDel.result.isError, undefined, `revise_in_voice failed for mode=${revMode}`);
    assert.equal(mcpDel.result.structuredContent.draft, "Sentence one stays. Sentence two stays too.");
    assert.deepEqual(mcpDel.result.structuredContent.deleted_sentence_indices, [0, 3]);
  }

  // =========================================================================
  // PART 3B: STAGING 9-BUG BUNDLE REGRESSIONS (#2, #5, #6, #7)
  // =========================================================================
  // Bug #2: Fallback channel classification matches explicit platforms (Reddit, LinkedIn, X) BEFORE 'replies'
  const redditFb = buildFallbackPlaybook({
    slug: "jordan_reddit",
    display_name: "Jordan Reddit",
    context_type: "general",
    voice_description: "Direct, conversational Reddit replies and practical technical discussions.",
  });
  assert.equal(redditFb.channel, "general", "jordan_reddit must NOT be misclassified as email_reply");
  assert.notEqual(redditFb.recommended_params.format, "email");
  assert.ok(!redditFb.anatomy.some((b) => /greeting/i.test(b.beat)));

  // Trueground rev 53: underscore-delimited slug ('jordan_reddit') with generic 'replies' display name & empty description
  const redditSlugOnlyFb = buildFallbackPlaybook({
    slug: "jordan_reddit",
    display_name: "Jordan replies",
    context_type: "general",
    voice_description: "",
  });
  assert.equal(redditSlugOnlyFb.channel, "general", "Underscore-delimited slug 'jordan_reddit' must beat generic 'replies'");
  assert.notEqual(redditSlugOnlyFb.recommended_params.format, "email");

  const xRepliesFb = buildFallbackPlaybook({
    slug: "founder_x",
    display_name: "Founder X",
    context_type: "general",
    voice_description: "Blunt X replies and technical hot takes.",
  });
  assert.equal(xRepliesFb.channel, "x_post", "X replies must classify as x_post, not email_reply");

  // Bug #5: Every key in recommended_params MUST be a valid draft_in_voice MCP inputSchema property
  const { MCP_TOOLS } = await import("./src/mcp.js");
  const draftTool = MCP_TOOLS.find((t) => t.name === "draft_in_voice");
  assert.ok(draftTool && draftTool.inputSchema && draftTool.inputSchema.properties);
  const validDraftKeys = new Set(Object.keys(draftTool.inputSchema.properties));
  for (const pbObj of [redditFb, xRepliesFb, patchedPb.playbook]) {
    for (const k of Object.keys(pbObj.recommended_params)) {
      assert.ok(
        validDraftKeys.has(k),
        `recommended_params key '${k}' is rejected by draft_in_voice (additionalProperties: false)`
      );
    }
  }

  // Bug #6: Email-trained general voice playbooks explicitly scope email-only beats to format='email' / audience='direct'
  const emailTrainedStored = resolveVoicePlaybook({
    slug: "jordan_emails_pure",
    context_type: "general",
    voice_description: "Direct, plainspoken founder/engineer prose trained on Jordan pure sent emails.",
    playbook_json: JSON.stringify({
      version: "v2",
      channel: "general",
      purpose: "Direct founder prose trained on sent emails.",
      anatomy: [
        { beat: "Direct Answer", goal: "Directly address the reader with the main point.", typical_length: "1-2 sentences" },
        { beat: "Closing Apology/Thank You", goal: "End with a personal touch, such as an apology or thank you.", typical_length: "1 line" },
      ],
      bullet_prep_rules: ["Keep notes factual."],
      signature_moves: ["Directly address the reader"],
      taboos: ["Avoid hype."],
      recommended_params: { mode: "notes", format: "auto", person: "I", return_candidates: 2, temperature: 0.95 },
    }),
  });
  assert.equal(emailTrainedStored.email_beats_scoped_to_direct, true);
  assert.ok(emailTrainedStored.playbook_markdown.includes("Audience scoping:"));
  assert.ok(emailTrainedStored.playbook_markdown.includes("audience='public'"));
  assert.equal("temperature" in emailTrainedStored.recommended_params, false);

  // Bug #7: Staging /SKILL.md uses dynamic staging origin, updated 1.0x-1.4x & 8-15 min copy, and 0 em/en-dashes
  const stagingSkillRes = await worker.fetch(
    new Request("https://prosode-staging.jordan-624.workers.dev/SKILL.md"),
    { ...env, PUBLIC_BASE_URL: "https://prosode-staging.jordan-624.workers.dev" },
    {}
  );
  assert.equal(stagingSkillRes.status, 200);
  const stagingSkillMd = await stagingSkillRes.text();
  assert.ok(stagingSkillMd.includes("# Prosode Agent Guide (`https://prosode-staging.jordan-624.workers.dev`)"));
  assert.ok(stagingSkillMd.includes("https://prosode-staging.jordan-624.workers.dev/v1/mcp"));
  assert.ok(!stagingSkillMd.includes("https://prosode.dev"), "Staging /SKILL.md must not hardcode https://prosode.dev");
  assert.ok(stagingSkillMd.includes("~1.0x-1.4x"), "Expected realistic ~1.0x-1.4x Standard 9B bullet ratio");
  assert.ok(stagingSkillMd.includes("~8-15 min"), "Expected updated Pro 35B ~8-15 min train duration");
  assert.equal(stagingSkillMd.includes("\u2014"), false, "Staging /SKILL.md must have 0 em-dashes");
  assert.equal(stagingSkillMd.includes("\u2013"), false, "Staging /SKILL.md must have 0 en-dashes");

  // =========================================================================
  // PART 3C: STAGE-1 QA P1 BILLING ROLLBACK + P2 POLISH REGRESSIONS
  // =========================================================================
  // P1: Synchronous train dispatch failure (e.g. Daytona 400 out of GPU credits) MUST return HTTP 503 ok:false
  // AND atomically restore free_voice_used=0 (free_tier) or refund credits (credits)!
  const makeCleanSamples = (n = 22) =>
    Array.from({ length: n }, (_, i) =>
      `We shipped build ${i + 10} for our internal indexing worker last Tuesday and cut p99 latency from ${220 + i}ms down to ${40 + i}ms without touching Postgres.`
    );

  // 1) Free-tier user: synchronous Daytona 400 rejection restores free_voice_used = 0
  const freeDispUid = "usr_sync_fail_free";
  const freeDispKey = "prs_live_sync_fail_free_key";
  await env.DB.prepare(
    `INSERT INTO users (id, email, free_voice_used, credit_balance_micros) VALUES (?, ?, 0, 0)`
  ).bind(freeDispUid, "sync-free@example.com").run();
  await env.DB.prepare(
    `INSERT INTO api_keys (id, user_id, key_hash, key_prefix, name) VALUES (?, ?, ?, ?, ?)`
  ).bind("key_sync_free", freeDispUid, await sha256Hex(freeDispKey), "prs_live_sync", "sync free test").run();

  const savedFetchP1 = globalThis.fetch;
  globalThis.fetch = async (url, init) => {
    const u = String(url);
    if (u.includes("daytona.io") && String(init?.method || "GET").toUpperCase() === "POST") {
      return new Response(JSON.stringify({ message: "Organization doesn't have GPU credits" }), {
        status: 400,
        headers: { "Content-Type": "application/json" },
      });
    }
    return savedFetchP1(url, init);
  };
  try {
    const envWithDaytona = { ...env, DAYTONA_API_KEY: "dtn_test_sync_fail" };
    const freeFailRes = await worker.fetch(
      new Request("https://prosode.dev/v1/voices/train", {
        method: "POST",
        headers: { Authorization: `Bearer ${freeDispKey}`, "Content-Type": "application/json" },
        body: JSON.stringify({ slug: "sync_fail_free_voice", samples: makeCleanSamples(22) }),
      }),
      envWithDaytona,
      {}
    );
    assert.equal(freeFailRes.status, 503, "Sync dispatch failure MUST return HTTP 503 (not 202)");
    const freeFailData = await freeFailRes.json();
    assert.equal(freeFailData.ok, false);
    assert.equal(freeFailData.gpu_dispatched, false);
    assert.equal(freeFailData.refunded, true);
    const freeUserRow = await env.DB.prepare(`SELECT free_voice_used FROM users WHERE id = ?`).bind(freeDispUid).first();
    assert.equal(freeUserRow.free_voice_used, 0, "Free voice slot MUST be restored to 0 on sync dispatch failure");

    // 2) Paid credits user: synchronous Daytona 400 rejection refunds full $10 credit balance
    const credDispUid = "usr_sync_fail_cred";
    const credDispKey = "prs_live_sync_fail_cred_key";
    await env.DB.prepare(
      `INSERT INTO users (id, email, free_voice_used, credit_balance_micros) VALUES (?, ?, 1, 15000000)`
    ).bind(credDispUid, "sync-cred@example.com").run();
    await env.DB.prepare(
      `INSERT INTO api_keys (id, user_id, key_hash, key_prefix, name) VALUES (?, ?, ?, ?, ?)`
    ).bind("key_sync_cred", credDispUid, await sha256Hex(credDispKey), "prs_live_cred", "sync cred test").run();

    const credFailRes = await worker.fetch(
      new Request("https://prosode.dev/v1/voices/train", {
        method: "POST",
        headers: { Authorization: `Bearer ${credDispKey}`, "Content-Type": "application/json" },
        body: JSON.stringify({ slug: "sync_fail_cred_voice", samples: makeCleanSamples(22) }),
      }),
      envWithDaytona,
      {}
    );
    assert.equal(credFailRes.status, 503, "Paid sync dispatch failure MUST return HTTP 503");
    const credFailData = await credFailRes.json();
    assert.equal(credFailData.ok, false);
    assert.equal(credFailData.refunded, true);
    const credUserRow = await env.DB.prepare(`SELECT credit_balance_micros FROM users WHERE id = ?`).bind(credDispUid).first();
    assert.equal(credUserRow.credit_balance_micros, 15000000, "Full $10 credit charge MUST be refunded on sync dispatch failure");

    // 3) Trueground rev 54: Fault-injection on user slot-restore inside atomic refund transaction!
    //    Inject a 1-time DB failure on UPDATE users SET free_voice_used = 0 during webhook failure,
    //    verify training_jobs.paid_via rolled back to 'free_tier' (NOT stranded as 'free_tier_refunded'),
    //    then retry the failure webhook and verify the slot is restored EXACTLY ONCE!
    const txFaultUid = "usr_tx_fault_free";
    const txFaultVoiceId = "voc_tx_fault_free";
    const txFaultJobId = "job_tx_fault_free";
    await env.DB.prepare(
      `INSERT INTO users (id, email, free_voice_used, credit_balance_micros) VALUES (?, ?, 1, 0)`
    ).bind(txFaultUid, "tx-fault@example.com").run();
    await env.DB.prepare(
      `INSERT INTO voices (id, user_id, slug, display_name, context_type, status, generation, sample_count, r2_samples_key)
       VALUES (?, ?, 'tx_fault_voice', 'TX Fault Voice', 'general', 'training', 1, 22, 'samples/tx/f.jsonl')`
    ).bind(txFaultVoiceId, txFaultUid).run();
    await env.DB.prepare(
      `INSERT INTO training_jobs (id, voice_id, user_id, provider, status, progress_pct, cost_cents, paid_via)
       VALUES (?, ?, ?, 'daytona', 'training', 20, 0, 'free_tier')`
    ).bind(txFaultJobId, txFaultVoiceId, txFaultUid).run();

    env.DB.setNextFault((sql) => /UPDATE\s+users\s+SET\s+free_voice_used\s*=\s*0/i.test(sql));
    let faultWebhookThrew = false;
    try {
      const whRes1 = await worker.fetch(
        new Request(`https://prosode.dev/internal/jobs/${txFaultJobId}/webhook`, {
          method: "POST",
          headers: { Authorization: `Bearer ${env.PROSODE_INTERNAL_SECRET}`, "Content-Type": "application/json" },
          body: JSON.stringify({ status: "failed", error_message: "Simulated GPU crash" }),
        }),
        env,
        {}
      );
      if (whRes1.status >= 500) faultWebhookThrew = true;
    } catch {
      faultWebhookThrew = true;
    }
    assert.equal(faultWebhookThrew, true, "Fault-injected batch failure must propagate rather than silently strand paid_via");
    const jobAfterFault = await env.DB.prepare(`SELECT paid_via FROM training_jobs WHERE id = ?`).bind(txFaultJobId).first();
    const userAfterFault = await env.DB.prepare(`SELECT free_voice_used FROM users WHERE id = ?`).bind(txFaultUid).first();
    assert.equal(jobAfterFault.paid_via, "free_tier", "Transaction rollback must keep paid_via='free_tier' on user-update failure");
    assert.equal(userAfterFault.free_voice_used, 1, "User slot remains 1 until retry commits atomically");

    // Retry failure webhook -> single transaction commits BOTH free_voice_used=0 AND paid_via='free_tier_refunded'
    const whRes2 = await worker.fetch(
      new Request(`https://prosode.dev/internal/jobs/${txFaultJobId}/webhook`, {
        method: "POST",
        headers: { Authorization: `Bearer ${env.PROSODE_INTERNAL_SECRET}`, "Content-Type": "application/json" },
        body: JSON.stringify({ status: "failed", error_message: "Simulated GPU crash" }),
      }),
      env,
      {}
    );
    assert.equal(whRes2.status, 200);
    const jobAfterRetry = await env.DB.prepare(`SELECT paid_via FROM training_jobs WHERE id = ?`).bind(txFaultJobId).first();
    const userAfterRetry = await env.DB.prepare(`SELECT free_voice_used FROM users WHERE id = ?`).bind(txFaultUid).first();
    assert.equal(jobAfterRetry.paid_via, "free_tier_refunded");
    assert.equal(userAfterRetry.free_voice_used, 0, "Retry must atomically restore free_voice_used=0");

    // Duplicate retry after user uses their restored free slot on a brand-new voice must NOT re-zero free_voice_used!
    await env.DB.prepare(`UPDATE users SET free_voice_used = 1 WHERE id = ?`).bind(txFaultUid).run();
    const whRes3 = await worker.fetch(
      new Request(`https://prosode.dev/internal/jobs/${txFaultJobId}/webhook`, {
        method: "POST",
        headers: { Authorization: `Bearer ${env.PROSODE_INTERNAL_SECRET}`, "Content-Type": "application/json" },
        body: JSON.stringify({ status: "failed", error_message: "Duplicate replay" }),
      }),
      env,
      {}
    );
    assert.equal(whRes3.status, 200);
    const userAfterDup = await env.DB.prepare(`SELECT free_voice_used FROM users WHERE id = ?`).bind(txFaultUid).first();
    assert.equal(userAfterDup.free_voice_used, 1, "Duplicate refund replay must NOT restore slot a second time");

    // 4) Trueground rev 54 + rev 55: Stale-job reaper atomic failure+refund + fault-injection recovery on poll (NO webhook)!
    const reapFreeUid = "usr_reap_free";
    const reapFreeKey = "prs_live_reap_free_key";
    const reapFreeVoiceId = "voc_reap_free";
    const reapFreeJobId = "job_reap_free";
    await env.DB.prepare(
      `INSERT INTO users (id, email, free_voice_used, credit_balance_micros) VALUES (?, ?, 1, 0)`
    ).bind(reapFreeUid, "reap-free@example.com").run();
    await env.DB.prepare(
      `INSERT INTO api_keys (id, user_id, key_hash, key_prefix, name) VALUES (?, ?, ?, ?, ?)`
    ).bind("key_reap_free", reapFreeUid, await sha256Hex(reapFreeKey), "prs_live_reap", "reap free test").run();
    await env.DB.prepare(
      `INSERT INTO voices (id, user_id, slug, display_name, context_type, status, generation, sample_count, r2_samples_key)
       VALUES (?, ?, 'reap_free_voice', 'Reap Free Voice', 'general', 'training', 1, 22, 'samples/reap/f.jsonl')`
    ).bind(reapFreeVoiceId, reapFreeUid).run();
    await env.DB.prepare(
      `INSERT INTO training_jobs (id, voice_id, user_id, provider, status, progress_pct, cost_cents, paid_via, created_at, started_at)
       VALUES (?, ?, ?, 'daytona', 'training', 10, 0, 'free_tier', datetime('now', '-150 minutes'), datetime('now', '-150 minutes'))`
    ).bind(reapFreeJobId, reapFreeVoiceId, reapFreeUid).run();

    // Poll #1 with injected one-shot user-update fault: single atomic transaction rolls back BOTH failed status AND refund
    env.DB.setNextFault((sql) => /UPDATE\s+users\s+SET\s+free_voice_used\s*=\s*0/i.test(sql));
    const reapPoll1 = await worker.fetch(
      new Request("https://prosode.dev/v1/voices/reap_free_voice", {
        method: "GET",
        headers: { Authorization: `Bearer ${reapFreeKey}` },
      }),
      env,
      {}
    );
    assert.equal(reapPoll1.status, 200);
    const reapJobAfterFault = await env.DB.prepare(`SELECT status, paid_via FROM training_jobs WHERE id = ?`).bind(reapFreeJobId).first();
    const reapUserAfterFault = await env.DB.prepare(`SELECT free_voice_used FROM users WHERE id = ?`).bind(reapFreeUid).first();
    assert.equal(reapJobAfterFault.status, "training", "Atomic reaper batch rollback must NOT leave job failed without refund");
    assert.equal(reapJobAfterFault.paid_via, "free_tier");
    assert.equal(reapUserAfterFault.free_voice_used, 1);

    // Poll #2 (no webhook): commits failed status AND restores free_voice_used=0 in one transaction
    const reapGetRes = await worker.fetch(
      new Request("https://prosode.dev/v1/voices/reap_free_voice", {
        method: "GET",
        headers: { Authorization: `Bearer ${reapFreeKey}` },
      }),
      env,
      {}
    );
    assert.equal(reapGetRes.status, 200);
    const reapGetData = await reapGetRes.json();
    assert.equal(reapGetData.voice.status, "failed");
    const reapUserAfter = await env.DB.prepare(`SELECT free_voice_used FROM users WHERE id = ?`).bind(reapFreeUid).first();
    const reapJobAfter = await env.DB.prepare(`SELECT status, paid_via FROM training_jobs WHERE id = ?`).bind(reapFreeJobId).first();
    assert.equal(reapUserAfter.free_voice_used, 0, "Stale-job reaper MUST restore free_voice_used=0 on retry poll");
    assert.equal(reapJobAfter.status, "failed");
    assert.equal(reapJobAfter.paid_via, "free_tier_refunded");

    // Poll #3 (after user consumes restored slot -> free_voice_used=1): MUST NOT re-zero free_voice_used!
    await env.DB.prepare(`UPDATE users SET free_voice_used = 1 WHERE id = ?`).bind(reapFreeUid).run();
    const reapPoll3 = await worker.fetch(
      new Request("https://prosode.dev/v1/voices/reap_free_voice", {
        method: "GET",
        headers: { Authorization: `Bearer ${reapFreeKey}` },
      }),
      env,
      {}
    );
    assert.equal(reapPoll3.status, 200);
    const reapUserAfterPoll3 = await env.DB.prepare(`SELECT free_voice_used FROM users WHERE id = ?`).bind(reapFreeUid).first();
    assert.equal(reapUserAfterPoll3.free_voice_used, 1, "Reaper must restore free slot EXACTLY ONCE");

    // Also verify recovery branch for an already-failed job with unrefunded paid_via='free_tier' (e.g. external crash)
    const orphanUid = "usr_orphan_failed_free";
    const orphanKey = "prs_live_orphan_failed_key";
    await env.DB.prepare(`INSERT INTO users (id, email, free_voice_used, credit_balance_micros) VALUES (?, ?, 1, 0)`)
      .bind(orphanUid, "orphan-free@example.com").run();
    await env.DB.prepare(`INSERT INTO api_keys (id, user_id, key_hash, key_prefix, name) VALUES (?, ?, ?, ?, ?)`)
      .bind("key_orphan_free", orphanUid, await sha256Hex(orphanKey), "prs_live_orph", "orphan free test").run();
    await env.DB.prepare(
      `INSERT INTO voices (id, user_id, slug, display_name, context_type, status, generation, sample_count, r2_samples_key)
       VALUES ('voc_orphan_free', ?, 'orphan_free_voice', 'Orphan Free Voice', 'general', 'failed', 1, 22, 'samples/o/f.jsonl')`
    ).bind(orphanUid).run();
    await env.DB.prepare(
      `INSERT INTO training_jobs (id, voice_id, user_id, provider, status, progress_pct, cost_cents, paid_via)
       VALUES ('job_orphan_free', 'voc_orphan_free', ?, 'daytona', 'failed', 10, 0, 'free_tier')`
    ).bind(orphanUid).run();
    const orphanPoll = await worker.fetch(
      new Request("https://prosode.dev/v1/voices/orphan_free_voice", {
        method: "GET",
        headers: { Authorization: `Bearer ${orphanKey}` },
      }),
      env,
      {}
    );
    assert.equal(orphanPoll.status, 200);
    const orphanUserAfter = await env.DB.prepare(`SELECT free_voice_used FROM users WHERE id = ?`).bind(orphanUid).first();
    const orphanJobAfter = await env.DB.prepare(`SELECT paid_via FROM training_jobs WHERE id = 'job_orphan_free'`).first();
    assert.equal(orphanUserAfter.free_voice_used, 0, "Failed unrefunded job must recover free_voice_used=0 on next poll");
    assert.equal(orphanJobAfter.paid_via, "free_tier_refunded");
  } finally {
    globalThis.fetch = savedFetchP1;
  }

  // P2 polish assertions: serverInfo.version='2.1.0', no stale ~2-3x in MCP_SERVER_INSTRUCTIONS,
  // dynamic origin in staging /llms.txt, and mode='rephrase' in draft_in_voice MCP schema
  const { MCP_SERVER_INSTRUCTIONS } = await import("./src/mcp.js");
  assert.equal(MCP_SERVER_INSTRUCTIONS.includes("~2-3x"), false, "Stale ~2-3x must be removed from MCP_SERVER_INSTRUCTIONS");
  assert.ok(MCP_SERVER_INSTRUCTIONS.includes("~1.0x-1.4x"));
  assert.ok(draftTool.inputSchema.properties.mode.enum.includes("rephrase"));

  const initMcpRes = await mcpCall({
    jsonrpc: "2.0",
    id: 210,
    method: "initialize",
    params: { protocolVersion: "2025-03-26", capabilities: {}, clientInfo: { name: "qa", version: "1.0" } },
  });
  assert.equal(initMcpRes.result.serverInfo.version, "2.1.0");

  const stagingLlmsRes = await worker.fetch(
    new Request("https://prosode-staging.jordan-624.workers.dev/llms.txt"),
    { ...env, PUBLIC_BASE_URL: "https://prosode-staging.jordan-624.workers.dev" },
    {}
  );
  const stagingLlmsTxt = await stagingLlmsRes.text();
  assert.ok(stagingLlmsTxt.includes("hosted MCP and API at https://prosode-staging.jordan-624.workers.dev."));
  assert.equal(stagingLlmsTxt.includes("https://prosode.dev"), false, "Staging /llms.txt must not hardcode https://prosode.dev");

  // =========================================================================
  // PART 4: SYNTAX VALIDATION OF public/app.html INLINE SCRIPT
  // =========================================================================
  const appHtml = fs.readFileSync(path.join(__dirname, "public", "app.html"), "utf8");
  assert.ok(appHtml.includes("Voice Playbook (Agent Skill)"));
  assert.ok(appHtml.includes("Copy Skill Markdown"));
  assert.ok(appHtml.includes("/playbook"));
  const scriptMatches = [...appHtml.matchAll(/<script>([\s\S]*?)<\/script>/g)];
  assert.ok(scriptMatches.length >= 1, "Expected inline script in app.html");
  for (const m of scriptMatches) {
    new vm.Script(m[1], { filename: "public/app.html" });
  }

  console.log("ALL PROSODE V2 CLOUD VOICE PLAYBOOK + REST + WEBHOOK + MCP + UI TESTS PASSED");
} finally {
  globalThis.fetch = origFetch;
}
