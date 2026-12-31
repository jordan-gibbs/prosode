/**
 * End-to-end tests for:
 *  1. Full Standard MCP Browser OAuth 2.1 + PKCE (S256) + RFC 9728 + RFC 8414 + RFC 7591
 *  2. 1 Free Gen-2 Polish Retrain Per Voice + PATCH /v1/voices/:id + additional_samples + voice_description
 *
 * Run with: node prosode-site/test_oauth_and_retrain.mjs
 */
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { DatabaseSync } from "node:sqlite";

import worker from "./src/index.js";
import { computePkceS256 } from "./src/oauth.js";
import { DAYTONA_DEFAULT_API_URL, INFER_KV_KEY } from "./src/daytona.js";

const __dirname = path.dirname(fileURLToPath(import.meta.url));

function createSqliteD1() {
  const db = new DatabaseSync(":memory:");
  db.exec("PRAGMA foreign_keys = ON;");
  const migDir = path.join(__dirname, "migrations");
  for (const mig of fs.readdirSync(migDir).filter((f) => f.endsWith(".sql")).sort()) {
    const sql = fs.readFileSync(path.join(migDir, mig), "utf8");
    db.exec(sql);
  }

  function makeStmt(sql, params = []) {
    return {
      bind(...args) {
        return makeStmt(sql, args);
      },
      async first() {
        const stmt = db.prepare(sql);
        const row = stmt.get(...params);
        return row === undefined ? null : row;
      },
      async all() {
        const stmt = db.prepare(sql);
        const results = stmt.all(...params);
        return { results };
      },
      async run() {
        const stmt = db.prepare(sql);
        const res = stmt.run(...params);
        return { meta: { changes: Number(res.changes || 0) } };
      },
      _sql: sql,
      _params: params,
    };
  }

  return {
    prepare(sql) {
      return makeStmt(sql, []);
    },
    async batch(stmts) {
      const out = [];
      for (const s of stmts) {
        out.push(await s.run());
      }
      return out;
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
    _store: store,
  };
}

function bytesToBase64Url(bytes) {
  const arr = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
  let bin = "";
  for (let i = 0; i < arr.length; i += 1) bin += String.fromCharCode(arr[i]);
  return btoa(bin).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
}

async function createTestClerkSigner() {
  const keyPair = await crypto.subtle.generateKey(
    {
      name: "RSASSA-PKCS1-v1_5",
      modulusLength: 2048,
      publicExponent: new Uint8Array([1, 0, 1]),
      hash: "SHA-256",
    },
    true,
    ["sign", "verify"]
  );
  const publicJwk = await crypto.subtle.exportKey("jwk", keyPair.publicKey);
  publicJwk.kid = "test-kid-1";
  publicJwk.alg = "RS256";
  publicJwk.use = "sig";

  async function signJwt(payload) {
    const header = { alg: "RS256", typ: "JWT", kid: "test-kid-1" };
    const enc = new TextEncoder();
    const h = bytesToBase64Url(enc.encode(JSON.stringify(header)));
    const p = bytesToBase64Url(enc.encode(JSON.stringify(payload)));
    const sig = await crypto.subtle.sign(
      "RSASSA-PKCS1-v1_5",
      keyPair.privateKey,
      enc.encode(`${h}.${p}`)
    );
    return `${h}.${p}.${bytesToBase64Url(new Uint8Array(sig))}`;
  }

  return { jwks: { keys: [publicJwk] }, signJwt };
}

const d1 = createSqliteD1();
const r2 = makeMemoryR2({
  "runtime/cleanroom.py": "# cleanroom",
  "runtime/daytona_train_job.py": "# train job",
});
const waitlistKv = makeMemoryKv();
const inferKv = makeMemoryKv();
const clerk = await createTestClerkSigner();

const CLERK_ISSUER = "https://clerk.prosode.dev";
const CLERK_JWKS_URL = `${CLERK_ISSUER}/.well-known/jwks.json`;

const uploadedJobManifests = [];
const inferPayloads = [];
const revisePayloads = [];
const origFetch = globalThis.fetch;

globalThis.fetch = async (url, init = {}) => {
  const u = String(url);
  if (u === CLERK_JWKS_URL) {
    return new Response(JSON.stringify(clerk.jwks), {
      status: 200,
      headers: { "Content-Type": "application/json" },
    });
  }
  if (u === `${DAYTONA_DEFAULT_API_URL}/sandbox/sbx_infer_e2e`) {
    return new Response(
      JSON.stringify({ id: "sbx_infer_e2e", state: "started", labels: { project: "prosode-prod", role: "infer" } }),
      { status: 200 }
    );
  }
  if (u === "https://8000-sbx-infer-e2e.proxy.daytona.works/health") {
    return new Response(JSON.stringify({ ok: true, ready: true }), { status: 200 });
  }
  if (u === "https://8000-sbx-infer-e2e.proxy.daytona.works/infer") {
    const body = JSON.parse(init.body);
    inferPayloads.push(body);
    return new Response(
      JSON.stringify({
        text: "Prosode ships on `v1/draft` at https://prosode.dev with zero drift.",
        candidates: [
          { text: "Prosode ships on `v1/draft` at https://prosode.dev with zero drift.", score: 0.98 },
          { text: "Use `v1/draft` on https://prosode.dev for zero-drift rendering.", score: 0.93 },
          { text: "Third ranked candidate.", score: 0.87 },
        ],
        warnings: ["Strict mode pruned 1 unsupported sentence."],
        inferred_format: "reference",
        faithfulness: {
          anchor_recall: 1.0,
          zero_hallucination: true,
          copy_4gram: 0.08,
          missing_anchors: [],
          hallucinated_tokens: [],
          len_ratio: 0.95,
          issues: [],
          unsupported_sentences: [{ index: 1, text: "Pruned example.", reason: "nli_unsupported" }],
          missing_protected_spans: [],
          strict_passed: true,
          invented_quotes: [],
          rate_unit_mismatches: [],
        },
        usage: { prompt_tokens: 45, completion_tokens: 18, total_tokens: 63 },
        sandbox_id: "sbx_infer_e2e",
      }),
      { status: 200 }
    );
  }
  if (u === "https://8000-sbx-infer-e2e.proxy.daytona.works/revise") {
    const body = JSON.parse(init.body);
    revisePayloads.push(body);
    return new Response(
      JSON.stringify({
        text: "Untouched paragraph.\n\nRevised clean paragraph on `v1/revise`.",
        revise_mode: "reroll_span",
        original_span: "Old bad paragraph.",
        revised_span: "Revised clean paragraph on `v1/revise`.",
        candidates: [
          { text: "Revised clean paragraph on `v1/revise`.", score: 0.97 },
          { text: "Alternate revised paragraph on `v1/revise`.", score: 0.91 },
        ],
        warnings: ["Engine strict check passed."],
        faithfulness: {
          anchor_recall: 1.0,
          zero_hallucination: true,
          copy_4gram: 0.05,
          missing_anchors: [],
          hallucinated_tokens: [],
          len_ratio: 1.0,
          issues: [],
          unsupported_sentences: [],
          missing_protected_spans: [],
          strict_passed: true,
          invented_quotes: [],
          rate_unit_mismatches: [],
        },
        usage: { prompt_tokens: 38, completion_tokens: 14, total_tokens: 52 },
        sandbox_id: "sbx_infer_e2e",
      }),
      { status: 200 }
    );
  }
  if (u === `${DAYTONA_DEFAULT_API_URL}/sandbox` && init.method === "POST") {
    const parsed = JSON.parse(init.body);
    return new Response(
      JSON.stringify({
        id: `sbx_train_${uploadedJobManifests.length + 1}`,
        state: "started",
        toolboxProxyUrl: "https://proxy.daytona.io/toolbox",
        labels: parsed.labels,
      }),
      { status: 200 }
    );
  }
  if (u.includes("/files/upload-v2?path=%2Fworkspace%2Fjob.json")) {
    // Capture uploaded job.json manifest from multipart form data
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
    return new Response(JSON.stringify({ cmdId: "cmd_1" }), { status: 200 });
  }
  if (u.startsWith(`${DAYTONA_DEFAULT_API_URL}/sandbox/`) && init.method === "DELETE") {
    return new Response(null, { status: 204 });
  }
  throw new Error(`Unexpected fetch in test: ${init.method || "GET"} ${u}`);
};

const env = {
  DB: d1,
  ADAPTERS: r2,
  WAITLIST: waitlistKv,
  INFER_SANDBOX: inferKv,
  ASSETS: {
    async fetch(req) {
      const p = new URL(req.url).pathname;
      if (p === "/oauth-authorize.html") {
        const html = fs.readFileSync(path.join(__dirname, "public", "oauth-authorize.html"), "utf8");
        return new Response(html, {
          status: 200,
          headers: { "Content-Type": "text/html; charset=utf-8" },
        });
      }
      return new Response("Not found", { status: 404 });
    },
  },
  PUBLIC_BASE_URL: "https://prosode.dev",
  CLERK_ISSUER,
  CLERK_JWKS_URL,
  CLERK_PUBLISHABLE_KEY: "pk_test_prosode",
  PROSODE_INTERNAL_SECRET: "internal_sec_test_123",
  DAYTONA_API_KEY: "dtn_test_key",
  EXTRA_VOICE_PRICE_CENTS: "1000",
  STARTER_CREDIT_MICROS: "0",
};

const clerkJwt = await clerk.signJwt({
  sub: "user_clerk_oauth_1",
  email: "founder@prosode.dev",
  iss: CLERK_ISSUER,
  exp: Math.floor(Date.now() / 1000) + 3600,
});

try {
  // =========================================================================
  // PART 1: FULL STANDARD MCP BROWSER OAUTH 2.1 + PKCE (S256) FLOW
  // =========================================================================

  // 1. Unauthenticated POST /v1/mcp and GET /v1/mcp return 401 with RFC 9728 WWW-Authenticate
  const unauthPost = await worker.fetch(
    new Request("https://prosode.dev/v1/mcp", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ jsonrpc: "2.0", id: 1, method: "initialize" }),
    }),
    env,
    {}
  );
  assert.equal(unauthPost.status, 401);
  const wwwAuth = unauthPost.headers.get("WWW-Authenticate") || "";
  assert.equal(
    wwwAuth,
    'Bearer realm="prosode", resource_metadata="https://prosode.dev/.well-known/oauth-protected-resource", scope="mcp:tools"'
  );
  assert.ok((unauthPost.headers.get("Access-Control-Expose-Headers") || "").includes("WWW-Authenticate"));

  const unauthGet = await worker.fetch(new Request("https://prosode.dev/v1/mcp", { method: "GET" }), env, {});
  assert.equal(unauthGet.status, 401);
  assert.equal(unauthGet.headers.get("WWW-Authenticate"), wwwAuth);

  // 2. RFC 9728 Protected Resource Metadata (both endpoints)
  for (const prmPath of [
    "/.well-known/oauth-protected-resource",
    "/.well-known/oauth-protected-resource/v1/mcp",
  ]) {
    const res = await worker.fetch(new Request(`https://prosode.dev${prmPath}`), env, {});
    assert.equal(res.status, 200);
    assert.equal(res.headers.get("Access-Control-Allow-Origin"), "*");
    const meta = await res.json();
    assert.equal(meta.resource, "https://prosode.dev/v1/mcp");
    assert.deepEqual(meta.authorization_servers, ["https://prosode.dev"]);
    assert.deepEqual(meta.bearer_methods_supported, ["header"]);
    assert.deepEqual(meta.scopes_supported, ["mcp:tools", "voices:read", "voices:write", "draft:write", "offline_access"]);
  }

  // 3. RFC 8414 Authorization Server Metadata (both endpoints)
  for (const asmPath of [
    "/.well-known/oauth-authorization-server",
    "/.well-known/openid-configuration",
  ]) {
    const res = await worker.fetch(new Request(`https://prosode.dev${asmPath}`), env, {});
    assert.equal(res.status, 200);
    assert.equal(res.headers.get("Access-Control-Allow-Origin"), "*");
    const meta = await res.json();
    assert.equal(meta.issuer, "https://prosode.dev");
    assert.equal(meta.authorization_endpoint, "https://prosode.dev/oauth/authorize");
    assert.equal(meta.client_id_metadata_document_supported, true);
    assert.equal(meta.token_endpoint, "https://prosode.dev/oauth/token");
    assert.equal(meta.registration_endpoint, "https://prosode.dev/oauth/register");
    assert.equal(meta.revocation_endpoint, "https://prosode.dev/oauth/revoke");
    assert.deepEqual(meta.response_types_supported, ["code"]);
    assert.deepEqual(meta.grant_types_supported, ["authorization_code", "refresh_token"]);
    assert.deepEqual(meta.code_challenge_methods_supported, ["S256"]);
    assert.deepEqual(meta.token_endpoint_auth_methods_supported, ["none", "client_secret_post"]);
  }

  // 4. RFC 7591 Dynamic Client Registration (reject bad URIs, accept localhost + cursor://)
  const badReg = await worker.fetch(
    new Request("https://prosode.dev/oauth/register", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        client_name: "Evil Client",
        redirect_uris: ["http://evil.example.com/steal"],
      }),
    }),
    env,
    {}
  );
  assert.equal(badReg.status, 400);

  const redirectUri = "http://127.0.0.1:43210/oauth/callback";
  const regRes = await worker.fetch(
    new Request("https://prosode.dev/oauth/register", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        client_name: "Claude Code CLI",
        redirect_uris: [redirectUri, "cursor://anysphere.cursor/oauth/callback"],
      }),
    }),
    env,
    {}
  );
  assert.equal(regRes.status, 201);
  const regData = await regRes.json();
  assert.ok(regData.client_id.startsWith("prs_cli_"));
  assert.equal(regData.client_name, "Claude Code CLI");
  assert.equal(regData.token_endpoint_auth_method, "none");
  assert.deepEqual(regData.redirect_uris, [redirectUri, "cursor://anysphere.cursor/oauth/callback"]);

  // Client metadata lookup for consent page
  const clientLookup = await worker.fetch(
    new Request(`https://prosode.dev/api/oauth/client?client_id=${encodeURIComponent(regData.client_id)}`),
    env,
    {}
  );
  assert.equal(clientLookup.status, 200);
  const clientMeta = await clientLookup.json();
  assert.equal(clientMeta.ok, true);
  assert.equal(clientMeta.client.client_name, "Claude Code CLI");

  // 5. GET /oauth/authorize validation & HTML rendering
  const codeVerifier = "dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk_prosode_pkce_verifier_2026";
  const codeChallenge = await computePkceS256(codeVerifier);
  const oauthState = "st_xyz_987654";

  // Reject plain PKCE
  const badAuthz = await worker.fetch(
    new Request(
      `https://prosode.dev/oauth/authorize?response_type=code&client_id=${encodeURIComponent(regData.client_id)}&redirect_uri=${encodeURIComponent(redirectUri)}&code_challenge=${encodeURIComponent(codeChallenge)}&code_challenge_method=plain`
    ),
    env,
    {}
  );
  assert.equal(badAuthz.status, 400);
  assert.ok((await badAuthz.text()).includes("S256"));

  // Valid GET /oauth/authorize serves oauth-authorize.html
  const okAuthz = await worker.fetch(
    new Request(
      `https://prosode.dev/oauth/authorize?response_type=code&client_id=${encodeURIComponent(regData.client_id)}&redirect_uri=${encodeURIComponent(redirectUri)}&code_challenge=${encodeURIComponent(codeChallenge)}&code_challenge_method=S256&state=${encodeURIComponent(oauthState)}`
    ),
    env,
    {}
  );
  assert.equal(okAuthz.status, 200);
  const consentHtml = await okAuthz.text();
  assert.ok(consentHtml.includes("Approve &amp; connect agent"));
  assert.ok(consentHtml.includes("clerk.prosode.dev/npm/@clerk/ui@1/dist/ui.browser.js"));
  assert.ok(consentHtml.includes("clerk.prosode.dev/npm/@clerk/clerk-js@6/dist/clerk.browser.js"));

  // 6. POST /api/oauth/approve with Clerk RS256 JWT
  const approveRes = await worker.fetch(
    new Request("https://prosode.dev/api/oauth/approve", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Authorization: `Bearer ${clerkJwt}`,
      },
      body: JSON.stringify({
        client_id: regData.client_id,
        redirect_uri: redirectUri,
        code_challenge: codeChallenge,
        code_challenge_method: "S256",
        state: oauthState,
        scope: "mcp:tools voices:read voices:write draft:write",
        resource: "https://prosode.dev/v1/mcp",
      }),
    }),
    env,
    {}
  );
  assert.equal(approveRes.status, 200);
  const approveData = await approveRes.json();
  assert.equal(approveData.ok, true);
  const cbUrl = new URL(approveData.redirect_url);
  assert.equal(cbUrl.origin + cbUrl.pathname, redirectUri);
  assert.equal(cbUrl.searchParams.get("state"), oauthState);
  const authCode = cbUrl.searchParams.get("code");
  assert.ok(authCode && authCode.startsWith("prs_code_"));

  // 7. Wrong PKCE code_verifier MUST be rejected
  const wrongVerifierRes = await worker.fetch(
    new Request("https://prosode.dev/oauth/token", {
      method: "POST",
      headers: { "Content-Type": "application/x-www-form-urlencoded" },
      body: new URLSearchParams({
        grant_type: "authorization_code",
        code: authCode,
        client_id: regData.client_id,
        redirect_uri: redirectUri,
        code_verifier: "wrong_verifier_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
      }).toString(),
    }),
    env,
    {}
  );
  assert.equal(wrongVerifierRes.status, 400);
  const wrongVerifierBody = await wrongVerifierRes.json();
  assert.equal(wrongVerifierBody.error, "invalid_grant");

  // 8. Correct PKCE code_verifier exchanges code -> prs_oauth_ + prs_ref_
  const tokenRes = await worker.fetch(
    new Request("https://prosode.dev/oauth/token", {
      method: "POST",
      headers: { "Content-Type": "application/x-www-form-urlencoded" },
      body: new URLSearchParams({
        grant_type: "authorization_code",
        code: authCode,
        client_id: regData.client_id,
        redirect_uri: redirectUri,
        code_verifier: codeVerifier,
      }).toString(),
    }),
    env,
    {}
  );
  assert.equal(tokenRes.status, 200);
  const tokenData = await tokenRes.json();
  assert.ok(tokenData.access_token.startsWith("prs_oauth_"));
  assert.ok(tokenData.refresh_token.startsWith("prs_ref_"));
  assert.equal(tokenData.token_type, "Bearer");
  assert.equal(tokenData.expires_in, 2592000);

  // Replaying same code MUST fail
  const replayRes = await worker.fetch(
    new Request("https://prosode.dev/oauth/token", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        grant_type: "authorization_code",
        code: authCode,
        client_id: regData.client_id,
        redirect_uri: redirectUri,
        code_verifier: codeVerifier,
      }),
    }),
    env,
    {}
  );
  assert.equal(replayRes.status, 400);

  // 9. Authenticated POST /v1/mcp call using prs_oauth_ token
  const mcpStatusRes = await worker.fetch(
    new Request("https://prosode.dev/v1/mcp", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Authorization: `Bearer ${tokenData.access_token}`,
      },
      body: JSON.stringify({
        jsonrpc: "2.0",
        id: 1,
        method: "tools/call",
        params: { name: "get_account_status", arguments: {} },
      }),
    }),
    env,
    {}
  );
  assert.equal(mcpStatusRes.status, 200);
  const mcpStatusBody = await mcpStatusRes.json();
  assert.equal(mcpStatusBody.result.structuredContent.ok, true);
  assert.equal(mcpStatusBody.result.structuredContent.email, "founder@prosode.dev");
  assert.equal(mcpStatusBody.result.structuredContent.pricing.first_retrain_per_voice_usd, 0);

  // GET /api/me reports auth_type: "oauth"
  const meOAuthRes = await worker.fetch(
    new Request("https://prosode.dev/api/me", {
      headers: { Authorization: `Bearer ${tokenData.access_token}` },
    }),
    env,
    {}
  );
  assert.equal(meOAuthRes.status, 200);
  assert.equal((await meOAuthRes.json()).auth_type, "oauth");

  // GET /api/oauth/connections lists the active connection
  const connsRes = await worker.fetch(
    new Request("https://prosode.dev/api/oauth/connections", {
      headers: { Authorization: `Bearer ${clerkJwt}` },
    }),
    env,
    {}
  );
  assert.equal(connsRes.status, 200);
  const connsData = await connsRes.json();
  assert.equal(connsData.connections.length, 1);
  assert.equal(connsData.connections[0].client_name, "Claude Code CLI");

  // 10. Refresh token rotation (JSON body)
  const refreshRes = await worker.fetch(
    new Request("https://prosode.dev/oauth/token", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        grant_type: "refresh_token",
        refresh_token: tokenData.refresh_token,
        client_id: regData.client_id,
      }),
    }),
    env,
    {}
  );
  assert.equal(refreshRes.status, 200);
  const refreshed = await refreshRes.json();
  assert.ok(refreshed.access_token.startsWith("prs_oauth_"));
  assert.notEqual(refreshed.access_token, tokenData.access_token);
  assert.ok(refreshed.refresh_token.startsWith("prs_ref_"));

  // Old access token is now revoked
  const oldTokAttempt = await worker.fetch(
    new Request("https://prosode.dev/v1/mcp", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Authorization: `Bearer ${tokenData.access_token}`,
      },
      body: JSON.stringify({ jsonrpc: "2.0", id: 2, method: "ping" }),
    }),
    env,
    {}
  );
  assert.equal(oldTokAttempt.status, 401);

  // Refreshed access token works
  const newTokAttempt = await worker.fetch(
    new Request("https://prosode.dev/v1/mcp", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Authorization: `Bearer ${refreshed.access_token}`,
      },
      body: JSON.stringify({ jsonrpc: "2.0", id: 3, method: "ping" }),
    }),
    env,
    {}
  );
  assert.equal(newTokAttempt.status, 200);

  // Verify RFC 8252 Section 7.3 loopback port matching (unblocks Codex CLI & Claude Code CIMD)
  const codexClientId = "prs_cli_codex_loopback_test";
  await env.DB.prepare(
    `INSERT INTO oauth_clients (client_id, client_name, redirect_uris_json)
     VALUES (?, ?, ?)`
  )
    .bind(
      codexClientId,
      "Codex",
      JSON.stringify(["http://127.0.0.1/callback/EHYhefeq6TBn", "http://localhost/callback/EHYhefeq6TBn"])
    )
    .run();
  const codexAuthPage = await worker.fetch(
    new Request(
      `https://prosode.dev/oauth/authorize?response_type=code&client_id=${encodeURIComponent(
        codexClientId
      )}&redirect_uri=${encodeURIComponent(
        "http://127.0.0.1:49152/callback/EHYhefeq6TBn"
      )}&code_challenge=${encodeURIComponent(codeChallenge)}&code_challenge_method=S256&state=codex_ok`
    ),
    env,
    {}
  );
  assert.equal(codexAuthPage.status, 200);
  const codexWrongPath = await worker.fetch(
    new Request(
      `https://prosode.dev/oauth/authorize?response_type=code&client_id=${encodeURIComponent(
        codexClientId
      )}&redirect_uri=${encodeURIComponent(
        "http://127.0.0.1:49152/wrongpath"
      )}&code_challenge=${encodeURIComponent(codeChallenge)}&code_challenge_method=S256&state=codex_bad`
    ),
    env,
    {}
  );
  assert.equal(codexWrongPath.status, 400);

  // =========================================================================
  // PART 2: 20-SAMPLE FLOOR + 1 FREE GEN-2 POLISH RETRAIN PER VOICE + VOICE EDITING
  // =========================================================================

  const seedSentences = [
    "We built a small LoRA adapter per channel so cold email replies never bleed into long blog prose.",
    "Short replies win more meetings than five-paragraph pitches filled with filler adjectives.",
    "Ship the benchmark numbers in the first sentence and let readers verify the latency chart themselves.",
    "Every client gets isolated weights trained on real messages they actually wrote and sent.",
    "If a sentence sounds like a press release, cut half the words and state the concrete metric instead.",
  ];

  // Fewer than 20 clean samples must be rejected with 400
  const tooFewRes = await worker.fetch(
    new Request("https://prosode.dev/v1/voices", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Authorization: `Bearer ${refreshed.access_token}`,
      },
      body: JSON.stringify({
        slug: "too_few_samples_voice",
        display_name: "Too Few",
        context_type: "cold_email",
        samples: seedSentences,
      }),
    }),
    env,
    {}
  );
  assert.equal(tooFewRes.status, 400);
  const tooFewBody = await tooFewRes.json();
  assert.match(tooFewBody.error, /minimum 20/i);
  assert.equal(tooFewBody.cleanroom.minimum_required, 20);

  // Generate 22 unique clean samples (exceeding the 20-sample minimum floor)
  const cleanSamples = Array.from({ length: 22 }, (_, i) => {
    const topicNum = i + 1;
    const base = seedSentences[i % seedSentences.length];
    return `Note ${topicNum} from our engineering dispatch for team batch ${topicNum}: ${base}`;
  });

  // Create initial voice (uses the user's 1 free voice; user has $0 credits!)
  const createVoiceRes = await worker.fetch(
    new Request("https://prosode.dev/v1/voices", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Authorization: `Bearer ${refreshed.access_token}`,
      },
      body: JSON.stringify({
        slug: "founder_cold_email",
        display_name: "Founder Cold Email",
        context_type: "cold_email",
        samples: cleanSamples,
      }),
    }),
    env,
    {}
  );
  assert.equal(createVoiceRes.status, 202);
  const created = await createVoiceRes.json();
  assert.equal(created.ok, true);
  assert.equal(created.cost_cents, 0);
  assert.equal(created.voice.free_retrains_used, 0);
  assert.equal(created.voice.free_retrain_available, true);

  // Finish Gen-1 training via internal webhook so voice becomes ready
  const gen1Webhook = await worker.fetch(
    new Request(`https://prosode.dev/internal/jobs/${created.job_id}/webhook`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Authorization: `Bearer ${env.PROSODE_INTERNAL_SECRET}`,
      },
      body: JSON.stringify({
        status: "ready",
        progress_pct: 100,
        adapter_key: `adapters/${created.voice.id}/adapter.tar.gz`,
        final_loss: 0.91,
        train_seconds: 165,
      }),
    }),
    env,
    {}
  );
  assert.equal(gen1Webhook.status, 200);

  // Verify GET /v1/voices and GET /v1/voices/:id expose free_retrains_used & free_retrain_available
  const listRes = await worker.fetch(
    new Request("https://prosode.dev/v1/voices", {
      headers: { Authorization: `Bearer ${refreshed.access_token}` },
    }),
    env,
    {}
  );
  assert.equal(listRes.status, 200);
  const listBody = await listRes.json();
  assert.equal(listBody.voices.length, 1);
  assert.equal(listBody.voices[0].free_retrains_used, 0);
  assert.equal(listBody.voices[0].free_retrain_available, true);
  // Public voice listings must strip internal R2 keys & user_id
  assert.equal("r2_samples_key" in listBody.voices[0], false);
  assert.equal("r2_adapter_key" in listBody.voices[0], false);
  assert.equal("user_id" in listBody.voices[0], false);

  // Verify PATCH /v1/voices/:id updates display_name & voice_description
  const patchRes = await worker.fetch(
    new Request(`https://prosode.dev/v1/voices/${created.voice.id}`, {
      method: "PATCH",
      headers: {
        "Content-Type": "application/json",
        Authorization: `Bearer ${refreshed.access_token}`,
      },
      body: JSON.stringify({
        name: "Founder Outbound v1",
        voice_description: "Crisp founder cold email cadence with zero fluff.",
      }),
    }),
    env,
    {}
  );
  assert.equal(patchRes.status, 200);
  const patched = await patchRes.json();
  assert.equal(patched.voice.display_name, "Founder Outbound v1");
  assert.equal(patched.voice.voice_description, "Crisp founder cold email cadence with zero fluff.");

  // Retrain without edits, additional_samples, or voice_description MUST fail 400
  const emptyRetrain = await worker.fetch(
    new Request(`https://prosode.dev/v1/voices/${created.voice.id}/retrain`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Authorization: `Bearer ${refreshed.access_token}`,
      },
      body: JSON.stringify({}),
    }),
    env,
    {}
  );
  assert.equal(emptyRetrain.status, 400);

  // Gen-2 Free Polish Retrain ($0!) with additional_samples + updated voice_description (zero credits!)
  const gen2Desc = "Ultra-concise founder outreach that leads with metrics and skips pleasantries.";
  const gen2Retrain = await worker.fetch(
    new Request(`https://prosode.dev/v1/voices/${created.voice.id}/retrain`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Authorization: `Bearer ${refreshed.access_token}`,
      },
      body: JSON.stringify({
        voice_description: gen2Desc,
        additional_samples: [
          "Skip the intro paragraph and put the customer impact number right in line one.",
          { text: "Send two concrete slots for Thursday afternoon instead of pasting a generic calendar link." },
        ],
      }),
    }),
    env,
    {}
  );
  assert.equal(gen2Retrain.status, 202);
  const gen2Data = await gen2Retrain.json();
  assert.equal(gen2Data.ok, true);
  assert.equal(gen2Data.cost_cents, 0);
  assert.equal(gen2Data.paid_via, "free_retrain");
  assert.equal(gen2Data.is_free_retrain, true);
  assert.equal(gen2Data.target_generation, 2);
  assert.equal(gen2Data.zero_downtime, true);
  assert.equal(gen2Data.dataset_summary.extra_samples_kept, 2);
  assert.equal(gen2Data.voice.free_retrains_used, 1);
  assert.equal(gen2Data.voice.free_retrain_available, false);
  assert.equal(gen2Data.voice.voice_description, gen2Desc);

  // Confirm Daytona received the updated voice_description
  const latestManifest = uploadedJobManifests[uploadedJobManifests.length - 1];
  assert.equal(latestManifest.voice_description, gen2Desc);

  // Finish Gen-2 training via webhook -> generation becomes 2
  const gen2Webhook = await worker.fetch(
    new Request(`https://prosode.dev/internal/jobs/${gen2Data.job_id}/webhook`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Authorization: `Bearer ${env.PROSODE_INTERNAL_SECRET}`,
      },
      body: JSON.stringify({
        status: "ready",
        progress_pct: 100,
        adapter_key: `adapters/${created.voice.id}/adapter_gen2.tar.gz`,
        final_loss: 0.78,
        train_seconds: 158,
      }),
    }),
    env,
    {}
  );
  assert.equal(gen2Webhook.status, 200);
  assert.equal((await gen2Webhook.json()).generation, 2);

  // Gen-3 Retrain MUST require $10 (402 because user has $0 credits and free_retrains_used === 1)
  const gen3Retrain = await worker.fetch(
    new Request(`https://prosode.dev/v1/voices/${created.voice.id}/retrain`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Authorization: `Bearer ${refreshed.access_token}`,
      },
      body: JSON.stringify({
        voice_description: "Third iteration voice tuning.",
      }),
    }),
    env,
    {}
  );
  assert.equal(gen3Retrain.status, 402);
  const gen3Data = await gen3Retrain.json();
  assert.equal(gen3Data.required_cents, 1000);
  assert.equal(gen3Data.target_generation, 3);

  // Verify Gen-2 completion advanced r2_samples_key to train_gen2.jsonl AND Gen-3 carries forward
  // ALL Gen-1 (22) + Gen-2 extra_samples (2) = 24 original_samples without double-counting Gen-2 edits!
  const vAfterGen2 = await env.DB.prepare(`SELECT r2_samples_key FROM voices WHERE id = ?`).bind(created.voice.id).first();
  assert.match(vAfterGen2.r2_samples_key, /train_gen2\.jsonl$/);
  const uForGen3 = await env.DB.prepare(`SELECT id FROM users LIMIT 1`).first();
  await env.DB.prepare(`UPDATE users SET credit_balance_micros = 15000000 WHERE id = ?`).bind(uForGen3.id).run();
  const gen3EditRes = await worker.fetch(
    new Request(`https://prosode.dev/v1/voices/${created.voice.id}/edits`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Authorization: `Bearer ${refreshed.access_token}`,
      },
      body: JSON.stringify({
        draft_text: "Generic placeholder sentence about reliability.",
        edited_text: "Measure real p95 latency on live payloads before tuning anything else.",
        verdict: "edited",
      }),
    }),
    env,
    {}
  );
  assert.equal(gen3EditRes.status, 201);
  const gen3PaidRes = await worker.fetch(
    new Request(`https://prosode.dev/v1/voices/${created.voice.id}/retrain`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Authorization: `Bearer ${refreshed.access_token}`,
      },
      body: JSON.stringify({}),
    }),
    env,
    {}
  );
  assert.equal(gen3PaidRes.status, 202);
  const gen3PaidData = await gen3PaidRes.json();
  assert.equal(gen3PaidData.target_generation, 3);
  assert.equal(gen3PaidData.dataset_summary.original_samples, 24);
  assert.equal(gen3PaidData.dataset_summary.pending_edits_used, 1);
  assert.equal(gen3PaidData.dataset_summary.historical_edits_used, 0);
  // 24 cumulative base+Gen2 extra + 1 pending edit (2x) = 26 total
  assert.equal(gen3PaidData.dataset_summary.total_training_records, 26);
  // Finish Gen-3 job so concurrency guard doesn't interfere with Part 3
  const gen3Webhook = await worker.fetch(
    new Request(`https://prosode.dev/internal/jobs/${gen3PaidData.job_id}/webhook`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Authorization: `Bearer ${env.PROSODE_INTERNAL_SECRET}`,
      },
      body: JSON.stringify({
        status: "ready",
        progress_pct: 100,
        adapter_key: `adapters/${created.voice.id}/adapter_gen3.tar.gz`,
        final_loss: 0.72,
        train_seconds: 140,
      }),
    }),
    env,
    {}
  );
  assert.equal(gen3Webhook.status, 200);
  const vAfterGen3 = await env.DB.prepare(`SELECT r2_samples_key FROM voices WHERE id = ?`).bind(created.voice.id).first();
  assert.match(vAfterGen3.r2_samples_key, /train_gen3\.jsonl$/);

  // =========================================================================
  // PART 3: VOICE FIT METADATA, PHASE 1/2 CONTROLS, LOUD FEEDBACK & EDGE ATOMIC OPS
  // =========================================================================

  // Verify fit metadata on GET /v1/voices and GET /v1/voices/:id for cold_email + seeded essay, x_post, and docs voices
  const userRow = await env.DB.prepare(`SELECT id FROM users LIMIT 1`).first();
  await env.DB.prepare(`UPDATE users SET credit_balance_micros = 5000000 WHERE id = ?`).bind(userRow.id).run();
  await env.DB.batch([
    env.DB.prepare(
      `INSERT INTO voices (id, user_id, slug, display_name, voice_description, context_type, base_model, status, sample_count, r2_adapter_key)
       VALUES (?, ?, ?, ?, ?, ?, ?, 'ready', 45, ?)`
    ).bind(
      "voc_jordan_essays",
      userRow.id,
      "jordan_essays",
      "Jordan Personal Essays",
      "Personal founder essays with bio anecdotes and strong first-person takes.",
      "article",
      "Qwen/Qwen3.5-9B-Base",
      "adapters/u/voc_jordan_essays/adapter.tar.gz"
    ),
    env.DB.prepare(
      `INSERT INTO voices (id, user_id, slug, display_name, voice_description, context_type, base_model, status, sample_count, r2_adapter_key)
       VALUES (?, ?, ?, ?, ?, ?, ?, 'ready', 40, ?)`
    ).bind(
      "voc_indie_x",
      userRow.id,
      "prosode_indie_x",
      "Indie X Voice",
      "Short punchy X posts and replies.",
      "x_post",
      "Qwen/Qwen3.5-9B-Base",
      "adapters/u/voc_indie_x/adapter.tar.gz"
    ),
    env.DB.prepare(
      `INSERT INTO voices (id, user_id, slug, display_name, voice_description, context_type, base_model, status, sample_count, r2_adapter_key)
       VALUES (?, ?, ?, ?, ?, ?, ?, 'ready', 50, ?)`
    ).bind(
      "voc_api_docs",
      userRow.id,
      "acme_api_docs",
      "Acme Reference Docs",
      "Concise impersonal API reference documentation.",
      "article",
      "Qwen/Qwen3.5-9B-Base",
      "adapters/u/voc_api_docs/adapter.tar.gz"
    ),
  ]);

  const voicesFitRes = await worker.fetch(
    new Request("https://prosode.dev/v1/voices", {
      headers: { Authorization: `Bearer ${refreshed.access_token}` },
    }),
    env,
    {}
  );
  assert.equal(voicesFitRes.status, 200);
  const voicesFitBody = await voicesFitRes.json();
  const bySlug = Object.fromEntries(voicesFitBody.voices.map((v) => [v.slug, v]));

  assert.equal(bySlug.founder_cold_email.fit.register, "direct_email");
  assert.ok(bySlug.founder_cold_email.fit.good_for.includes("outbound emails"));
  assert.ok(bySlug.founder_cold_email.fit.good_for.includes("direct replies"));

  assert.equal(bySlug.jordan_essays.fit.register, "personal_essay");
  assert.equal(bySlug.jordan_essays.fit.default_person, "I");
  assert.ok(
    bySlug.jordan_essays.fit.not_for.some((s) => s.includes("impersonal third-person reference docs") && s.includes("no_anecdotes=true"))
  );

  assert.equal(bySlug.prosode_indie_x.fit.register, "short_social");
  assert.ok(bySlug.prosode_indie_x.fit.good_for.includes("short social posts"));
  assert.ok(bySlug.prosode_indie_x.fit.good_for.includes("threads"));

  assert.equal(bySlug.acme_api_docs.fit.register, "technical_reference");
  assert.equal(bySlug.acme_api_docs.fit.default_person, "none");

  // Verify MCP list_voices and get_voice_status expose fit metadata too
  const mcpListVoices = await worker.fetch(
    new Request("https://prosode.dev/v1/mcp", {
      method: "POST",
      headers: { "Content-Type": "application/json", Authorization: `Bearer ${refreshed.access_token}` },
      body: JSON.stringify({ jsonrpc: "2.0", id: 30, method: "tools/call", params: { name: "list_voices", arguments: {} } }),
    }),
    env,
    {}
  );
  const mcpListBody = await mcpListVoices.json();
  const mcpEssayVoice = mcpListBody.result.structuredContent.voices.find((v) => v.slug === "jordan_essays");
  assert.equal(mcpEssayVoice.fit.register, "personal_essay");

  const mcpVoiceStatus = await worker.fetch(
    new Request("https://prosode.dev/v1/mcp", {
      method: "POST",
      headers: { "Content-Type": "application/json", Authorization: `Bearer ${refreshed.access_token}` },
      body: JSON.stringify({
        jsonrpc: "2.0",
        id: 31,
        method: "tools/call",
        params: { name: "get_voice_status", arguments: { slug: "jordan_essays" } },
      }),
    }),
    env,
    {}
  );
  const mcpStatusVoice = (await mcpVoiceStatus.json()).result.structuredContent.voice;
  assert.equal(mcpStatusVoice.fit.register, "personal_essay");

  // Seed active inference sandbox in KV for E2E /v1/draft and /v1/revise tests
  await inferKv.put(
    INFER_KV_KEY,
    JSON.stringify({
      sandbox_id: "sbx_infer_e2e",
      preview_url: "https://8000-sbx-infer-e2e.proxy.daytona.works",
      preview_token: "tok_e2e",
      warm_inference: false,
    })
  );

  // Validation checks on POST /v1/draft for Phase 1/2 params
  const badPersonRes = await worker.fetch(
    new Request("https://prosode.dev/v1/draft", {
      method: "POST",
      headers: { "Content-Type": "application/json", Authorization: `Bearer ${refreshed.access_token}` },
      body: JSON.stringify({ model: "jordan_essays", notes: ["test"], person: "third" }),
    }),
    env,
    {}
  );
  assert.equal(badPersonRes.status, 400);

  const badCandCountRes = await worker.fetch(
    new Request("https://prosode.dev/v1/draft", {
      method: "POST",
      headers: { "Content-Type": "application/json", Authorization: `Bearer ${refreshed.access_token}` },
      body: JSON.stringify({ model: "jordan_essays", notes: ["test"], return_candidates: 9 }),
    }),
    env,
    {}
  );
  assert.equal(badCandCountRes.status, 400);

  const badMaxWordsRes = await worker.fetch(
    new Request("https://prosode.dev/v1/draft", {
      method: "POST",
      headers: { "Content-Type": "application/json", Authorization: `Bearer ${refreshed.access_token}` },
      body: JSON.stringify({ model: "jordan_essays", notes: ["test"], max_words: 2 }),
    }),
    env,
    {}
  );
  assert.equal(badMaxWordsRes.status, 400);

  // Full POST /v1/draft with all 8 Phase 1/2 params -> forwarded cleanly & surfaces candidates, warnings, full faithfulness
  const draftP2Res = await worker.fetch(
    new Request("https://prosode.dev/v1/draft", {
      method: "POST",
      headers: { "Content-Type": "application/json", Authorization: `Bearer ${refreshed.access_token}` },
      body: JSON.stringify({
        model: "jordan_essays",
        notes: ["Prosode runs v1/draft at https://prosode.dev"],
        protected_spans: ["`v1/draft`", "https://prosode.dev"],
        avoid: ["old stale phrase"],
        banned_strings: ["delve", "tapestry"],
        max_words: 60,
        person: "none",
        no_anecdotes: true,
        strict: true,
        return_candidates: 2,
      }),
    }),
    env,
    {}
  );
  assert.equal(draftP2Res.status, 200);
  const draftP2 = await draftP2Res.json();
  assert.equal(draftP2.ok, true);
  assert.equal(draftP2.candidates.length, 2);
  assert.deepEqual(draftP2.warnings, ["Strict mode pruned 1 unsupported sentence."]);
  assert.equal(draftP2.faithfulness.strict_passed, true);
  assert.deepEqual(draftP2.faithfulness.missing_protected_spans, []);
  assert.deepEqual(draftP2.faithfulness.invented_quotes, []);
  assert.deepEqual(draftP2.faithfulness.rate_unit_mismatches, []);
  assert.equal(draftP2.faithfulness.unsupported_sentences[0].index, 1);

  const lastInferPayload = inferPayloads[inferPayloads.length - 1];
  assert.deepEqual(lastInferPayload.protected_spans, ["`v1/draft`", "https://prosode.dev"]);
  assert.deepEqual(lastInferPayload.avoid, ["old stale phrase"]);
  assert.deepEqual(lastInferPayload.banned_strings, ["delve", "tapestry"]);
  assert.equal(lastInferPayload.max_words, 60);
  assert.equal(lastInferPayload.person, "none");
  assert.equal(lastInferPayload.no_anecdotes, true);
  assert.equal(lastInferPayload.strict, true);
  assert.equal(lastInferPayload.return_candidates, 2);

  // Loud 400 on deprecated feedback-only POST /v1/revise
  const feedbackOnlyRes = await worker.fetch(
    new Request("https://prosode.dev/v1/revise", {
      method: "POST",
      headers: { "Content-Type": "application/json", Authorization: `Bearer ${refreshed.access_token}` },
      body: JSON.stringify({
        model: "jordan_essays",
        draft: "Some draft paragraph.",
        feedback: "Make this punchier and remove the second claim.",
      }),
    }),
    env,
    {}
  );
  assert.equal(feedbackOnlyRes.status, 400);
  const feedbackOnlyBody = await feedbackOnlyRes.json();
  assert.ok(feedbackOnlyBody.error.includes("'feedback' is ignored by pre-RLHF voice models"));
  assert.ok(feedbackOnlyBody.error.includes("replacement_facts"));

  // Edge atomic deletions + delete_sentence_indices ($0, zero GPU calls!)
  const revCountBeforeEdge = revisePayloads.length;
  const edgeDelRes = await worker.fetch(
    new Request("https://prosode.dev/v1/revise", {
      method: "POST",
      headers: { "Content-Type": "application/json", Authorization: `Bearer ${refreshed.access_token}` },
      body: JSON.stringify({
        model: "jordan_essays",
        draft: "First good sentence. Second invented sentence.\n\nThird sentence with totally free filler. Fourth good sentence.",
        delete_sentence_indices: [1, 99],
        deletions: ["totally free "],
        feedback: "deprecated note alongside valid atomic ops",
      }),
    }),
    env,
    {}
  );
  assert.equal(edgeDelRes.status, 200);
  const edgeDelBody = await edgeDelRes.json();
  assert.equal(revisePayloads.length, revCountBeforeEdge, "Edge atomic deletions must not call GPU");
  assert.equal(edgeDelBody.revise_mode, "atomic");
  assert.equal(
    edgeDelBody.draft,
    "First good sentence.\n\nThird sentence with filler. Fourth good sentence."
  );
  assert.deepEqual(edgeDelBody.deleted_sentence_indices, [1]);
  assert.deepEqual(edgeDelBody.out_of_range_sentence_indices, [99]);
  assert.equal(edgeDelBody.applied_deletions.length, 1);
  assert.equal(edgeDelBody.usage.cost_micros, 0);
  assert.equal(edgeDelBody.warnings.length, 1);
  assert.ok(edgeDelBody.warnings[0].includes("'feedback' is deprecated and ignored by pre-RLHF voice models"));

  // Edge batch atomic mode (drafts[] with replacements + deletions + delete_sentence_indices, $0, zero GPU calls!)
  const batchRes = await worker.fetch(
    new Request("https://prosode.dev/v1/revise", {
      method: "POST",
      headers: { "Content-Type": "application/json", Authorization: `Bearer ${refreshed.access_token}` },
      body: JSON.stringify({
        model: "jordan_essays",
        drafts: [
          "Section 1 is almost ready. Bad invented claim.\n\nShip today.",
          "Section 2 is almost ready. Keep this line.",
        ],
        replacements: [{ find: "almost ready", replace: "ready" }],
        deletions: ["Bad invented claim."],
      }),
    }),
    env,
    {}
  );
  assert.equal(batchRes.status, 200);
  const batchBody = await batchRes.json();
  assert.equal(revisePayloads.length, revCountBeforeEdge, "Batch atomic mode must not call GPU");
  assert.equal(batchBody.revise_mode, "atomic_batch");
  assert.equal(batchBody.drafts.length, 2);
  assert.equal(batchBody.drafts[0], "Section 1 is ready.\n\nShip today.");
  assert.equal(batchBody.drafts[1], "Section 2 is ready. Keep this line.");
  assert.equal(batchBody.applied_count, 3);
  assert.equal(batchBody.results.length, 2);
  assert.equal(batchBody.usage.cost_micros, 0);

  // Batch atomic rejects GPU reroll fields
  const badBatchGpu = await worker.fetch(
    new Request("https://prosode.dev/v1/revise", {
      method: "POST",
      headers: { "Content-Type": "application/json", Authorization: `Bearer ${refreshed.access_token}` },
      body: JSON.stringify({
        model: "jordan_essays",
        drafts: ["One.", "Two."],
        replacement_facts: "New facts",
        paragraph_index: 0,
      }),
    }),
    env,
    {}
  );
  assert.equal(badBatchGpu.status, 400);

  // GPU reroll_span via MCP revise_in_voice with Phase 1/2 params + deprecated feedback warning
  const mcpReviseRes = await worker.fetch(
    new Request("https://prosode.dev/v1/mcp", {
      method: "POST",
      headers: { "Content-Type": "application/json", Authorization: `Bearer ${refreshed.access_token}` },
      body: JSON.stringify({
        jsonrpc: "2.0",
        id: 32,
        method: "tools/call",
        params: {
          name: "revise_in_voice",
          arguments: {
            model: "jordan_essays",
            draft: "Untouched paragraph.\n\nOld bad paragraph.",
            paragraph_index: 1,
            replacement_facts: "Updated paragraph covers `v1/revise`.",
            feedback: "also ignored",
            protected_spans: ["`v1/revise`"],
            avoid: ["Old bad paragraph"],
            banned_strings: ["leverage"],
            max_words: 40,
            person: "none",
            no_anecdotes: true,
            strict: true,
            return_candidates: 2,
          },
        },
      }),
    }),
    env,
    {}
  );
  assert.equal(mcpReviseRes.status, 200);
  const mcpReviseBody = await mcpReviseRes.json();
  const mcpRevSc = mcpReviseBody.result.structuredContent;
  assert.equal(mcpRevSc.revise_mode, "reroll_span");
  assert.equal(mcpRevSc.candidates.length, 2);
  assert.ok(mcpRevSc.warnings.some((w) => w.includes("'feedback' is deprecated")));
  assert.ok(mcpRevSc.warnings.includes("Engine strict check passed."));
  assert.equal(mcpRevSc.faithfulness.strict_passed, true);

  const lastRevPayload = revisePayloads[revisePayloads.length - 1];
  assert.deepEqual(lastRevPayload.protected_spans, ["`v1/revise`"]);
  assert.deepEqual(lastRevPayload.avoid, ["Old bad paragraph"]);
  assert.deepEqual(lastRevPayload.banned_strings, ["leverage"]);
  assert.equal(lastRevPayload.max_words, 40);
  assert.equal(lastRevPayload.person, "none");
  assert.equal(lastRevPayload.no_anecdotes, true);
  assert.equal(lastRevPayload.strict, true);
  assert.equal(lastRevPayload.return_candidates, 2);

  // Verify MCP tools/list exposes updated retrain_voice schema (additional_samples + voice_description + 1 free Gen-2 copy)
  const mcpToolsRes = await worker.fetch(
    new Request("https://prosode.dev/v1/mcp", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Authorization: `Bearer ${refreshed.access_token}`,
      },
      body: JSON.stringify({ jsonrpc: "2.0", id: 4, method: "tools/list" }),
    }),
    env,
    {}
  );
  const mcpToolsBody = await mcpToolsRes.json();
  const retrainTool = mcpToolsBody.result.tools.find((t) => t.name === "retrain_voice");
  assert.ok(retrainTool.inputSchema.properties.additional_samples);
  assert.ok(retrainTool.inputSchema.properties.voice_description);
  assert.ok(retrainTool.description.includes("Generation 2+ retrain"));
  assert.ok(!retrainTool.description.includes("checkout_url"));

  // Verify Revocation (POST /oauth/revoke) invalidates active access token
  const revokeRes = await worker.fetch(
    new Request("https://prosode.dev/oauth/revoke", {
      method: "POST",
      headers: { "Content-Type": "application/x-www-form-urlencoded" },
      body: new URLSearchParams({ token: refreshed.access_token }).toString(),
    }),
    env,
    {}
  );
  assert.equal(revokeRes.status, 200);

  const afterRevoke = await worker.fetch(
    new Request("https://prosode.dev/v1/mcp", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Authorization: `Bearer ${refreshed.access_token}`,
      },
      body: JSON.stringify({ jsonrpc: "2.0", id: 5, method: "ping" }),
    }),
    env,
    {}
  );
  assert.equal(afterRevoke.status, 401);
  assert.ok((afterRevoke.headers.get("WWW-Authenticate") || "").includes("oauth-protected-resource"));

  // Verify /llms.txt, /SKILL.md, and /.well-known/mcp/server-card.json advertise OAuth 2.1 + 1 free Gen-2 retrain
  const llmsTxt = await (await worker.fetch(new Request("https://prosode.dev/llms.txt"), env, {})).text();
  assert.ok(llmsTxt.includes("claude mcp add --transport http prosode https://prosode.dev/v1/mcp"));
  assert.ok(llmsTxt.includes("codex mcp add prosode --url https://prosode.dev/v1/mcp"));
  assert.ok(llmsTxt.includes("1 free per writing style") || llmsTxt.includes("1 free per voice"));

  const skillMd = await (await worker.fetch(new Request("https://prosode.dev/SKILL.md"), env, {})).text();
  assert.ok(skillMd.includes("Zero-Key Browser OAuth 2.1"));
  assert.ok(skillMd.includes("1 free Generation-2 polish retrain"));

  const serverCard = await (
    await worker.fetch(new Request("https://prosode.dev/.well-known/mcp/server-card.json"), env, {})
  ).json();
  assert.equal(serverCard.authentication.type, "oauth2");
  assert.equal(serverCard.authentication.pkce, "S256");

  // ---------------------------------------------------------------------------
  // 8. FIRST-TOUCH UTM & REFERER ATTRIBUTION (Web Clerk + OAuth 2.1 MCP)
  // ---------------------------------------------------------------------------
  const attrLandRes = await worker.fetch(
    new Request(
      "https://prosode.dev/?utm_source=reddit&utm_medium=paid_social&utm_campaign=reddit_100_test&utm_content=hook_a&rdt_cid=rc_999",
      {
        method: "GET",
        headers: { Referer: "https://www.reddit.com/r/LocalLLaMA/comments/xyz?foo=bar" },
      }
    ),
    env,
    {}
  );
  const setCookieHeader = attrLandRes.headers.get("Set-Cookie") || "";
  assert.ok(setCookieHeader.startsWith("prosode_attr="), `Expected prosode_attr Set-Cookie, got: ${setCookieHeader}`);
  assert.ok(setCookieHeader.includes("Max-Age=2592000"));
  assert.ok(setCookieHeader.includes("SameSite=Lax"));
  assert.ok(setCookieHeader.includes("Secure"));
  const attrCookiePair = setCookieHeader.split(";")[0];

  // Second touch with different UTMs must NOT overwrite existing prosode_attr cookie!
  const secondTouchRes = await worker.fetch(
    new Request("https://prosode.dev/benchmarks?utm_source=x&utm_campaign=x_override", {
      method: "GET",
      headers: { Cookie: attrCookiePair, Referer: "https://x.com/someone" },
    }),
    env,
    {}
  );
  assert.equal(secondTouchRes.headers.get("Set-Cookie"), null, "First-touch cookie must not be overwritten!");

  // New Clerk web user signs in via /api/me carrying first-touch prosode_attr cookie
  const nowSec = Math.floor(Date.now() / 1000);
  const redditUserJwt = await clerk.signJwt({
    sub: "user_clerk_reddit_01",
    iss: CLERK_ISSUER,
    exp: nowSec + 3600,
    iat: nowSec,
    email: "reddit-lead@example.com",
  });
  const meRedditRes = await worker.fetch(
    new Request("https://prosode.dev/api/me", {
      method: "GET",
      headers: { Authorization: `Bearer ${redditUserJwt}`, Cookie: attrCookiePair },
    }),
    env,
    {}
  );
  assert.equal(meRedditRes.status, 200);
  const redditUserRow = d1._db
    .prepare(
      "SELECT id, utm_source, utm_medium, utm_campaign, utm_content, first_referer, attribution_json FROM users WHERE clerk_user_id = ?"
    )
    .get("user_clerk_reddit_01");
  assert.equal(redditUserRow.utm_source, "reddit");
  assert.equal(redditUserRow.utm_medium, "paid_social");
  assert.equal(redditUserRow.utm_campaign, "reddit_100_test");
  assert.equal(redditUserRow.utm_content, "hook_a");
  assert.equal(redditUserRow.first_referer, "https://www.reddit.com/r/LocalLLaMA/comments/xyz");
  assert.equal(JSON.parse(redditUserRow.attribution_json).rdt_cid, "rc_999");

  // New Browser OAuth 2.1 MCP user landing on /oauth/authorize with X UTMs persists attribution via /api/oauth/approve
  const xLandRes = await worker.fetch(
    new Request("https://prosode.dev/?utm_source=x&utm_medium=paid_social&utm_campaign=x_100_mcp&twclid=tw_42", {
      method: "GET",
      headers: { Referer: "https://t.co/shortlink" },
    }),
    env,
    {}
  );
  const xCookiePair = (xLandRes.headers.get("Set-Cookie") || "").split(";")[0];
  assert.ok(xCookiePair.startsWith("prosode_attr="));
  const xUserJwt = await clerk.signJwt({
    sub: "user_clerk_x_mcp_02",
    iss: CLERK_ISSUER,
    exp: nowSec + 3600,
    iat: nowSec,
    email: "x-mcp-lead@example.com",
  });
  // Calling /api/oauth/approve authenticates & provisions the user via Clerk JWT with browser cookie
  const oauthAttrRes = await worker.fetch(
    new Request("https://prosode.dev/api/oauth/approve", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Authorization: `Bearer ${xUserJwt}`,
        Cookie: xCookiePair,
      },
      body: JSON.stringify({}), // invalid params -> 400 AFTER Clerk JWT provisions user with attribution!
    }),
    env,
    {}
  );
  assert.equal(oauthAttrRes.status, 400);
  const xUserRow = d1._db
    .prepare("SELECT utm_source, utm_campaign, first_referer, attribution_json FROM users WHERE clerk_user_id = ?")
    .get("user_clerk_x_mcp_02");
  assert.equal(xUserRow.utm_source, "x");
  assert.equal(xUserRow.utm_campaign, "x_100_mcp");
  assert.equal(xUserRow.first_referer, "https://t.co/shortlink");
  assert.equal(JSON.parse(xUserRow.attribution_json).twclid, "tw_42");

  // ---------------------------------------------------------------------------
  // 9. ONE-TIME UNUSED FREE-VOICE DELETE REFUND + ANTI-ABUSE CAP
  // ---------------------------------------------------------------------------
  const refundSamples = Array.from(
    { length: 22 },
    (_, i) =>
      `Writing sample number ${i + 1} explains concrete engineering tradeoffs around queue latency and caching without any fluff or marketing filler.`
  );
  // Train 1st free voice for reddit-lead user
  const vFree1Res = await worker.fetch(
    new Request("https://prosode.dev/v1/voices", {
      method: "POST",
      headers: { "Content-Type": "application/json", Authorization: `Bearer ${redditUserJwt}` },
      body: JSON.stringify({ slug: "accidental_first", samples: refundSamples }),
    }),
    env,
    {}
  );
  assert.equal(vFree1Res.status, 202);
  assert.equal(d1._db.prepare("SELECT free_voice_used FROM users WHERE id = ?").get(redditUserRow.id).free_voice_used, 1);

  // Delete before generating any drafts -> restores free_voice_used = 0 (1-time mulligan!)
  const delFree1Res = await worker.fetch(
    new Request("https://prosode.dev/v1/voices/accidental_first", {
      method: "DELETE",
      headers: { Authorization: `Bearer ${redditUserJwt}` },
    }),
    env,
    {}
  );
  const delFree1 = await delFree1Res.json();
  assert.equal(delFree1Res.status, 200);
  assert.equal(delFree1.free_voice_restored, true);
  assert.ok(delFree1.note && delFree1.note.includes("restored"));
  const uAfterRefund1 = d1._db
    .prepare("SELECT free_voice_used, free_voice_refunds FROM users WHERE id = ?")
    .get(redditUserRow.id);
  assert.equal(uAfterRefund1.free_voice_used, 0);
  assert.equal(uAfterRefund1.free_voice_refunds, 1);

  // User trains 2nd free voice with restored slot -> succeeds cleanly without hitting 402!
  const vFree2Res = await worker.fetch(
    new Request("https://prosode.dev/v1/voices", {
      method: "POST",
      headers: { "Content-Type": "application/json", Authorization: `Bearer ${redditUserJwt}` },
      body: JSON.stringify({ slug: "cybersec_paper_voice", samples: refundSamples }),
    }),
    env,
    {}
  );
  assert.equal(vFree2Res.status, 202);

  // Deleting a 2nd time MUST NOT refund again (strict 1-time anti-abuse cap!)
  const delFree2Res = await worker.fetch(
    new Request("https://prosode.dev/v1/voices/cybersec_paper_voice", {
      method: "DELETE",
      headers: { Authorization: `Bearer ${redditUserJwt}` },
    }),
    env,
    {}
  );
  const delFree2 = await delFree2Res.json();
  assert.equal(delFree2Res.status, 200);
  assert.equal(delFree2.free_voice_restored, false);
  assert.equal(d1._db.prepare("SELECT free_voice_used FROM users WHERE id = ?").get(redditUserRow.id).free_voice_used, 1);

  // Verify deleting a voice AFTER generating >= 1 draft does NOT restore free slot
  const vUsedRes = await worker.fetch(
    new Request("https://prosode.dev/v1/voices", {
      method: "POST",
      headers: { "Content-Type": "application/json", Authorization: `Bearer ${xUserJwt}` },
      body: JSON.stringify({ slug: "used_free_voice", samples: refundSamples }),
    }),
    env,
    {}
  );
  assert.equal(vUsedRes.status, 202);
  const vUsedBody = await vUsedRes.json();
  const xUid = d1._db.prepare("SELECT id FROM users WHERE clerk_user_id = ?").get("user_clerk_x_mcp_02").id;
  d1._db
    .prepare(
      "INSERT INTO usage_events (id, user_id, voice_id, input_tokens, output_tokens, cost_micros, latency_ms) VALUES ('usg_used_1', ?, ?, 100, 100, 100, 500)"
    )
    .run(xUid, vUsedBody.voice.id);
  const delUsedRes = await worker.fetch(
    new Request("https://prosode.dev/v1/voices/used_free_voice", {
      method: "DELETE",
      headers: { Authorization: `Bearer ${xUserJwt}` },
    }),
    env,
    {}
  );
  const delUsed = await delUsedRes.json();
  assert.equal(delUsed.free_voice_restored, false);
  assert.equal(d1._db.prepare("SELECT free_voice_used FROM users WHERE id = ?").get(xUid).free_voice_used, 1);

  // =========================================================================
  // PART 7: CLEANROOM LONG-DOC PARITY + IDEMPOTENT AUTO-REFUND ON PAID FAIL
  // =========================================================================
  const { cleanroomPreprocess, cleanSingleSample } = await import("./src/cleanroom.js");
  // Single-newline 900w+ paste (kamallenw_eh2 regression) segments cleanly into >=4 chunks with 0 too_long
  const singleNlPara =
    "Once I checked into the quiet hallway, the nurse recorded every single reading on her clipboard with calm precision. Ten minutes later a resident asked how long the symptoms had been building before I drove over.";
  const longSingleNlDoc = Array.from({ length: 24 }, (_, i) => `Section ${i + 1} entry detail: ${singleNlPara}`).join("\n");
  const segRes = cleanroomPreprocess([longSingleNlDoc]);
  assert.equal(segRes.dropReasons.too_long || 0, 0, `Expected 0 too_long drops, got ${JSON.stringify(segRes.dropReasons)}`);
  assert.ok(segRes.keptCount >= 4, `Expected >=4 segmented chunks, got ${segRes.keptCount}`);
  assert.ok(segRes.cleaned.every((c) => c.words <= 400));
  // Direct cleanSingleSample enforces 400-word parity cap when called without segmentation
  const rawOver400 = cleanSingleSample(longSingleNlDoc);
  assert.equal(rawOver400.ok, false);
  assert.equal(rawOver400.reason, "too_long");

  // Failed paid training webhook (stripe_checkout, $10) auto-credits $10.00 ONCE and never double-credits on retry
  const balBefore = Number(
    d1._db.prepare("SELECT credit_balance_micros FROM users WHERE id = ?").get(xUid).credit_balance_micros
  );
  d1._db
    .prepare(
      `INSERT INTO voices (id, user_id, slug, display_name, context_type, base_model, status, sample_count)
       VALUES ('voc_paid_fail_1', ?, 'paid_fail_voice', 'Paid Fail', 'article', 'Qwen/Qwen3.5-9B-Base', 'training', 21)`
    )
    .run(xUid);
  d1._db
    .prepare(
      `INSERT INTO training_jobs (id, voice_id, user_id, provider, status, progress_pct, cost_cents, paid_via)
       VALUES ('job_paid_fail_1', 'voc_paid_fail_1', ?, 'daytona', 'training', 20, 1000, 'stripe_checkout')`
    )
    .run(xUid);

  const failWh1Res = await worker.fetch(
    new Request("https://prosode.dev/internal/jobs/job_paid_fail_1/webhook", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Authorization: `Bearer ${env.PROSODE_INTERNAL_SECRET}`,
      },
      body: JSON.stringify({ status: "failed", error_message: "Simulated GPU OOM failure" }),
    }),
    env,
    {}
  );
  assert.equal(failWh1Res.status, 200);
  const failWh1 = await failWh1Res.json();
  assert.equal(failWh1.refunded_micros, 10_000_000);
  assert.equal(failWh1.refunded_usd, "10.00");
  const balAfter1 = Number(
    d1._db.prepare("SELECT credit_balance_micros FROM users WHERE id = ?").get(xUid).credit_balance_micros
  );
  assert.equal(balAfter1, balBefore + 10_000_000);
  assert.equal(
    d1._db.prepare("SELECT paid_via FROM training_jobs WHERE id = 'job_paid_fail_1'").get().paid_via,
    "stripe_checkout_refunded"
  );

  // Duplicate failure webhook MUST NOT double-credit!
  const failWh2Res = await worker.fetch(
    new Request("https://prosode.dev/internal/jobs/job_paid_fail_1/webhook", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Authorization: `Bearer ${env.PROSODE_INTERNAL_SECRET}`,
      },
      body: JSON.stringify({ status: "failed", error_message: "Duplicate retry webhook" }),
    }),
    env,
    {}
  );
  assert.equal(failWh2Res.status, 200);
  const failWh2 = await failWh2Res.json();
  assert.equal(failWh2.refunded_micros, undefined);
  const balAfter2 = Number(
    d1._db.prepare("SELECT credit_balance_micros FROM users WHERE id = ?").get(xUid).credit_balance_micros
  );
  assert.equal(balAfter2, balAfter1, "Duplicate failed webhook must NEVER double-refund!");

  // Verify /api/admin/send-email rejects non-admin users with 403
  const nonAdminEmailRes = await worker.fetch(
    new Request("https://prosode.dev/api/admin/send-email", {
      method: "POST",
      headers: { "Content-Type": "application/json", Authorization: `Bearer ${xUserJwt}` },
      body: JSON.stringify({ to: "test@example.com", subject: "Hi", text: "Hello" }),
    }),
    env,
    {}
  );
  assert.equal(nonAdminEmailRes.status, 403);

  console.log(
    "ALL OAUTH 2.1 PKCE (RFC 9728/8414/7591 + REFRESH + REVOKE) AND 1 FREE GEN-2 RETRAIN + PATCH VOICE + FIRST-TOUCH ATTRIBUTION + FREE-VOICE & PAID-FAIL AUTO-REFUND TESTS PASSED"
  );
} finally {
  globalThis.fetch = origFetch;
}
