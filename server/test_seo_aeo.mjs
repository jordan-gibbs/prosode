#!/usr/bin/env node
import assert from "node:assert/strict";
import test from "node:test";
import worker from "./src/index.js";

function makeAssets(files = {}) {
  return {
    async fetch(req) {
      const u = new URL(typeof req === "string" ? req : req.url);
      if (Object.prototype.hasOwnProperty.call(files, u.pathname)) {
        const entry = files[u.pathname];
        const body = typeof entry === "string" ? entry : entry.body;
        const ct = typeof entry === "string" ? "text/html; charset=utf-8" : entry.contentType || "text/html; charset=utf-8";
        return new Response(body, { status: 200, headers: { "Content-Type": ct } });
      }
      return new Response("Not Found", { status: 404 });
    },
  };
}

function prodEnv(files = {}) {
  return {
    PUBLIC_BASE_URL: "https://prosode.dev",
    ASSETS: makeAssets({
      "/index.html": "<html><head><title>Home</title></head><body>Home</body></html>",
      "/fr/index.html": "<html lang='fr'><body>Bonjour</body></html>",
      "/docs.html": "<html><body>Docs HTML</body></html>",
      "/docs.md": { body: "# Prosode Docs\nDedicated docs markdown.", contentType: "text/markdown; charset=utf-8" },
      "/benchmarks/index.html": "<html><body>Benchmarks</body></html>",
      "/benchmarks/index.md": { body: "# Benchmarks", contentType: "text/markdown; charset=utf-8" },
      "/vs/index.html": "<html><body>VS Hub</body></html>",
      "/vs/quillbot/index.html": "<html><body>QuillBot</body></html>",
      "/vs/quillbot/index.md": { body: "# QuillBot MD", contentType: "text/markdown; charset=utf-8" },
      "/vs/spiral/index.html": "<html><body>Spiral</body></html>",
      "/vs/spiral/index.md": { body: "# Spiral MD", contentType: "text/markdown; charset=utf-8" },
      "/voice-md-claude-code/index.html": "<html><body>VOICE.md</body></html>",
      "/voice-md-claude-code/index.md": { body: "# VOICE.md", contentType: "text/markdown; charset=utf-8" },
      "/pass-gptzero/index.html": "<html><body>GPTZero</body></html>",
      "/pass-originality-ai/index.html": "<html><body>Originality</body></html>",
      "/tools/index.html": "<html><body>Tools Hub</body></html>",
      "/tools/voice-md-generator/index.html": "<html><body>VOICE Generator</body></html>",
      "/demo/index.html": "<html><body>Blind Demo</body></html>",
      "/author/jordan-gibbs/index.html": "<html><body>Jordan Gibbs</body></html>",
      "/blog/fine-tune-ai-on-your-writing-style.html": "<html><body>Blog HTML</body></html>",
      "/blog/fine-tune-ai-on-your-writing-style.md": { body: "# Blog MD", contentType: "text/markdown; charset=utf-8" },
      ...files,
    }),
  };
}

function stagingEnv(files = {}) {
  return {
    ...prodEnv(files),
    PUBLIC_BASE_URL: "https://prosode-staging.jordan-624.workers.dev",
    DAYTONA_PROJECT_LABEL: "prosode-staging",
  };
}

test("staging blocks all indexing via robots.txt, 404 sitemap, and X-Robots-Tag", async () => {
  const env = stagingEnv();
  const robots = await worker.fetch(new Request("https://prosode-staging.jordan-624.workers.dev/robots.txt"), env, {});
  assert.equal(robots.status, 200);
  assert.equal(robots.headers.get("X-Robots-Tag"), "noindex, nofollow");
  const robotsTxt = await robots.text();
  assert.ok(robotsTxt.includes("Disallow: /"));
  assert.ok(!robotsTxt.includes("Sitemap:"));

  const sm = await worker.fetch(new Request("https://prosode-staging.jordan-624.workers.dev/sitemap.xml"), env, {});
  assert.equal(sm.status, 404);
  assert.equal(sm.headers.get("X-Robots-Tag"), "noindex, nofollow");

  const home = await worker.fetch(new Request("https://prosode-staging.jordan-624.workers.dev/"), env, {});
  assert.equal(home.status, 200);
  assert.equal(home.headers.get("X-Robots-Tag"), "noindex, nofollow");

  const vs = await worker.fetch(new Request("https://prosode-staging.jordan-624.workers.dev/vs/quillbot"), env, {});
  assert.equal(vs.status, 200);
  assert.equal(vs.headers.get("X-Robots-Tag"), "noindex, nofollow");
});

test("production enforces single-hop 301 canonicalization across protocol, host, slashes, .html, raw /index.md, and aliases", async () => {
  const env = prodEnv();
  const cases = [
    ["http://prosode.dev/", "https://prosode.dev/"],
    ["http://prosode.dev/docs?ref=x", "https://prosode.dev/docs?ref=x"],
    ["https://www.prosode.dev/index.html", "https://prosode.dev/"],
    ["https://prosode.dev/fr/", "https://prosode.dev/fr"],
    ["https://prosode.dev/fr/index.html", "https://prosode.dev/fr"],
    ["https://prosode.dev/docs.html", "https://prosode.dev/docs"],
    ["https://prosode.dev/vs/quillbot/", "https://prosode.dev/vs/quillbot"],
    ["https://prosode.dev/vs/quillbot//", "https://prosode.dev/vs/quillbot"],
    ["https://prosode.dev/vs/quillbot/index.html", "https://prosode.dev/vs/quillbot"],
    ["https://prosode.dev/vs/quillbot/index.md", "https://prosode.dev/vs/quillbot.md"],
    ["https://prosode.dev/blog/fine-tune-ai-on-your-writing-style.html", "https://prosode.dev/blog/fine-tune-ai-on-your-writing-style"],
    ["https://prosode.dev/pangram-4-1", "https://prosode.dev/pass-pangram"],
    ["https://prosode.dev/pass-turnitin", "https://prosode.dev/academic-essay-writing-style"],
    ["https://prosode.dev/pass-turnitin/", "https://prosode.dev/academic-essay-writing-style"],
  ];

  for (const [input, expected] of cases) {
    const res = await worker.fetch(new Request(input), env, {});
    assert.equal(res.status, 301, `Expected 301 for ${input}, got ${res.status}`);
    assert.equal(res.headers.get("Location"), expected, `Wrong Location for ${input}`);
  }
});

test("markdown content negotiation respects q=0, prefers HTML on tie, uses dedicated docs.md, and preserves localized HTML", async () => {
  const env = prodEnv();

  // q=0 must NOT return markdown
  const q0 = await worker.fetch(
    new Request("https://prosode.dev/", { headers: { Accept: "text/markdown;q=0, text/html;q=0.8" } }),
    env,
    {}
  );
  assert.ok((q0.headers.get("Content-Type") || "").includes("text/html"));

  // Tie must prefer HTML
  const tie = await worker.fetch(
    new Request("https://prosode.dev/", { headers: { Accept: "text/html, text/markdown" } }),
    env,
    {}
  );
  assert.ok((tie.headers.get("Content-Type") || "").includes("text/html"));

  // /fr with Accept: text/markdown must NOT return English llms.txt
  const frMd = await worker.fetch(
    new Request("https://prosode.dev/fr", { headers: { Accept: "text/markdown" } }),
    env,
    {}
  );
  assert.ok((frMd.headers.get("Content-Type") || "").includes("text/html"));
  assert.equal(frMd.headers.get("Content-Language"), "fr");
  assert.ok((await frMd.text()).includes("Bonjour"));

  // /docs with Accept: text/markdown returns dedicated docs.md with absolute canonical
  const docsMd = await worker.fetch(
    new Request("https://prosode.dev/docs", { headers: { Accept: "text/markdown" } }),
    env,
    {}
  );
  assert.ok((docsMd.headers.get("Content-Type") || "").includes("text/markdown"));
  assert.equal(docsMd.headers.get("Link"), '<https://prosode.dev/docs>; rel="canonical"');
  assert.ok((await docsMd.text()).includes("Dedicated docs markdown"));

  // Explicit BOFU .md mirror returns absolute canonical Link header
  const qbMd = await worker.fetch(new Request("https://prosode.dev/vs/quillbot.md"), env, {});
  assert.equal(qbMd.status, 200);
  assert.equal(qbMd.headers.get("Link"), '<https://prosode.dev/vs/quillbot>; rel="canonical"');
});

test("noindex BOFU pages emit X-Robots-Tag and are excluded from sitemap.xml alongside machine files", async () => {
  const env = prodEnv();
  const gz = await worker.fetch(new Request("https://prosode.dev/pass-gptzero"), env, {});
  assert.equal(gz.status, 200);
  assert.equal(gz.headers.get("X-Robots-Tag"), "noindex, follow");

  const orig = await worker.fetch(new Request("https://prosode.dev/pass-originality-ai"), env, {});
  assert.equal(orig.status, 200);
  assert.equal(orig.headers.get("X-Robots-Tag"), "noindex, follow");

  const smRes = await worker.fetch(new Request("https://prosode.dev/sitemap.xml"), env, {});
  assert.equal(smRes.status, 200);
  const xml = await smRes.text();
  for (const forbidden of ["/llms.txt", "/llms-full.txt", "/SKILL.md", "/pass-gptzero", "/pass-originality-ai", "/pass-turnitin"]) {
    assert.ok(!xml.includes(`<loc>https://prosode.dev${forbidden}</loc>`), `Sitemap should exclude ${forbidden}`);
  }
  for (const required of [
    "/",
    "/fr",
    "/vs",
    "/vs/spiral",
    "/voice-md-claude-code",
    "/tools",
    "/tools/voice-md-generator",
    "/demo",
    "/author/jordan-gibbs",
    "/fr/pourquoi-ia-sonne-faux-en-francais",
  ]) {
    assert.ok(xml.includes(`<loc>https://prosode.dev${required}</loc>`), `Sitemap missing ${required}`);
  }
});

test("new hubs/demo/author routes serve 200 and agent-card + llms.txt advertise both Standard 9B and Pro 35B", async () => {
  const env = prodEnv();
  for (const p of ["/vs", "/vs/spiral", "/voice-md-claude-code", "/tools", "/tools/voice-md-generator", "/demo", "/author/jordan-gibbs"]) {
    const res = await worker.fetch(new Request(`https://prosode.dev${p}`), env, {});
    assert.equal(res.status, 200, `Route ${p} returned ${res.status}`);
  }

  const card = await (await worker.fetch(new Request("https://prosode.dev/.well-known/agent-card.json"), env, {})).json();
  assert.ok(card.description.includes("35B"));
  assert.ok(card.description.includes("9B"));

  const llms = await (await worker.fetch(new Request("https://prosode.dev/llms.txt"), env, {})).text();
  assert.ok(llms.includes("Standard"));
  assert.ok(llms.includes("35B"));
  assert.ok(llms.includes("/vs/spiral"));
  assert.ok(llms.includes("/tools/voice-md-generator"));
  assert.ok(!llms.includes("detector-safe"));
});
