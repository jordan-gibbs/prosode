/**
 * Tests for verified-email Clerk account re-linking in prosode-site/src/auth.js.
 *
 * Ensures:
 *  1. Returning user with a new Clerk user ID and verified email (via Clerk API) re-attaches
 *     to their existing D1 user row instead of creating a blank duplicate account.
 *  2. Unverified Clerk API email NEVER hijacks/re-links an existing user row.
 *  3. JWT claim `email_verified: false` NEVER re-links an existing user row.
 *  4. JWT claim `email_verified: true` re-links case-insensitively without Clerk API.
 *  5. JWT claim with omitted `email_verified` and no `CLERK_SECRET_KEY` fails closed.
 *
 * Run with: node prosode-site/test_auth_linking.mjs
 */
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { DatabaseSync } from "node:sqlite";

import { verifyClerkJwt } from "./src/auth.js";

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
        const row = db.prepare(sql).get(...params);
        return row === undefined ? null : row;
      },
      async all() {
        const results = db.prepare(sql).all(...params);
        return { results };
      },
      async run() {
        const res = db.prepare(sql).run(...params);
        return { meta: { changes: Number(res.changes || 0) } };
      },
    };
  }

  return {
    prepare(sql) {
      return makeStmt(sql, []);
    },
    _db: db,
  };
}

function toBase64Url(bytes) {
  return Buffer.from(bytes)
    .toString("base64")
    .replace(/\+/g, "-")
    .replace(/\//g, "_")
    .replace(/=+$/g, "");
}

async function createRsaSigner() {
  const pair = await crypto.subtle.generateKey(
    {
      name: "RSASSA-PKCS1-v1_5",
      modulusLength: 2048,
      publicExponent: new Uint8Array([1, 0, 1]),
      hash: "SHA-256",
    },
    true,
    ["sign", "verify"]
  );
  const publicJwk = await crypto.subtle.exportKey("jwk", pair.publicKey);
  publicJwk.kid = "test-kid-auth-link";
  publicJwk.alg = "RS256";
  publicJwk.use = "sig";

  async function signJwt(payload) {
    const header = { alg: "RS256", typ: "JWT", kid: publicJwk.kid };
    const signingInput = `${toBase64Url(JSON.stringify(header))}.${toBase64Url(JSON.stringify(payload))}`;
    const sig = await crypto.subtle.sign(
      "RSASSA-PKCS1-v1_5",
      pair.privateKey,
      new TextEncoder().encode(signingInput)
    );
    return `${signingInput}.${toBase64Url(new Uint8Array(sig))}`;
  }

  return { publicJwk, signJwt };
}

async function main() {
  const { publicJwk, signJwt } = await createRsaSigner();
  const issuer = "https://clerk.test.prosode.dev";
  const jwksUrl = `${issuer}/.well-known/jwks.json`;
  const nowSec = Math.floor(Date.now() / 1000);

  const clerkUsers = new Map();
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async (url, init) => {
    const u = String(url);
    if (u === jwksUrl) {
      return new Response(JSON.stringify({ keys: [publicJwk] }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    }
    const m = u.match(/^https:\/\/api\.clerk\.com\/v1\/users\/([^/?#]+)$/);
    if (m) {
      const id = decodeURIComponent(m[1]);
      const rec = clerkUsers.get(id);
      if (!rec) {
        return new Response(JSON.stringify({ error: "not_found" }), { status: 404 });
      }
      return new Response(JSON.stringify(rec), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    }
    return originalFetch(url, init);
  };

  try {
    // -------------------------------------------------------------------------
    // Case 1: Verified returning user via Clerk API re-links to existing row
    // -------------------------------------------------------------------------
    {
      const db = createSqliteD1();
      db._db
        .prepare(
          `INSERT INTO users (id, clerk_user_id, email, free_voice_used, credit_balance_micros, created_at)
           VALUES ('usr_orig', 'user_old_1', 'ThatsFawaz@gmail.com', 1, 967261, '2026-12-12 09:05:37')`
        )
        .run();
      db._db
        .prepare(
          `INSERT INTO voices (id, user_id, slug, display_name, status)
           VALUES ('voc_fawaz', 'usr_orig', 'fawaz', 'Fawaz', 'ready')`
        )
        .run();

      clerkUsers.set("user_new_2", {
        id: "user_new_2",
        primary_email_address_id: "idn_1",
        email_addresses: [
          {
            id: "idn_1",
            email_address: "thatsfawaz@gmail.com",
            verification: { status: "verified" },
          },
        ],
      });

      const token = await signJwt({
        sub: "user_new_2",
        iss: issuer,
        iat: nowSec - 10,
        exp: nowSec + 300,
      });

      const res = await verifyClerkJwt(token, {
        DB: db,
        CLERK_ISSUER: issuer,
        CLERK_JWKS_URL: jwksUrl,
        CLERK_SECRET_KEY: "sk_test_mock",
      });

      assert.equal(res.ok, true, "verified returning user should authenticate");
      assert.equal(res.user.id, "usr_orig", "must re-attach to existing user ID");
      assert.equal(res.user.clerk_user_id, "user_new_2", "must update clerk_user_id to new Clerk ID");
      assert.equal(res.user.free_voice_used, 1, "must preserve free_voice_used");
      assert.equal(res.user.credit_balance_micros, 967261, "must preserve existing credit balance");

      const userCount = db._db.prepare("SELECT count(*) AS n FROM users").get().n;
      assert.equal(userCount, 1, "must NOT create duplicate user row");
      const voiceOwner = db._db.prepare("SELECT user_id FROM voices WHERE id = 'voc_fawaz'").get().user_id;
      assert.equal(voiceOwner, "usr_orig", "existing voice must remain attached to original user");
    }

    // -------------------------------------------------------------------------
    // Case 2: Unverified Clerk API email NEVER hijacks existing user
    // -------------------------------------------------------------------------
    {
      const db = createSqliteD1();
      db._db
        .prepare(
          `INSERT INTO users (id, clerk_user_id, email, free_voice_used, credit_balance_micros)
           VALUES ('usr_victim', 'user_victim', 'victim@example.com', 1, 5000000)`
        )
        .run();

      clerkUsers.set("user_attacker", {
        id: "user_attacker",
        primary_email_address_id: "idn_unverified",
        email_addresses: [
          {
            id: "idn_unverified",
            email_address: "victim@example.com",
            verification: { status: "unverified" },
          },
        ],
      });

      const token = await signJwt({
        sub: "user_attacker",
        iss: issuer,
        iat: nowSec - 10,
        exp: nowSec + 300,
      });

      const res = await verifyClerkJwt(token, {
        DB: db,
        CLERK_ISSUER: issuer,
        CLERK_JWKS_URL: jwksUrl,
        CLERK_SECRET_KEY: "sk_test_mock",
      });

      assert.equal(res.ok, true);
      assert.notEqual(res.user.id, "usr_victim", "unverified email must NEVER link to existing user");
      const victimRow = db._db.prepare("SELECT clerk_user_id FROM users WHERE id = 'usr_victim'").get();
      assert.equal(victimRow.clerk_user_id, "user_victim", "victim clerk_user_id must stay untouched");
    }

    // -------------------------------------------------------------------------
    // Case 3: JWT claim email_verified: false NEVER hijacks even with CLERK_SECRET_KEY
    // -------------------------------------------------------------------------
    {
      const db = createSqliteD1();
      db._db
        .prepare(
          `INSERT INTO users (id, clerk_user_id, email, free_voice_used, credit_balance_micros)
           VALUES ('usr_victim2', 'user_victim2', 'victim2@example.com', 1, 5000000)`
        )
        .run();

      // Even if Clerk API had stale/different state, explicit email_verified: false on JWT must fail closed
      clerkUsers.set("user_attacker2", {
        id: "user_attacker2",
        primary_email_address_id: "idn_x",
        email_addresses: [
          {
            id: "idn_x",
            email_address: "victim2@example.com",
            verification: { status: "verified" },
          },
        ],
      });

      const token = await signJwt({
        sub: "user_attacker2",
        iss: issuer,
        email: "victim2@example.com",
        email_verified: false,
        iat: nowSec - 10,
        exp: nowSec + 300,
      });

      const res = await verifyClerkJwt(token, {
        DB: db,
        CLERK_ISSUER: issuer,
        CLERK_JWKS_URL: jwksUrl,
        CLERK_SECRET_KEY: "sk_test_mock",
      });

      assert.equal(res.ok, true);
      assert.notEqual(res.user.id, "usr_victim2", "email_verified=false claim must not link");
    }

    // -------------------------------------------------------------------------
    // Case 4: JWT claim email_verified: true re-links case-insensitively
    // -------------------------------------------------------------------------
    {
      const db = createSqliteD1();
      db._db
        .prepare(
          `INSERT INTO users (id, clerk_user_id, email, free_voice_used, credit_balance_micros)
           VALUES ('usr_claim', 'user_claim_old', 'claim@example.com', 1, 2500000)`
        )
        .run();

      const token = await signJwt({
        sub: "user_claim_new",
        iss: issuer,
        email: "CLAIM@Example.com",
        email_verified: true,
        iat: nowSec - 10,
        exp: nowSec + 300,
      });

      const res = await verifyClerkJwt(token, {
        DB: db,
        CLERK_ISSUER: issuer,
        CLERK_JWKS_URL: jwksUrl,
      });

      assert.equal(res.ok, true);
      assert.equal(res.user.id, "usr_claim");
      assert.equal(res.user.clerk_user_id, "user_claim_new");
      assert.equal(res.user.credit_balance_micros, 2500000);
    }

    // -------------------------------------------------------------------------
    // Case 5: JWT claim email without email_verified and no CLERK_SECRET_KEY fails closed
    // -------------------------------------------------------------------------
    {
      const db = createSqliteD1();
      db._db
        .prepare(
          `INSERT INTO users (id, clerk_user_id, email, free_voice_used, credit_balance_micros)
           VALUES ('usr_closed', 'user_closed_old', 'closed@example.com', 1, 3000000)`
        )
        .run();

      const token = await signJwt({
        sub: "user_closed_new",
        iss: issuer,
        email: "closed@example.com",
        iat: nowSec - 10,
        exp: nowSec + 300,
      });

      const res = await verifyClerkJwt(token, {
        DB: db,
        CLERK_ISSUER: issuer,
        CLERK_JWKS_URL: jwksUrl,
      });

      assert.equal(res.ok, true);
      assert.notEqual(res.user.id, "usr_closed", "unverified JWT email without Clerk API must fail closed");
    }

    console.log("ALL 5 auth linking tests passed!");
  } finally {
    globalThis.fetch = originalFetch;
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
