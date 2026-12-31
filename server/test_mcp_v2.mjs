import assert from "node:assert/strict";
import { handleMcpPayload, LATEST_MCP_VERSION, MCP_TOOLS, MCP_SERVER_INSTRUCTIONS } from "./src/mcp.js";
import { cleanSingleSample } from "./src/cleanroom.js";

const mockAuth = { user: { id: "usr_test", email: "founder@prosode.dev" }, apiKey: { id: "key_1" } };

let lastDraftArgs = null;
let lastReviseArgs = null;

const mockServices = {
  async getAccountStatus() {
    return { ok: true, free_voice_available: true, credit_balance_usd: 20, voices_total: 1, voices_ready: 1 };
  },
  async listVoices() {
    return { ok: true, voices: [{ id: "voc_1", slug: "prosode_founder_x", status: "ready", sample_count: 42 }] };
  },
  previewCleanroom(samples) {
    return { ok: true, input_count: samples.length, kept_count: samples.length, dropped_count: 0, ready_for_training: samples.length >= 5 };
  },
  async createVoice(_u, args) {
    if (args.slug === "paid_voice") {
      return { ok: false, status: 402, voice_id: "voc_paid_1", checkout_url: "https://checkout.stripe.com/c/pay/cs_live_123" };
    }
    return { ok: true, voice: { id: "voc_2", slug: args.slug, status: "queued" }, job: { id: "job_1", status: "queued" } };
  },
  async getVoice(_u, slug) {
    return { ok: true, voice: { id: "voc_1", slug, status: "ready" } };
  },
  async draftInVoice(_a, args) {
    lastDraftArgs = args;
    if (args.model === "cold_model") {
      return { ok: false, status: 503, warming: true, retry_after_sec: 20, sandbox_id: "sbx_123", error: "Warming" };
    }
    if (args.model === "broke_model") {
      return { ok: false, status: 402, credit_balance_micros: 0, checkout_url: "https://checkout.stripe.com/c/pay/cs_topup_20", error: "Zero balance" };
    }
    const isTranslate = Boolean(args.source_text);
    return {
      ok: true,
      id: "usg_123",
      model: args.model,
      generation: 1,
      draft: isTranslate
        ? "Shipped v2.4 on Daytona H200 — latency dropped 38% to 410ms. Details at https://prosode.dev, hat tip @alexchen."
        : "Real human-sounding output.",
      ...(args.return_candidates > 1
        ? { candidates: [{ text: "Real human-sounding output.", score: 0.99 }, { text: "Alternate crisp draft.", score: 0.94 }] }
        : {}),
      ...(args.strict ? { warnings: ["Pruned 1 unsupported sentence in strict mode."] } : {}),
      ...(isTranslate || args.strict
        ? {
            faithfulness: {
              anchor_recall: 1.0,
              zero_hallucination: true,
              copy_4gram: 0.14,
              missing_anchors: [],
              hallucinated_tokens: [],
              len_ratio: 0.94,
              issues: [],
              unsupported_sentences: [],
              missing_protected_spans: [],
              strict_passed: true,
              invented_quotes: [],
              rate_unit_mismatches: [],
            },
          }
        : {}),
      ...(args.format ? { inferred_format: args.format } : {}),
      usage: { input_tokens: 40, output_tokens: 22, cost_usd: "0.0001" },
    };
  },
  async reviseInVoice(_a, args) {
    lastReviseArgs = args;
    if (Array.isArray(args.drafts)) {
      const patched = args.drafts.map((d) =>
        (args.replacements || []).reduce((acc, r) => acc.replace(r.find, r.replace), d)
      );
      return {
        ok: true,
        id: "rev_batch_1",
        model: args.model,
        generation: 1,
        revise_mode: "atomic_batch",
        drafts: patched,
        applied_count: patched.length,
        results: patched.map((d, index) => ({ index, draft: d, changed: d !== args.drafts[index], applied_count: 1 })),
        ...(args.feedback ? { warnings: ["'feedback' is deprecated and ignored by pre-RLHF voice models; pass positive 'replacement_facts' and/or 'avoid' instead."] } : {}),
        usage: { input_tokens: 0, output_tokens: 0, total_tokens: 0, cost_usd: "0.0000" },
      };
    }
    if (args.replacements && !args.feedback && !args.target_span && args.paragraph_index === undefined) {
      let out = args.draft;
      for (const r of args.replacements) {
        out = out.replace(r.find, r.replace);
      }
      return {
        ok: true,
        id: "rev_1",
        model: args.model,
        generation: 1,
        revise_mode: "atomic",
        draft: out,
        applied_replacements: args.replacements.map((r) => ({ ...r, count: 1, match: "exact" })),
        unmatched_replacements: [],
        usage: { input_tokens: 0, output_tokens: 0, total_tokens: 0, cost_usd: "$0.0000" },
      };
    }
    return {
      ok: true,
      id: "rev_2",
      model: args.model,
      generation: 1,
      revise_mode: "reroll_span",
      draft: "Untouched paragraph.\n\nRevised paragraph with Pangram 4.1 detector intact.",
      original_span: args.target_span || "bad span",
      revised_span: "Revised paragraph with Pangram 4.1 detector intact.",
      ...(args.feedback
        ? { warnings: ["'feedback' is deprecated and ignored by pre-RLHF voice models; pass positive 'replacement_facts' and/or 'avoid' instead."] }
        : {}),
      ...(args.return_candidates > 1
        ? { candidates: [{ text: "Revised paragraph with Pangram 4.1 detector intact." }, { text: "Second candidate." }] }
        : {}),
      faithfulness: { anchor_recall: 1.0, zero_hallucination: true, copy_4gram: 0.04, missing_anchors: [], hallucinated_tokens: [], len_ratio: 1.0, strict_passed: true },
      usage: { input_tokens: 30, output_tokens: 16, total_tokens: 46, cost_usd: "$0.0001" },
    };
  },
  async saveVoiceEdit(_u, idOrSlug, payload) {
    return {
      ok: true,
      status: 201,
      edit: {
        id: "edt_1",
        voice_id: "voc_1",
        generation: 1,
        verdict: payload.verdict || "edited",
        original_draft: payload.original_draft,
        edited_text: payload.edited_text || payload.original_draft,
        edit_note: payload.edit_note || null,
        source: payload.source || "mcp",
        consumed_in_generation: null,
      },
      voice_slug: idOrSlug,
      generation: 1,
      pending_edits_count: 3,
      recommended_retrain_threshold: 5,
    };
  },
  async listVoiceEdits(_u, idOrSlug, opts) {
    return {
      ok: true,
      voice_id: "voc_1",
      voice_slug: idOrSlug,
      generation: 1,
      pending_count: 3,
      total_count: 3,
      pending_only: Boolean(opts?.pendingOnly),
      edits: [
        {
          id: "edt_1",
          generation: 1,
          verdict: "edited",
          original_draft: "Too wordy opener.",
          edited_text: "Tight opener.",
          edit_note: "shorter opener",
          source: "mcp",
          consumed_in_generation: null,
        },
      ],
    };
  },
  async retrainVoice(_u, idOrSlug, opts) {
    if (idOrSlug === "paid_retrain_voice") {
      return {
        ok: false,
        status: 402,
        voice_id: "voc_retrain_paid",
        voice_slug: idOrSlug,
        target_generation: 2,
        checkout_url: "https://checkout.stripe.com/c/pay/cs_retrain_gen2",
        error: "Credits below $10",
      };
    }
    return {
      ok: true,
      status: 202,
      voice: { id: "voc_1", slug: idOrSlug, status: "ready", generation: 1, pending_edits_count: 3 },
      job_id: "job_gen2",
      generation: 1,
      target_generation: 2,
      zero_downtime: true,
      paid_via: "credits",
      cost_cents: 1000,
      extra_samples_received: Array.isArray(opts?.extra_samples) ? opts.extra_samples.length : 0,
    };
  },
  async deleteVoice(_u, id) {
    return { ok: true, deleted: id };
  },
};

// 1. Initialize negotiates 2025-11-25 and includes data collection + style cloning instructions
const initRes = await handleMcpPayload(
  { jsonrpc: "2.0", id: 1, method: "initialize", params: { protocolVersion: "2025-11-25" } },
  mockAuth,
  mockServices
);
assert.equal(initRes.status, 200);
assert.equal(initRes.protocolVersion, "2025-11-25");
assert.equal(initRes.payload.result.protocolVersion, LATEST_MCP_VERSION);
assert.ok(initRes.payload.result.instructions.includes("prosode://collection-playbook"));
assert.ok(initRes.payload.result.instructions.includes("prosode://guide"));
assert.ok(initRes.payload.result.instructions.includes("save_voice_edit"));
assert.ok(initRes.payload.result.instructions.includes("retrain_voice"));
assert.ok(initRes.payload.result.instructions.includes("revise_in_voice"));
assert.ok(initRes.payload.result.instructions.includes("source_text"));
assert.ok(!initRes.payload.result.instructions.includes("NEVER pass a polished AI-written paragraph"));
assert.ok(!initRes.payload.result.instructions.includes("checkout_url"));

// 2. Notification returns 202 with null payload
const notifRes = await handleMcpPayload({ jsonrpc: "2.0", method: "notifications/initialized" }, mockAuth, mockServices);
assert.equal(notifRes.status, 202);
assert.equal(notifRes.payload, null);

// 3. tools/list returns all 14 tools with annotations
const toolsRes = await handleMcpPayload({ jsonrpc: "2.0", id: 2, method: "tools/list" }, mockAuth, mockServices);
const tools = toolsRes.payload.result.tools;
assert.equal(tools.length, 14);
assert.ok(tools.some((t) => t.name === "enable_pro_voice"));
const byName = Object.fromEntries(tools.map((t) => [t.name, t]));
assert.equal(byName.get_account_status.annotations.readOnlyHint, true);
assert.equal(byName.get_voice_playbook.annotations.readOnlyHint, true);
assert.equal(byName.get_voice_playbook.annotations.idempotentHint, true);
assert.equal(byName.update_voice_playbook.annotations.destructiveHint, true);
assert.equal(byName.save_voice_edit.annotations.destructiveHint, false);
assert.equal(byName.save_voice_edit.annotations.idempotentHint, false);
assert.equal(byName.list_voice_edits.annotations.readOnlyHint, true);
assert.equal(byName.retrain_voice.annotations.destructiveHint, true);
assert.equal(byName.delete_voice.annotations.destructiveHint, true);
assert.ok(byName.draft_in_voice.inputSchema.properties.source_text);
assert.ok(byName.draft_in_voice.inputSchema.properties.notes);
assert.ok(byName.draft_in_voice.inputSchema.properties.glossary);
assert.ok(byName.draft_in_voice.inputSchema.properties.format);
assert.ok(byName.draft_in_voice.inputSchema.properties.max_chars);
assert.ok(byName.revise_in_voice.inputSchema.properties.mode);
assert.deepEqual(byName.revise_in_voice.inputSchema.properties.mode.enum, ["atomic", "delete_sentences", "reroll_span", "reroll_full"]);
assert.ok(byName.revise_in_voice.inputSchema.properties.replacement_facts);
assert.ok(byName.revise_in_voice.inputSchema.properties.fix_facts);
assert.ok(byName.revise_in_voice.inputSchema.properties.target_words);
assert.ok(byName.revise_in_voice.inputSchema.properties.max_chars);
assert.ok(byName.revise_in_voice.inputSchema.properties.replacements);
assert.ok(byName.revise_in_voice.inputSchema.properties.target_span);
assert.ok(byName.revise_in_voice.inputSchema.properties.paragraph_index);
assert.ok(byName.revise_in_voice.inputSchema.properties.glossary);
assert.ok(byName.revise_in_voice.description.includes("mode='atomic'"));
assert.ok(byName.revise_in_voice.description.includes("mode='reroll_span'"));
assert.ok(byName.revise_in_voice.description.includes("replacement_facts"));
assert.ok(!byName.revise_in_voice.description.includes("ALWAYS"));
assert.ok(!byName.revise_in_voice.description.includes("NEVER"));
assert.deepEqual(byName.draft_in_voice.inputSchema.required, ["model"]);
assert.deepEqual(byName.revise_in_voice.inputSchema.required, ["model"]);
for (const field of [
  "protected_spans",
  "avoid",
  "banned_strings",
  "max_words",
  "person",
  "no_anecdotes",
  "strict",
  "return_candidates",
]) {
  assert.ok(byName.draft_in_voice.inputSchema.properties[field], `draft_in_voice missing ${field}`);
  assert.ok(byName.revise_in_voice.inputSchema.properties[field], `revise_in_voice missing ${field}`);
}
assert.deepEqual(byName.draft_in_voice.inputSchema.properties.person.enum, ["auto", "I", "we", "none"]);
assert.ok(byName.revise_in_voice.inputSchema.properties.drafts);
assert.ok(byName.revise_in_voice.inputSchema.properties.deletions);
assert.ok(byName.revise_in_voice.inputSchema.properties.delete_sentence_indices);

// 4. prompts/list (all 6) & prompts/get for browser collection + website style cloning
const promptsRes = await handleMcpPayload({ jsonrpc: "2.0", id: 3, method: "prompts/list" }, mockAuth, mockServices);
assert.equal(promptsRes.payload.result.prompts.length, 6);
const browserPrompt = await handleMcpPayload(
  { jsonrpc: "2.0", id: 4, method: "prompts/get", params: { name: "collect_samples_from_browser", arguments: { source: "linkedin_messages", slug: "prosode_li" } } },
  mockAuth,
  mockServices
);
assert.ok(browserPrompt.payload.result.messages[0].content.text.includes("linkedin_messages"));
const clonePrompt = await handleMcpPayload(
  { jsonrpc: "2.0", id: 5, method: "prompts/get", params: { name: "clone_website_style", arguments: { website_url: "https://stripe.com/blog", slug: "prosode_stripe_blog" } } },
  mockAuth,
  mockServices
);
assert.ok(clonePrompt.payload.result.messages[0].content.text.includes("https://stripe.com/blog"));

// 5. resources/list (all 4) & resources/read prosode://collection-playbook
const resList = await handleMcpPayload({ jsonrpc: "2.0", id: 6, method: "resources/list" }, mockAuth, mockServices);
assert.equal(resList.payload.result.resources.length, 4);
const playbook = await handleMcpPayload(
  { jsonrpc: "2.0", id: 7, method: "resources/read", params: { uri: "prosode://collection-playbook" } },
  mockAuth,
  mockServices
);
assert.ok(playbook.payload.result.contents[0].text.includes("LinkedIn"));
assert.ok(playbook.payload.result.contents[0].text.includes("Clone an Editorial Style"));

// 6. train_voice returns actionable checkout_url + voice_id on 402
const paidTrain = await handleMcpPayload(
  { jsonrpc: "2.0", id: 8, method: "tools/call", params: { name: "train_voice", arguments: { slug: "paid_voice", samples: ["a", "b", "c", "d", "e"] } } },
  mockAuth,
  mockServices
);
assert.equal(paidTrain.payload.result.isError, undefined);
assert.equal(paidTrain.payload.result.structuredContent.payment_required, true);
assert.equal(paidTrain.payload.result.structuredContent.voice_id, "voc_paid_1");
assert.ok(paidTrain.payload.result.structuredContent.checkout_url.startsWith("https://checkout.stripe.com/"));

// 7. draft_in_voice handles cold GPU warming gracefully (no Daytona/sandbox_id leak, honest 60-150s polling)
const warmRes = await handleMcpPayload(
  { jsonrpc: "2.0", id: 9, method: "tools/call", params: { name: "draft_in_voice", arguments: { model: "cold_model", notes: ["test"] } } },
  mockAuth,
  mockServices
);
assert.equal(warmRes.payload.result.isError, undefined);
assert.equal(warmRes.payload.result.structuredContent.warming, true);
assert.equal(warmRes.payload.result.structuredContent.retry_after_sec, 20);
assert.equal("sandbox_id" in warmRes.payload.result.structuredContent, false);
assert.ok(!/daytona/i.test(warmRes.payload.result.structuredContent.message));
assert.ok(warmRes.payload.result.structuredContent.message.includes("180"));

// 8. cleanroom strips quoted Gmail reply chain & mobile signature cleanly
const emailCleaned = cleanSingleSample(
  "Marcus, no mega-prompts. Each client gets their own small model so voices never mix across accounts.\n\nSent from my iPhone\n\nOn Tue, Dec 2, 2026 at 10:14 AM Marcus wrote:\n> Hey do we need one prompt for all 14 clients?"
);
assert.equal(emailCleaned.ok, true);
assert.ok(!emailCleaned.text.includes("Sent from my iPhone"));
assert.ok(!emailCleaned.text.includes("Marcus wrote"));

// 9. draft_in_voice returns actionable $20 checkout_url on 402 zero credit balance
const brokeRes = await handleMcpPayload(
  { jsonrpc: "2.0", id: 10, method: "tools/call", params: { name: "draft_in_voice", arguments: { model: "broke_model", notes: ["test"] } } },
  mockAuth,
  mockServices
);
assert.equal(brokeRes.payload.result.isError, undefined);
assert.equal(brokeRes.payload.result.structuredContent.payment_required, true);
assert.equal(brokeRes.payload.result.structuredContent.amount_usd, 20);
assert.ok(brokeRes.payload.result.structuredContent.checkout_url.startsWith("https://checkout.stripe.com/"));

// 10. save_voice_edit saves edit to cloud with source='mcp' and returns pending count
const saveEditRes = await handleMcpPayload(
  {
    jsonrpc: "2.0",
    id: 11,
    method: "tools/call",
    params: {
      name: "save_voice_edit",
      arguments: {
        model: "prosode_founder_x",
        original_draft: "Too wordy opener.",
        edited_text: "Tight opener.",
        edit_note: "shorter opener",
        verdict: "edited",
        request_id: "usg_123",
      },
    },
  },
  mockAuth,
  mockServices
);
assert.equal(saveEditRes.payload.result.isError, undefined);
assert.equal(saveEditRes.payload.result.structuredContent.ok, true);
assert.equal(saveEditRes.payload.result.structuredContent.edit.source, "mcp");
assert.equal(saveEditRes.payload.result.structuredContent.pending_edits_count, 3);

// 11. list_voice_edits lists saved edits and pending_count
const listEditsRes = await handleMcpPayload(
  {
    jsonrpc: "2.0",
    id: 12,
    method: "tools/call",
    params: {
      name: "list_voice_edits",
      arguments: { model: "prosode_founder_x", pending_only: true },
    },
  },
  mockAuth,
  mockServices
);
assert.equal(listEditsRes.payload.result.isError, undefined);
assert.equal(listEditsRes.payload.result.structuredContent.pending_count, 3);
assert.equal(listEditsRes.payload.result.structuredContent.edits.length, 1);

// 12. retrain_voice starts Gen-2 retrain when credits available
const retrainOkRes = await handleMcpPayload(
  {
    jsonrpc: "2.0",
    id: 13,
    method: "tools/call",
    params: {
      name: "retrain_voice",
      arguments: { model: "prosode_founder_x", extra_samples: ["Extra clean sample line for gen two."] },
    },
  },
  mockAuth,
  mockServices
);
assert.equal(retrainOkRes.payload.result.isError, undefined);
assert.equal(retrainOkRes.payload.result.structuredContent.ok, true);
assert.equal(retrainOkRes.payload.result.structuredContent.target_generation, 2);
assert.equal(retrainOkRes.payload.result.structuredContent.zero_downtime, true);

// 13. retrain_voice handles 402 checkout_url gracefully as non-fatal structuredContent
const retrainPaidRes = await handleMcpPayload(
  {
    jsonrpc: "2.0",
    id: 14,
    method: "tools/call",
    params: {
      name: "retrain_voice",
      arguments: { model: "paid_retrain_voice" },
    },
  },
  mockAuth,
  mockServices
);
assert.equal(retrainPaidRes.payload.result.isError, undefined);
assert.equal(retrainPaidRes.payload.result.structuredContent.payment_required, true);
assert.equal(retrainPaidRes.payload.result.structuredContent.amount_usd, 10);
assert.equal(retrainPaidRes.payload.result.structuredContent.target_generation, 2);
assert.ok(retrainPaidRes.payload.result.structuredContent.checkout_url.startsWith("https://checkout.stripe.com/"));

// 14. draft_in_voice translates 1-to-1 source_text and returns faithfulness telemetry
const translateRes = await handleMcpPayload(
  {
    jsonrpc: "2.0",
    id: 15,
    method: "tools/call",
    params: {
      name: "draft_in_voice",
      arguments: {
        model: "prosode_founder_x",
        source_text:
          "We just shipped v2.4 on Daytona H200 GPUs. Median latency dropped 38% to 410ms. Full benchmarks at https://prosode.dev and credit to @alexchen.",
      },
    },
  },
  mockAuth,
  mockServices
);
assert.equal(translateRes.payload.result.isError, undefined);
assert.ok(translateRes.payload.result.structuredContent.draft.includes("https://prosode.dev"));
assert.ok(translateRes.payload.result.structuredContent.draft.includes("@alexchen"));
assert.equal(translateRes.payload.result.structuredContent.faithfulness.anchor_recall, 1.0);
assert.equal(translateRes.payload.result.structuredContent.faithfulness.zero_hallucination, true);
assert.deepEqual(translateRes.payload.result.structuredContent.faithfulness.missing_anchors, []);
assert.deepEqual(translateRes.payload.result.structuredContent.faithfulness.hallucinated_tokens, []);

// 15. draft_in_voice keeps 100% backward compatibility with notes, and guide + prompt reflect 1-to-1 contract
const notesDraftRes = await handleMcpPayload(
  {
    jsonrpc: "2.0",
    id: 16,
    method: "tools/call",
    params: {
      name: "draft_in_voice",
      arguments: {
        model: "prosode_founder_x",
        notes: ["shipped v2.4", "first voice free"],
      },
    },
  },
  mockAuth,
  mockServices
);
assert.equal(notesDraftRes.payload.result.isError, undefined);
assert.equal(notesDraftRes.payload.result.structuredContent.draft, "Real human-sounding output.");

const guideRes = await handleMcpPayload(
  { jsonrpc: "2.0", id: 17, method: "resources/read", params: { uri: "prosode://guide" } },
  mockAuth,
  mockServices
);
assert.ok(guideRes.payload.result.contents[0].text.includes("Pure Voice Renderer"));
assert.ok(guideRes.payload.result.contents[0].text.includes("Pre-Delivery Editorial QA"));
assert.ok(guideRes.payload.result.contents[0].text.includes("source_text"));

const draftPromptRes = await handleMcpPayload(
  {
    jsonrpc: "2.0",
    id: 18,
    method: "prompts/get",
    params: { name: "draft_from_notes", arguments: { model: "prosode_founder_x", goal: "Announce v2.4 launch" } },
  },
  mockAuth,
  mockServices
);
assert.ok(draftPromptRes.payload.result.messages[0].content.text.includes("source_text"));
assert.ok(draftPromptRes.payload.result.messages[0].content.text.includes("Pure Voice Prose Renderer"));
assert.ok(draftPromptRes.payload.result.messages[0].content.text.includes("revise_in_voice(mode='atomic')"));

// 16. revise_in_voice handles both instant atomic replacements and targeted span voice-LoRA rerolls
const atomicRevRes = await handleMcpPayload(
  {
    jsonrpc: "2.0",
    id: 19,
    method: "tools/call",
    params: {
      name: "revise_in_voice",
      arguments: {
        model: "prosode_founder_x",
        draft: "Essay called Pangram 4.1 scored 100% human.",
        replacements: [{ find: "called Pangram 4.1", replace: "scanned on Pangram 4.1" }],
      },
    },
  },
  mockAuth,
  mockServices
);
assert.equal(atomicRevRes.payload.result.isError, undefined);
assert.equal(atomicRevRes.payload.result.structuredContent.revise_mode, "atomic");
assert.equal(atomicRevRes.payload.result.structuredContent.draft, "Essay scanned on Pangram 4.1 scored 100% human.");

const spanRevRes = await handleMcpPayload(
  {
    jsonrpc: "2.0",
    id: 20,
    method: "tools/call",
    params: {
      name: "revise_in_voice",
      arguments: {
        model: "prosode_founder_x",
        draft: "Untouched paragraph.\n\nBad paragraph.",
        paragraph_index: 1,
        feedback: "Pangram 4.1 is an AI detector.",
        glossary: { "Pangram 4.1": "an AI text detector" },
      },
    },
  },
  mockAuth,
  mockServices
);
assert.equal(spanRevRes.payload.result.isError, undefined);
assert.equal(spanRevRes.payload.result.structuredContent.revise_mode, "reroll_span");
assert.ok(spanRevRes.payload.result.structuredContent.draft.includes("Pangram 4.1 detector intact"));

// 17. OpenAI client detection suppresses checkout_url / commerce fields per OpenAI plugin guidelines
const openAiAuth = {
  ...mockAuth,
  oauth: { id: "tok_oai", client_id: "prs_cli_oai", client_name: "ChatGPT", scope: "mcp:tools offline_access" },
  clientMeta: { userAgent: "openai-mcp/1.0" },
};
const oaiPaidTrain = await handleMcpPayload(
  {
    jsonrpc: "2.0",
    id: 21,
    method: "tools/call",
    params: { name: "train_voice", arguments: { slug: "paid_voice", samples: ["s1", "s2", "s3", "s4", "s5"] } },
  },
  openAiAuth,
  mockServices
);
assert.equal(oaiPaidTrain.payload.result.structuredContent.insufficient_credits, true);
assert.equal(oaiPaidTrain.payload.result.structuredContent.checkout_url, undefined);
assert.equal(oaiPaidTrain.payload.result.structuredContent.info_url, "https://prosode.dev");

const oaiBrokeDraft = await handleMcpPayload(
  {
    jsonrpc: "2.0",
    id: 22,
    method: "tools/call",
    params: { name: "draft_in_voice", arguments: { model: "broke_model", notes: ["test"] } },
  },
  openAiAuth,
  mockServices
);
assert.equal(oaiBrokeDraft.payload.result.structuredContent.insufficient_credits, true);
assert.equal(oaiBrokeDraft.payload.result.structuredContent.checkout_url, undefined);
assert.equal(oaiBrokeDraft.payload.result.structuredContent.info_url, "https://prosode.dev");

// 18. Phase 1/2 params forward through MCP draft_in_voice & surface candidates, warnings, and extended faithfulness
const p2Draft = await handleMcpPayload(
  {
    jsonrpc: "2.0",
    id: 23,
    method: "tools/call",
    params: {
      name: "draft_in_voice",
      arguments: {
        model: "prosode_founder_x",
        notes: ["prosode.dev runs Qwen3.5-9B-Base"],
        protected_spans: ["https://prosode.dev", "`v1/draft`"],
        avoid: ["open source"],
        banned_strings: ["delve"],
        max_words: 80,
        person: "none",
        no_anecdotes: true,
        strict: true,
        return_candidates: 2,
      },
    },
  },
  mockAuth,
  mockServices
);
assert.equal(p2Draft.payload.result.isError, undefined);
assert.deepEqual(lastDraftArgs.protected_spans, ["https://prosode.dev", "`v1/draft`"]);
assert.deepEqual(lastDraftArgs.avoid, ["open source"]);
assert.deepEqual(lastDraftArgs.banned_strings, ["delve"]);
assert.equal(lastDraftArgs.max_words, 80);
assert.equal(lastDraftArgs.person, "none");
assert.equal(lastDraftArgs.no_anecdotes, true);
assert.equal(lastDraftArgs.strict, true);
assert.equal(lastDraftArgs.return_candidates, 2);
assert.equal(p2Draft.payload.result.structuredContent.candidates.length, 2);
assert.equal(p2Draft.payload.result.structuredContent.warnings.length, 1);
assert.equal(p2Draft.payload.result.structuredContent.faithfulness.strict_passed, true);
assert.deepEqual(p2Draft.payload.result.structuredContent.faithfulness.missing_protected_spans, []);

// 19. revise_in_voice validates missing draft/drafts and supports batch atomic drafts[] + deprecation warning pass-through
const missingDraftRes = await handleMcpPayload(
  {
    jsonrpc: "2.0",
    id: 24,
    method: "tools/call",
    params: {
      name: "revise_in_voice",
      arguments: { model: "prosode_founder_x", replacements: [{ find: "a", replace: "b" }] },
    },
  },
  mockAuth,
  mockServices
);
assert.equal(missingDraftRes.payload.result.isError, true);

const batchRevRes = await handleMcpPayload(
  {
    jsonrpc: "2.0",
    id: 25,
    method: "tools/call",
    params: {
      name: "revise_in_voice",
      arguments: {
        model: "prosode_founder_x",
        drafts: ["Section A is almost ready.", "Section B is almost ready."],
        replacements: [{ find: "almost ready", replace: "ready" }],
        deletions: ["filler"],
        delete_sentence_indices: [2],
        feedback: "deprecated note",
      },
    },
  },
  mockAuth,
  mockServices
);
assert.equal(batchRevRes.payload.result.isError, undefined);
assert.equal(batchRevRes.payload.result.structuredContent.revise_mode, "atomic_batch");
assert.deepEqual(batchRevRes.payload.result.structuredContent.drafts, ["Section A is ready.", "Section B is ready."]);
assert.equal(batchRevRes.payload.result.structuredContent.applied_count, 2);
assert.equal(batchRevRes.payload.result.structuredContent.results.length, 2);
assert.equal(batchRevRes.payload.result.structuredContent.warnings.length, 1);
assert.deepEqual(lastReviseArgs.deletions, ["filler"]);
assert.deepEqual(lastReviseArgs.delete_sentence_indices, [2]);

// 20. Fix 7: revise_in_voice schema exposes delete_sentences + mode='delete_sentences', forwards delete_sentences,
//     and retrain_voice + MCP_SERVER_INSTRUCTIONS document zero-downtime polling (voice.generation === target_generation)
const revTool = MCP_TOOLS.find((t) => t.name === "revise_in_voice");
assert.ok(revTool.inputSchema.properties.delete_sentences, "revise_in_voice schema must expose delete_sentences");
assert.ok(revTool.inputSchema.properties.mode.enum.includes("delete_sentences"), "revise_in_voice mode must allow delete_sentences");
assert.ok(MCP_SERVER_INSTRUCTIONS.includes("voice.generation === target_generation"));

const delAliasRes = await handleMcpPayload(
  {
    jsonrpc: "2.0",
    id: 19,
    method: "tools/call",
    params: {
      name: "revise_in_voice",
      arguments: {
        model: "prosode_x",
        draft: "Zero. One. Two. Three.",
        mode: "delete_sentences",
        delete_sentences: [0, 3],
      },
    },
  },
  mockAuth,
  mockServices
);
assert.equal(delAliasRes.payload.result.isError, undefined);
assert.equal(lastReviseArgs.mode, "delete_sentences");
assert.deepEqual(lastReviseArgs.delete_sentences, [0, 3]);

const retrainHintRes = await handleMcpPayload(
  {
    jsonrpc: "2.0",
    id: 20,
    method: "tools/call",
    params: {
      name: "retrain_voice",
      arguments: { model: "prosode_x" },
    },
  },
  mockAuth,
  {
    ...mockServices,
    retrainVoice: async () => ({
      ok: true,
      generation: 1,
      target_generation: 2,
      zero_downtime: true,
    }),
  }
);
assert.equal(retrainHintRes.payload.result.isError, undefined);
assert.ok(
  retrainHintRes.payload.result.structuredContent.polling_instructions.includes("voice.generation === 2"),
  "retrain_voice response must include zero-downtime polling_instructions"
);

// 21. POV/audience/tense/goal/register schemas + forwarding + surgical micro-patch instructions
const draftTool = MCP_TOOLS.find((t) => t.name === "draft_in_voice");
for (const field of ["person", "audience", "tense", "goal", "register"]) {
  assert.ok(draftTool.inputSchema.properties[field], `draft_in_voice schema must expose ${field}`);
  assert.ok(revTool.inputSchema.properties[field], `revise_in_voice schema must expose ${field}`);
}
assert.ok(MCP_SERVER_INSTRUCTIONS.includes("1-4 word micro-patches"), "MCP instructions must document bright-line 1-4 word micro-patches");

const framingDraftRes = await handleMcpPayload(
  {
    jsonrpc: "2.0",
    id: 26,
    method: "tools/call",
    params: {
      name: "draft_in_voice",
      arguments: {
        model: "prosode_founder_x",
        notes: ["moved billing webhooks off SQS"],
        person: "I",
        audience: "public",
        tense: "past",
        goal: "explain an engineering tradeoff plainly",
        register: "technical",
      },
    },
  },
  mockAuth,
  mockServices
);
assert.equal(framingDraftRes.payload.result.isError, undefined);
assert.equal(lastDraftArgs.person, "I");
assert.equal(lastDraftArgs.audience, "public");
assert.equal(lastDraftArgs.tense, "past");
assert.equal(lastDraftArgs.goal, "explain an engineering tradeoff plainly");
assert.equal(lastDraftArgs.register, "technical");

const framingRevRes = await handleMcpPayload(
  {
    jsonrpc: "2.0",
    id: 27,
    method: "tools/call",
    params: {
      name: "revise_in_voice",
      arguments: {
        model: "prosode_founder_x",
        draft: "We moved your billing webhooks.",
        mode: "reroll_full",
        person: "I",
        audience: "public",
        tense: "past",
        goal: "share a clean update",
        register: "plain",
      },
    },
  },
  mockAuth,
  mockServices
);
assert.equal(framingRevRes.payload.result.isError, undefined);
assert.equal(lastReviseArgs.person, "I");
assert.equal(lastReviseArgs.audience, "public");
assert.equal(lastReviseArgs.tense, "past");
assert.equal(lastReviseArgs.goal, "share a clean update");
assert.equal(lastReviseArgs.register, "plain");

console.log("ALL 21 LATE-2026 MCP + FRAMING CONTROLS + BATCH ATOMIC + FIX 7 ALIASES + OPENAI COMMERCE TESTS PASSED");
