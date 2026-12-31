"""Unit tests for Phase 1 decoding tail, deterministic craft/repetition/filler/length scorers, and reroll_span fixes."""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

GPU_DIR = Path(__file__).resolve().parent
if str(GPU_DIR) not in sys.path:
    sys.path.insert(0, str(GPU_DIR))

import cleanroom  # noqa: E402
import daytona_infer_server  # noqa: E402


# ------------------------------------------------------------------------------
# 1. Tuned Decoding Tail & frequency_penalty Propagation
# ------------------------------------------------------------------------------


def test_default_decode_config_phase1_values() -> None:
    cfg = cleanroom.DEFAULT_DECODE_CONFIG
    assert cfg["temperature"] == pytest.approx(0.88)
    assert cfg["min_p"] == pytest.approx(0.045)
    assert cfg["repetition_penalty"] == pytest.approx(1.03)
    assert cfg["frequency_penalty"] == pytest.approx(0.04)
    assert cfg["damp_strength"] == 0.0  # Law 4: NO AntiPeak


def test_build_vllm_sampling_params_msgspec_struct_and_frequency_penalty(monkeypatch: pytest.MonkeyPatch) -> None:
    # Simulate vLLM 0.21.0 msgspec.Struct: __init__ has opaque (*args, **kwargs), fields live in __struct_fields__!
    class _FakeMsgspecStructSP:
        __struct_fields__ = (
            "n",
            "temperature",
            "min_p",
            "repetition_penalty",
            "frequency_penalty",
            "max_tokens",
            "stop",
            "bad_words",
            "logit_bias",
            "logprobs",
        )

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.kwargs = dict(kwargs)

    fake_vllm = ModuleType("vllm")
    fake_vllm.SamplingParams = _FakeMsgspecStructSP  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)

    eng = daytona_infer_server.DaytonaInferenceEngine(preferred_backend="vllm")
    sp = eng._build_vllm_sampling_params(
        max_tokens=256,
        temperature=0.88,
        min_p=0.045,
        repetition_penalty=1.03,
        frequency_penalty=0.04,
        num_candidates=4,
        stop_sequences=["\n\nVoice:"],
    )
    assert sp.kwargs["frequency_penalty"] == pytest.approx(0.04)
    assert sp.kwargs["temperature"] == pytest.approx(0.88)
    assert sp.kwargs["min_p"] == pytest.approx(0.045)
    assert sp.kwargs["repetition_penalty"] == pytest.approx(1.03)
    assert sp.kwargs["bad_words"] == cleanroom.ZERO_TELL_PUNCT_BAD_WORDS
    assert sp.kwargs["logprobs"] == 0
    assert sp.kwargs["stop"] == ["\n\nVoice:"]

    # Also verify graceful fallback when SamplingParams declares neither __struct_fields__ nor frequency_penalty
    class _FakeSPNoFreq:
        def __init__(
            self,
            *,
            n: int = 1,
            temperature: float = 1.0,
            min_p: float = 0.0,
            repetition_penalty: float = 1.0,
            max_tokens: int = 128,
        ) -> None:
            self.kwargs = {
                "n": n,
                "temperature": temperature,
                "min_p": min_p,
                "repetition_penalty": repetition_penalty,
                "max_tokens": max_tokens,
            }

    fake_vllm.SamplingParams = _FakeSPNoFreq  # type: ignore[attr-defined]
    sp2 = eng._build_vllm_sampling_params(
        max_tokens=200,
        temperature=0.88,
        min_p=0.045,
        repetition_penalty=1.03,
        frequency_penalty=0.04,
        num_candidates=2,
    )
    assert "frequency_penalty" not in sp2.kwargs


def test_heavy_two_phase_keeps_think_separate_from_frequency_penalty(monkeypatch: pytest.MonkeyPatch) -> None:
    seen_sps: list[dict[str, Any]] = []

    class _FakeSP:
        def __init__(
            self,
            *,
            n: int = 1,
            temperature: float = 1.0,
            top_p: float = 1.0,
            min_p: float = 0.0,
            repetition_penalty: float = 1.0,
            frequency_penalty: float = 0.0,
            max_tokens: int = 128,
            stop: list[str] | None = None,
            stop_token_ids: list[int] | None = None,
            include_stop_str_in_output: bool = False,
            seed: int | None = None,
            bad_words: list[str] | None = None,
            logit_bias: dict[int, float] | None = None,
            logprobs: int | None = None,
        ) -> None:
            self.kwargs = {
                "n": n,
                "temperature": temperature,
                "top_p": top_p,
                "min_p": min_p,
                "repetition_penalty": repetition_penalty,
                "frequency_penalty": frequency_penalty,
                "max_tokens": max_tokens,
                "stop": stop,
                "seed": seed,
            }
            seen_sps.append(self.kwargs)

    fake_vllm = ModuleType("vllm")
    fake_vllm.SamplingParams = _FakeSP  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)

    class _FakeEngine:
        async def generate(self, prompt_s: str, sp_obj: Any, request_id: str, lora_request: Any = None):
            if request_id.startswith("prosode_hv_t_"):
                yield SimpleNamespace(
                    prompt_token_ids=[1, 2, 3],
                    outputs=[
                        SimpleNamespace(index=0, text="Plan A", token_ids=[10, 11]),
                        SimpleNamespace(index=1, text="Plan B", token_ids=[12, 13]),
                    ],
                )
            else:
                yield SimpleNamespace(
                    prompt_token_ids=[1, 2, 3, 4],
                    outputs=[
                        SimpleNamespace(
                            index=0,
                            text="Clean prose output from phase two.",
                            token_ids=list(range(12)),
                            cumulative_logprob=-30.0,
                        )
                    ],
                )

    eng = daytona_infer_server.DaytonaInferenceEngine(preferred_backend="vllm")
    eng.vllm_engine = _FakeEngine()
    eng.heavy_mode = True

    cands, pt, ct, ppls, r_tok, p_tok = asyncio.run(
        eng._run_heavy_two_phase_generation(
            heavy_prompt="<think>\n",
            budget_info={"prompt_tokens_est": 20},
            voice_id="v1",
            adapter_dir=None,
            adapter_key=None,
            adapter_url=None,
            prose_max_tokens=220,
            temperature=0.88,
            min_p=0.05,
            repetition_penalty=1.07,
            frequency_penalty=0.18,
            num_candidates=2,
        )
    )
    assert len(cands) == 2
    assert r_tok == 4 and p_tok == 24
    # Index 0 is Phase-1 <think>: frequency_penalty must remain untouched (0.0 default, not 0.18)
    assert seen_sps[0]["stop"] == ["</think>"]
    assert seen_sps[0]["frequency_penalty"] == 0.0
    # Indices 1..2 are Phase-2 prose: must receive frequency_penalty=0.18
    assert len(seen_sps) == 3
    assert seen_sps[1]["frequency_penalty"] == pytest.approx(0.18)
    assert seen_sps[2]["frequency_penalty"] == pytest.approx(0.18)


def test_pydantic_request_models_accept_frequency_penalty() -> None:
    if daytona_infer_server.InferRequest is Any:
        pytest.skip("pydantic not installed")
    req_def = daytona_infer_server.InferRequest(source_text="Ship fast.")
    assert req_def.temperature == pytest.approx(0.88)
    assert req_def.min_p == pytest.approx(0.045)
    assert req_def.repetition_penalty == pytest.approx(1.03)
    assert req_def.frequency_penalty == pytest.approx(0.04)

    req_custom = daytona_infer_server.InferRequest(source_text="Ship fast.", frequency_penalty=0.25)
    assert req_custom.frequency_penalty == pytest.approx(0.25)

    rev_def = daytona_infer_server.ReviseRequest(draft="Ship fast.")
    assert rev_def.frequency_penalty == pytest.approx(0.04)
    rev_custom = daytona_infer_server.ReviseRequest(draft="Ship fast.", frequency_penalty=0.0)
    assert rev_custom.frequency_penalty == pytest.approx(0.0)


# ------------------------------------------------------------------------------
# 2. Local Repetition, Cross-Sentence Duplication, Filler Bloat & Broken Grammar
# ------------------------------------------------------------------------------


def test_local_repetition_discourse_adverbs_and_stem_tautology() -> None:
    cost_instead, tags_instead = cleanroom.detect_local_repetition(
        "Instead, the small crew shipped a flat billing cache instead."
    )
    assert 0.0 < cost_instead <= 5.0
    assert "local_repetition:instead" in tags_instead

    cost_also, tags_also = cleanroom.detect_local_repetition(
        "We also benchmarked latency and also audited memory growth."
    )
    assert 0.0 < cost_also <= 5.0
    assert "local_repetition:also" in tags_also

    cost_however, tags_however = cleanroom.detect_local_repetition(
        "However, the rollout held steady, however tight the schedule looked."
    )
    assert 0.0 < cost_however <= 5.0
    assert "local_repetition:however" in tags_however

    cost_taut, tags_taut = cleanroom.detect_local_repetition(
        "The lab sparked explosive creative explosions across the whole studio."
    )
    assert 0.0 < cost_taut <= 5.0
    assert any(t.startswith("local_repetition:explos") for t in tags_taut)

    # Repeated list filler ("and so on" >= 2x)
    cost_list, tags_list = cleanroom.detect_local_repetition(
        "We tested queues, caches, and so on, then alerts, retries, and so on."
    )
    assert 0.0 < cost_list <= 5.0
    assert "local_repetition:and_so_on" in tags_list

    # Repeated source/topic nouns must incur ZERO local-repetition penalty!
    cost_topic, tags_topic = cleanroom.detect_local_repetition(
        "The sensor reads the pressure. Low pressure shuts the valve. High pressure opens it.",
        source_text="The sensor monitors pressure to control the valve.",
    )
    assert cost_topic == 0.0 and tags_topic == []

    # Normal singular/plural ('application' / 'applications') must NOT false-trigger
    cost_pl, tags_pl = cleanroom.detect_local_repetition(
        "We reviewed thousands of applications before updating our application form."
    )
    assert cost_pl == 0.0 and tags_pl == []

    # Clean prose should get zero local repetition penalty
    cost_clean, tags_clean = cleanroom.detect_local_repetition(
        "Small teams patch production bugs in twenty minutes while big committees spend two days scheduling triage calls."
    )
    assert cost_clean == 0.0
    assert tags_clean == []

    # Non-English prose (French/German/Japanese) must be strictly bypassed (0 penalty)
    for non_en in (
        "Nous avons aussi mesure la latence et aussi verifie les journaux cette semaine.",
        "Wir haben auch die Latenz gemessen und auch den Speicher geprueft.",
    ):
        c_ne, t_ne = cleanroom.detect_local_repetition(non_en)
        assert c_ne == 0.0 and t_ne == []

    # Candidate selection prefers clean phrasing over local echo / tautology
    src = "- Small studio triggered major burst of creative work in 2026\n- Switched to flat billing instead of per-seat tiers"
    bad_cand = (
        "Instead, the small studio moved to flat billing instead in 2026, "
        "sparking explosive creative explosions across every release."
    )
    good_cand = (
        "In 2026, the small studio dropped per-seat tiers for flat billing, "
        "opening up a sharp surge of fresh work across every release."
    )
    sel = cleanroom.select_best_translation_candidate([bad_cand, good_cand], source_text=src)
    assert sel["chosen_index"] == 1
    assert any(v.startswith("local_repetition:") for v in sel["all_scores"][0]["violations"])
    assert not any(v.startswith("local_repetition:") for v in sel["all_scores"][1]["violations"])


def test_cross_sentence_duplication_across_paragraphs() -> None:
    # Near-verbatim full-sentence duplication (>=0.80 Jaccard) across paragraphs is caught,
    # even when paragraphs as a whole are distinct (has_duplicate_paragraphs at >=0.85 returns False)!
    dup_exact_sent = (
        "The migration cut cold start latency by 40 percent across Europe. "
        "Operators kept the old Postgres cluster online during the cutover.\n\n"
        "Billing stayed flat at $20 per month for every workspace. "
        "The migration cut cold start latency by 40 percent across Europe."
    )
    assert cleanroom.has_duplicate_paragraphs(dup_exact_sent) is False
    assert cleanroom.has_duplicate_sentences(dup_exact_sent) is True

    # Near-verbatim reordered sentence (>=0.80 Jaccard) is caught
    dup_jacc = (
        "Every billing worker checks retry queues before closing database connections.\n\n"
        "Before closing database connections, every billing worker checks retry queues."
    )
    assert cleanroom.has_duplicate_sentences(dup_jacc) is True

    # Parallel clauses sharing prepositional boilerplate MUST incur ZERO duplicate-sentence penalty!
    parallel_clauses = "At the end of the trial, sales rose. At the end of the year, profits fell."
    assert cleanroom.has_duplicate_sentences(parallel_clauses) is False

    # Legitimate human essay argument phrase reuse (only a shared 5-word phrase in different sentences)
    # must NOT be falsely penalized on standalone drafts!
    human_reversal = (
        "Most founders think the hard part of building software is shipping the first release quickly. "
        "Later they realize the hard part of building software is maintaining clean abstractions over five years."
    )
    assert cleanroom.has_duplicate_sentences(human_reversal) is False

    clean_multi = (
        "The migration cut cold start latency by 40 percent across Europe. "
        "Operators kept the old Postgres cluster online during the cutover.\n\n"
        "Billing stayed flat at $20 per month for every workspace while support tickets dropped."
    )
    assert cleanroom.has_duplicate_sentences(clean_multi) is False

    src = "- Migration cut cold start latency by 40% across Europe\n- Old Postgres cluster stayed online during cutover\n- Flat billing at $20 per month"
    sel = cleanroom.select_best_translation_candidate([dup_exact_sent, clean_multi], source_text=src)
    assert sel["chosen_index"] == 1
    assert "duplicate_sentence" in sel["all_scores"][0]["violations"]
    assert sel["all_scores"][0]["passed_all"] is False
    assert "duplicate_sentence" not in sel["all_scores"][1]["violations"]


def test_filler_bloat_and_expanded_broken_grammar() -> None:
    # Local filler clustering (>=3 same filler in window) + stacked deadwood phrases absent from source
    # Penalty MUST stay capped <= 5.0 pts so it never overrides faithfulness!
    src = "- Cache layer cuts query latency to 12 ms\n- Team removed manual lock files"
    bloated = (
        "When it comes to the fact that the cache layer cuts query latency to 12 ms, "
        "it is worth noting that the team actually removed manual lock files, "
        "actually simplified config, and actually cleared stale sockets "
        "in order to keep deploys clean at the end of the day."
    )
    crisp = (
        "The cache layer brings query latency down to 12 ms, "
        "and the team stripped out manual lock files across the deployment."
    )
    f_cost, f_tags = cleanroom.detect_filler_bloat(bloated, source_text=src)
    assert 0.0 < f_cost <= 5.0
    assert "filler_bloat:the_fact_that" in f_tags
    assert "filler_bloat:in_order_to" in f_tags
    assert "filler_bloat:worth_noting" in f_tags
    assert "filler_bloat:at_the_end_of_the_day" in f_tags
    assert "filler_bloat:when_it_comes_to" in f_tags
    assert any(t.startswith("filler_bloat:cluster(") for t in f_tags)

    # Single natural uses of "just", "very", "really", or a single "in order to" must NEVER be penalized!
    natural_human = (
        "We just moved dead-letter jobs onto SQLite shards in order to cut p99 latency. "
        "It was a very clean fix and really helped the on-call crew sleep."
    )
    c_nat, t_nat = cleanroom.detect_filler_bloat(natural_human, source_text=src)
    assert c_nat == 0.0 and t_nat == []

    # Also test paired "on the one hand ... on the other" and "well aware of the phenomenon"
    cost_paired, tags_paired = cleanroom.detect_filler_bloat(
        "Engineers are well aware of the phenomenon. On the one hand queues stay short, on the other hand retries spike.",
        source_text="Queues stay short while retries spike.",
    )
    assert 0.0 < cost_paired <= 5.0
    assert "filler_bloat:on_the_one_hand" in tags_paired
    assert "filler_bloat:well_aware_phenomenon" in tags_paired

    # Phrases explicitly present in source_text must NOT be penalized
    c_src_present, t_src_present = cleanroom.detect_filler_bloat(
        "It is worth noting that we kept the check in order to verify query latency.",
        source_text="It is worth noting that we kept the check in order to verify query latency.",
    )
    assert c_src_present == 0.0
    assert t_src_present == []

    sel = cleanroom.select_best_translation_candidate([bloated, crisp], source_text=src)
    assert sel["chosen_index"] == 1
    assert any(v.startswith("filler_bloat:") for v in sel["all_scores"][0]["violations"])

    # Expanded broken_grammar checks
    for bad_txt in (
        "The queue tries to hand them over to the other worker pool.",
        "Traffic routed to into the backup region.",
        "We built a script for to restart the daemon.",
        "The size of of the index grew overnight.",
        "Check the the primary shard before failing over.",
        "They added a a lightweight proxy in front.",
        "Workers kept polling cache cache on startup.",
    ):
        ok, viols, _ = cleanroom.editorial_slop_gate(bad_txt, min_words=4)
        assert not ok and "broken_grammar" in viols, f"Expected broken_grammar for: {bad_txt}"

    # Valid English "had had" / "that that" must NOT false-trigger broken_grammar
    ok_valid, viols_valid, _ = cleanroom.editorial_slop_gate(
        "She knew that that patch had had enough review before launch.",
        min_words=4,
    )
    assert "broken_grammar" not in viols_valid


def test_build_prompt_respects_target_length_without_contradictory_shorter_clause() -> None:
    prompt = cleanroom.build_prompt(
        facts="- Small team cut latency to 12 ms\n- Removed manual lock files",
        voice="Clear Informative Editorial",
        target_words=200,
        fmt="prose",
    )
    assert "(~200 words)" in prompt
    assert "same length or shorter than the facts" not in prompt.lower()


def test_empirical_false_positive_rate_under_2pct_on_real_human_corpora() -> None:
    import json
    import re

    repo_root = GPU_DIR.parent
    bg_pat = next(pat for name, pat in cleanroom.STRUCTURAL_PATTERNS if name == "broken_grammar")
    bg_re = re.compile(bg_pat, re.IGNORECASE | re.MULTILINE)

    corpora = [
        repo_root / "data" / "famous_voices" / "clear_essay.jsonl",
        repo_root / "data" / "rebake_clean" / "jordan_essays_gen3.jsonl",
    ]
    checked = 0
    for path in corpora:
        if not path.is_file():
            continue
        texts = []
        for ln in path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            obj = json.loads(ln)
            txt = (obj.get("text") or obj.get("content") or "").strip()
            if txt:
                texts.append(txt)
        if not texts:
            continue
        checked += 1
        n = len(texts)
        dup_fp = sum(1 for t in texts if cleanroom.has_duplicate_sentences(t)) / n
        loc_fp = sum(1 for t in texts if cleanroom.detect_local_repetition(t)[0] > 0) / n
        fil_fp = sum(1 for t in texts if cleanroom.detect_filler_bloat(t)[0] > 0) / n
        bg_fp = sum(1 for t in texts if bg_re.search(t)) / n
        assert dup_fp < 0.02, f"{path.name}: dup_sentences FP {dup_fp:.3f} >= 0.02"
        assert loc_fp < 0.02, f"{path.name}: local_rep FP {loc_fp:.3f} >= 0.02"
        assert fil_fp < 0.02, f"{path.name}: filler_bloat FP {fil_fp:.3f} >= 0.02"
        assert bg_fp < 0.02, f"{path.name}: broken_grammar FP {bg_fp:.3f} >= 0.02"
    if checked == 0:
        # Public repo checkouts do not bundle private reference corpora; verify zero false positives on clean human prose
        sample_passages = [
            "We cut billing retries from 12 to 3 last Tuesday and watched P95 queue lag drop from 840ms to 31ms.",
            "Most founders rewrite their landing page four times before asking five paying users why they signed up.",
            "After six months running Postgres on a single box, we moved read traffic to a replica and freed half the CPU.",
        ]
        for t in sample_passages:
            assert not cleanroom.has_duplicate_sentences(t)
            assert cleanroom.detect_local_repetition(t)[0] == 0
            assert cleanroom.detect_filler_bloat(t)[0] == 0
            assert not bg_re.search(t)


# ------------------------------------------------------------------------------
# 3. Tighter Under-Length Fidelity & Softened Non-Strict NLI Bridge Penalty
# ------------------------------------------------------------------------------


def test_tighter_under_length_scoring_below_078_and_062() -> None:
    src = (
        "- Quarterly engineering postmortem covering Q4 2026 queue reliability\n"
        "- Primary Redis cluster hit 94% memory after a retry storm\n"
        "- Team moved dead-letter jobs to SQLite shards and cut p99 latency to 38 ms\n"
        "- Alert noise dropped by 60% after adding per-tenant backpressure caps"
    )
    # Half-length (~95w on target_words=200 -> r=0.475)
    short_half = (
        "During Q4 2026, our primary Redis cluster hit 94% memory after a retry storm woke the on-call rotation. "
        "The crew moved dead-letter jobs onto local SQLite shards, pulling p99 latency down to 38 ms under normal load. "
        "We then shipped per-tenant backpressure caps at the gateway so one noisy tenant could not fill the shared queue again. "
        "Within two weeks, alert noise dropped by 60%, closing out the quarterly engineering postmortem without extra hardware spend or manual intervention across our production clusters."
    )
    # Near-target (~182w on target_words=200 -> r=0.91)
    full_target = (
        "Our Q4 2026 quarterly engineering postmortem focused on queue reliability after a noisy weekend incident. "
        "A retry storm pushed the primary Redis cluster to 94% memory before automated alerts woke the on-call engineer. "
        "Once we traced the spike to stalled webhooks piling up inside the same keyspace, the root cause became obvious.\n\n"
        "Rather than throwing larger instances at the problem, we pulled dead-letter jobs off Redis and routed them onto local SQLite shards. "
        "That split freed memory right away and brought p99 latency down to 38 ms under peak morning traffic. "
        "Nothing else in the intake pipeline had to change, so downstream consumers kept draining messages without pausing or dropping events.\n\n"
        "To stop a single noisy account from repeating the outage, we added per-tenant backpressure caps at the edge gateway. "
        "Within two weeks, alert noise dropped by 60%, giving the infrastructure crew room to finish planned schema cleanups "
        "and long-deferred index rebuilds instead of babysitting pager notifications every night of the week. "
        "Queue depth has stayed flat ever since, even during heavy batch imports."
    )
    # Mildly short (~144w on target_words=200 -> r=0.72, between 0.62 and 0.78)
    mild_short = (
        "Our Q4 2026 quarterly engineering postmortem focused on queue reliability after a noisy weekend incident. "
        "A retry storm pushed the primary Redis cluster to 94% memory before automated alerts woke the on-call engineer. "
        "Once we traced the spike to stalled webhooks piling up inside the same keyspace, the root cause became clear.\n\n"
        "Rather than throwing larger instances at the problem, we pulled dead-letter jobs off Redis and routed them onto local SQLite shards. "
        "That split freed memory right away and brought p99 latency down to 38 ms under peak morning traffic. "
        "Nothing else in the intake pipeline had to change, so downstream consumers kept draining messages without pausing.\n\n"
        "To stop one noisy account from repeating the outage, we added per-tenant backpressure caps at the edge gateway. "
        "Within two weeks, alert noise dropped by 60%, letting the crew finish planned schema cleanups without nightly pager alerts."
    )

    sel = cleanroom.select_best_translation_candidate(
        [short_half, mild_short, full_target],
        source_text=src,
        target_words=200,
    )
    assert sel["chosen_index"] == 2
    assert "under_length" in sel["all_scores"][0]["violations"]
    assert "under_length" not in sel["all_scores"][1]["violations"]
    assert sel["all_scores"][0]["cost"] > sel["all_scores"][1]["cost"] > sel["all_scores"][2]["cost"]


def test_softened_nonstrict_nli_bridge_vs_strict_mode() -> None:
    src = (
        "Small 3-person teams patch production bugs in 20 minutes while 40-person organizations schedule three triage meetings. "
        "Cutting approval layers in 2026 doubled our weekly release cadence."
    )
    # Candidate A: stiff high-copy literal stitching (copy_4gram ~0.38..0.48, NOT verbatim_echo, NLI entailment 0.95)
    stiff_copy = (
        "Small 3-person teams patch production bugs in 20 minutes while 40-person organizations hold three triage meetings. "
        "Cutting approval layers in 2026 let our crew double weekly release cadence."
    )
    # Candidate B: fluid natural prose with 1 low-contradiction connective bridge sentence (~34w, fits target_words=35)
    fluid_bridge = (
        "A 3-person crew fixes live bugs inside 20 minutes whereas 40-person firms book three triage calls. "
        "That speed gap compounds fast. "
        "Removing extra sign-off layers in 2026 let us double our weekly shipping pace."
    )
    nli_scores = [
        {
            "contradiction_max": 0.01,
            "entailment_mean": 0.95,
            "unsupported_frac": 0.0,
            "unsupported_sentences": [],
        },
        {
            "contradiction_max": 0.04,
            "entailment_mean": 0.68,
            "unsupported_frac": 0.25,
            "unsupported_sentences": [
                {
                    "index": 1,
                    "text": "That speed gap compounds fast.",
                    "entailment": 0.18,
                    "contradiction": 0.04,
                }
            ],
        },
    ]

    # Non-strict mode: mild bridge penalty (4.0) + ent_target=0.68 lets fluid natural prose beat stiff copy!
    sel_nonstrict = cleanroom.select_best_translation_candidate(
        [stiff_copy, fluid_bridge],
        source_text=src,
        target_words=32,
        nli_scores=nli_scores,
        strict=False,
    )
    assert sel_nonstrict["chosen_index"] == 1

    # Strict mode: unsupported bridge sentence STILL gets heavy penalty (>50) and loses!
    sel_strict = cleanroom.select_best_translation_candidate(
        [stiff_copy, fluid_bridge],
        source_text=src,
        target_words=32,
        nli_scores=nli_scores,
        strict=True,
    )
    assert sel_strict["chosen_index"] == 0
    assert any(v.startswith("nli_unsupported:") for v in sel_strict["all_scores"][1]["violations"])


# ------------------------------------------------------------------------------
# 4. reroll_span: surrounding_echo, heavy prompt construction & bounded retry
# ------------------------------------------------------------------------------


def test_surrounding_echo_penalty_against_prefix_and_suffix() -> None:
    prefix = "Our billing service migrated off legacy cron jobs back in March. Latency fell immediately across all European nodes."
    suffix = "Next quarter we plan to shard the webhook logs into regional buckets for faster replay."
    span_facts = "- New worker queue handles 12,000 events per second with zero dropped payloads"

    echo_prefix = (
        "Our billing service migrated off legacy cron jobs back in March. "
        "The new worker queue processes 12,000 events per second with zero dropped payloads."
    )
    echo_suffix = (
        "The new worker queue processes 12,000 events per second with zero dropped payloads. "
        "Next quarter we plan to shard the webhook logs into regional buckets for faster replay."
    )
    echo_paraphrase = (
        "Across all European nodes, latency fell immediately after the cutover. "
        "The new worker queue processes 12,000 events per second with zero dropped payloads."
    )
    clean_span = (
        "The updated worker queue sustains 12,000 events per second while keeping dropped payloads at zero."
    )

    assert cleanroom.has_surrounding_echo(echo_prefix, prefix_text=prefix, suffix_text=suffix, source_text=span_facts) is True
    assert cleanroom.has_surrounding_echo(echo_suffix, prefix_text=prefix, suffix_text=suffix, source_text=span_facts) is True
    assert cleanroom.has_surrounding_echo(echo_paraphrase, prefix_text=prefix, suffix_text=suffix, source_text=span_facts) is True
    assert cleanroom.has_surrounding_echo(clean_span, prefix_text=prefix, suffix_text=suffix, source_text=span_facts) is False

    sel = cleanroom.select_best_translation_candidate(
        [echo_prefix, echo_suffix, clean_span],
        source_text=span_facts,
        prefix_text=prefix,
        suffix_text=suffix,
        is_span_reroll=True,
        target_words=18,
    )
    assert sel["chosen_index"] == 2
    assert "surrounding_echo" in sel["all_scores"][0]["violations"]
    assert "surrounding_echo" in sel["all_scores"][1]["violations"]
    assert sel["all_scores"][0]["passed_all"] is False
    assert sel["all_scores"][0]["cost"] >= sel["all_scores"][2]["cost"] + 60.0
    assert "surrounding_echo" not in sel["all_scores"][2]["violations"]

    # _needs_quality_retry must trigger on surrounding_echo and duplicate_sentence
    assert daytona_infer_server.DaytonaInferenceEngine._needs_quality_retry(
        {"faithfulness": {"anchor_recall": 1.0, "issues": []}, "guards": {"violations": ["surrounding_echo"]}}
    ) is True
    assert daytona_infer_server.DaytonaInferenceEngine._needs_quality_retry(
        {"faithfulness": {"anchor_recall": 1.0, "issues": []}, "guards": {"violations": ["duplicate_sentence"]}}
    ) is True


def test_heavy_reroll_span_prompt_builder_compact_seam_and_choppy_notes() -> None:
    long_prefix = (
        "Early paragraph sentence one about initial architecture choices and cluster sizing over 2025. "
        "Early paragraph sentence two explaining why the old database stalled under concurrent writes every Tuesday morning. "
        "Early paragraph sentence three detailing how operators ran manual vacuum scripts overnight to recover disk space. "
        "Final seam sentence right before the target span."
    )
    long_suffix = (
        "First seam sentence right after the target span. "
        "Later paragraph sentence two discussing quarterly pricing adjustments and enterprise contracts in detail. "
        "Later paragraph sentence three describing multi-region failover drills planned for December."
    )
    orig_span = (
        "The redesigned scheduler processes 15,000 background jobs per minute on two L40S nodes "
        "and cuts queue wait time by 70%."
    )

    # 1. When eff_facts is empty -> extracts choppy notes & uses input_kind="sparse_notes"
    h_in, h_kind, h_ctx = daytona_infer_server._build_heavy_reroll_span_inputs(
        original_span=orig_span,
        eff_facts=None,
        prefix=long_prefix,
        suffix=long_suffix,
        context=None,
        span_tw=24,
        is_single_para=True,
    )
    assert h_kind == "sparse_notes"
    assert h_in.startswith("- ")
    assert "15,000" in h_in and "70%" in h_in and "L40S" in h_in
    # Must NOT dump the earlier 450-char raw prefix/suffix paragraphs!
    assert "Early paragraph sentence one" not in h_ctx
    assert "Early paragraph sentence two" not in h_ctx
    assert "Later paragraph sentence two" not in h_ctx
    assert "Preceding text" not in h_ctx
    assert "Following text" not in h_ctx
    # Must contain ONLY the compact seam sentences
    assert "Final seam sentence right before the target span." in h_ctx
    assert "First seam sentence right after the target span." in h_ctx

    # 2. When include_boundary=False (retry after surrounding_echo), omits seam text entirely
    _, _, h_ctx_nobnd = daytona_infer_server._build_heavy_reroll_span_inputs(
        original_span=orig_span,
        eff_facts=None,
        prefix=long_prefix,
        suffix=long_suffix,
        include_boundary=False,
    )
    assert "Final seam sentence" not in h_ctx_nobnd
    assert "First seam sentence" not in h_ctx_nobnd


def test_heavy_mode_reroll_span_retries_on_surrounding_echo_bounded_k2() -> None:
    captured_calls: list[dict[str, Any]] = []

    class _FakeTokenizer:
        def apply_chat_template(self, msgs: list[dict[str, str]], **kwargs: Any) -> str:
            return "\n\n".join(f"[{m['role']}]\n{m['content']}" for m in msgs)

    class _HeavyRerollMockEngine(daytona_infer_server.DaytonaInferenceEngine):
        def __init__(self) -> None:
            super().__init__(base_model="Qwen/Qwen3.5-9B-Base", preferred_backend="vllm")
            self.backend = "vllm"
            self.heavy_mode = True
            self.tokenizer = _FakeTokenizer()
            self.call_count = 0

        async def ensure_loaded(self) -> None:
            return None

        async def _prepare_adapter(self, voice_id, adapter_key, adapter_url):
            return None, 0.0

        async def _run_heavy_two_phase_generation(self, **kwargs: Any):
            self.call_count += 1
            captured_calls.append(dict(kwargs))
            if self.call_count == 1:
                # Batch 1: both candidates echo prefix text!
                return (
                    [
                        "We cut cold start latency in half last spring. The new retry queue handles 12,000 events per second cleanly.",
                        "We cut cold start latency in half last spring. Our retry queue runs 12,000 events per second with zero drops.",
                    ],
                    100,
                    60,
                    [15.0, 15.2],
                    30,
                    30,
                )
            # Batch 2 (retry): clean replacement with no prefix echo
            return (
                [
                    "The updated retry queue sustains 12,000 events per second with zero dropped payloads.",
                    "Our rebuilt retry queue clears 12,000 events per second without dropping a payload.",
                ],
                85,
                40,
                [14.8, 15.1],
                20,
                20,
            )

        async def _score_candidates_nli(self, *, source_text: str, candidates: list[str], glossary=None, prefer_strong_nli: bool = False):
            return [
                {"contradiction_max": 0.01, "entailment_mean": 0.92, "unsupported_frac": 0.0, "unsupported_sentences": []}
                for _ in candidates
            ]

    draft = (
        "We cut cold start latency in half last spring.\n\n"
        "The old queue stalled at 3,000 events per second during Monday bursts.\n\n"
        "Next month we will roll out regional log buckets across Frankfurt."
    )
    eng = _HeavyRerollMockEngine()
    res = asyncio.run(
        eng.revise(
            voice_id="v_heavy",
            draft=draft,
            mode="reroll_span",
            paragraph_index=1,
            replacement_facts="- New retry queue handles 12,000 events per second with zero dropped payloads",
            num_candidates=4,
            frequency_penalty=0.15,
        )
    )

    assert len(captured_calls) == 2
    # Batch 1 used K=4, frequency_penalty=0.15, and compact boundary seam
    assert captured_calls[0]["num_candidates"] == 4
    assert captured_calls[0]["frequency_penalty"] == pytest.approx(0.15)
    assert "Boundary continuity only" in captured_calls[0]["heavy_prompt"]
    # Batch 2 retry was bounded to K=2, seed_offset=1, and omitted boundary seam after surrounding_echo!
    assert captured_calls[1]["num_candidates"] == 2
    assert captured_calls[1]["seed_offset"] == 1
    assert captured_calls[1]["frequency_penalty"] == pytest.approx(0.15)
    assert "Boundary continuity only" not in captured_calls[1]["heavy_prompt"]
    assert "We cut cold start latency" not in captured_calls[1]["heavy_prompt"]

    assert res["revise_mode"] == "reroll_span"
    assert res["guards"].get("quality_retry_used") is True
    assert "We cut cold start latency" not in res["revised_span"]
    assert "12,000" in res["revised_span"]
    assert res["text"].count("We cut cold start latency in half last spring.") == 1


# ------------------------------------------------------------------------------
# 5. Critic #3 Regression Guards: Strict NLI Sort, Smooth Cliff, PPL Telemetry,
#    Multi-Paragraph reroll_span Preservation & Bulleted Span Dropped-Bullets
# ------------------------------------------------------------------------------


def test_strict_mode_never_picks_high_nli_contradiction_and_vllm_ppl_is_telemetry_only() -> None:
    src = "Deployments run on weekdays between 9 AM and 5 PM with zero weekend windows."
    # Candidate 0: hits every anchor verbatim-ish, EXCEPT contradicts weekday -> weekend (NLI contradiction=0.95)!
    contra_cand = "Deployments run on weekends between 9 AM and 5 PM instead of weekday windows."
    # Candidate 1: faithful, zero contradiction, clean low-PPL technical prose (PPL=5.0 must NOT add +14.3pt penalty!)
    clean_cand = "Releases ship on weekdays from 9 AM to 5 PM, with no weekend windows scheduled."

    sel_strict = cleanroom.select_best_translation_candidate(
        [contra_cand, clean_cand],
        source_text=src,
        cand_ppls=[18.0, 5.0],
        nli_scores=[
            {"contradiction_max": 0.95, "entailment_mean": 0.15, "unsupported_frac": 0.0, "unsupported_sentences": []},
            {"contradiction_max": 0.02, "entailment_mean": 0.92, "unsupported_frac": 0.0, "unsupported_sentences": []},
        ],
        strict=True,
    )
    assert sel_strict["chosen_index"] == 1
    assert sel_strict["guards"].get("vllm_ppl") == pytest.approx(5.0)
    # Verify uncalibrated vLLM PPL=5.0 vs PPL=18.0 does NOT change cost!
    sel_ppl_cmp = cleanroom.select_best_translation_candidate(
        [clean_cand, clean_cand],
        source_text=src,
        cand_ppls=[5.0, 18.0],
    )
    assert sel_ppl_cmp["all_scores"][0]["cost"] == pytest.approx(sel_ppl_cmp["all_scores"][1]["cost"])


def test_nonstrict_nli_unsupported_smooth_ramp_no_73pt_cliff() -> None:
    src = "- Primary Redis cluster hit 94% memory during Q4 2026\n- SQLite shards cut p99 latency to 38 ms"
    cand = (
        "During Q4 2026, our primary Redis cluster hit 94% memory before SQLite shards pulled p99 latency down to 38 ms. "
        "That shift kept the on-call rotation quiet."
    )
    nli_33 = [{
        "contradiction_max": 0.04,
        "entailment_mean": 0.72,
        "unsupported_frac": 0.33,
        "unsupported_sentences": [{"index": 1, "text": "That shift kept the on-call rotation quiet.", "entailment": 0.15, "contradiction": 0.04}],
    }]
    nli_50 = [{
        "contradiction_max": 0.04,
        "entailment_mean": 0.72,
        "unsupported_frac": 0.50,
        "unsupported_sentences": [{"index": 1, "text": "That shift kept the on-call rotation quiet.", "entailment": 0.15, "contradiction": 0.04}],
    }]
    c33 = cleanroom.select_best_translation_candidate([cand], source_text=src, nli_scores=nli_33, strict=False)["guard_cost"]
    c50 = cleanroom.select_best_translation_candidate([cand], source_text=src, nli_scores=nli_50, strict=False)["guard_cost"]
    # Smooth linear ramp: diff between 0.33 and 0.50 must be modest (~3.4 pts), NEVER a 73-pt cliff!
    assert 0.0 < (c50 - c33) < 10.0


def test_multiparagraph_reroll_span_preserves_both_paragraphs_and_bullet_coverage() -> None:
    bullet_facts = (
        "- Cache layer cut p99 latency from 210 ms to 38 ms across Europe\n"
        "- Per-tenant backpressure caps reduced on-call pager alerts by 60%"
    )
    two_para_cand = (
        "Adding the local cache layer brought p99 latency down from 210 ms to 38 ms across our European cluster.\n\n"
        "On top of that, per-tenant backpressure caps cut on-call pager alerts by 60% over the next two weeks."
    )
    dropped_bullet_cand = (
        "Adding the local cache layer brought p99 latency down from 210 ms to 38 ms across our European cluster."
    )

    # Multi-paragraph section reroll (single_paragraph=False, is_span_reroll=True) MUST keep BOTH paragraphs!
    sel = cleanroom.select_best_translation_candidate(
        [dropped_bullet_cand, two_para_cand],
        source_text=bullet_facts,
        is_span_reroll=True,
        single_paragraph=False,
        target_words=38,
    )
    assert sel["chosen_index"] == 1
    assert "\n\n" in sel["text"]
    assert "38 ms" in sel["text"] and "60%" in sel["text"]
    # Bulleted replacement facts during is_span_reroll MUST still catch dropped_bullets!
    assert "dropped_bullet" in sel["all_scores"][0]["violations"]
    assert "dropped_bullet" not in sel["all_scores"][1]["violations"]


def test_late_2026_tier1_v3_rule_pack_exact_parity() -> None:
    import json
    from pathlib import Path

    total_rules = (
        len(cleanroom.LATE_2026_TIER1_LOCAL_25_EN)
        + len(cleanroom.LATE_2026_TIER1_EXTERNAL_50_EN)
        + sum(len(v) for v in cleanroom.LATE_2026_TIER1_MULTILINGUAL_23.values())
    )
    assert total_rules == 98
    struct_map = dict(cleanroom.STRUCTURAL_PATTERNS)
    assert "not_x_but_y" in struct_map
    rules_path = Path(__file__).resolve().parent.parent / "data" / "eval_gold_v3" / "late_2026_tier1_rules_v3.json"
    if rules_path.is_file():
        frozen = json.loads(rules_path.read_text(encoding="utf-8"))
        assert cleanroom.LATE_2026_TIER1_LOCAL_25_EN == frozen["local_25_en_regex"]
        assert cleanroom.LATE_2026_TIER1_EXTERNAL_50_EN == frozen["external_50_en_regex"]
        assert cleanroom.LATE_2026_TIER1_MULTILINGUAL_23 == frozen["multilingual_23_regex"]
        assert struct_map["not_x_but_y"] == frozen["tight_not_x_but_y"]


def test_late_2026_tier1_v3_source_and_language_gating() -> None:
    # 1. Claudisms / subtle tells absent from source are flagged
    c1, t1 = cleanroom.detect_late_2026_tier1_tells(
        "This matters because that single abstraction is load-bearing and earns its keep.",
        source_text="The abstraction keeps memory bounded at 2 GB.",
    )
    assert c1 > 0.0
    assert "tier1_v3:this_matters" in t1
    assert "tier1_v3:claudism_load_bearing" in t1
    assert "tier1_v3:claudism_earns_its_keep" in t1

    # 2. If the user's own source_text already wrote the phrase, ZERO penalty (source-gated!)
    c_src, t_src = cleanroom.detect_late_2026_tier1_tells(
        "That column is load-bearing in the schema.",
        source_text="Note: that column is load-bearing in the schema.",
    )
    assert c_src == 0.0 and t_src == []

    # 3. outline_directive_leak is ALWAYS penalized (+28.0) even if present in source_text!
    c_dir, t_dir = cleanroom.detect_late_2026_tier1_tells(
        "Give the reader a concrete example of why caches fail. Close on a check.",
        source_text="Give the reader a concrete example of why caches fail. Close on a check.",
    )
    assert c_dir >= 28.0
    assert "tier1_v3:outline_directive_leak" in t_dir

    # 4. Multilingual language gating (FR/DE/ES/JA)
    c_fr, t_fr = cleanroom.detect_late_2026_tier1_tells(
        "Il convient de noter que cette architecture fait du sens dans un monde en constante evolution.",
        source_text="Les equipes utilisent une architecture simple pour reduire les delais dans la production.",
    )
    assert c_fr > 0.0
    assert "tier1_v3:fr_il_convient_de" in t_fr
    assert "tier1_v3:fr_faire_du_sens" in t_fr

    c_ja, t_ja = cleanroom.detect_late_2026_tier1_tells(
        "この設計は重要な役割を果たすと言えるでしょう。",
        source_text="この設計は処理速度を改善します。",
    )
    assert c_ja > 0.0
    assert "tier1_v3:ja_juyo_yakuwari" in t_ja
    assert "tier1_v3:ja_to_ieru_deshou" in t_ja

    # 5. tight_not_x_but_y does NOT false-positive on natural human sentences
    ok_h, viols_h, _ = cleanroom.editorial_slop_gate(
        "It's not about money, we just wanted faster builds. Good tooling doesn't just appear overnight either.",
        min_words=8,
    )
    assert "not_x_but_y" not in viols_h
    ok_ai, viols_ai, _ = cleanroom.editorial_slop_gate(
        "It's not just about speed; it's about trust across the entire engineering organization.",
        min_words=8,
    )
    assert "not_x_but_y" in viols_ai


def test_invented_timeframes_and_k6_ranking() -> None:
    # Catches observed real failures: 'this week', 'one sprint', 'a week', 'a month'
    src_cache = "Our team introduced a 30-minute cache to reduce database load."
    assert "this week" in cleanroom.detect_invented_timeframes(
        src_cache, "This week we launched a new feature with a 30-minute cache."
    )

    src_coord = "Afternoon features suddenly take 3 sprints and 4 design reviews. Solo owner ships in 20 minutes."
    tfs = cleanroom.detect_invented_timeframes(
        src_coord, "Features that used to take one sprint now take a week and a month to ship."
    )
    assert "one sprint" in tfs and "a week" in tfs and "a month" in tfs

    # Supported timeframes must NOT false-trigger, while duration-verb fabrications ("takes a week")
    # MUST still be caught even when an unrelated bullet mentions "weekly"!
    assert cleanroom.detect_invented_timeframes(
        "Features take 3 sprints and billing is $29/mo per year with weekly syncs.",
        "Features take three sprints and billing saves $360 a year with a week of weekly syncs.",
    ) == []
    assert "a week" in cleanroom.detect_invented_timeframes(
        "Pod fixes ship in 20 minutes instead of forcing five teams into weekly dependency syncs.",
        "What used to take 20 minutes now takes a week because of weekly dependency syncs.",
    )

    # K=6 selection: clean faithful candidate beats Claudism/directive-leak candidate,
    # while faithful candidate with 1 minor Tier-1 hit STILL beats unfaithful candidate missing an anchor!
    src = "- Migration cut p99 latency from 240 ms to 41 ms\n- Billing stayed at $29/mo"
    cand_tells = (
        "The migration cut p99 latency from 240 ms to 41 ms while billing stayed at $29/mo. "
        "This matters because that cache layer is load-bearing and earns its keep."
    )
    cand_clean = (
        "Moving off the old proxy cut p99 latency from 240 ms down to 41 ms, "
        "and monthly billing stayed flat at $29/mo."
    )
    cand_missing_anchor = (
        "Moving off the old proxy cut p99 latency sharply, and monthly billing stayed flat."
    )
    sel1 = cleanroom.select_best_translation_candidate([cand_tells, cand_clean], source_text=src)
    assert sel1["chosen_index"] == 1
    assert any(v.startswith("tier1_v3:") for v in sel1["all_scores"][0]["violations"])

    sel2 = cleanroom.select_best_translation_candidate([cand_tells, cand_missing_anchor], source_text=src)
    assert sel2["chosen_index"] == 0  # Faithfulness (anchors) MUST still dominate soft Tier-1 tells!


def test_phase15_staging_bugfixes_verbatim_echo_hyphen_timeframe_and_lexicon() -> None:
    # 1. Byte-identical AI-slop source_text echo MUST lose (+500.0) to a genuine rewrite candidate!
    slop_src = (
        "At its core, modern engineering is about fostering alignment across teams. "
        "Moreover, clean APIs are the cornerstones of a fast-changing world. In conclusion, ship faster."
    )
    genuine_rewrite = (
        "Good engineering teams keep their work lined up with simple APIs so they can ship without dragging out reviews."
    )
    sel = cleanroom.select_best_translation_candidate([slop_src, genuine_rewrite], source_text=slop_src)
    assert sel["chosen_index"] == 1
    assert sel["all_scores"][0]["cost"] >= 95.0

    # 1b. Ordinal ('90th percentile') and spelled-out duration ('six hours', 'six-month') anchors MUST be extracted
    #     so a rewrite silently dropping them cannot score anchor_recall=1.0 or beat a faithful candidate!
    src_w02 = "Response times fell below six hours at the 90th percentile after a six-month overhaul."
    drop_cand = "Response times improved dramatically after the recent overhaul."
    keep_cand = "Following the 6-month overhaul, response times at the 90th percentile stayed under 6 hours."
    fa_drop = cleanroom.audit_faithfulness_1to1(src_w02, drop_cand)
    fa_keep = cleanroom.audit_faithfulness_1to1(src_w02, keep_cand)
    assert "90th" in fa_drop["missing_numbers"]
    assert "6" in fa_drop["missing_numbers"]
    assert fa_drop["anchor_recall"] < 1.0
    assert fa_keep["anchor_recall"] == 1.0 and fa_keep["missing_numbers"] == []
    # Severe fact-dropping rewrite (2+ missing anchors) must NOT beat even a faithful echo in non-strict mode!
    sel_safe = cleanroom.select_best_translation_candidate([src_w02, drop_cand], source_text=src_w02, strict=False)
    assert sel_safe["chosen_index"] == 0
    # Faithful rewrite MUST beat the verbatim echo cleanly!
    sel_good = cleanroom.select_best_translation_candidate([src_w02, keep_cand], source_text=src_w02, strict=False)
    assert sel_good["chosen_index"] == 1

    # 2. Hyphenated duration in source ("Six-month rewrite") must NOT trigger invented_timeframe on "six month"
    assert cleanroom.detect_invented_timeframes(
        "Teams often launch a six-month rewrite that stalls shipping.",
        "They usually start a six month rewrite that slows everything down.",
    ) == []

    # 3. Lexicon additions ("cornerstones", "fast-changing") and wider outline directive leak
    ok_lex, viols_lex, _ = cleanroom.editorial_slop_gate(
        "Clean APIs remain the cornerstones of shipping in today's fast-changing world for startups.",
        min_words=8,
    )
    assert not ok_lex
    assert any("cornerstones" in v for v in viols_lex)
    assert "pseudo_deep" in viols_lex

    c_dir, t_dir = cleanroom.detect_late_2026_tier1_tells(
        "End on a question about whether teams actually need weekly syncs.",
        source_text="End on a question about whether teams actually need weekly syncs.",
    )
    assert c_dir >= 28.0 and "tier1_v3:outline_directive_leak" in t_dir

    # 4. ensure_anchors_in_notes MUST recognize spelled-out durations ('six hours') and ordinals ('90th')
    #    inside stripped choppy notes without appending bogus '- exact facts: 6, 90th', AND scrub 'At its core,' / 'In conclusion,'!
    w02_like = (
        "At its core, customer support is about speed and clarity. Median response time is 12 minutes, "
        "yet complex tickets waited six hours at the 90th percentile. Moreover, billing bugs spiked 18%. "
        "In conclusion, the team decided to publish both median and 90th percentile response times."
    )
    choppy_w02 = cleanroom.ensure_anchors_in_notes(
        w02_like,
        cleanroom.strip_prose_to_choppy_notes(w02_like, aggressive=True),
    )
    assert "exact facts:" not in choppy_w02.lower(), f"Spurious exact facts appended: {choppy_w02}"
    assert "at its core" not in choppy_w02.lower(), f"Failed to scrub 'At its core': {choppy_w02}"
    assert "in conclusion" not in choppy_w02.lower(), f"Failed to scrub 'In conclusion': {choppy_w02}"


def test_unprompted_fluff_padding_guard() -> None:
    assert cleanroom.FLUFF_PADDING_GUARD_REV == "2026-12-30-v3"
    src = (
        "- many solo API founders ship public endpoints without per-key rate limits\n"
        "- one runaway retry loop in a customer's cron job can burn $400 in under 2 hours\n"
        "- a 20-line sliding-window limiter in Cloudflare KV or Redis stops 99% of accidental billing blowups"
    )
    fluff_cand = (
        "One of the most painful lessons in API engineering is that solo founders ship public endpoints "
        "without per-key rate limits, and a runaway retry loop in a customer's cron job can burn $400 in under 2 hours. "
        "The fix is shockingly simple: a 20-line sliding-window limiter in Cloudflare KV or Redis stops 99% of accidental billing blowups. "
        "My rule of thumb is this: it's infinitely better than waiting for a bill."
    )
    clean_cand = (
        "Solo API founders often push public endpoints live with no per-key rate limits. "
        "If one customer's cron job gets stuck in a retry loop, it can chew through $400 in upstream credits in under 2 hours. "
        "Dropping a 20-line sliding-window limiter into Cloudflare KV or Redis stops 99% of those accidental billing blowups before they hit your server."
    )
    cost_fluff, hits_fluff = cleanroom.detect_unprompted_fluff_padding(fluff_cand, source_text=src)
    assert cost_fluff >= 28.0
    assert "fluff_pad:fake_lesson_opener" in hits_fluff
    assert "fluff_pad:shockingly_simple" in hits_fluff
    assert "fluff_pad:meta_announcement_colon" in hits_fluff
    assert "fluff_pad:hype_infinitely" in hits_fluff

    # Strict source-gating: if the user explicitly wrote the phrase, incur zero penalty
    cost_self, hits_self = cleanroom.detect_unprompted_fluff_padding(fluff_cand, source_text=fluff_cand)
    assert cost_self == 0.0 and hits_self == []

    # Clean factual candidate beats fluff-padded candidate in Best-of-K selection
    sel = cleanroom.select_best_translation_candidate([fluff_cand, clean_cand], source_text=src)
    assert sel["chosen_index"] == 1
    assert any(v.startswith("fluff_pad:") for v in sel["all_scores"][0]["violations"])
    assert not any(v.startswith("fluff_pad:") for v in sel["all_scores"][1]["violations"])


def test_unprompted_punct_meta_and_outro_guards() -> None:
    src = (
        "- sleeping 3 extra hours on Saturday and Sunday shifts your body clock like flying across time zones\n"
        "- Monday morning grogginess comes from that schedule shift, not total hours slept\n"
        "- keeping wake time within 45 minutes every day beats pricey sleep supplements\n"
        "- a short 20-minute afternoon nap beats sleeping until noon"
    )
    # 1. URLs, times, host:port, and quoted spans must NOT trigger unprompted_colon
    exempt_cand = 'Check https://prosode.dev at 10:30 on localhost:8000 where he said "Note: fine; ok."'
    p_cost, p_hits = cleanroom.detect_unprompted_punct_tells(exempt_cand, source_text=src)
    assert p_cost == 0.0 and p_hits == []

    # 2. Source-gating: if source already has a colon or semicolon, zero penalty for that mark
    p_src_colon, h_src_colon = cleanroom.detect_unprompted_punct_tells(
        "Result: latency dropped fast.", source_text="Result: latency dropped."
    )
    assert p_src_colon == 0.0 and h_src_colon == []

    # 3. Period vs semicolon identical-word control pair: period strictly beats stacked semicolons
    period_cand = (
        "Sleeping 3 extra hours on Saturday and Sunday shifts your body clock like flying across time zones. "
        "Monday morning grogginess comes from that schedule shift, not just total hours slept. "
        "Keeping your wake time within 45 minutes every day helps energy more than pricey sleep supplements. "
        "A short 20-minute afternoon nap beats sleeping until noon."
    )
    semi_cand = (
        "Sleeping 3 extra hours on Saturday and Sunday shifts your body clock like flying across time zones; "
        "Monday morning grogginess comes from that schedule shift, not just total hours slept. "
        "Keeping your wake time within 45 minutes every day helps energy more than pricey sleep supplements; "
        "a short 20-minute afternoon nap beats sleeping until noon."
    )
    sel_ps = cleanroom.select_best_translation_candidate(
        [semi_cand, period_cand], source_text=src, is_notes_mode=True
    )
    assert sel_ps["chosen_index"] == 1
    assert "unprompted_semicolon" in sel_ps["all_scores"][0]["violations"]
    assert sel_ps["all_scores"][0]["cost"] - sel_ps["all_scores"][1]["cost"] == pytest.approx(18.0, abs=0.05)

    # 4. Meta-writing intros ('Note:', 'The answer is going to be:', 'Here's the harsh truth:') & empty wrap-up outros
    meta_outro = (
        "The answer is going to be: try sleeping 3 extra hours on Saturday and Sunday. "
        "Note: keep your wake time within 45 minutes every day. "
        "In conclusion, consistency matters."
    )
    f_cost, f_hits = cleanroom.detect_unprompted_fluff_padding(meta_outro, source_text=src)
    assert f_cost >= 28.0
    assert "fluff_pad:meta_announcement_colon" in f_hits
    assert "fluff_pad:label_colon_prefix" in f_hits
    assert "fluff_pad:empty_wrap_up_outro" in f_hits


def test_notes_mode_vs_translate_mode_copy_calibration() -> None:
    src = (
        "- paid work trials of 3 to 5 hours show real output better than whiteboard interviews\n"
        "- give candidates a real bug from your backlog and pay a fair flat fee\n"
        "- small teams still need a quick fluency check first so paid trials stay focused"
    )
    faithful_notes_cand = (
        "Paid work trials of 3 to 5 hours show real output better than whiteboard interviews. "
        "Give candidates a real bug from your backlog and pay a fair flat fee. "
        "Small teams still need a quick fluency check first so paid trials stay focused."
    )
    label_padded_cand = (
        "Note: work trials of 3 to 5 hours show real output better than whiteboard interviews. "
        "Here's the harsh truth about hiring: give candidates a real bug from your backlog and pay a fair flat fee. "
        "Small teams still need a quick fluency check first so paid trials stay focused."
    )
    # In notes mode: faithful candidate wins cleanly without hitting the +38 verbatim_echo cliff
    sel_notes = cleanroom.select_best_translation_candidate(
        [label_padded_cand, faithful_notes_cand], source_text=src, is_notes_mode=True
    )
    assert sel_notes["chosen_index"] == 1
    assert "verbatim_echo" not in sel_notes["all_scores"][1]["violations"]

    # In translate mode (default is_notes_mode=False): strict verbatim_echo cliff >= 0.58 stays intact!
    sel_trans = cleanroom.select_best_translation_candidate(
        [faithful_notes_cand], source_text=src, is_notes_mode=False
    )
    assert "verbatim_echo" in sel_trans["all_scores"][0]["violations"]
    assert sel_trans["all_scores"][0]["cost"] >= 80.0


def test_latin_multilingual_language_mismatch_and_harsh_truth() -> None:
    # 1. Pure German notes collapsing to English MUST be flagged as language_mismatch (+120) so fluent German wins
    de_src = (
        "- Wir haben letzte Woche unseren Cache von Redis auf Valkey 8 umgestellt\n"
        "- Die p99 Latenz fiel von 4,2 ms auf 1,8 ms ohne Änderungen am Client"
    )
    en_leak = "Last week we migrated our cache from Redis to Valkey 8 and p99 latency dropped from 4.2 ms to 1.8 ms without client changes."
    de_good = "Letzte Woche haben wir unseren Cache von Redis auf Valkey 8 umgestellt, wodurch die p99 Latenz ohne Änderungen am Client von 4,2 ms auf 1,8 ms sank."
    sel_de = cleanroom.select_best_translation_candidate(
        [en_leak, de_good],
        source_text=de_src,
        nli_scores=[
            {"contradiction_max": 0.0, "entailment_mean": 0.998, "unsupported_frac": 0.0, "unsupported_sentences": []},
            {"contradiction_max": 0.0, "entailment_mean": 0.95, "unsupported_frac": 0.0, "unsupported_sentences": []},
        ],
        is_notes_mode=True,
    )
    assert sel_de["chosen_index"] == 1
    assert "language_mismatch" in sel_de["all_scores"][0]["violations"]
    assert "language_mismatch" not in sel_de["all_scores"][1]["violations"]

    # 2. "The harsh truth is that..." caught by hard_truth_or_overengineer
    cost_h, hits_h = cleanroom.detect_unprompted_fluff_padding(
        "The harsh truth is that most independent coffee shops close within 18 months.",
        source_text="- most independent coffee shops close within 18 months",
    )
    assert cost_h >= 14.0 and "fluff_pad:hard_truth_or_overengineer" in hits_h


def test_person_i_audience_tense_goal_register_prompts_and_scoring() -> None:
    # 1. Prompt conditioning for person="I", audience, tense, goal, register (Standard + Heavy EN/FR)
    ctrl_en = cleanroom.build_control_prompt_lines(
        person="I",
        audience="auto",
        tense="past",
        goal="explain an engineering tradeoff plainly",
        register="technical",
        fmt="post",
        source_text="- I moved billing webhooks off SQS to Postgres yesterday",
    )
    joined_en = "\n".join(ctrl_en)
    assert "first-person singular (I/me/my); never use we, our, or us" in joined_en
    assert "Audience: Public post" in joined_en
    assert "simple past tense" in joined_en
    assert "Goal: explain an engineering tradeoff plainly" in joined_en
    assert "Register: technical." in joined_en

    class _FakeTok:
        def apply_chat_template(self, msgs, **kwargs):
            return "\n".join(m["content"] for m in msgs)

    heavy_fr = cleanroom.build_heavy_native_prompt(
        _FakeTok(),
        input_text="- J'ai migre les webhooks hier pour reduire la latence dans notre service.",
        voice_description="Direct FR",
        target_words=80,
        person="I",
        audience="public",
        tense="past",
        goal="expliquer la migration simplement",
        register="technical",
        lang="fr",
    )
    assert "premiere personne du singulier" in heavy_fr
    assert "Public : texte public" in heavy_fr
    assert "Temps : ecrire au passe" in heavy_fr
    assert "Objectif : expliquer la migration simplement" in heavy_fr

    # 2. Prompt echo guard catches leaked POV/Audience/Tense/Goal/Register header lines
    assert cleanroom.has_prompt_echo("Audience: Public post (not a client email).\nI moved the webhooks.") is True
    assert cleanroom.has_prompt_echo("Goal: explain an engineering tradeoff plainly\nI moved the webhooks.") is True
    assert cleanroom.has_prompt_echo("I moved the billing webhooks to Postgres last Tuesday.") is False

    # 3. person="I" penalizes unprompted we/our/us, excludes uppercase US and quotes, allows when source has 'we'
    src_p1 = (
        "- I moved billing webhooks off SQS onto Postgres last week\n"
        "- US webhook latency dropped from 420ms to 19ms\n"
        "- monthly bill fell by $180"
    )
    drifted_we = (
        "We moved billing webhooks off SQS onto Postgres last week. "
        "Our US webhook latency dropped from 420ms to 19ms and our monthly bill fell by $180."
    )
    clean_i = (
        "I moved billing webhooks off SQS onto Postgres last week. "
        "US webhook latency dropped from 420ms to 19ms and the monthly bill fell by $180."
    )
    sel_i = cleanroom.select_best_translation_candidate(
        [drifted_we, clean_i], source_text=src_p1, fmt="post", person="I", audience="auto", tense="past", is_notes_mode=True
    )
    assert sel_i["chosen_index"] == 1
    assert "person_mismatch" in sel_i["all_scores"][0]["violations"]
    assert "person_mismatch" not in sel_i["all_scores"][1]["violations"]

    # 4. Audience enforcement: post/public flags unprompted 'your billing webhooks' / 'your staff'; email/direct allows it
    leaked_you = (
        "I moved your billing webhooks off SQS onto Postgres last week. "
        "US webhook latency dropped from 420ms to 19ms and your monthly bill fell by $180."
    )
    aud_cost_pub, aud_viols_pub = cleanroom.detect_audience_mismatch(leaked_you, source_text=src_p1, audience="auto", fmt="post")
    assert aud_cost_pub > 0 and "audience_mismatch" in aud_viols_pub
    aud_cost_email, aud_viols_email = cleanroom.detect_audience_mismatch(leaked_you, source_text=src_p1, audience="auto", fmt="email")
    assert aud_cost_email == 0.0 and aud_viols_email == []
    aud_cost_dir, aud_viols_dir = cleanroom.detect_audience_mismatch(leaked_you, source_text=src_p1, audience="direct", fmt="post")
    assert aud_cost_dir == 0.0 and aud_viols_dir == []

    # 5. Tense clash (always-on) & explicit tense="past" / "present"
    src_pan = "- bought a $40 cast iron pan 6 years ago\n- still use it every morning for eggs"
    clash_pan = "I've bought this cast iron pan for $40 about 6 years ago and still use it every morning for eggs."
    clean_pan = "I bought a $40 cast iron pan 6 years ago and still use it every morning for eggs."
    tc_cost, tc_viols = cleanroom.detect_tense_issues(clash_pan, source_text=src_pan, tense="auto")
    assert tc_cost > 0 and "tense_clash" in tc_viols
    tc_clean, tc_clean_v = cleanroom.detect_tense_issues(clean_pan, source_text=src_pan, tense="auto")
    assert tc_clean == 0.0 and tc_clean_v == []

    # Explicit tense="past" catches unprompted present-perfect lead-ins ('I've moved', 'has jumped', 'I have successfully migrated')
    pp_drift = "I've moved the billing webhooks and throughput has jumped."
    tp_cost, tp_viols = cleanroom.detect_tense_issues(pp_drift, source_text="- moved billing webhooks\n- throughput jumped", tense="past")
    assert tp_cost > 0 and "tense_mismatch" in tp_viols
    tp_adv_cost, tp_adv_viols = cleanroom.detect_tense_issues(
        "I have successfully migrated the billing webhooks off SQS.",
        source_text="- migrated billing webhooks off SQS",
        tense="past",
    )
    assert tp_adv_cost > 0 and "tense_mismatch" in tp_adv_viols
    # Always-on tense_clash also catches present-perfect + 'before that'
    tc_bt_cost, tc_bt_viols = cleanroom.detect_tense_issues(
        "I have thrown out 3 nonstick pans before that.",
        source_text="- threw out 3 nonstick pans before that",
        tense="auto",
    )
    assert tc_bt_cost > 0 and "tense_clash" in tc_bt_viols


def test_hallucination_never_loses_to_pronoun_guard_and_retry_unmet_warnings() -> None:
    # 1. Calibration (Trueground rev 118 P3C finding): a candidate with clean pronouns that hallucinates
    #    an unsupported claim/token MUST NEVER beat a faithful candidate with a pronoun/audience violation!
    src = (
        "- migrated staff roster sync off legacy CSV imports on Friday\n"
        "- staff can now bulk-edit 500 tags in 3 seconds"
    )
    faithful_pronoun_slip = (
        "We migrated the staff roster sync off legacy CSV imports on Friday. "
        "Your staff can now bulk-edit 500 tags in 3 seconds."
    )
    halluc_clean_pronoun = (
        "I migrated the staff roster sync off legacy CSV imports on Friday and fixed 12 bugs with the old tool. "
        "Staff can now bulk-edit 500 tags in 3 seconds."
    )
    sel_h = cleanroom.select_best_translation_candidate(
        [faithful_pronoun_slip, halluc_clean_pronoun],
        source_text=src,
        fmt="post",
        person="I",
        audience="public",
        is_notes_mode=True,
    )
    assert sel_h["chosen_index"] == 0, "Faithful candidate must beat hallucinated token ('12') even with pronoun slip"

    # Also test NLI unsupported_claim calibration (e.g. 'fixed a few bugs with the old tool' with no new digits)
    halluc_prose_clean_pronoun = (
        "I migrated the staff roster sync off legacy CSV imports on Friday and fixed a few bugs with the old tool. "
        "Staff can now bulk-edit 500 tags in 3 seconds."
    )
    sel_nli_h = cleanroom.select_best_translation_candidate(
        [faithful_pronoun_slip, halluc_prose_clean_pronoun],
        source_text=src,
        fmt="post",
        person="I",
        audience="public",
        nli_scores=[
            {"contradiction_max": 0.02, "entailment_mean": 0.94, "unsupported_frac": 0.0, "unsupported_sentences": []},
            {
                "contradiction_max": 0.30,
                "entailment_mean": 0.55,
                "unsupported_frac": 0.50,
                "unsupported_sentences": [
                    {"index": 0, "text": "fixed a few bugs with the old tool.", "entailment": 0.05, "contradiction": 0.30}
                ],
            },
        ],
        is_notes_mode=True,
    )
    assert sel_nli_h["chosen_index"] == 0, "Faithful candidate must beat NLI-flagged invented claim even with pronoun slip"

    # 2. _needs_quality_retry triggers on person_mismatch, audience_mismatch, tense_mismatch, tense_clash
    for vtag in ("person_mismatch", "audience_mismatch", "tense_mismatch", "tense_clash"):
        assert daytona_infer_server.DaytonaInferenceEngine._needs_quality_retry(
            {"faithfulness": {"anchor_recall": 1.0, "issues": []}, "guards": {"violations": [vtag]}}
        ) is True

    # 3. End-to-end infer() targeted Batch-2 retry + explicit unmet-constraint reporting (never silent!)
    captured_prompts: list[str] = []

    class _MockConstraintEngine(daytona_infer_server.DaytonaInferenceEngine):
        def __init__(self) -> None:
            super().__init__(base_model="Qwen/Qwen3.5-9B-Base", preferred_backend="transformers")
            self.backend = "transformers"
            self.heavy_mode = False
            self.calls = 0

        async def ensure_loaded(self) -> None:
            return None

        async def _prepare_adapter(self, voice_id, adapter_key, adapter_url):
            return None, 0.0

        async def _run_raw_generation(self, *, safe_prompt: str, **kwargs: Any):
            self.calls += 1
            captured_prompts.append(safe_prompt)
            # Both Batch 1 and Batch 2 still violate person="I" + audience="public" -> must NOT fail silently!
            return (
                [
                    "We moved your billing webhooks off SQS to Postgres yesterday and cut costs by $180.",
                    "We've moved your billing webhooks off SQS to Postgres yesterday and saved $180.",
                ],
                80,
                40,
                [14.0, 14.5],
                None,
            )

        async def _score_candidates_nli(self, *, source_text: str, candidates: list[str], glossary=None, prefer_strong_nli: bool = False):
            return [
                {"contradiction_max": 0.01, "entailment_mean": 0.94, "unsupported_frac": 0.0, "unsupported_sentences": []}
                for _ in candidates
            ]

    eng = _MockConstraintEngine()
    out = asyncio.run(
        eng.infer(
            voice_id="v_email",
            facts="- moved billing webhooks off SQS to Postgres yesterday\n- saved $180",
            fmt="post",
            person="I",
            audience="public",
            tense="past",
            goal="share a quick engineering win",
            register="plain",
            num_candidates=2,
        )
    )
    assert eng.calls == 2, "Must run exactly 1 targeted retry pass when Batch 1 fails POV/audience/tense"
    assert "Hard constraints:" in captured_prompts[1], "Batch 2 retry prompt must include reinforced constraints"
    assert out["guards"].get("quality_retry_used") is True
    assert "person_mismatch" in out["faithfulness"]["issues"]
    assert "audience_mismatch" in out["faithfulness"]["issues"]
    assert out["faithfulness"]["strict_passed"] is False
    assert out.get("warnings"), "Must surface explicit warnings when constraints remain unmet after retry"
    assert any("mode='atomic'" in w for w in out["warnings"])


def test_rhetorical_q_reveal_acronym_plural_and_atomic_micropatches() -> None:
    # 1. Rhetorical-question reveals (source-gated, outside quotes)
    for phrase in (
        "The best part? Latency dropped to 12ms.",
        "Best part? Latency dropped to 12ms.",
        "Best of all? Latency dropped to 12ms.",
        "Best of all, latency dropped to 12ms.",
        "The secret? We dropped the ORM.",
        "The catch? Memory doubled.",
        "The most embarrassing part? The bug sat there for 6 months.",
    ):
        c_rq, v_rq = cleanroom.detect_unprompted_fluff_padding(phrase, source_text="- latency dropped to 12ms")
        assert c_rq >= 14.0 and "fluff_pad:rhetorical_q_reveal" in v_rq, f"Missed rhetorical_q_reveal on: {phrase}"
        # Source-gated: zero penalty if source already wrote it
        c_self, v_self = cleanroom.detect_unprompted_fluff_padding(phrase, source_text=phrase)
        assert c_self == 0.0 and v_self == []
    # Quoted span ignored
    c_q, v_q = cleanroom.detect_unprompted_fluff_padding('He joked "The best part?" and walked off.', source_text="- he joked")
    assert c_q == 0.0 and v_q == []

    # 2. Acronym / noun singular-plural anchor matching (PDF <-> PDFs, API <-> APIs, LLM <-> LLMs, URL <-> URLs)
    src_pl = "- exported 40 PDFs through our APIs and validated all URLs with two LLMs"
    cand_sg = "I exported 40 PDF files through our API layer and validated every URL with two LLM passes."
    fa_pl = cleanroom.audit_faithfulness_1to1(src_pl, cand_sg)
    assert fa_pl["anchor_recall"] == 1.0, f"Unexpected missing anchors: {fa_pl['missing_anchors']}"
    assert fa_pl["missing_anchors"] == []

    # 3. Surgical 1-4 word atomic micro-patches for POV, audience, and verb tense
    patched = cleanroom.apply_atomic_replacements(
        "I've moved your billing webhooks. Your staff noticed. I've bought a $40 pan 6 years ago. We're seeing 19ms p99.",
        [
            {"find": "I've moved your", "replace": "I moved the"},
            {"find": "Your staff", "replace": "Staff"},
            {"find": "I've bought", "replace": "I bought"},
            {"find": "We're seeing", "replace": "I'm seeing"},
        ],
    )
    assert patched["text"] == "I moved the billing webhooks. Staff noticed. I bought a $40 pan 6 years ago. I'm seeing 19ms p99."
    assert len(patched["applied"]) == 4

    # 4. Atomic empty-string deletion (`replace: ""`) for zero-substance slop lead-ins & clauses + clean capitalization/spacing
    slop_pruned = cleanroom.apply_atomic_replacements(
        "Here's the latest migration! Best of all, latency dropped to 12ms, resulting in a massive reduction.",
        [
            {"find": "Here's the latest migration! ", "replace": ""},
            {"find": "Best of all, ", "replace": ""},
            {"find": ", resulting in a massive reduction", "replace": ""},
        ],
    )
    assert slop_pruned["text"] == "Latency dropped to 12ms."
    assert len(slop_pruned["applied"]) == 3

    # 5. Scoped capitalization regression (Trueground rev 51): deleting 'The best part?' must ONLY capitalize
    #    the newly exposed sentence start and leave untouched lowercase author styling byte-for-byte identical!
    lowercase_author = "i write in lowercase. my pen works. The best part? it costs less."
    scoped_gpu = cleanroom.apply_atomic_replacements(
        lowercase_author,
        [{"find": "The best part?", "replace": ""}],
    )
    assert scoped_gpu["text"] == "i write in lowercase. my pen works. It costs less."
    assert scoped_gpu["text"].startswith("i write in lowercase. my pen works. ")


def test_staging_9bug_bundle_contradiction_swap_audit_pro_copy_salutation_and_guards() -> None:
    # Bug #1: Sentence-level contradiction ranking/swap BEFORE returning response
    # Repro (dogfood Task 3, strict=False, sentence_audit=True): Cand 0 has lower guard_cost
    # on initial scoring, yet bidirectional sentence_audit flags Cand 0 as status='contradiction'
    # while Cand 1 is clean -> Cand 1 MUST be promoted to winning draft and candidates[0]!
    src_t3 = (
        "- Teams blame frontier models when AI agent demos fail on messy real PDFs\n"
        "- Boring workflow hygiene like file indexes and checklists fixes 80% of failures"
    )
    inverted_cand = (
        "Most AI agent demos break on messy real PDFs because of boring workflow hygiene "
        "like file indexes and checklists that fix 80% of failures."
    )
    clean_cand = (
        "Teams blame frontier models when AI agent demos fail on messy real PDFs, "
        "yet boring workflow hygiene like file indexes and checklists fixes 80% of failures."
    )

    class _MockContradictionSwapEngine(daytona_infer_server.DaytonaInferenceEngine):
        def __init__(self) -> None:
            super().__init__(base_model="Qwen/Qwen3.5-9B-Base", preferred_backend="transformers")
            self.backend = "transformers"
            self.heavy_mode = False
            self.seen_prefer_strong: list[bool] = []

        async def ensure_loaded(self) -> None:
            return None

        async def _prepare_adapter(self, voice_id, adapter_key, adapter_url):
            return None, 0.0

        async def _run_raw_generation(self, **kwargs: Any):
            return ([inverted_cand, clean_cand], 60, 50, [14.0, 14.5], None)

        async def _score_candidates_nli(self, *, source_text: str, candidates: list[str], glossary=None, prefer_strong_nli: bool = False):
            self.seen_prefer_strong.append(bool(prefer_strong_nli))
            # Simulate weak Batch-1 NLI missing the causality inversion on Cand 0
            return [
                {"contradiction_max": 0.05, "entailment_mean": 0.90, "unsupported_frac": 0.0, "unsupported_sentences": []},
                {"contradiction_max": 0.02, "entailment_mean": 0.99, "unsupported_frac": 0.0, "unsupported_sentences": []},
            ]

        async def _audit_winner_sentences_bidirectional(self, *, source_text: str, draft_text: str, glossary=None, context=None, prefer_strong_nli: bool = False):
            if "because of boring workflow hygiene" in draft_text:
                row = {
                    "index": 0,
                    "sentence": draft_text,
                    "matched_source": "Boring workflow hygiene like file indexes and checklists fixes 80% of failures",
                    "status": "contradiction",
                    "entailment": 0.1549,
                    "contradiction": 0.4761,
                    "reverse_entailment": 0.9851,
                    "reason": "contradiction",
                }
                return {"judge": "mdeberta", "sentence_audit": [row], "drift_sentences": [row]}
            row = {
                "index": 0,
                "sentence": draft_text,
                "matched_source": "Boring workflow hygiene like file indexes and checklists fixes 80% of failures",
                "status": "grounded",
                "entailment": 0.9903,
                "contradiction": 0.002,
                "reverse_entailment": 0.96,
            }
            return {"judge": "mdeberta", "sentence_audit": [row], "drift_sentences": []}

    eng_swap = _MockContradictionSwapEngine()
    res_swap = asyncio.run(
        eng_swap.infer(
            voice_id="jordan_indie_x",
            facts=src_t3,
            fmt="x_post",
            audience="public",
            tense="present",
            protected_spans=["80%", "PDFs"],
            strict=False,
            sentence_audit=True,
            return_candidates=2,
            num_candidates=2,
        )
    )
    assert eng_swap.seen_prefer_strong and eng_swap.seen_prefer_strong[0] is True
    assert "because of boring workflow hygiene" not in res_swap["text"]
    assert res_swap["guards"].get("contradiction_swap_applied") is True
    assert res_swap["candidates"][0]["text"] == res_swap["text"]
    assert not any(r.get("status") == "contradiction" for r in (res_swap["faithfulness"].get("sentence_audit") or []))

    # Bug #3(a): Numbered-list splitter must NEVER emit standalone '1.' or '2.' sentences
    numbered_ai = (
        "Reliability comes from deliberate context redundancy:\n\n"
        "1. Dedicated indexing first: Split out a lightweight indexing skill upfront to map every file.\n"
        "2. Redundant re-reads: Have both skills re-read exact appendix sections twice before drafting."
    )
    split_num = cleanroom.split_sentences(numbered_ai)
    assert not any(s.strip() in ("1.", "2.") for s in split_num), f"Bare list markers leaked: {split_num}"
    assert any(s.startswith("1. Dedicated indexing first:") for s in split_num)
    assert any(s.startswith("2. Redundant re-reads:") for s in split_num)

    # Bug #3(b): Ungrounded short opener ('Thanks for the feedback.') penalized & audited as unsupported (never 'grounded')
    pen_g, viol_g = cleanroom.detect_unprompted_email_greeting_bleed(
        "Thanks for the feedback. I wouldn't jump to a bigger model.",
        source_text="- I wouldn't jump to a bigger model",
    )
    assert pen_g >= 20.0 and "unprompted_greeting" in viol_g
    # Allowed when present in source_text
    pen_ok, viol_ok = cleanroom.detect_unprompted_email_greeting_bleed(
        "Thanks for the feedback. I fixed the parser.",
        source_text="- thanks for the feedback, I fixed the parser",
    )
    assert pen_ok == 0.0 and viol_ok == []
    # Also verify candidate ranking demotes unprompted greeting bleed cleanly
    sel_g = cleanroom.select_best_translation_candidate(
        [
            "Thanks for the feedback. I would not jump straight to a bigger model or pile on extra prompt rules.",
            "I would not jump straight to a bigger model or pile on extra prompt rules.",
        ],
        source_text="- I wouldn't jump to a bigger model or pile on prompt rules",
        fmt="prose",
        is_notes_mode=True,
    )
    assert sel_g["chosen_index"] == 1
    assert "unprompted_greeting" in sel_g["all_scores"][0]["violations"]

    # Bug #4: Aggressive choppy-notes stripper dismantles AI draft phrasing & numbered lists;
    # Heavy notes-mode triggers retry at copy_4gram >= 0.78; high-copy warning surfaces at >= 0.75 in notes mode
    ai_draft = (
        "This is not a model ceiling — it is fundamentally an architecture challenge.\n\n"
        "1. Dedicated indexing first: Split out a lightweight indexing skill upfront to map every file and page range.\n"
        "2. Redundant re-reads: Have both the extraction and writing skills re-read exact appendix sections twice.\n\n"
        "Regarding your fine-tuned LoRA memos, LinkedIn posts and newsletters are surprisingly noisy training corpora.\n"
        "In short, cleaner architecture and cleaner data will unlock dramatically better results."
    )
    choppy_retry = cleanroom.ensure_anchors_in_notes(
        ai_draft,
        cleanroom.strip_prose_to_choppy_notes(ai_draft, aggressive=True),
    )
    assert cleanroom.non_anchor_4gram_copy_ratio(ai_draft, choppy_retry) < 0.75
    assert "Dedicated indexing first:" not in choppy_retry
    assert "In short," not in choppy_retry
    assert "Regarding " not in choppy_retry
    # P0 regression: NEVER strip relational prepositions/copulas/quantifiers ('from', 'of', 'to', 'both')
    # out of user-supplied bulleted notes or prose!
    user_notes_rel = (
        "- trained both on 85 real sent emails filtered from 711\n"
        "- picked the email voice 3 of 4 times over original essays\n"
        "- only patch 1 to 4 words after, never rewrite sentences"
    )
    kept_notes = cleanroom.strip_prose_to_choppy_notes(user_notes_rel, aggressive=True)
    assert "filtered from 711" in kept_notes, f"Lost 'from' relation: {kept_notes}"
    assert "3 of 4 times" in kept_notes, f"Lost 'of' relation: {kept_notes}"
    assert "1 to 4 words" in kept_notes, f"Lost 'to' relation: {kept_notes}"
    assert "trained both on 85" in kept_notes, f"Lost 'both on' relation: {kept_notes}"
    # Heavy notes mode must NOT trigger an aggressive Batch-2 pidgin retry (honest >=0.75 warning instead)
    assert daytona_infer_server.DaytonaInferenceEngine._needs_quality_retry(
        {"faithfulness": {"anchor_recall": 1.0, "copy_4gram": 0.81, "issues": []}, "guards": {"violations": ["copy_ceiling"]}},
        is_notes_mode=True,
        heavy_mode=True,
    ) is False
    assert daytona_infer_server.DaytonaInferenceEngine._needs_quality_retry(
        {"faithfulness": {"anchor_recall": 1.0, "copy_4gram": 0.81, "issues": []}, "guards": {"violations": ["copy_ceiling"]}},
        is_notes_mode=True,
        heavy_mode=False,
    ) is False

    # P1 multilingual regression: Japanese mixed ASCII+CJK boundary extraction (no fused Latin+particle tokens)
    ja_src = (
        "- Cloudflare Workersに移行したところレイテンシが42msに下がった\n"
        "- Postgresのスキーマ変更は一切不要だった"
    )
    ja_cand = "Cloudflare Workersに移行したところレイテンシが42msまで下がりました。Postgresのスキーマ変更は一切不要でした。"
    ja_anchors = cleanroom.extract_anchors(ja_src, include_sentence_start_proper=True)
    assert "Cloudflare" in ja_anchors["entities"]
    assert "Workers" in ja_anchors["entities"]
    assert "Postgres" in ja_anchors["entities"]
    assert not any("に移行" in e or "のスキーマ" in e for e in ja_anchors["entities"]), f"Fused CJK entity: {ja_anchors['entities']}"
    ja_fa = cleanroom.audit_faithfulness_1to1(ja_src, ja_cand)
    assert ja_fa["anchor_recall"] == 1.0, f"JA anchor recall failed: {ja_fa}"
    assert ja_fa["zero_hallucination"] is True, f"JA false hallucination: {ja_fa['hallucinated_tokens']}"
    assert ja_fa["hallucinated_tokens"] == []
    assert ja_fa["missing_anchors"] == []

    # Verify high-copy warning surfaces in notes mode when final copy_4gram >= 0.75
    verbatim_notes = (
        "- I wouldn't jump to a bigger model or pile on more prompt rules\n"
        "- In my staging runs today, Qwen3.5-35B-A3B Thinking copied input phrasing far more than Qwen3.5-9B-Base"
    )
    verbatim_out = (
        "I wouldn't jump to a bigger model or pile on more prompt rules. "
        "In my staging runs today, Qwen3.5-35B-A3B Thinking copied input phrasing far more than Qwen3.5-9B-Base."
    )

    class _MockHighCopyNotesEngine(daytona_infer_server.DaytonaInferenceEngine):
        def __init__(self) -> None:
            super().__init__(base_model="Qwen/Qwen3.5-9B-Base", preferred_backend="transformers")
            self.backend = "transformers"
            self.heavy_mode = False

        async def ensure_loaded(self) -> None:
            return None

        async def _prepare_adapter(self, voice_id, adapter_key, adapter_url):
            return None, 0.0

        async def _run_raw_generation(self, **kwargs: Any):
            return ([verbatim_out], 50, 40, [14.0], None)

        async def _score_candidates_nli(self, *, source_text: str, candidates: list[str], glossary=None, prefer_strong_nli: bool = False):
            return [{"contradiction_max": 0.0, "entailment_mean": 1.0, "unsupported_frac": 0.0, "unsupported_sentences": []}]

    eng_hc = _MockHighCopyNotesEngine()
    res_hc = asyncio.run(
        eng_hc.infer(
            voice_id="jordan_emails_pure",
            facts=verbatim_notes,
            mode="notes",
            fmt="prose",
            num_candidates=1,
        )
    )
    assert res_hc["faithfulness"]["copy_4gram"] >= 0.75
    assert any("copy_4gram" in w for w in (res_hc.get("warnings") or []))

    # Bug #8: Email salutation handling preserves '- Hi Sarah' and protected_spans=['Sarah', '140,000']
    email_src = (
        "- Hi Sarah\n"
        "- I finished migrating 140,000 archive records to the new search index\n"
        "- I fixed the default setting hiding non-public collections"
    )
    sel_sal = cleanroom.select_best_translation_candidate(
        [
            "I finished migrating the 140,000 archive records to the new search index and fixed the default setting hiding non-public collections.",
            "I moved all 140,000 archive records over to the new search index and fixed the default setting that was hiding non-public collections.",
        ],
        source_text=email_src,
        fmt="email",
        protected_spans=["Sarah", "140,000"],
        is_notes_mode=True,
    )
    assert sel_sal["text"].startswith("Hi Sarah,\n\n")
    assert sel_sal["faithfulness"]["missing_protected_spans"] == []
    assert sel_sal["faithfulness"]["anchor_recall"] == 1.0

    # Bug #9(a): tense='past' catches embedded present-tense narrative phrases ('it turns out')
    t_cost, t_viols = cleanroom.detect_tense_issues(
        "I audited my old Medium voice and it turns out the training data had 3 ChatGPT outputs.",
        source_text="- I audited my old Medium voice and found 3 ChatGPT outputs",
        tense="past",
    )
    assert t_cost > 0 and "tense_mismatch" in t_viols
    t_ok_c, t_ok_v = cleanroom.detect_tense_issues(
        "I audited my old Medium voice and it turned out the training data had 3 ChatGPT outputs.",
        source_text="- I audited my old Medium voice and found 3 ChatGPT outputs",
        tense="past",
    )
    assert t_ok_c == 0.0 and t_ok_v == []

    # Bug #9(b): audience='public' on format='x_post' does NOT over-flag generic 'Before you blame...'
    a_ok_c, a_ok_v = cleanroom.detect_audience_mismatch(
        "Before you blame frontier models, boring workflow hygiene fixes 80% of agent demo failures.",
        source_text="- Teams blame frontier models; boring workflow hygiene fixes 80% of failures",
        audience="public",
        fmt="x_post",
    )
    assert a_ok_c == 0.0 and a_ok_v == []
    # Still catches direct client-email possessive leakage ('your billing webhooks')
    a_bad_c, a_bad_v = cleanroom.detect_audience_mismatch(
        "I migrated your billing webhooks off SQS to Postgres yesterday.",
        source_text="- I migrated the billing webhooks off SQS to Postgres yesterday",
        audience="public",
        fmt="x_post",
    )
    assert a_bad_c >= 18.0 and "audience_mismatch" in a_bad_v

    # P0 regression: reroll_span with copy_4gram >= 0.75 and EMPTY span_ctrl_warnings must NOT crash (UnboundLocalError: cur_iss),
    # AND reroll_span with non-empty span_ctrl_warnings + copy_4gram < 0.75 must still record unmet constraint issues & strict_passed=False!
    class _MockSpanReviseEngine(daytona_infer_server.DaytonaInferenceEngine):
        def __init__(self, span_out: str) -> None:
            super().__init__(base_model="Qwen/Qwen3.5-9B-Base", preferred_backend="transformers")
            self.backend = "transformers"
            self.heavy_mode = False
            self._span_out = span_out

        async def ensure_loaded(self) -> None:
            return None

        async def _prepare_adapter(self, voice_id, adapter_key, adapter_url):
            return None, 0.0

        async def _run_raw_generation(self, **kwargs: Any):
            return ([self._span_out], 40, 30, [14.0], None)

        async def _score_candidates_nli(self, *, source_text: str, candidates: list[str], glossary=None, prefer_strong_nli: bool = False):
            return [{"contradiction_max": 0.0, "entailment_mean": 1.0, "unsupported_frac": 0.0, "unsupported_sentences": []}]

    base_draft = "Intro sentence stays untouched.\n\nOld second paragraph to replace."
    # Branch A: copy_4gram >= 0.75 with empty span_ctrl_warnings (previously crashed with UnboundLocalError!)
    facts_copy = "I migrated all 140,000 archive records to the new search index and added bulk tag editing."
    eng_span_copy = _MockSpanReviseEngine(facts_copy)
    res_span_copy = asyncio.run(
        eng_span_copy.revise(
            voice_id="v_span",
            draft=base_draft,
            mode="reroll_span",
            paragraph_index=1,
            replacement_facts=facts_copy,
            person="I",
            audience="public",
            num_candidates=1,
        )
    )
    assert res_span_copy["revise_mode"] == "reroll_span"
    assert res_span_copy["locator"] == "paragraph_index:1"
    assert any("copy_4gram" in w for w in (res_span_copy.get("warnings") or []))
    assert res_span_copy["faithfulness"].get("strict_passed") is not False
    assert res_span_copy["faithfulness"]["issues"] == []

    # Branch B: non-empty span_ctrl_warnings with low copy_4gram (< 0.75) -> records unmet issues & strict_passed=False
    eng_span_ctrl = _MockSpanReviseEngine(
        "We moved your 140,000 archived records over to a fresh index and wired up bulk tag edits."
    )
    res_span_ctrl = asyncio.run(
        eng_span_ctrl.revise(
            voice_id="v_span",
            draft=base_draft,
            mode="reroll_span",
            paragraph_index=1,
            replacement_facts="- moved 140,000 archive records to new search index\n- added bulk tag editing",
            person="I",
            audience="public",
            num_candidates=1,
        )
    )
    assert "person_mismatch" in res_span_ctrl["faithfulness"]["issues"]
    assert "audience_mismatch" in res_span_ctrl["faithfulness"]["issues"]
    assert res_span_ctrl["faithfulness"]["strict_passed"] is False
    assert any("person='I'" in w for w in (res_span_ctrl.get("warnings") or []))

    # P2 regression: Japanese polite-vs-plain _select_best_source_sentence matches the right bullet (not bullet 0!)
    ja_bullets = (
        "- 昨日ジョブキューをCloudflare Workersに移行した\n"
        "- レイテンシが42msに下がった\n"
        "- Postgresのスキーマ変更は一切不要だった"
    )
    matched_ja = daytona_infer_server.DaytonaInferenceEngine._select_best_source_sentence(
        ja_bullets,
        "Postgresのスキーマ変更は一切不要でした。",
    )
    assert matched_ja == "Postgresのスキーマ変更は一切不要だった", f"Wrong JA matched_source: {matched_ja!r}"
