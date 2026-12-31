"""Unit tests for European / French number, currency, percent, clock time, and guillemet handling in cleanroom.py."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cleanroom as cr  # noqa: E402


def test_eu_currency_and_decimals() -> None:
    src = "Le café coûte 4,90 € et le loyer atteint 1\u202f250 € par mois (ou 1 250,50 € avec charges)."
    anc = cr.extract_anchors(src, include_sentence_start_proper=True)
    assert any("4,90" in d for d in anc["dollars"]), f"Expected 4,90 € in dollars, got {anc}"
    assert any("250" in d for d in anc["dollars"]), f"Expected 1 250 € in dollars, got {anc}"
    assert "90" not in anc["numbers"], f"4,90 must NOT split into bare 90: {anc}"
    assert "250" not in anc["numbers"], f"1 250 must NOT collapse into bare 250: {anc}"

    # Faithful French candidate with narrow NBSP and ASCII spaces should pass 100%
    good = "Ton café te revient à 4,90\u202f€, et ton loyer monte à 1 250 € (1 250,50 € charges comprises)."
    audit_good = cr.audit_faithfulness_1to1(src, good)
    assert audit_good["anchor_recall"] == 1.0, f"Expected recall 1.0, got {audit_good}"
    assert audit_good["zero_hallucination"] is True, f"Expected zero hallucination, got {audit_good}"

    # Corrupted amount: dropping the leading '1' from '1 250 €' -> '250 €' MUST fail!
    bad = "Le café coûte 4,90 € et le loyer est de 250 € par mois (1 250,50 € avec charges)."
    audit_bad = cr.audit_faithfulness_1to1(src, bad)
    assert audit_bad["anchor_recall"] < 1.0, f"Dropping 1 from 1 250 € must lower recall: {audit_bad}"
    assert audit_bad["zero_hallucination"] is False, f"250 € must be flagged as hallucinated: {audit_bad}"

    # German/ES dot-thousands + decimal comma: 1.250,50 € <-> 1 250,50 €
    src_de = "Der Preis liegt bei 1.250,50 € und die Gebühr bei 4,90 EUR."
    cand_de = "Das kostet 1 250,50 € plus 4,90 € Gebühr."
    audit_de = cr.audit_faithfulness_1to1(src_de, cand_de)
    assert audit_de["anchor_recall"] == 1.0, f"DE dot-thousands should match: {audit_de}"
    assert audit_de["zero_hallucination"] is True, f"DE dot-thousands should not hallucinate: {audit_de}"


def test_eu_percents_and_spaces() -> None:
    src = "La marge a progressé de 12,5 % en un trimestre, soit +4,0 % de mieux que prévu."
    anc = cr.extract_anchors(src, include_sentence_start_proper=True)
    assert len(anc["percents"]) == 2, f"Expected 2 spaced FR percents, got {anc}"

    good = "En un trimestre, ta marge grimpe de 12,5\u202f%, 4 % au-dessus des prévisions."
    audit = cr.audit_faithfulness_1to1(src, good)
    assert audit["anchor_recall"] == 1.0, f"Expected 1.0 recall for FR percents: {audit}"
    assert audit["zero_hallucination"] is True, f"Expected zero hallucination for FR percents: {audit}"

    bad = "Ta marge a bondi de 18,5 % contre 4 % attendu."
    audit_bad = cr.audit_faithfulness_1to1(src, bad)
    assert audit_bad["zero_hallucination"] is False, f"18,5 % hallucination must be caught: {audit_bad}"


def test_french_clock_times_and_guillemets() -> None:
    src = "Rendez-vous à 18h30 devant la gare, dernier train à 23h."
    anc = cr.extract_anchors(src, include_sentence_start_proper=True)
    assert "18h30" in anc["numbers"] and "23h" in anc["numbers"], f"Expected 18h30 and 23h: {anc}"

    good = "Tu arrives devant la gare à 18 heures trente; le dernier train part à vingt-trois heures."
    audit = cr.audit_faithfulness_1to1(src, good)
    assert audit["anchor_recall"] == 1.0, f"Spelled FR clock times should match: {audit}"
    assert audit["zero_hallucination"] is True, f"Spelled FR clock times should not hallucinate: {audit}"

    # 18h00 must NOT satisfy 18h30
    bad_time = "Rendez-vous à 18h00 devant la gare, dernier train à 23h."
    audit_bad = cr.audit_faithfulness_1to1(src, bad_time)
    assert "18h30" in audit_bad["missing_anchors"], f"18h00 must NOT match 18h30: {audit_bad}"

    # Guillemets: capitalized sentence starter inside « … » must NOT be flagged as hallucinated entity
    src_q = "Il ferme la porte et murmure que tout va bien."
    cand_q = "Il claque la porte et glisse : « Demain tout ira mieux. »"
    audit_q = cr.audit_faithfulness_1to1(src_q, cand_q)
    assert "Demain" not in audit_q["hallucinated_tokens"], (
        f"Capitalized opener inside French guillemets must not trigger hallucinated entity: {audit_q}"
    )


def test_english_regressions_preserved() -> None:
    src = "We cut latency from $1,250.50/mo to $49.99/mo (96% savings) in March 12 2026 across 42k users."
    cand = "Latency costs dropped from $1,250.50 a month to $49.99 (96% less) on March 12 2026 for 42,000 users."
    audit = cr.audit_faithfulness_1to1(src, cand)
    assert audit["anchor_recall"] == 1.0, f"EN regression: {audit}"
    assert audit["zero_hallucination"] is True, f"EN regression hallucination: {audit}"


if __name__ == "__main__":
    test_eu_currency_and_decimals()
    test_eu_percents_and_spaces()
    test_french_clock_times_and_guillemets()
    test_english_regressions_preserved()
    print("ALL EU/FR cleanroom tests passed!")
