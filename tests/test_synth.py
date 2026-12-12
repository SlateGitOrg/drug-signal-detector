import re
from collections import Counter

import pytest

from drug_signal_detector.disproportionality import Counts
from drug_signal_detector.lexicon import load_lexicon
from drug_signal_detector.synth import (
    background_rates,
    drug_weights,
    generate,
    read_corpus,
    write_corpus,
)


def truth_counts(corpus):
    """Case-level counts of affirmed drugs, events and pairs straight from the hidden truth."""
    drug, event, pair = Counter(), Counter(), Counter()
    for n in corpus.narratives:
        drugs = {m.concept for m in n.mentions if m.kind == "drug" and m.modifier == "affirmed"}
        events = {m.concept for m in n.mentions if m.kind == "event" and m.modifier == "affirmed"}
        drug.update(drugs)
        event.update(events)
        pair.update((d, e) for d in drugs for e in events)
    return Counts(len(corpus.narratives), dict(drug), dict(event), dict(pair))


def test_corpus_shape(corpus):
    assert len(corpus.narratives) == 8000
    assert len({n.case_id for n in corpus.narratives}) == 8000
    for n in corpus.narratives:
        sentences = re.findall(r"[^.]+\.", n.text)
        assert 2 <= len(sentences) <= 5, n.text
        assert "".join(sentences).replace(" ", "") == n.text.replace(" ", "")


def test_generation_is_deterministic_and_seed_dependent():
    a, b, c = generate(13, 300), generate(13, 300), generate(14, 300)
    assert [n.text for n in a.narratives] == [n.text for n in b.narratives]
    assert [n.text for n in a.narratives] != [n.text for n in c.narratives]


def test_truth_offsets_point_at_the_written_phrases(corpus):
    lex = load_lexicon()
    checked = 0
    for n in corpus.narratives[:1500]:
        for m in n.mentions:
            phrase = n.text[m.start : m.end]
            assert phrase.lower() == phrase.lower().strip()
            if m.in_lexicon:
                entry = lex.lookup(phrase)
                assert entry is not None and entry.concept == m.concept, (n.text, phrase)
            else:
                assert lex.lookup(phrase) is None
            checked += 1
    assert checked > 3000


def test_dictionary_scale_matches_the_design(corpus):
    lex = load_lexicon()
    assert len(lex.drugs) == 25 and len(lex.preferred_terms) == 40
    used = {m.concept for n in corpus.narratives for m in n.mentions if m.kind == "drug"}
    assert used == set(lex.drugs)


def test_drug_use_is_zipf_distributed(corpus):
    weights = drug_weights(25)
    assert weights[0] / weights[9] == pytest.approx(10.0)
    counts = truth_counts(corpus).drug
    ordered = [counts[d] for d in load_lexicon().drugs]
    # Zipf with exponent 1: rank 1 is about ten times rank 10, and rank 10 well above rank 25.
    assert ordered[0] > 5 * ordered[9]
    assert ordered[9] > 2 * ordered[24]
    assert ordered[0] > ordered[1] > ordered[4] > ordered[9] > ordered[19]


def test_background_rates_span_a_realistic_range():
    rates = background_rates()
    assert len(rates) == 40
    assert max(rates.values()) == pytest.approx(0.08)
    assert min(rates.values()) == pytest.approx(0.0018)


def test_family_history_is_about_two_percent_of_event_mentions(corpus):
    events = [m for n in corpus.narratives for m in n.mentions if m.kind == "event"]
    share = sum(m.modifier == "other_experiencer" for m in events) / len(events)
    assert 0.015 <= share <= 0.03
    assert {m.modifier for m in events} == {
        "affirmed",
        "negated",
        "historical",
        "hypothetical",
        "other_experiencer",
    }


def test_planted_signals_have_high_relative_reporting(corpus):
    counts = truth_counts(corpus)
    assert len(corpus.truth.signals) == 4
    for s in corpus.truth.signals:
        assert 4.0 <= s.relative_reporting <= 6.0
        n = counts.pair[(s.drug, s.pt)]
        expected = counts.drug[s.drug] * counts.event[s.pt] / counts.n_cases
        # Planted at 4-6 times the background rate; the realised n/E is lower (3.1-4.4 at seed 13)
        # because the expected count E also contains the planted cases themselves.
        assert n >= 15 and n / expected >= 3.0, (s, n, expected)


def test_rare_pairs_are_seen_exactly_three_times_with_small_expectation(corpus):
    counts = truth_counts(corpus)
    assert len(corpus.truth.rare) == 5
    for r in corpus.truth.rare:
        expected = counts.drug[r.drug] * counts.event[r.pt] / counts.n_cases
        assert counts.pair[(r.drug, r.pt)] == 3
        # Designed for about 0.3-0.5; the realised values at seed 13 are 0.34-0.60.
        assert 0.3 <= expected <= 0.65, (r, expected)


def test_decoys_mostly_appear_behind_a_modifier(corpus):
    assert len(corpus.truth.decoys) == 3
    assert {d.modifier for d in corpus.truth.decoys} == {"negated", "historical", "hypothetical"}
    for decoy in corpus.truth.decoys:
        hidden = affirmed = 0
        for n in corpus.narratives:
            drugs = {m.concept for m in n.mentions if m.kind == "drug" and m.modifier == "affirmed"}
            if decoy.drug not in drugs:
                continue
            for m in n.mentions:
                if m.kind == "event" and m.concept == decoy.pt:
                    if m.modifier == decoy.modifier:
                        hidden += 1
                    elif m.modifier == "affirmed":
                        affirmed += 1
        assert hidden >= 30 and hidden > 5 * max(affirmed, 1), (decoy, hidden, affirmed)


def test_labels_cover_exactly_the_planted_pairs(corpus):
    labels = corpus.truth.labels()
    assert len(labels) == 12
    assert sorted(labels.values()) == ["decoy"] * 3 + ["rare"] * 5 + ["signal"] * 4


def test_some_event_phrases_are_not_in_the_dictionary(corpus):
    missing = sum(not m.in_lexicon for n in corpus.narratives for m in n.mentions)
    total = sum(m.kind == "event" for n in corpus.narratives for m in n.mentions)
    assert 0.01 < missing / total < 0.05


def test_corpus_round_trips_through_files(tmp_path):
    corpus = generate(5, 400)
    write_corpus(corpus, tmp_path)
    again = read_corpus(tmp_path)
    assert again.truth == corpus.truth
    assert [(n.case_id, n.text, n.mentions) for n in again.narratives] == [
        (n.case_id, n.text, n.mentions) for n in corpus.narratives
    ]
