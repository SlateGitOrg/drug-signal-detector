import pytest
from hypothesis import given
from hypothesis import strategies as st

from drug_signal_detector.context import TRIGGERS
from drug_signal_detector.lexicon import Entry, Lexicon, fold, load_lexicon, tokenize


@pytest.fixture(scope="module")
def lex():
    return load_lexicon()


def lookup(lex, text):
    tokens = tokenize(text)
    return [(m.entry.concept, tokens[m.first].text, tokens[m.last].text) for m in lex.find(tokens)]


def test_dictionary_sizes(lex):
    assert len(lex.drugs) == 25
    assert len(lex.preferred_terms) == 40
    assert len(set(lex.organ_classes.values())) == 8


def test_every_preferred_term_has_two_to_five_lay_synonyms(lex):
    for pt in lex.preferred_terms:
        assert 2 <= len(lex.terms_for(pt, ("lay",))) <= 5, pt


def test_every_preferred_term_name_is_itself_a_term(lex):
    for pt in lex.preferred_terms:
        entry = lex.lookup(pt)
        assert entry is not None and entry.concept == pt


def test_lay_phrases_normalise_to_preferred_terms(lex):
    assert lookup(lex, "throwing up") == [("Vomiting", "throwing", "up")]
    assert lookup(lex, "She felt dizzy") == [("Dizziness", "felt", "dizzy")]
    assert lookup(lex, "Took Zelvia") == [("zelvatrin", "Zelvia", "Zelvia")]


def test_brand_and_generic_resolve_to_the_same_drug(lex):
    assert lex.lookup("Zelvia").concept == lex.lookup("zelvatrin").concept == "zelvatrin"


def test_organ_class_comes_from_the_preferred_term(lex):
    assert lex.lookup("throwing up").group == "Gastrointestinal"
    assert lex.lookup("hair loss").group == "Skin"


def test_plurals_and_inflections_fold_together(lex):
    for a, b in [("headaches", "headache"), ("vomited", "vomiting"), ("bruises", "bruise")]:
        assert fold(a) == fold(b)
    assert lookup(lex, "two seizures and a rash")[0][0] == "Seizure"
    assert lookup(lex, "vomited twice")[0][0] == "Vomiting"


def test_longest_match_wins(lex):
    assert lookup(lex, "shortness of breath") == [("Dyspnoea", "shortness", "breath")]
    assert lookup(lex, "dry skin") == [("Dry skin", "dry", "skin")]
    assert lookup(lex, "dry cough") == [("Cough", "dry", "cough")]


def test_matches_do_not_overlap_and_run_left_to_right(lex):
    tokens = tokenize("nausea, throwing up and loose stools after Korpamex")
    found = lex.find(tokens)
    assert [m.entry.concept for m in found] == ["Nausea", "Vomiting", "Diarrhoea", "korpamide"]
    assert all(a.last < b.first for a, b in zip(found, found[1:], strict=False))


def test_semicolon_breaks_a_phrase(lex):
    assert lookup(lex, "throwing; up") == []


def test_no_dictionary_term_contains_a_context_trigger_phrase(lex):
    for entry in lex.entries:
        words = tuple(t.text.lower() for t in tokenize(entry.term))
        for trigger in TRIGGERS:
            n = len(trigger.phrase)
            windows = (words[i : i + n] for i in range(len(words) - n + 1))
            assert trigger.phrase not in windows, entry.term


def test_conflicting_terms_are_rejected():
    entries = [
        Entry("event", "Headache", "Nervous system", "headaches", "lay"),
        Entry("event", "Migraine", "Nervous system", "headache", "lay"),
    ]
    with pytest.raises(ValueError, match="same key"):
        Lexicon(entries)


def test_tokenizer_keeps_offsets_and_scope_punctuation():
    text = "History of seizures; h/o rash: none."
    tokens = tokenize(text)
    assert [t.text for t in tokens] == [
        "History",
        "of",
        "seizures",
        ";",
        "h/o",
        "rash",
        ":",
        "none",
    ]
    assert all(text[t.start : t.end] == t.text for t in tokens)


@given(st.text(alphabet="abcdefghij ,.;:'/-0123456789", max_size=60))
def test_tokens_always_slice_back_to_the_source(text):
    for token in tokenize(text):
        assert text[token.start : token.end] == token.text


@given(st.text(alphabet="abcdefghijklmnopqrstuvwxyz", min_size=1, max_size=12))
def test_fold_is_deterministic_and_lowercase(word):
    assert fold(word) == fold(word.upper()) == fold(word)
