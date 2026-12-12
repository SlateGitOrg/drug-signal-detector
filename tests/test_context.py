import pytest

from drug_signal_detector.extract import extract_case


def modifiers(text):
    return {m.concept: m.modifier for m in extract_case("t", text).mentions}


@pytest.mark.parametrize(
    ("text", "concept", "modifier"),
    [
        ("Patient denies any rash.", "Rash", "negated"),
        ("History of seizures; started Zelvia last week.", "Seizure", "historical"),
        ("History of seizures; started Zelvia last week.", "zelvatrin", "affirmed"),
        ("Her mother had migraines.", "Migraine", "other_experiencer"),
        ("Stop if dizziness occurs.", "Dizziness", "hypothetical"),
        ("No fever but reports nausea.", "Pyrexia", "negated"),
        ("No fever but reports nausea.", "Nausea", "affirmed"),
    ],
)
def test_context_fixtures(text, concept, modifier):
    assert modifiers(text)[concept] == modifier


def test_negation_covers_a_list_until_the_sentence_ends():
    got = modifiers("Denies nausea, vomiting, diarrhoea or headache.")
    assert set(got.values()) == {"negated"} and len(got) == 4


def test_hard_terminators_end_a_scope():
    got = modifiers("No rash however patient had nausea.")
    assert got["Rash"] == "negated" and got["Nausea"] == "affirmed"
    assert modifiers("No rash noted since starting Zelvia.")["zelvatrin"] == "affirmed"


def test_soft_terminator_ends_negation_but_not_other_experiencer():
    got = modifiers("Denies rash, reports nausea.")
    assert got["Rash"] == "negated" and got["Nausea"] == "affirmed"
    assert modifiers("Her mother reports migraines.")["Migraine"] == "other_experiencer"
    assert modifiers("His brother had migraines; patient reports nausea.")["Nausea"] == "affirmed"


def test_scopes_do_not_cross_sentences():
    got = modifiers("Denies rash. Reports nausea.")
    assert got == {"Rash": "negated", "Nausea": "affirmed"}
    assert modifiers("No other complaints. Developed rash.")["Rash"] == "affirmed"


def test_backward_trigger_negates_the_preceding_mention():
    assert modifiers("Rash was ruled out.")["Rash"] == "negated"
    assert modifiers("Fever was absent.")["Pyrexia"] == "negated"


def test_scope_window_is_limited():
    text = "No " + " ".join(["word"] * 12) + " rash."
    assert modifiers(text)["Rash"] == "affirmed"


def test_hypothetical_does_not_reach_back_to_the_drug():
    got = modifiers("Told to stop Zelvia if a rash appears.")
    assert got == {"zelvatrin": "affirmed", "Rash": "hypothetical"}


def test_historical_drug_is_excluded_from_the_current_drugs():
    case = extract_case("t", "Previously took Korpamex. Started Zelvia last week.")
    assert case.drugs == ["zelvatrin"]
    assert [m.concept for m in case.excluded] == ["korpamide"]


def test_family_history_is_other_experiencer_not_historical():
    assert modifiers("Family history of seizures.")["Seizure"] == "other_experiencer"


def test_negated_historical_prefers_negation():
    assert modifiers("No history of seizures.")["Seizure"] == "negated"


def test_curly_apostrophe_contractions_are_triggers():
    assert modifiers("She didn’t have a rash.")["Rash"] == "negated"


@pytest.mark.parametrize(
    ("text", "modifier"),
    [
        ("She has not experienced rash.", "negated"),
        ("Patient never had a rash.", "negated"),
        ("Hasn't had any rash.", "negated"),
        ("Never developed rash.", "negated"),
        ("Denies having had rash.", "negated"),
        ("Has no history of rash.", "negated"),
        ("Previously had rash.", "historical"),
        ("Stop if rash develops.", "hypothetical"),
    ],
)
def test_verb_after_a_trigger_does_not_end_its_scope(text, modifier):
    assert modifiers(text)["Rash"] == modifier


def test_soft_terminator_after_content_still_ends_negation():
    got = modifiers("Denies rash and reported nausea.")
    assert got["Rash"] == "negated" and got["Nausea"] == "affirmed"
