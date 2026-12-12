from drug_signal_detector.extract import extract_case, extract_corpus


def test_mentions_carry_offsets_into_the_original_text():
    text = "Caller has been taking Zelvia. Denies any hair loss! Reports nausea."
    case = extract_case("c1", text)
    assert [text[m.start : m.end] for m in case.mentions] == [m.text for m in case.mentions]
    assert [m.text for m in case.mentions] == ["Zelvia", "hair loss", "nausea"]


def test_case_level_pairs_are_drug_by_preferred_term():
    case = extract_case("c1", "Started Zelvia and Korpamex. Reports throwing up and felt dizzy.")
    assert case.drugs == ["korpamide", "zelvatrin"]
    assert case.events == ["Dizziness", "Vomiting"]
    assert case.pairs == [
        ("korpamide", "Dizziness"),
        ("korpamide", "Vomiting"),
        ("zelvatrin", "Dizziness"),
        ("zelvatrin", "Vomiting"),
    ]


def test_repeated_mentions_count_once_per_case():
    case = extract_case("c1", "Took Zelvia. Nausea at night. Nausea again, nauseous at noon.")
    assert case.events == ["Nausea"]
    assert len(case.counted("event")) == 3


def test_excluded_mentions_keep_the_modifier_and_trigger():
    case = extract_case("c1", "Started Zelvia. Denies rash. Told to call if migraine appears.")
    excluded = {m.concept: (m.modifier, m.triggers) for m in case.excluded}
    assert excluded == {
        "Rash": ("negated", ("denies",)),
        "Migraine": ("hypothetical", ("if",)),
    }
    assert case.pairs == []


def test_ignoring_modifiers_counts_every_hit():
    text = "Started Zelvia. Denies rash. Her mother had migraines."
    respected = extract_case("c1", text)
    ignored = extract_case("c1", text, respect_modifiers=False)
    assert respected.events == [] and ignored.events == ["Migraine", "Rash"]
    assert ignored.excluded == []


def test_empty_and_unmatched_narratives():
    assert extract_case("c1", "").mentions == []
    assert extract_case("c1", "Caller asked about the dosing schedule.").pairs == []


def test_corpus_extraction_keeps_order_and_ids():
    cases = extract_corpus([("a", "Took Zelvia."), ("b", "Reports rash.")])
    assert [c.case_id for c in cases] == ["a", "b"]
    assert cases[0].drugs == ["zelvatrin"] and cases[1].events == ["Rash"]


def test_decimals_and_titles_do_not_split_sentences():
    from drug_signal_detector.extract import SENTENCE_RE

    text = "Dr. Smith gave 0.5 mg. No rash."
    assert [m.group(0) for m in SENTENCE_RE.finditer(text)] == [
        "Dr. Smith gave 0.5 mg.",
        " No rash.",
    ]
    # Other abbreviations still split: a documented limitation.
    assert len(list(SENTENCE_RE.finditer("Seen by Nurse A. Then rash."))) == 2
