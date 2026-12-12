import pandas as pd

from drug_signal_detector.evaluate import Ablation, run_ablation, score_extraction, score_recovery
from drug_signal_detector.extract import extract_corpus
from drug_signal_detector.signals import build_signals, rank


def planted(corpus, label):
    return {pair for pair, name in corpus.truth.labels().items() if name == label}


def test_extraction_quality_on_the_synthetic_narratives(corpus, cases):
    scores = score_extraction(corpus, cases)
    assert scores.event_precision >= 0.95
    assert scores.event_recall >= 0.90
    assert scores.modifier_accuracy >= 0.95
    assert scores.drug_precision >= 0.95 and scores.drug_recall >= 0.95
    assert scores.pair_precision >= 0.95


def test_extraction_misses_only_garbled_phrases(corpus, cases):
    scores = score_extraction(corpus, cases)
    garbled = sum(not m.in_lexicon for n in corpus.narratives for m in n.mentions)
    assert scores.n_truth_events - scores.n_predicted_events <= garbled


def test_gps_flags_all_signals_and_no_decoy_or_rare_pair(corpus, table):
    flagged = table.flagged("gps")
    assert planted(corpus, "signal") <= flagged
    assert not flagged & planted(corpus, "decoy")
    assert not flagged & planted(corpus, "rare")
    assert flagged == planted(corpus, "signal")


def test_evans_flags_most_rare_pairs_that_gps_rejects(corpus, table):
    rare = planted(corpus, "rare")
    assert len(table.flagged("evans") & rare) >= 3
    assert not table.flagged("gps") & rare
    result = score_recovery(table, corpus, "evans")
    assert (result.signals_found, result.rare_flagged) == (4, 5)


def test_ignoring_modifiers_flags_every_decoy(corpus, table_ignored):
    assert planted(corpus, "decoy") <= table_ignored.flagged("gps")
    result = score_recovery(table_ignored, corpus, "gps")
    assert (result.decoys_flagged, result.signals_found, result.rare_flagged) == (3, 4, 0)


def test_context_handling_removes_exactly_the_decoys(corpus, table, table_ignored):
    ablation = Ablation(table, table_ignored)
    assert ablation.context_removed() == planted(corpus, "decoy")
    assert ablation.context_added() == set()
    assert planted(corpus, "rare") <= ablation.shrinkage_removed()
    assert ablation.shrinkage_added() == set()


def test_run_ablation_matches_the_fixtures(corpus, table, table_ignored):
    result = run_ablation(corpus)
    assert result.respected.flagged("gps") == table.flagged("gps")
    assert result.ignored.flagged("gps") == table_ignored.flagged("gps")


def test_shrinkage_pulls_rare_pairs_below_their_raw_ratio(corpus, table):
    frame = table.table.set_index(["drug", "pt"])
    for pair in planted(corpus, "rare"):
        row = frame.loc[pair]
        assert row.n == 3 and row.prr >= 2 and row.eb05 < 1.5 and row.ebgm < row.prr / 3


def test_signal_table_sort_is_total_and_stable(table):
    frame = table.table
    keys = list(zip(-frame["eb05"].round(9), frame["drug"], frame["pt"], strict=True))
    assert keys == sorted(keys)
    assert not frame.duplicated(["drug", "pt"]).any()


def test_rank_ignores_input_order(table):
    frame = table.table
    shuffled = frame.sample(frac=1.0, random_state=1)
    pd.testing.assert_frame_equal(rank(shuffled), frame)


def test_signal_table_is_identical_across_runs(corpus, table):
    again = build_signals(extract_corpus(corpus.texts()))
    pd.testing.assert_frame_equal(again.table, table.table)
    assert again.fit == table.fit


def test_flag_columns_follow_their_rules(table):
    frame = table.table
    assert ((frame["eb05"] >= 2) == frame["flag_gps"]).all()
    assert (
        ((frame["n"] >= 3) & (frame["prr"] >= 2) & (frame["chi2"] >= 4)) == frame["flag_evans"]
    ).all()
    assert (frame["eb05"] <= frame["ebgm"]).all() and (frame["ebgm"] <= frame["eb95"]).all()


def test_fitted_prior_is_a_proper_mixture(table):
    prior = table.fit.prior
    assert table.fit.converged and table.fit.n_pairs == 1000
    assert 0 < prior.p < 1 and prior.mean() > 0.9
