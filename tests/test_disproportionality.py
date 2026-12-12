import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from drug_signal_detector.disproportionality import (
    Counts,
    count_cases,
    evans_flag,
    pair_table,
    prr_ror,
    yates_chi2,
)
from drug_signal_detector.extract import extract_case


def test_prr_and_ror_reference_table():
    r = prr_ror(20, 80, 100, 1800)
    assert float(r["prr"]) == pytest.approx(3.8, abs=1e-9)
    assert (float(r["prr_lo"]), float(r["prr_hi"])) == pytest.approx((2.457, 5.876), abs=1e-3)
    assert float(r["ror"]) == pytest.approx(4.5, abs=1e-9)
    assert (float(r["ror_lo"]), float(r["ror_hi"])) == pytest.approx((2.649, 7.643), abs=1e-3)


def test_yates_chi_square_by_hand():
    # N=2000, |ad-bc| = 28000, (28000 - 1000)^2 * 2000 / (100 * 1900 * 120 * 1880)
    expected = 27000**2 * 2000 / (100 * 1900 * 120 * 1880)
    assert float(yates_chi2(20, 80, 100, 1800)) == pytest.approx(expected)


def test_empty_cell_gets_a_half_count_and_stays_finite():
    r = prr_ror(5, 45, 0, 950)
    assert np.isfinite(r["prr"]) and np.isfinite(r["ror_hi"])
    assert float(r["prr"]) == pytest.approx((5.5 / 51.0) / (0.5 / 951.0))


def test_evans_thresholds_are_inclusive():
    assert evans_flag([3], [2.0], [4.0])[0]
    assert not evans_flag([2], [9.0], [9.0])[0]
    assert not evans_flag([3], [1.99], [9.0])[0]
    assert not evans_flag([3], [9.0], [3.99])[0]


def test_counts_use_each_case_once():
    cases = [
        extract_case("1", "Took Zelvia. Nausea, nausea and more nausea."),
        extract_case("2", "Took Zelvia. Denies nausea."),
        extract_case("3", "Took Korpamex. Reports nausea."),
        extract_case("4", "Caller asked about the dosing schedule."),
    ]
    counts = count_cases(cases)
    assert counts == Counts(
        4,
        {"zelvatrin": 2, "korpamide": 1},
        {"Nausea": 2},
        {("zelvatrin", "Nausea"): 1, ("korpamide", "Nausea"): 1},
    )


def test_pair_table_cells_and_expected_count():
    counts = Counts(2000, {"d": 100}, {"e": 120}, {("d", "e"): 20})
    row = pair_table(counts).iloc[0]
    assert (row.a, row.b, row.c, row.d) == (20, 80, 100, 1800)
    assert row.E == pytest.approx(100 * 120 / 2000)
    assert row.prr == pytest.approx(3.8) and bool(row.evans)


def test_full_grid_lists_pairs_never_seen_together():
    counts = Counts(100, {"d1": 10, "d2": 20}, {"e1": 5, "e2": 8}, {("d1", "e1"): 1})
    grid = pair_table(counts, observed_only=False)
    assert len(grid) == 4 and grid["n"].sum() == 1
    assert len(pair_table(counts)) == 1


def test_real_table_cells_add_up(table):
    frame = table.table
    total = frame["a"] + frame["b"] + frame["c"] + frame["d"]
    assert (total == table.counts.n_cases).all()
    assert (frame["a"] == frame["n"]).all() and (frame[["b", "c", "d"]] >= 0).all().all()


@given(st.integers(1, 200), st.integers(1, 500), st.integers(1, 500), st.integers(1, 5000))
def test_chi_square_is_non_negative_and_ci_brackets_the_estimate(a, b, c, d):
    r = prr_ror(a, b, c, d)
    assert float(yates_chi2(a, b, c, d)) >= 0
    assert float(r["prr_lo"]) <= float(r["prr"]) <= float(r["prr_hi"])
    assert float(r["ror_lo"]) <= float(r["ror"]) <= float(r["ror_hi"])
