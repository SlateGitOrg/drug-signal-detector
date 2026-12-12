"""Ranked signal table combining disproportionality statistics and Gamma-Poisson shrinkage."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import pandas as pd

from drug_signal_detector import gps
from drug_signal_detector.disproportionality import Counts, count_cases, pair_table
from drug_signal_detector.extract import CaseExtraction

EB05_THRESHOLD = 2.0

COLUMNS = [
    "drug",
    "pt",
    "n",
    "E",
    "prr",
    "ror",
    "ebgm",
    "eb05",
    "eb95",
    "flag_gps",
    "flag_evans",
]


@dataclass(frozen=True)
class SignalTable:
    """Ranked pair table plus the fitted prior and the counts it came from."""

    table: pd.DataFrame
    fit: gps.FitResult
    counts: Counts

    def flagged(self, method: str) -> set[tuple[str, str]]:
        """Pairs flagged by ``gps`` (EB05 >= 2) or ``evans``."""
        column = {"gps": "flag_gps", "evans": "flag_evans"}[method]
        rows = self.table[self.table[column]]
        return set(zip(rows["drug"], rows["pt"], strict=True))


def rank(table: pd.DataFrame) -> pd.DataFrame:
    """Sort by EB05 descending, then drug, then preferred term.

    EB05 is rounded to 9 decimals so the order does not depend on floating-point noise, and
    (drug, preferred term) is unique per row, which makes the order total.
    """
    keyed = table.assign(_key=table["eb05"].round(9))
    keyed = keyed.sort_values(
        ["_key", "drug", "pt"], ascending=[False, True, True], kind="mergesort"
    )
    return keyed.drop(columns="_key").reset_index(drop=True)


def build_signals(cases: Iterable[CaseExtraction]) -> SignalTable:
    """Fit the prior on every drug-event combination and score the observed pairs."""
    counts = count_cases(cases)
    grid = pair_table(counts, observed_only=False)
    fit = gps.fit_prior(grid["n"].to_numpy(), grid["E"].to_numpy())
    table = pair_table(counts, observed_only=True)
    n = table["n"].to_numpy(dtype=float)
    e = table["E"].to_numpy()
    lo, hi = gps.eb_interval(n, e, fit.prior)
    table["ebgm"] = gps.ebgm(n, e, fit.prior)
    table["eb05"] = lo
    table["eb95"] = hi
    table["flag_gps"] = table["eb05"] >= EB05_THRESHOLD
    table["flag_evans"] = table["evans"]
    return SignalTable(rank(table), fit, counts)
