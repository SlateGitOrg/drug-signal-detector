"""2x2 contingency tables per drug-event pair, PRR and ROR with 95% intervals, Evans criteria."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from drug_signal_detector.extract import CaseExtraction

Z95 = 1.959963984540054
EVANS_PRR = 2.0
EVANS_CHI2 = 4.0
EVANS_N = 3


@dataclass(frozen=True)
class Counts:
    """Case-level counts: cases overall, per drug, per preferred term and per pair."""

    n_cases: int
    drug: dict[str, int]
    event: dict[str, int]
    pair: dict[tuple[str, str], int]


def count_cases(cases: Iterable[CaseExtraction]) -> Counts:
    """Count each case once per drug, once per preferred term and once per pair."""
    n_cases = 0
    drug: Counter[str] = Counter()
    event: Counter[str] = Counter()
    pair: Counter[tuple[str, str]] = Counter()
    for case in cases:
        n_cases += 1
        drug.update(case.drugs)
        event.update(case.events)
        pair.update(case.pairs)
    return Counts(n_cases, dict(drug), dict(event), dict(pair))


def _cells(a: np.ndarray, n_drug: np.ndarray, n_event: np.ndarray, total: int):
    a = np.asarray(a, dtype=float)
    b = np.asarray(n_drug, dtype=float) - a
    c = np.asarray(n_event, dtype=float) - a
    d = total - a - b - c
    return a, b, c, d


def prr_ror(a, b, c, d) -> dict[str, np.ndarray]:
    """PRR and ROR with 95% confidence intervals on the log scale.

    A pair with an empty cell would give 0 or infinity, so 0.5 is added to every cell of that
    table only (Haldane-Anscombe); tables without an empty cell are used as counted.
    """
    a, b, c, d = (np.asarray(x, dtype=float) for x in (a, b, c, d))
    fix = (a == 0) | (b == 0) | (c == 0) | (d == 0)
    a, b, c, d = (np.where(fix, x + 0.5, x) for x in (a, b, c, d))
    prr = (a / (a + b)) / (c / (c + d))
    se_prr = np.sqrt(1 / a - 1 / (a + b) + 1 / c - 1 / (c + d))
    ror = (a * d) / (b * c)
    se_ror = np.sqrt(1 / a + 1 / b + 1 / c + 1 / d)
    return {
        "prr": prr,
        "prr_lo": np.exp(np.log(prr) - Z95 * se_prr),
        "prr_hi": np.exp(np.log(prr) + Z95 * se_prr),
        "ror": ror,
        "ror_lo": np.exp(np.log(ror) - Z95 * se_ror),
        "ror_hi": np.exp(np.log(ror) + Z95 * se_ror),
    }


def yates_chi2(a, b, c, d) -> np.ndarray:
    """Pearson chi-square with Yates continuity correction for a 2x2 table."""
    a, b, c, d = (np.asarray(x, dtype=float) for x in (a, b, c, d))
    total = a + b + c + d
    num = total * np.maximum(np.abs(a * d - b * c) - total / 2, 0) ** 2
    den = (a + b) * (c + d) * (a + c) * (b + d)
    return np.divide(num, den, out=np.zeros_like(num), where=den > 0)


def evans_flag(n, prr, chi2) -> np.ndarray:
    """Evans criteria: n >= 3, PRR >= 2 and Yates chi-square >= 4."""
    return (
        (np.asarray(n) >= EVANS_N)
        & (np.asarray(prr) >= EVANS_PRR)
        & (np.asarray(chi2) >= EVANS_CHI2)
    )


def pair_table(counts: Counts, observed_only: bool = True) -> pd.DataFrame:
    """One row per pair with cells, expected count, PRR, ROR, Yates chi-square and Evans flag.

    ``E`` is the independence expectation ``n_drug * n_event / N``. With
    ``observed_only=False`` every drug-by-event combination with a positive expectation is
    listed, including pairs that were never seen together.
    """
    if observed_only:
        keys = sorted(counts.pair)
    else:
        keys = [(d, e) for d in sorted(counts.drug) for e in sorted(counts.event)]
    drugs = [k[0] for k in keys]
    events = [k[1] for k in keys]
    n = np.array([counts.pair.get(k, 0) for k in keys], dtype=float)
    n_drug = np.array([counts.drug[d] for d in drugs], dtype=float)
    n_event = np.array([counts.event[e] for e in events], dtype=float)
    a, b, c, d = _cells(n, n_drug, n_event, counts.n_cases)
    stats = prr_ror(a, b, c, d)
    chi2 = yates_chi2(a, b, c, d)
    frame = pd.DataFrame(
        {
            "drug": drugs,
            "pt": events,
            "n": n.astype(int),
            "a": a.astype(int),
            "b": b.astype(int),
            "c": c.astype(int),
            "d": d.astype(int),
            "E": n_drug * n_event / counts.n_cases,
            **stats,
            "chi2": chi2,
        }
    )
    frame["evans"] = evans_flag(n, frame["prr"].to_numpy(), chi2)
    return frame
