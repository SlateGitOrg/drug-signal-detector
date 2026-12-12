"""Scoring against the generator's hidden truth: extraction quality, signal recovery, ablation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from drug_signal_detector.context import AFFIRMED
from drug_signal_detector.extract import CaseExtraction, extract_corpus
from drug_signal_detector.signals import SignalTable, build_signals
from drug_signal_detector.synth import Corpus


@dataclass(frozen=True)
class ExtractionScores:
    """Mention-level scores of the extractor against the generator's truth."""

    event_precision: float
    event_recall: float
    drug_precision: float
    drug_recall: float
    modifier_accuracy: float
    pair_precision: float
    pair_recall: float
    n_truth_events: int
    n_predicted_events: int


def _ratio(num: int, den: int) -> float:
    return num / den if den else 1.0


def score_extraction(corpus: Corpus, cases: Sequence[CaseExtraction]) -> ExtractionScores:
    """Compare affirmed mentions and modifiers with the truth of every narrative.

    A predicted mention matches a true one when case, kind, concept and start offset agree.
    Modifier accuracy is measured over event and drug mentions found in both.
    """
    by_id = {c.case_id: c for c in cases}
    stats = {"event": [0, 0, 0], "drug": [0, 0, 0]}  # true affirmed, predicted affirmed, both
    mod_total = mod_right = 0
    pair_truth = pair_pred = pair_both = 0
    for narrative in corpus.narratives:
        case = by_id[narrative.case_id]
        truth = {(m.kind, m.concept, m.start): m for m in narrative.mentions}
        pred = {(m.kind, m.concept, m.start): m for m in case.mentions}
        for key, mention in truth.items():
            if key in pred:
                mod_total += 1
                mod_right += pred[key].modifier == mention.modifier
        for kind in ("event", "drug"):
            t = {k for k, m in truth.items() if k[0] == kind and m.modifier == AFFIRMED}
            p = {k for k, m in pred.items() if k[0] == kind and m.modifier == AFFIRMED}
            stats[kind][0] += len(t)
            stats[kind][1] += len(p)
            stats[kind][2] += len(t & p)
        t_drugs = {k[1] for k, m in truth.items() if k[0] == "drug" and m.modifier == AFFIRMED}
        t_events = {k[1] for k, m in truth.items() if k[0] == "event" and m.modifier == AFFIRMED}
        t_pairs = {(d, e) for d in t_drugs for e in t_events}
        p_pairs = set(case.pairs)
        pair_truth += len(t_pairs)
        pair_pred += len(p_pairs)
        pair_both += len(t_pairs & p_pairs)
    ev, dr = stats["event"], stats["drug"]
    return ExtractionScores(
        event_precision=_ratio(ev[2], ev[1]),
        event_recall=_ratio(ev[2], ev[0]),
        drug_precision=_ratio(dr[2], dr[1]),
        drug_recall=_ratio(dr[2], dr[0]),
        modifier_accuracy=_ratio(mod_right, mod_total),
        pair_precision=_ratio(pair_both, pair_pred),
        pair_recall=_ratio(pair_both, pair_truth),
        n_truth_events=ev[0],
        n_predicted_events=ev[1],
    )


@dataclass(frozen=True)
class Recovery:
    """How one method's flags line up with the planted truth."""

    method: str
    signals_found: int
    signals_total: int
    decoys_flagged: int
    decoys_total: int
    rare_flagged: int
    rare_total: int
    other_flagged: int
    n_flagged: int


def score_recovery(table: SignalTable, corpus: Corpus, method: str) -> Recovery:
    """Count planted signals, decoys and rare pairs among the pairs a method flags."""
    flagged = table.flagged(method)
    labels = corpus.truth.labels()
    count = {"signal": 0, "decoy": 0, "rare": 0}
    other = 0
    for pair in flagged:
        label = labels.get(pair)
        if label is None:
            other += 1
        else:
            count[label] += 1
    truth = corpus.truth
    return Recovery(
        method,
        count["signal"],
        len(truth.signals),
        count["decoy"],
        len(truth.decoys),
        count["rare"],
        len(truth.rare),
        other,
        len(flagged),
    )


@dataclass(frozen=True)
class Ablation:
    """Two signal tables, modifiers respected and ignored; each carries Evans and GPS flags."""

    respected: SignalTable
    ignored: SignalTable

    def context_removed(self) -> set[tuple[str, str]]:
        """GPS flags that exist only because modifiers were ignored."""
        return self.ignored.flagged("gps") - self.respected.flagged("gps")

    def context_added(self) -> set[tuple[str, str]]:
        """GPS flags that exist only when modifiers are respected."""
        return self.respected.flagged("gps") - self.ignored.flagged("gps")

    def shrinkage_removed(self) -> set[tuple[str, str]]:
        """Pairs Evans flags on the respected counts that GPS does not."""
        return self.respected.flagged("evans") - self.respected.flagged("gps")

    def shrinkage_added(self) -> set[tuple[str, str]]:
        """Pairs GPS flags on the respected counts that Evans does not."""
        return self.respected.flagged("gps") - self.respected.flagged("evans")


def run_ablation(corpus: Corpus) -> Ablation:
    """Score the same narratives with and without modifier handling."""
    texts = corpus.texts()
    return Ablation(
        build_signals(extract_corpus(texts, respect_modifiers=True)),
        build_signals(extract_corpus(texts, respect_modifiers=False)),
    )
