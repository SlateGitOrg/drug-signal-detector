"""Command line interface: gen, extract, signals, ablate, evaluate."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

from drug_signal_detector import __version__
from drug_signal_detector.evaluate import run_ablation, score_extraction, score_recovery
from drug_signal_detector.extract import CaseExtraction, extract_corpus
from drug_signal_detector.signals import SignalTable, build_signals
from drug_signal_detector.synth import (
    DEFAULT_CASES,
    DEFAULT_SEED,
    Corpus,
    generate,
    read_corpus,
    write_corpus,
)


def format_table(headers: Sequence[str], rows: Sequence[Sequence[str]], left: Sequence[int]) -> str:
    """Plain-text table; columns listed in ``left`` are left-aligned, the rest right-aligned."""
    widths = [
        max(len(h), *(len(r[i]) for r in rows)) if rows else len(h) for i, h in enumerate(headers)
    ]

    def line(cells: Sequence[str]) -> str:
        parts = [
            c.ljust(widths[i]) if i in left else c.rjust(widths[i]) for i, c in enumerate(cells)
        ]
        return "  ".join(parts).rstrip()

    return "\n".join([line(headers), line(["-" * w for w in widths]), *(line(r) for r in rows)])


def _add_data_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="generator seed")
    parser.add_argument("--cases", type=int, default=DEFAULT_CASES, help="number of narratives")
    parser.add_argument("--data", type=Path, help="directory written by `gen` (skips generation)")


def _load(args: argparse.Namespace) -> Corpus:
    if args.data is not None:
        return read_corpus(args.data)
    return generate(args.seed, args.cases)


def cmd_gen(args: argparse.Namespace) -> int:
    corpus = generate(args.seed, args.cases)
    write_corpus(corpus, args.out)
    print(f"wrote {len(corpus.narratives)} narratives, mentions and truth to {args.out}")
    return 0


def cmd_extract(args: argparse.Namespace) -> int:
    corpus = _load(args)
    cases: list[CaseExtraction] = extract_corpus(corpus.texts())
    rows: list[list[str]] = []
    for case in cases:
        if args.case and case.case_id != args.case:
            continue
        for m in case.mentions:
            rows.append(
                [
                    case.case_id,
                    m.kind,
                    m.text,
                    m.concept,
                    m.modifier,
                    ", ".join(m.triggers) or "-",
                    f"{m.start}-{m.end}",
                ]
            )
    shown = rows if args.limit <= 0 else rows[: args.limit]
    headers = ["case", "kind", "text", "concept", "modifier", "trigger", "span"]
    print(format_table(headers, shown, left=[0, 1, 2, 3, 4, 5]))
    if len(shown) < len(rows):
        print(f"... {len(rows) - len(shown)} more mentions")
    return 0


def _signal_rows(table: SignalTable, corpus: Corpus, method: str, top: int) -> list[list[str]]:
    frame = table.table
    if method == "evans":
        frame = frame[frame["flag_evans"]].sort_values(
            ["prr", "drug", "pt"], ascending=[False, True, True], kind="mergesort"
        )
    rows = []
    for rank, row in enumerate(frame.head(top).itertuples(index=False), start=1):
        flag = row.flag_gps if method == "gps" else row.flag_evans
        rows.append(
            [
                str(rank),
                row.drug,
                row.pt,
                str(row.n),
                f"{row.E:.2f}",
                f"{row.prr:.2f}",
                f"{row.ebgm:.2f}",
                f"{row.eb05:.2f}",
                "yes" if flag else "no",
                _label(corpus, row.drug, row.pt),
            ]
        )
    return rows


def cmd_signals(args: argparse.Namespace) -> int:
    corpus = _load(args)
    cases = extract_corpus(corpus.texts(), respect_modifiers=not args.ignore_modifiers)
    table = build_signals(cases)
    mode = "modifiers ignored" if args.ignore_modifiers else "modifiers respected"
    rule = "EB05 >= 2" if args.method == "gps" else "Evans: n >= 3, PRR >= 2, chi2 >= 4"
    print(f"{len(corpus.narratives)} narratives, {mode}; flag rule: {rule}")
    headers = ["#", "drug", "preferred term", "n", "E", "PRR", "EBGM", "EB05", "flag", "truth"]
    rows = _signal_rows(table, corpus, args.method, args.top)
    print(format_table(headers, rows, left=[1, 2, 8, 9]))
    total = len(table.flagged(args.method))
    print(f"{total} pairs flagged by {args.method}; showing the top {len(rows)}")
    return 0


def _label(corpus: Corpus, drug: str, pt: str) -> str:
    return corpus.truth.labels().get((drug, pt), "-")


def _name(label: str) -> str:
    return "unplanted" if label == "-" else label


def _stats(table: SignalTable, pair: tuple[str, str]) -> tuple[int, float, float, float]:
    """(n, E, PRR, EB05) of a pair; zeros when the pair was never seen."""
    frame = table.table
    row = frame[(frame["drug"] == pair[0]) & (frame["pt"] == pair[1])]
    if row.empty:
        return 0, 0.0, 0.0, 0.0
    r = row.iloc[0]
    return int(r["n"]), float(r["E"]), float(r["prr"]), float(r["eb05"])


def _pair_lines(
    pairs: set[tuple[str, str]],
    corpus: Corpus,
    describe: Callable[[tuple[str, str]], str],
    limit: int = 6,
) -> list[str]:
    ordered = sorted(pairs, key=lambda p: (_name(_label(corpus, *p)), p))
    lines = [
        f"    {d} / {pt} [{_name(_label(corpus, d, pt))}]: {describe((d, pt))}"
        for d, pt in ordered[:limit]
    ]
    if len(ordered) > limit:
        lines.append(f"    ... {len(ordered) - limit} more")
    return lines


def _by_label(pairs: set[tuple[str, str]], corpus: Corpus) -> str:
    counts: dict[str, int] = {}
    for pair in pairs:
        name = _name(_label(corpus, *pair))
        counts[name] = counts.get(name, 0) + 1
    return ", ".join(f"{counts[k]} {k}" for k in sorted(counts)) or "none"


def cmd_ablate(args: argparse.Namespace) -> int:
    corpus = _load(args)
    result = run_ablation(corpus)
    respected, ignored = result.respected, result.ignored
    print(f"Ablation on {len(corpus.narratives)} narratives (seed {corpus.truth.seed})")
    print()
    print("Context handling (GPS, EB05 >= 2)")
    print(f"  modifiers ignored:   {len(ignored.flagged('gps'))} pairs flagged")
    print(f"  modifiers respected: {len(respected.flagged('gps'))} pairs flagged")
    removed = result.context_removed()
    print(f"  removed by context handling: {len(removed)} ({_by_label(removed, corpus)})")

    def context_detail(pair: tuple[str, str]) -> str:
        before, after = _stats(ignored, pair), _stats(respected, pair)
        return f"n {before[0]} -> {after[0]}, EB05 {before[3]:.2f} -> {after[3]:.2f}"

    print("\n".join(_pair_lines(removed, corpus, context_detail)))
    print(f"  added by context handling: {len(result.context_added())}")
    print()
    print("Shrinkage (modifiers respected)")
    print(f"  Evans criteria (no shrinkage): {len(respected.flagged('evans'))} pairs flagged")
    print(f"  GPS (EB05 >= 2):               {len(respected.flagged('gps'))} pairs flagged")
    cut = result.shrinkage_removed()
    print(f"  removed by shrinkage: {len(cut)} ({_by_label(cut, corpus)})")

    def shrinkage_detail(pair: tuple[str, str]) -> str:
        n, e, prr, eb05 = _stats(respected, pair)
        return f"n {n}, E {e:.2f}, PRR {prr:.2f}, EB05 {eb05:.2f}"

    print("\n".join(_pair_lines(cut, corpus, shrinkage_detail)))
    print(f"  added by shrinkage: {len(result.shrinkage_added())}")
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    corpus = _load(args)
    cases = extract_corpus(corpus.texts())
    ex = score_extraction(corpus, cases)
    print(f"Extraction ({len(corpus.narratives)} narratives)")
    print(f"  affirmed events: precision {ex.event_precision:.3f}, recall {ex.event_recall:.3f}")
    print(f"  affirmed drugs:  precision {ex.drug_precision:.3f}, recall {ex.drug_recall:.3f}")
    print(f"  drug-event pairs: precision {ex.pair_precision:.3f}, recall {ex.pair_recall:.3f}")
    print(f"  modifier accuracy: {ex.modifier_accuracy:.3f}")
    table = build_signals(cases)
    prior = table.fit.prior
    print()
    print(
        f"Fitted prior: P={prior.p:.3f}, Gamma({prior.alpha1:.1f}, {prior.beta1:.1f}) + "
        f"Gamma({prior.alpha2:.1f}, {prior.beta2:.1f}), log-likelihood {table.fit.loglik:.1f}"
    )
    print()
    print("Recovery of planted structure")
    for method in ("gps", "evans"):
        r = score_recovery(table, corpus, method)
        print(
            f"  {method:5s} signals {r.signals_found}/{r.signals_total}, "
            f"decoys {r.decoys_flagged}/{r.decoys_total}, rare {r.rare_flagged}/{r.rare_total}, "
            f"other pairs {r.other_flagged} (flagged in total: {r.n_flagged})"
        )
    ignored = build_signals(extract_corpus(corpus.texts(), respect_modifiers=False))
    r = score_recovery(ignored, corpus, "gps")
    print(
        f"  gps with modifiers ignored: signals {r.signals_found}/{r.signals_total}, "
        f"decoys {r.decoys_flagged}/{r.decoys_total}, rare {r.rare_flagged}/{r.rare_total}"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="drug-signal-detector",
        description="Adverse-event signal detection from case narratives.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    gen = sub.add_parser("gen", help="write synthetic narratives and hidden truth to a directory")
    gen.add_argument("--out", type=Path, required=True)
    gen.add_argument("--seed", type=int, default=DEFAULT_SEED)
    gen.add_argument("--cases", type=int, default=DEFAULT_CASES)
    gen.set_defaults(func=cmd_gen)

    ext = sub.add_parser("extract", help="print the mention table")
    _add_data_options(ext)
    ext.add_argument("--case", help="only this case id")
    ext.add_argument("--limit", type=int, default=20, help="rows to print (0 for all)")
    ext.set_defaults(func=cmd_extract)

    sig = sub.add_parser("signals", help="ranked signal table")
    _add_data_options(sig)
    sig.add_argument("--method", choices=["gps", "evans"], default="gps")
    sig.add_argument("--top", type=int, default=10)
    sig.add_argument("--ignore-modifiers", action="store_true", help="count every dictionary hit")
    sig.set_defaults(func=cmd_signals)

    abl = sub.add_parser("ablate", help="signals with modifiers ignored versus respected")
    _add_data_options(abl)
    abl.set_defaults(func=cmd_ablate)

    ev = sub.add_parser("evaluate", help="score extraction and signal recovery against the truth")
    _add_data_options(ev)
    ev.set_defaults(func=cmd_evaluate)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
