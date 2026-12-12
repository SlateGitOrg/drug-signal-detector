"""Synthetic product dictionary and two-level event terminology with longest-match lookup."""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from functools import lru_cache
from importlib import resources

TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:['\u2019/][A-Za-z0-9]+)*|[;:]")


@dataclass(frozen=True)
class Token:
    """A word (or ``;`` / ``:``) with its character offsets in the source text."""

    text: str
    start: int
    end: int


def tokenize(text: str) -> list[Token]:
    """Split text into word tokens and the scope-breaking punctuation ``;`` and ``:``."""
    return [Token(m.group(0), m.start(), m.end()) for m in TOKEN_RE.finditer(text)]


def fold(word: str) -> str:
    """Fold plural and inflected forms to a common stem.

    The same function is applied to dictionary terms and to text, so the stem only has to be
    consistent, not linguistically correct: ``headaches`` and ``headache`` both become ``headach``.
    """
    w = word.lower()
    if len(w) > 4 and w.endswith("ies"):
        w = w[:-3] + "y"
    else:
        for suffix in ("ing", "ed", "es", "s"):
            if w.endswith(suffix) and len(w) - len(suffix) >= 3:
                w = w[: -len(suffix)]
                break
    if len(w) > 3 and w.endswith("e"):
        w = w[:-1]
    return w


def fold_phrase(phrase: str) -> tuple[str, ...]:
    """Fold every word of a phrase (punctuation tokens are dropped)."""
    return tuple(fold(t.text) for t in tokenize(phrase) if t.text not in ";:")


@dataclass(frozen=True)
class Entry:
    """One dictionary entry resolved to its concept."""

    kind: str  # "drug" or "event"
    concept: str  # generic name or preferred term
    group: str | None  # organ class for events
    term: str
    level: str  # "generic", "brand", "pt", "llt" or "lay"


@dataclass(frozen=True)
class Match:
    """A dictionary hit over tokens ``[first, last]`` (inclusive) of a token list."""

    first: int
    last: int
    entry: Entry


def _read_csv(name: str) -> list[dict[str, str]]:
    with (
        resources.files("drug_signal_detector.data")
        .joinpath(name)
        .open(encoding="utf-8", newline="") as handle
    ):
        return list(csv.DictReader(handle))


class Lexicon:
    """Drug and event dictionary with tokenised longest-match lookup."""

    def __init__(self, entries: list[Entry], organ_classes: dict[str, str] | None = None):
        self._index: dict[tuple[str, ...], Entry] = {}
        for entry in entries:
            key = fold_phrase(entry.term)
            if not key:
                raise ValueError(f"empty dictionary term: {entry.term!r}")
            existing = self._index.get(key)
            if existing is not None and (existing.kind, existing.concept) != (
                entry.kind,
                entry.concept,
            ):
                raise ValueError(
                    f"term {entry.term!r} folds to the same key as {existing.term!r} "
                    f"but maps to a different concept"
                )
            self._index[key] = entry
        self.entries = list(entries)
        self.max_len = max(len(k) for k in self._index)
        self.organ_classes = dict(organ_classes or {})

    @property
    def drugs(self) -> list[str]:
        """Generic drug names in dictionary order."""
        seen: dict[str, None] = {}
        for e in self.entries:
            if e.kind == "drug":
                seen.setdefault(e.concept, None)
        return list(seen)

    @property
    def preferred_terms(self) -> list[str]:
        """Preferred terms in dictionary order."""
        seen: dict[str, None] = {}
        for e in self.entries:
            if e.kind == "event":
                seen.setdefault(e.concept, None)
        return list(seen)

    def terms_for(self, concept: str, levels: tuple[str, ...] | None = None) -> list[str]:
        """Dictionary terms mapping to a concept, optionally restricted to some levels."""
        return [
            e.term
            for e in self.entries
            if e.concept == concept and (levels is None or e.level in levels)
        ]

    def lookup(self, phrase: str) -> Entry | None:
        """Resolve a whole phrase (not a substring search) to its entry."""
        return self._index.get(fold_phrase(phrase))

    def find(self, tokens: list[Token]) -> list[Match]:
        """Left-to-right, non-overlapping, longest-match lookup over a token list."""
        folded = [fold(t.text) if t.text not in ";:" else t.text for t in tokens]
        matches: list[Match] = []
        i = 0
        while i < len(tokens):
            hit: Match | None = None
            if tokens[i].text not in ";:":
                longest = min(self.max_len, len(tokens) - i)
                for length in range(longest, 0, -1):
                    window = folded[i : i + length]
                    if any(w in ";:" for w in window):
                        continue
                    entry = self._index.get(tuple(window))
                    if entry is not None:
                        hit = Match(i, i + length - 1, entry)
                        break
            if hit is None:
                i += 1
            else:
                matches.append(hit)
                i = hit.last + 1
        return matches


@lru_cache(maxsize=1)
def load_lexicon() -> Lexicon:
    """Load the committed synthetic drug and event dictionaries."""
    entries: list[Entry] = []
    for row in _read_csv("drugs.csv"):
        generic, brand = row["generic"].strip(), row["brand"].strip()
        entries.append(Entry("drug", generic, None, generic, "generic"))
        entries.append(Entry("drug", generic, None, brand, "brand"))
    organ = {r["preferred_term"]: r["organ_class"] for r in _read_csv("preferred_terms.csv")}
    for row in _read_csv("event_terms.csv"):
        pt = row["preferred_term"]
        if pt not in organ:
            raise ValueError(f"event term {row['term']!r} maps to unknown preferred term {pt!r}")
        entries.append(Entry("event", pt, organ[pt], row["term"], row["level"]))
    return Lexicon(entries, organ)
