"""ConText-style modifier detection: negated, historical, hypothetical, other-experiencer.

A trigger phrase opens a scope in one direction. The scope runs for at most ``window`` tokens and
stops early at a terminator. Hard terminators (``but``, ``however``, ``;`` ...) end every scope;
soft terminators (``reports``, ``developed`` ...) end only the scopes that exclude a mention, and
only once the scope holds a content token, so "her mother reports migraines" keeps the migraines
with the mother, "denies rash and reports nausea" lets the nausea through and "never had a rash"
stays negated.
"""

from __future__ import annotations

from dataclasses import dataclass

from drug_signal_detector.lexicon import Token

AFFIRMED = "affirmed"
NEGATED = "negated"
HISTORICAL = "historical"
HYPOTHETICAL = "hypothetical"
OTHER = "other_experiencer"

MODIFIERS = (AFFIRMED, NEGATED, HISTORICAL, HYPOTHETICAL, OTHER)
# When several scopes cover one mention the strongest exclusion wins.
PRECEDENCE = (OTHER, HYPOTHETICAL, NEGATED, HISTORICAL)

WINDOW = 10
FORWARD = "forward"
BACKWARD = "backward"


@dataclass(frozen=True)
class Trigger:
    phrase: tuple[str, ...]
    modifier: str
    direction: str


def _t(modifier: str, direction: str, *phrases: str) -> list[Trigger]:
    return [Trigger(tuple(p.split()), modifier, direction) for p in phrases]


TRIGGERS: list[Trigger] = [
    *_t(
        NEGATED,
        FORWARD,
        "no",
        "denies",
        "denied",
        "denying",
        "without",
        "not",
        "never",
        "negative for",
        "free of",
        "absence of",
        "no evidence of",
        "no signs of",
        "didn't",
        "doesn't",
        "hasn't",
        "wasn't",
    ),
    *_t(
        NEGATED,
        BACKWARD,
        "ruled out",
        "not present",
        "not observed",
        "was negative",
        "is absent",
        "was absent",
    ),
    *_t(
        HISTORICAL,
        FORWARD,
        "history of",
        "hx of",
        "h/o",
        "previous",
        "previously",
        "prior",
        "remote",
        "formerly",
        "used to",
    ),
    *_t(
        HYPOTHETICAL,
        FORWARD,
        "if",
        "should",
        "in case of",
        "in the event of",
        "watch for",
        "monitor for",
        "risk of",
        "may develop",
        "could develop",
        "possible",
        "counselled about",
        "warned about",
    ),
    *_t(
        OTHER,
        FORWARD,
        "mother",
        "father",
        "sister",
        "brother",
        "aunt",
        "uncle",
        "grandmother",
        "grandfather",
        "daughter",
        "son",
        "husband",
        "wife",
        "cousin",
        "sibling",
        "family",
        "relative",
        "neighbour",
        "friend",
        "colleague",
    ),
]

HARD_TERMINATORS = frozenset(
    {
        ";",
        ":",
        "but",
        "however",
        "although",
        "though",
        "except",
        "yet",
        "whereas",
        "while",
        "since",
        "after",
        "during",
        "following",
        "because",
        "otherwise",
    }
)
SOFT_TERMINATORS = frozenset(
    {
        "reports",
        "reported",
        "complains",
        "complained",
        "c/o",
        "developed",
        "presents",
        "presented",
        "experienced",
        "noted",
        "had",
        "has",
        "gets",
    }
)
# Auxiliaries that can sit between a trigger and its verb ("denies having had rash").
AUXILIARIES = frozenset({"have", "having", "been", "any"})


@dataclass(frozen=True)
class TriggerHit:
    """A trigger found in a token list: tokens ``[first, last]`` inclusive."""

    trigger: Trigger
    first: int
    last: int


def _norm(token: Token) -> str:
    return token.text.lower().replace("’", "'")


_BY_FIRST_WORD: dict[str, list[Trigger]] = {}
for _trigger in sorted(TRIGGERS, key=lambda t: -len(t.phrase)):
    _BY_FIRST_WORD.setdefault(_trigger.phrase[0], []).append(_trigger)


def find_triggers(tokens: list[Token]) -> list[TriggerHit]:
    """All trigger phrases in a token list (longest phrase first at each position)."""
    words = [_norm(t) for t in tokens]
    hits: list[TriggerHit] = []
    for i, word in enumerate(words):
        for trig in _BY_FIRST_WORD.get(word, ()):
            n = len(trig.phrase)
            if tuple(words[i : i + n]) == trig.phrase:
                hits.append(TriggerHit(trig, i, i + n - 1))
    return hits


def _scope(
    hit: TriggerHit, words: list[str], size: int, window: int = WINDOW
) -> tuple[int, int] | None:
    """Token range ``[lo, hi]`` covered by a trigger, or ``None`` if empty."""
    soft = hit.trigger.modifier != OTHER
    # A soft terminator ends a scope only after the scope has taken a content token. Directly
    # after the trigger it is the verb of the negated clause ("never had a rash", "has not
    # experienced rash"), not the start of a new assertion.
    if hit.trigger.direction == FORWARD:
        lo = hit.last + 1
        hi = lo - 1
        content = False
        while hi + 1 < size and hi - lo + 1 < window:
            word = words[hi + 1]
            if word in HARD_TERMINATORS or (soft and content and word in SOFT_TERMINATORS):
                break
            content = content or (word not in SOFT_TERMINATORS and word not in AUXILIARIES)
            hi += 1
        return (lo, hi) if hi >= lo else None
    hi = hit.first - 1
    lo = hi + 1
    content = False
    while lo - 1 >= 0 and hi - lo + 1 < window:
        word = words[lo - 1]
        if word in HARD_TERMINATORS or (soft and content and word in SOFT_TERMINATORS):
            break
        content = content or (word not in SOFT_TERMINATORS and word not in AUXILIARIES)
        lo -= 1
    return (lo, hi) if hi >= lo else None


def classify_spans(
    tokens: list[Token], spans: list[tuple[int, int]]
) -> list[tuple[str, list[str]]]:
    """Modifier for each mention span (token indexes, inclusive) of one sentence.

    Returns ``(modifier, trigger_texts)`` per span; ``affirmed`` when no scope covers the span.
    """
    words = [_norm(t) for t in tokens]
    scopes: list[tuple[TriggerHit, tuple[int, int]]] = []
    for hit in find_triggers(tokens):
        scope = _scope(hit, words, len(tokens))
        if scope is not None:
            scopes.append((hit, scope))
    out: list[tuple[str, list[str]]] = []
    for first, last in spans:
        covering = [
            h
            for h, (lo, hi) in scopes
            if lo <= first and last <= hi and not (first <= h.last and h.first <= last)
        ]
        if not covering:
            out.append((AFFIRMED, []))
            continue
        mods = {h.trigger.modifier for h in covering}
        chosen = next(m for m in PRECEDENCE if m in mods)
        out.append((chosen, [" ".join(h.trigger.phrase) for h in covering]))
    return out
