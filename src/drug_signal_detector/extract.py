"""Per-case affirmed drug and event mentions, and the modifiers that excluded the rest."""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field

from drug_signal_detector.context import AFFIRMED, classify_spans
from drug_signal_detector.lexicon import Lexicon, load_lexicon, tokenize

# A sentence ends at ., ! or ?. A full stop inside a number ("0.5 mg") or after a common title or
# abbreviation ("Dr.", "vs.") does not end it; other abbreviations still split.
SENTENCE_RE = re.compile(r"(?:\b(?:Dr|Mr|Mrs|Ms|Prof|St|vs)\.|(?<=\d)\.(?=\d)|[^.!?])+(?:[.!?]+|$)")


@dataclass(frozen=True)
class Mention:
    """A dictionary hit in a narrative with its resolved concept and modifier."""

    kind: str  # "drug" or "event"
    text: str
    start: int
    end: int
    concept: str
    group: str | None
    modifier: str
    triggers: tuple[str, ...] = ()

    @property
    def affirmed(self) -> bool:
        return self.modifier == AFFIRMED


@dataclass
class CaseExtraction:
    """Everything extracted from one narrative."""

    case_id: str
    mentions: list[Mention] = field(default_factory=list)

    def counted(self, kind: str) -> list[Mention]:
        return [m for m in self.mentions if m.kind == kind and m.affirmed]

    @property
    def drugs(self) -> list[str]:
        """Distinct generic names of affirmed drug mentions, sorted."""
        return sorted({m.concept for m in self.counted("drug")})

    @property
    def events(self) -> list[str]:
        """Distinct preferred terms of affirmed event mentions, sorted."""
        return sorted({m.concept for m in self.counted("event")})

    @property
    def pairs(self) -> list[tuple[str, str]]:
        """Case-level drug by preferred-term pairs."""
        return [(d, e) for d in self.drugs for e in self.events]

    @property
    def excluded(self) -> list[Mention]:
        """Mentions kept out of the counts, each carrying the modifier that excluded it."""
        return [m for m in self.mentions if not m.affirmed]


def extract_case(
    case_id: str,
    text: str,
    lexicon: Lexicon | None = None,
    respect_modifiers: bool = True,
) -> CaseExtraction:
    """Extract drug and event mentions from one narrative.

    With ``respect_modifiers=False`` every dictionary hit counts as affirmed; this is the
    keyword-counting baseline used by the ablation.
    """
    lex = lexicon or load_lexicon()
    result = CaseExtraction(case_id)
    for sentence in SENTENCE_RE.finditer(text):
        base = sentence.start()
        tokens = tokenize(sentence.group(0))
        matches = lex.find(tokens)
        if not matches:
            continue
        verdicts = classify_spans(tokens, [(m.first, m.last) for m in matches])
        for match, (modifier, triggers) in zip(matches, verdicts, strict=True):
            start = base + tokens[match.first].start
            end = base + tokens[match.last].end
            result.mentions.append(
                Mention(
                    kind=match.entry.kind,
                    text=text[start:end],
                    start=start,
                    end=end,
                    concept=match.entry.concept,
                    group=match.entry.group,
                    modifier=modifier if respect_modifiers else AFFIRMED,
                    triggers=tuple(triggers) if respect_modifiers else (),
                )
            )
    return result


def extract_corpus(
    narratives: Iterable[tuple[str, str]],
    lexicon: Lexicon | None = None,
    respect_modifiers: bool = True,
) -> list[CaseExtraction]:
    """Extract every ``(case_id, text)`` narrative."""
    lex = lexicon or load_lexicon()
    return [extract_case(cid, text, lex, respect_modifiers) for cid, text in narratives]
