"""Seeded generator of adverse-event case narratives with hidden truth.

Each case is planned first (which drugs, which events, with which modifier) and then rendered from
sentence templates, so every mention in the text has a known concept, modifier and character span.
Planted structure:

* four true signals, relative reporting 4-6 times the background rate;
* three decoys, drug-event pairs that co-occur mostly as negated, historical or hypothetical
  mentions (the drug's narratives often say "denies feeling down");
* five rare pairs seen exactly three times with an expected count of about 0.3-0.6, which pass the
  Evans criteria by chance.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from drug_signal_detector.context import (
    AFFIRMED,
    HISTORICAL,
    HYPOTHETICAL,
    NEGATED,
    OTHER,
)
from drug_signal_detector.lexicon import Lexicon, load_lexicon, tokenize

DEFAULT_SEED = 13
DEFAULT_CASES = 8000

# Preferred terms from most to least frequent background event.
PT_BY_RATE = [
    "Headache", "Fatigue", "Nausea", "Dizziness", "Insomnia", "Cough", "Diarrhoea", "Back pain",
    "Abdominal pain", "Somnolence", "Rash", "Constipation", "Pruritus", "Myalgia", "Anxiety",
    "Dyspepsia", "Vomiting", "Arthralgia", "Pyrexia", "Nasal congestion", "Hyperhidrosis",
    "Weight gain", "Tremor", "Oedema", "Agitation", "Dry skin", "Hypertension", "Palpitations",
    "Migraine", "Asthenia", "Irritability", "Appetite decreased", "Alopecia", "Muscle cramps",
    "Depressed mood", "Urticaria", "Bruising", "Chest pain", "Dyspnoea", "Seizure",
]  # fmt: skip
RATE_TOP = 0.08
RATE_BOTTOM = 0.0018
LIFT_SIGMA = 0.25  # log-scale spread of per-pair background heterogeneity
ZIPF_EXPONENT = 1.0

# (drug rank, event, relative reporting) with ranks counted from the most used drug.
SIGNAL_PLAN = [(5, "Somnolence", 4.0), (6, "Pyrexia", 4.5), (8, "Constipation", 6.0),
               (10, "Anxiety", 5.0)]  # fmt: skip
# (drug rank, event, hiding modifier)
DECOY_PLAN = [
    (7, "Depressed mood", NEGATED),
    (9, "Alopecia", HISTORICAL),
    (11, "Muscle cramps", HYPOTHETICAL),
]
# (drug rank, event) seen exactly three times
RARE_PLAN = [(21, "Urticaria"), (22, "Bruising"), (23, "Chest pain"), (24, "Dyspnoea"),
             (25, "Seizure")]  # fmt: skip
RARE_COUNT = 3
DECOY_RATE = 0.14  # share of a decoy drug's cases that carry the hiding mention
MISSPELL_RATE = 0.03

NOISE_NEGATED = (0.22, 0.05)  # first and second negated mention per case
NOISE_HISTORICAL = 0.07
NOISE_HYPOTHETICAL = 0.05
NOISE_FAMILY = 0.033
HISTORICAL_DRUG_RATE = 0.03

SENTENCE_COUNT_WEIGHTS = (0.2, 0.35, 0.3, 0.15)  # target sentences 2..5


@dataclass(frozen=True)
class TruthMention:
    """A mention as written by the generator."""

    kind: str
    concept: str
    modifier: str
    start: int
    end: int
    in_lexicon: bool = True


@dataclass
class Narrative:
    case_id: str
    text: str
    mentions: list[TruthMention] = field(default_factory=list)


@dataclass(frozen=True)
class PlantedSignal:
    drug: str
    pt: str
    relative_reporting: float


@dataclass(frozen=True)
class PlantedDecoy:
    drug: str
    pt: str
    modifier: str


@dataclass(frozen=True)
class PlantedRare:
    drug: str
    pt: str


@dataclass(frozen=True)
class Truth:
    seed: int
    n_cases: int
    signals: tuple[PlantedSignal, ...]
    decoys: tuple[PlantedDecoy, ...]
    rare: tuple[PlantedRare, ...]

    def labels(self) -> dict[tuple[str, str], str]:
        """Hidden label of each planted pair: ``signal``, ``decoy`` or ``rare``."""
        out: dict[tuple[str, str], str] = {}
        out.update({(s.drug, s.pt): "signal" for s in self.signals})
        out.update({(d.drug, d.pt): "decoy" for d in self.decoys})
        out.update({(r.drug, r.pt): "rare" for r in self.rare})
        return out

    def to_json(self) -> dict:
        return {
            "seed": self.seed,
            "n_cases": self.n_cases,
            "signals": [s.__dict__ for s in self.signals],
            "decoys": [d.__dict__ for d in self.decoys],
            "rare": [r.__dict__ for r in self.rare],
        }

    @classmethod
    def from_json(cls, data: dict) -> Truth:
        return cls(
            data["seed"],
            data["n_cases"],
            tuple(PlantedSignal(**s) for s in data["signals"]),
            tuple(PlantedDecoy(**d) for d in data["decoys"]),
            tuple(PlantedRare(**r) for r in data["rare"]),
        )


@dataclass
class Corpus:
    narratives: list[Narrative]
    truth: Truth

    def texts(self) -> list[tuple[str, str]]:
        return [(n.case_id, n.text) for n in self.narratives]


# ---------------------------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Slot:
    kind: str
    concept: str
    phrase: str
    modifier: str
    in_lexicon: bool = True


Part = str | Slot


def _fill(template: str, slots: list[Slot]) -> list[Part]:
    pieces = template.split("{}")
    if len(pieces) - 1 != len(slots):
        raise ValueError(f"template {template!r} needs {len(pieces) - 1} slots, got {len(slots)}")
    parts: list[Part] = []
    for i, piece in enumerate(pieces):
        if piece:
            parts.append(piece)
        if i < len(slots):
            parts.append(slots[i])
    return parts


def _join(slots: list[Slot]) -> list[Part]:
    """Slots as a natural list: ``a``, ``a and b``, ``a, b and c``."""
    parts: list[Part] = []
    for i, slot in enumerate(slots):
        if i:
            parts.append(" and " if i == len(slots) - 1 else ", ")
        parts.append(slot)
    return parts


def _render(sentences: list[list[Part]]) -> tuple[str, list[TruthMention]]:
    text = ""
    mentions: list[TruthMention] = []
    for index, sentence in enumerate(sentences):
        if index:
            text += " "
        start_of_sentence = True
        for part in sentence:
            piece = part if isinstance(part, str) else part.phrase
            if start_of_sentence and piece:
                piece = piece[0].upper() + piece[1:]
                start_of_sentence = False
            if isinstance(part, Slot):
                mentions.append(
                    TruthMention(
                        part.kind,
                        part.concept,
                        part.modifier,
                        len(text),
                        len(text) + len(piece),
                        part.in_lexicon,
                    )
                )
            text += piece
        text += "."
    return text, mentions


# ---------------------------------------------------------------------------------------------
# Templates (lower case; the renderer capitalises the first letter of a sentence)
# ---------------------------------------------------------------------------------------------

WHEN = ["last week", "two days ago", "about a month ago", "in March", "ten days ago", "yesterday"]
DURATION = ["three weeks", "six months", "two weeks", "about a year", "ten days"]
DRUG_ONE = [
    "patient started {} {when}",
    "caller has been taking {} for {dur}",
    "{} was started {when}",
    "patient takes {} daily and began it {when}",
]
AFFIRMED_ONE = [
    "reports {}",
    "developed {} {when}",
    "complained of {}",
    "experienced {} after the second dose",
    "{} began {when}",
    "also had {}",
]
NEGATED_ONE = [
    "denies {}",
    "no {} reported",
    "patient denies any {}",
    "without any {}",
    "negative for {}",
    "no {} noted since starting treatment",
]
NEGATED_TWO = ["denies {} or {}", "no {} or {} reported"]
HISTORICAL_ONE = [
    "history of {}",
    "has a history of {}",
    "prior episodes of {}",
    "previous {} on another medicine",
    "remote history of {}",
]
HYPOTHETICAL_ONE = [
    "told to call the clinic if {} appears",
    "counselled to watch for {}",
    "advised to stop treatment if {} occurs",
    "monitor for {}",
    "stop if {} occurs",
]
HYPOTHETICAL_DRUG = ["told to stop {} if {} appears", "advised to stop {} if {} develops"]
FAMILY_ONE = [
    "her mother had {}",
    "family history of {}",
    "his brother also gets {}",
    "patient's sister had {}",
    "father has {}",
]
HISTORICAL_DRUG = ["previously took {}", "formerly on {} for a short time"]
FILLER = [
    "caller is a {age} year old {sex}",
    "no other complaints",
    "outcome not yet known",
    "follow up is planned",
    "dose has not been changed",
    "caller asked about the dosing schedule",
]
# Lay terms that are adjectives, participles or clauses ("dizzy", "threw up"). They read fine after
# "reports" or "felt" but not as the noun in "denies any ...", "history of ..." or "her mother
# had ...".
PREDICATE_TERMS = frozenset(
    {
        "agitated",
        "anxious",
        "blacked out and shook",
        "breathless",
        "broke out in a rash",
        "congested",
        "constipated",
        "convulsed",
        "cramping legs",
        "depressed",
        "dizzy",
        "drenched in sweat",
        "drowsy",
        "exhausted",
        "feeling down",
        "feeling weak",
        "felt dizzy",
        "feverish",
        "gained weight",
        "heart pounding",
        "heart racing",
        "irritable",
        "itchy",
        "light headed",
        "lightheaded",
        "losing hair",
        "nauseated",
        "nauseous",
        "nervous",
        "panicky",
        "puking",
        "putting on weight",
        "queasy",
        "restless",
        "short of breath",
        "short tempered",
        "sick to the stomach",
        "sleepy",
        "snappy",
        "threw up",
        "throwing up",
        "tired",
        "unable to sleep",
        "vomit",
        "weak",
        "woozy",
        "worn out",
    }
)
AGES = [34, 41, 47, 52, 58, 63, 67, 71, 76]
SEXES = ["woman", "man"]


def _misspell(phrase: str, lex: Lexicon, rng: np.random.Generator) -> str | None:
    """Drop one inner letter of the longest word; ``None`` if the result still matches."""
    words = phrase.split()
    index = max(range(len(words)), key=lambda i: (len(words[i]), -i))
    word = words[index]
    if len(word) < 5:
        return None
    cut = int(rng.integers(2, len(word) - 1))
    words[index] = word[:cut] + word[cut + 1 :]
    garbled = " ".join(words)
    return None if lex.find(tokenize(garbled)) else garbled


class _Writer:
    """Turns a planned case into sentences."""

    def __init__(self, rng: np.random.Generator, lex: Lexicon, planted_pts: set[str]):
        self.rng = rng
        self.lex = lex
        self.planted_pts = planted_pts

    def pick(self, options: list[str]) -> str:
        return options[int(self.rng.integers(len(options)))]

    def _sub(self, template: str) -> str:
        return (
            template.replace("{when}", self.pick(WHEN))
            .replace("{dur}", self.pick(DURATION))
            .replace("{age}", str(self.pick([str(a) for a in AGES])))
            .replace("{sex}", self.pick(SEXES))
        )

    def drug_slot(self, generic: str, modifier: str = AFFIRMED) -> Slot:
        if self.rng.random() < 0.5:
            phrase = generic
        else:
            phrase = self.pick(self.lex.terms_for(generic, ("brand",)))
        return Slot("drug", generic, phrase, modifier)

    def event_slot(self, pt: str, modifier: str, garble: bool = False) -> Slot:
        lay = self.lex.terms_for(pt, ("lay",))
        other = self.lex.terms_for(pt, ("llt",))
        if modifier != AFFIRMED:
            # Excluded mentions sit in noun slots ("denies any ..."), so use noun-form terms.
            lay = [t for t in lay if t not in PREDICATE_TERMS]
            other = [t for t in other if t not in PREDICATE_TERMS]
        use_lay = self.rng.random() < 0.8 or not other
        phrase = self.pick(lay if use_lay and lay else other)
        if garble and pt not in self.planted_pts and self.rng.random() < MISSPELL_RATE:
            garbled = _misspell(phrase, self.lex, self.rng)
            if garbled is not None:
                return Slot("event", pt, garbled, modifier, in_lexicon=False)
        return Slot("event", pt, phrase, modifier)

    def sentence(self, templates: list[str], slots: list[Slot]) -> list[Part]:
        return _fill(self._sub(self.pick(templates)), slots)

    def drug_sentence(self, drugs: list[str], prefix: list[Part] | None = None) -> list[Part]:
        first = self.sentence(DRUG_ONE, [self.drug_slot(drugs[0])])
        extra = drugs[1:]
        if extra:
            first.append(", also on ")
            first.extend(_join([self.drug_slot(d) for d in extra]))
        return (prefix or []) + first

    def affirmed_sentence(self, events: list[Slot]) -> list[Part]:
        if len(events) == 1:
            return self.sentence(AFFIRMED_ONE, events)
        return [self._sub(self.pick(["reports ", "developed ", "complained of "]))] + _join(events)

    def negated_sentence(self, events: list[Slot]) -> list[Part]:
        return self.sentence(NEGATED_TWO if len(events) == 2 else NEGATED_ONE, events)


@dataclass
class _Plan:
    """Everything that will be said about one case."""

    drugs: list[str]
    affirmed: list[tuple[str, bool]] = field(default_factory=list)  # (pt, may be garbled)
    hiding: list[tuple[str, str, str]] = field(default_factory=list)  # (drug, pt, modifier)
    negated: list[str] = field(default_factory=list)
    historical: list[str] = field(default_factory=list)
    hypothetical: list[str] = field(default_factory=list)
    family: list[str] = field(default_factory=list)
    historical_drug: str | None = None


def _write_case(plan: _Plan, w: _Writer) -> list[list[Part]]:
    rng = w.rng
    target = 2 + int(rng.choice(len(SENTENCE_COUNT_WEIGHTS), p=SENTENCE_COUNT_WEIGHTS))
    sentences: list[list[Part]] = []
    optional: list[Callable[[], list[Part]]] = []

    affirmed_slots = [w.event_slot(pt, AFFIRMED, garble) for pt, garble in plan.affirmed]
    negated = list(plan.negated)

    # Required: one drug sentence, one affirmed-event sentence, the hiding mentions.
    hist_for_merge: str | None = None
    if plan.historical and rng.random() < 0.3:
        hist_for_merge = plan.historical.pop(0)
    prefix: list[Part] | None = None
    if hist_for_merge is not None:
        prefix = _fill("history of {}; ", [w.event_slot(hist_for_merge, HISTORICAL)])
    sentences.append(w.drug_sentence(plan.drugs, prefix))

    if affirmed_slots:
        if negated and rng.random() < 0.3:
            neg = w.event_slot(negated.pop(0), NEGATED)
            template = w.pick(["no {} but reports ", "denies {}; reports "])
            sentences.append(_fill(template, [neg]) + _join(affirmed_slots))
        else:
            sentences.append(w.affirmed_sentence(affirmed_slots))

    for drug, pt, modifier in plan.hiding:
        if len(sentences) >= 5:
            break
        slot = w.event_slot(pt, modifier)
        if modifier == NEGATED:
            sentences.append(w.negated_sentence([slot]))
        elif modifier == HISTORICAL:
            sentences.append(w.sentence(HISTORICAL_ONE, [slot]))
        else:
            sentences.append(w.sentence(HYPOTHETICAL_DRUG, [w.drug_slot(drug), slot]))

    # Optional context noise, added in random order until the target length is reached.
    for pt in negated:
        pair = [pt]
        optional.append(
            lambda pair=pair: w.negated_sentence([w.event_slot(p, NEGATED) for p in pair])
        )
    for pt in plan.historical:
        optional.append(lambda pt=pt: w.sentence(HISTORICAL_ONE, [w.event_slot(pt, HISTORICAL)]))
    for pt in plan.hypothetical:
        optional.append(
            lambda pt=pt: w.sentence(HYPOTHETICAL_ONE, [w.event_slot(pt, HYPOTHETICAL)])
        )
    for pt in plan.family:
        optional.append(lambda pt=pt: w.sentence(FAMILY_ONE, [w.event_slot(pt, OTHER)]))
    if plan.historical_drug:
        drug = plan.historical_drug
        optional.append(lambda: w.sentence(HISTORICAL_DRUG, [w.drug_slot(drug, HISTORICAL)]))
    order = rng.permutation(len(optional))
    for i in order:
        if len(sentences) >= target:
            break
        sentences.append(optional[i]())
    while len(sentences) < 2:
        sentences.append(w.sentence(FILLER, []))
    if len(sentences) < target and rng.random() < 0.5:
        sentences.append(w.sentence(FILLER, []))

    first, rest = sentences[0], sentences[1:]
    rest = [rest[i] for i in rng.permutation(len(rest))]
    return [first, *rest]


# ---------------------------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------------------------


def background_rates() -> dict[str, float]:
    """Per-case probability of each preferred term, geometric from the most to the least common."""
    k = len(PT_BY_RATE)
    ratio = (RATE_BOTTOM / RATE_TOP) ** (1 / (k - 1))
    return {pt: RATE_TOP * ratio**i for i, pt in enumerate(PT_BY_RATE)}


def drug_weights(n_drugs: int) -> np.ndarray:
    """Zipf-distributed use: the k-th most used drug has weight proportional to ``1 / k``."""
    w = 1.0 / np.arange(1, n_drugs + 1) ** ZIPF_EXPONENT
    return w / w.sum()


def planted_truth(lex: Lexicon, seed: int, n_cases: int) -> Truth:
    drugs = lex.drugs
    return Truth(
        seed,
        n_cases,
        tuple(PlantedSignal(drugs[r - 1], pt, rr) for r, pt, rr in SIGNAL_PLAN),
        tuple(PlantedDecoy(drugs[r - 1], pt, m) for r, pt, m in DECOY_PLAN),
        tuple(PlantedRare(drugs[r - 1], pt) for r, pt in RARE_PLAN),
    )


def generate(seed: int = DEFAULT_SEED, n_cases: int = DEFAULT_CASES) -> Corpus:
    """Generate ``n_cases`` narratives of 2-5 sentences with planted structure."""
    lex = load_lexicon()
    if sorted(PT_BY_RATE) != sorted(lex.preferred_terms):
        raise ValueError("PT_BY_RATE must list every preferred term exactly once")
    rng = np.random.default_rng(seed)
    drugs = lex.drugs
    rates = background_rates()
    truth = planted_truth(lex, seed, n_cases)
    planted_pts = {s.pt for s in truth.signals} | {d.pt for d in truth.decoys}
    planted_pts |= {r.pt for r in truth.rare}
    writer = _Writer(rng, lex, planted_pts)
    weights = drug_weights(len(drugs))

    # 1. Drugs per case: a Zipf-distributed suspect drug plus 0-2 concomitant medications.
    case_drugs: list[list[str]] = []
    for _ in range(n_cases):
        primary = int(rng.choice(len(drugs), p=weights))
        n_extra = int(rng.choice(3, p=[0.5, 0.35, 0.15]))
        others = [i for i in range(len(drugs)) if i != primary]
        p = weights[others] / weights[others].sum()
        extra = rng.choice(others, size=n_extra, replace=False, p=p) if n_extra else []
        case_drugs.append([drugs[primary]] + [drugs[int(i)] for i in extra])

    # 2. Exactly three cases for every rare pair.
    forced: dict[int, list[str]] = {}
    for rare in truth.rare:
        holders = [i for i, ds in enumerate(case_drugs) if rare.drug in ds]
        if len(holders) < RARE_COUNT:  # tiny corpora: put the drug into a few more cases
            others = [i for i in range(n_cases) if rare.drug not in case_drugs[i]]
            for i in rng.choice(others, size=RARE_COUNT - len(holders), replace=False):
                case_drugs[int(i)].append(rare.drug)
                holders.append(int(i))
        for i in rng.choice(holders, size=RARE_COUNT, replace=False):
            forced.setdefault(int(i), []).append(rare.pt)
    rare_by_drug = {r.drug: r.pt for r in truth.rare}
    signal_by_drug = {s.drug: s for s in truth.signals}
    decoy_by_drug = {d.drug: d for d in truth.decoys}

    # 3. Plan each case. Every drug-event pair gets a small random lift so the background is not
    # perfectly independent. Planted events carry no lift, so their expected counts are controlled.
    pt_names = list(PT_BY_RATE)
    rate_vec = np.array([rates[p] for p in pt_names])
    lift = np.exp(LIFT_SIGMA * rng.standard_normal((len(drugs), len(pt_names))) - LIFT_SIGMA**2 / 2)
    drug_row = {d: i for i, d in enumerate(drugs)}
    pt_col = {p: j for j, p in enumerate(pt_names)}
    for planted_pt in planted_pts:
        lift[:, pt_col[planted_pt]] = 1.0
    narratives: list[Narrative] = []
    for index, ds in enumerate(case_drugs):
        case_lift = lift[[drug_row[d] for d in ds]].mean(axis=0)
        present = rng.random(len(pt_names)) < np.minimum(rate_vec * case_lift, 0.95)
        chosen = {pt for pt, hit in zip(pt_names, present, strict=True) if hit}
        for d in ds:
            if d in rare_by_drug:
                chosen.discard(rare_by_drug[d])
            if d in signal_by_drug:
                sig = signal_by_drug[d]
                p_event = min(sig.relative_reporting * rates[sig.pt], 0.9)
                if rng.random() < p_event:
                    chosen.add(sig.pt)
                else:
                    chosen.discard(sig.pt)
        chosen.update(forced.get(index, []))
        plan = _Plan(drugs=ds, affirmed=[(pt, True) for pt in pt_names if pt in chosen])
        for d in ds:
            decoy = decoy_by_drug.get(d)
            if decoy and decoy.pt not in chosen and rng.random() < DECOY_RATE:
                plan.hiding.append((d, decoy.pt, decoy.modifier))
        used = chosen | {pt for _, pt, _ in plan.hiding}
        free = [pt for pt in pt_names if pt not in used]

        def draw(prob: float, free: list[str] = free) -> list[str]:
            if rng.random() >= prob or not free:
                return []
            pt = free[int(rng.integers(len(free)))]
            free.remove(pt)
            return [pt]

        plan.negated = draw(NOISE_NEGATED[0]) + draw(NOISE_NEGATED[1])
        plan.historical = draw(NOISE_HISTORICAL)
        plan.hypothetical = draw(NOISE_HYPOTHETICAL)
        plan.family = draw(NOISE_FAMILY)
        if rng.random() < HISTORICAL_DRUG_RATE:
            others = [d for d in drugs if d not in ds]
            plan.historical_drug = others[int(rng.integers(len(others)))]
        text, mentions = _render(_write_case(plan, writer))
        narratives.append(Narrative(f"C{index + 1:05d}", text, mentions))
    return Corpus(narratives, truth)


# ---------------------------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------------------------


def write_corpus(corpus: Corpus, directory: Path) -> None:
    """Write ``narratives.jsonl``, ``mentions.jsonl`` and ``truth.json`` into a directory."""
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "narratives.jsonl").open("w", encoding="utf-8") as handle:
        for n in corpus.narratives:
            handle.write(json.dumps({"case_id": n.case_id, "text": n.text}) + "\n")
    with (directory / "mentions.jsonl").open("w", encoding="utf-8") as handle:
        for n in corpus.narratives:
            row = {"case_id": n.case_id, "mentions": [m.__dict__ for m in n.mentions]}
            handle.write(json.dumps(row) + "\n")
    (directory / "truth.json").write_text(
        json.dumps(corpus.truth.to_json(), indent=2) + "\n", encoding="utf-8"
    )


def read_corpus(directory: Path) -> Corpus:
    """Read a directory written by :func:`write_corpus`."""
    truth = Truth.from_json(json.loads((directory / "truth.json").read_text(encoding="utf-8")))
    mentions: dict[str, list[TruthMention]] = {}
    path = directory / "mentions.jsonl"
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            mentions[row["case_id"]] = [TruthMention(**m) for m in row["mentions"]]
    narratives = []
    for line in (directory / "narratives.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        narratives.append(Narrative(row["case_id"], row["text"], mentions.get(row["case_id"], [])))
    return Corpus(narratives, truth)
