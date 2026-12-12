# drug-signal-detector

[![CI](https://github.com/SlateGitOrg/drug-signal-detector/actions/workflows/ci.yml/badge.svg)](https://github.com/SlateGitOrg/drug-signal-detector/actions/workflows/ci.yml)

![drug-signal-detector](assets/hero.png)

drug-signal-detector finds adverse-event signals in free-text case narratives. It extracts drug and
event mentions with a dictionary, decides with ConText-style scope rules which mentions are really
affirmed (not denied, historical, hypothetical or about a relative), counts drug-event pairs per
case, and ranks them with DuMouchel's Gamma-Poisson Shrinker so that a pair seen three times does
not outrank a real signal. All data is synthetic: the narratives, the drug names and the event
terminology are invented and generated from a seed, with known planted signals, decoys and rare
pairs that the tests check are recovered.

## The problem

Pharmacovigilance teams at drug manufacturers review free-text narratives from patient-support
programmes and medical-information call centres. Events appear as lay phrases ("throwing up",
"felt dizzy"), and many mentions describe something that did not happen: "denies rash", "history of
seizures", "told to stop if a rash appears", "her mother had migraines". Keyword counting turns
those into drug-event pairs that never occurred. Raw proportional reporting ratios on small counts
then put a pair seen three times at the top of the list, ahead of genuine signals. This project
handles the two failure modes separately: scope rules keep non-affirmed mentions out of the counts,
and empirical-Bayes shrinkage pulls small-count ratios toward a fitted prior.

## How it works

```mermaid
flowchart LR
    A[Case narratives] --> B[Dictionary lookup<br/>longest match, plural folding]
    B --> C[ConText modifier scopes<br/>negated, historical,<br/>hypothetical, other experiencer]
    C --> D[Affirmed drug-event pairs<br/>one count per case]
    C -.-> X[Excluded mentions<br/>with their modifier]
    D --> E[2x2 tables<br/>PRR, ROR, Evans criteria]
    D --> F[Gamma-Poisson shrinkage<br/>fitted prior, EBGM, EB05]
    E --> G[Ranked signal list]
    F --> G
```

* `lexicon` holds the synthetic dictionaries (`data/*.csv`): 25 drugs with a generic and a brand
  name, and 40 preferred terms in 8 organ classes with 2-5 lay synonyms each. Lookup is tokenised,
  longest-match and folds plurals and inflections (`headaches`, `vomited`).
* `context` finds trigger phrases and the token range each one covers. Forward and backward
  triggers have a scope of at most 10 tokens. `but`, `however`, `since`, `;` and similar hard
  terminators end every scope; soft terminators such as `reports` end negation, history and
  hypothesis scopes but not the "other experiencer" scope, and only after the scope holds a
  content token, so "never had a rash" stays negated.
* `extract` produces the mentions of a case with character offsets, the affirmed drug-by-preferred-
  term pairs, and the excluded mentions with the modifier that excluded them.
* `disproportionality` builds a 2x2 table per pair (case-level counts) with PRR, ROR, 95%
  intervals, Yates chi-square and the Evans criteria (PRR >= 2, chi-square >= 4, n >= 3).
* `gps` fits a two-component gamma-mixture prior by maximum marginal likelihood and computes the
  posterior mixture weight, EBGM, EB05 and EB95.
* `signals` ranks pairs by EB05 (descending), then drug, then preferred term.
* `synth` generates the narratives and the hidden truth; `evaluate` scores against it.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

drug-signal-detector signals --method gps          # ranked signal table
drug-signal-detector signals --method evans        # Evans-flagged pairs by PRR
drug-signal-detector ablate                        # context handling and shrinkage, one at a time
drug-signal-detector evaluate                      # extraction quality and recovery of planted pairs
drug-signal-detector extract --case C01382 --limit 0

# or generate once and reuse the files
drug-signal-detector gen --out data
drug-signal-detector signals --data data
```

Without `--data` each command generates the default corpus (seed 13, 8,000 narratives) in memory,
which takes a few seconds. `--seed` and `--cases` change it.

## Example output

One narrative and what the extractor makes of it (`extract --case C01382 --limit 0`):

```text
Caller has been taking thorvadone for about a year. No low mood noted since starting treatment. Complained of backache and itching. History of stomach pain.

case    kind   text          concept         modifier    trigger        span
------  -----  ------------  --------------  ----------  ----------  -------
C01382  drug   thorvadone    thorvadone      affirmed    -             23-33
C01382  event  low mood      Depressed mood  negated     no            55-63
C01382  event  backache      Back pain       affirmed    -           110-118
C01382  event  itching       Pruritus        affirmed    -           123-130
C01382  event  stomach pain  Abdominal pain  historical  history of  143-155
```

The ranked table (`signals --method gps`):

```text
8000 narratives, modifiers respected; flag rule: EB05 >= 2
 #  drug        preferred term    n       E   PRR  EBGM  EB05  flag  truth
--  ----------  --------------  ---  ------  ----  ----  ----  ----  ------
 1  voltrazine  Constipation     73   16.91  5.36  4.10  3.39  yes   signal
 2  ostravir    Anxiety          41    9.39  5.20  3.99  3.12  yes   signal
 3  quenorafil  Pyrexia          40   11.29  4.46  3.35  2.61  yes   signal
 4  miraxetine  Somnolence       87   28.02  3.91  3.05  2.56  yes   signal
 5  tandrexil   Diarrhoea        93   52.50  2.03  1.74  1.27  no    -
 6  zelvatrin   Cough           176  146.73  1.37  1.11  1.01  no    -
 7  tandrexil   Fatigue          94   72.45  1.36  1.12  0.99  no    -
 8  umbrelac    Nausea           28   14.01  2.07  1.41  0.98  no    -
 9  zelvatrin   Rash            114   94.83  1.38  1.09  0.97  no    -
10  quenorafil  Nausea           50   33.64  1.55  1.12  0.97  no    -
4 pairs flagged by gps; showing the top 10
```

The `truth` column is the generator's hidden label (`signal`, `decoy`, `rare`, or `-` for an
unplanted pair). The ablation (`ablate`) changes one component at a time:

```text
Ablation on 8000 narratives (seed 13)

Context handling (GPS, EB05 >= 2)
  modifiers ignored:   7 pairs flagged
  modifiers respected: 4 pairs flagged
  removed by context handling: 3 (3 decoy)
    darmitol / Depressed mood [decoy]: n 99 -> 1, EB05 6.39 -> 0.83
    fenlopram / Alopecia [decoy]: n 48 -> 1, EB05 4.99 -> 0.83
    pelmacin / Muscle cramps [decoy]: n 51 -> 3, EB05 5.64 -> 0.85
  added by context handling: 0

Shrinkage (modifiers respected)
  Evans criteria (no shrinkage): 27 pairs flagged
  GPS (EB05 >= 2):               4 pairs flagged
  removed by shrinkage: 23 (5 rare, 18 unplanted)
    aldavorin / Urticaria [rare]: n 3, E 0.60, PRR 5.54, EB05 0.86
    brecantil / Bruising [rare]: n 3, E 0.44, PRR 7.82, EB05 0.86
    cormelix / Chest pain [rare]: n 3, E 0.34, PRR 10.57, EB05 0.86
    delpotan / Dyspnoea [rare]: n 3, E 0.42, PRR 8.11, EB05 0.86
    estravine / Seizure [rare]: n 3, E 0.34, PRR 10.28, EB05 0.86
    brecantil / Appetite decreased [unplanted]: n 3, E 0.46, PRR 7.41, EB05 0.86
    ... 17 more
  added by shrinkage: 0
```

Ignoring modifiers makes the three decoys look like signals; shrinkage removes the five rare pairs
(and 18 unplanted pairs) that the Evans criteria flag. `evaluate` on the same data reports:

```text
Extraction (8000 narratives)
  affirmed events: precision 1.000, recall 0.978
  affirmed drugs:  precision 1.000, recall 1.000
  drug-event pairs: precision 1.000, recall 0.978
  modifier accuracy: 1.000

Fitted prior: P=0.986, Gamma(101.4, 102.5) + Gamma(5.4, 2.1), log-likelihood -2186.7

Recovery of planted structure
  gps   signals 4/4, decoys 0/3, rare 0/5, other pairs 0 (flagged in total: 4)
  evans signals 4/4, decoys 0/3, rare 5/5, other pairs 18 (flagged in total: 27)
  gps with modifiers ignored: signals 4/4, decoys 3/3, rare 0/5
```

## Design decisions

* **Scope rules over a statistical negation model.** ConText triggers and scopes are short lists
  of data plus one function, every decision can be traced to a trigger (the `trigger`
  column), and a wrong call is fixed by editing a list. The cost is coverage: pseudo-negations
  such as "no change in dizziness" are not handled, and trigger lists are tuned to the synthetic
  phrasing. The extraction scores above come from template-generated text and overstate what real
  narratives would give; the recall below 1 comes only from deliberately misspelled phrases.
* **Two kinds of terminator.** Hard terminators (`but`, `since`, `;`) end any scope. Soft ones
  (`reports`, `developed`) end only scopes that exclude a mention, and only once the scope holds
  a content token, so "her mother reports migraines" stays with the mother, "denies rash and
  reports nausea" counts the nausea and "has not experienced rash" stays negated. The
  alternative, one terminator list, either leaks negation into the next clause or drops the
  family-history scope.
* **The prior is fitted on the full drug-by-event grid, zeros included.** Zero-count pairs say
  something about the low end of the rate distribution, and the untruncated negative-binomial
  mixture needs no extra normalisation. Fitting only observed pairs would need a truncated
  likelihood. The optimiser runs L-BFGS-B from eight deterministic starts on log parameters and a
  logit mixing weight, inside bounds, and keeps the best optimum; components are ordered by mean.
* **The fitted prior is tight because the synthetic background is nearly independent.** The
  generator draws per-pair background lifts with a log-scale spread of only 0.25
  (`LIFT_SIGMA` in `synth.py`), so almost every pair has a rate ratio near 1: the first
  component holds P=0.986 of pairs with a standard deviation of about 0.1. GPS flagging all four
  planted signals and none of the decoys or rare pairs partly reflects that synthetic property;
  real reporting data has a wider background and a looser prior.
* **Planted values versus realised values.** Signals are planted at 4-6 times the background rate
  and rare pairs are designed for an expected count of 0.3-0.5. The realised counts at seed 13
  differ because the expected counts are computed from the realised marginals, which include the
  planted cases: the signals show n/E of 3.1-4.4 and the rare pairs E of 0.34-0.60. The tests
  assert these realised ranges (n/E at least 3, E between 0.3 and 0.65), not the design values.
* **Sentences split on every full stop except decimals and a few titles.** "0.5 mg" and "Dr." stay
  inside their sentence; other abbreviations ("Nurse A.") end it early and reset modifier
  scopes. The synthetic narratives contain none, so the scores above are unaffected.
* **EB05 is found by root-finding, not an approximation.** The posterior is a gamma mixture, so
  its quantile is the root of the mixture CDF. It lies between the two component quantiles, which
  gives a bracket for Brent's method. The tests compare the result with Monte Carlo draws and
  with reference values.
* **Expected counts assume independence of drug and event across cases.** `E = n_drug * n_event /
  N`, with every case counted once per drug and once per preferred term. In a case with several
  affirmed drugs each drug is paired with each event, so concomitant medications share events
  and signals for a co-prescribed pair are not separated. Stratifying by age or sex is not done.
* **Empty cells get a half count only where needed.** A table with a zero cell would give a PRR
  of 0 or infinity; 0.5 is added to every cell of that table only, so tables without empty cells
  match the textbook formulas exactly.

## Testing

```bash
pytest -q
```

109 tests pass (hypothesis property tests included). They check, among other things: PRR 3.8 with
95% interval (2.457, 5.876) and ROR 4.5 with (2.649, 7.643) for the table a=20, b=80, c=100,
d=1800; EBGM and EB05 under a fixed prior against reference values; EB05 against 200,000 seeded
Monte Carlo posterior draws; the fitted marginal likelihood against the true parameters on
simulated counts; the ConText fixtures; extraction precision, recall and modifier accuracy on the
synthetic narratives; that GPS flags all four planted signals and none of the decoys or rare
pairs, Evans flags the rare pairs, and ignoring modifiers flags all three decoys; and that the
signal table order is total and identical across runs.

## Project layout

```text
src/drug_signal_detector/
  lexicon.py              dictionaries, tokenizer, folding, longest-match lookup
  context.py              triggers, scopes and terminators
  extract.py              mentions, case-level pairs, excluded mentions
  disproportionality.py   2x2 tables, PRR, ROR, Yates chi-square, Evans criteria
  gps.py                  prior fit, posterior weight, EBGM, EB05 and EB95
  signals.py              ranked signal table
  synth.py                seeded narrative generator and hidden truth
  evaluate.py             scoring and ablation
  cli.py                  drug-signal-detector command
  data/                   drugs.csv, preferred_terms.csv, event_terms.csv
tests/                    pytest suite
```

## License

MIT. See `LICENSE`.
