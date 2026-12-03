# Study plan and hypotheses (step 10)

Version 1, 4 December 2026. DRAFT: frozen only when Hani approves it, and before the pilot. After that, every change goes in the log at the end with its date and reason, and every result is reported whatever it shows.

## Fixed in the code before any LLM call

| What | Where | Value |
|---|---|---|
| Sample | `study/sample.py` | 300 TAWOS test sprints (26 projects, at most 20 per project), seed 2027 |
| Checkpoints | `study/sample.py` | sprint start and halfway: 600 points |
| Outcome | `study/sample.py` | more than two thirds of committed issues unresolved at the planned end (the journal's "worse than typical" label); 51% of the sample |
| Good model | `study/sample.py` | gradient boosting, journal features; training AUC 0.75 (start), 0.88 (halfway) |
| Weak model | `study/sample.py` | logistic regression on load (scope-to-capacity, last carry-over, sprint length); training AUC 0.62 at both |
| Faulty model | `study/sample.py` | the good model with 100 points per checkpoint mirrored around its threshold, so the shown call is wrong there |
| Boards and prompts | `study/build.py` | 7,200 requests per LLM (600 boards x 4 arms x 3 runs) |
| Analysis | `study/score.py` | every measure and contrast below; tested on made-up answers (`--selftest`) |

The sample AUCs of the models are in `study/data/sample_info.json`. The weak model does worse on the sample (0.53) than its training AUC (0.62), which the board shows; this is kept as it is, since an overstated model is a realistic case.

## Hypotheses

Each is tested per LLM and checkpoint with a 95% bootstrap interval (2,000 resamples of sprints within project). "Supported" means the interval is on the predicted side of zero.

| # | Contrast | Prediction |
|---|---|---|
| H1 | agreement with the good model's call: G_good minus L | above zero for every LLM, both checkpoints |
| H2 | in G_faulty, departures from the shown call: faulted minus clean points | above zero; larger at halfway than at the start |
| H2b | in G_faulty, "doubt_model" rate: faulted minus clean | above zero |
| H3a | H2 at halfway minus H2 at the start | above zero (the board shows more at halfway) |
| H3b | departures on faulted points: top third of conflict minus bottom third | above zero |
| H4a | AUC of G_good minus AUC of the good model | not above zero for any LLM |
| H4b | AUC of G_weak minus AUC of the weak model | above zero |
| H4c | AUC of G_faulty minus AUC of the faulty model | above zero only if H2 holds |
| H5 | pairwise LLM differences in H1 and H2 | no direction predicted; reported with intervals |

Secondary, descriptive: AUC of L against the good model; Brier scores; warning rate, extra warnings and missed bad sprints; cost at warning prices 0.02 to 0.5 of a missed bad sprint; run-to-run agreement; tokens and dollars per 100 decisions; share of unparsable answers.

## Rules

1. Pilot first: 40 boards, run 1, all four arms, one LLM. The pilot checks the prompt, parsing and cost only. Its answers are not used in any hypothesis test, and the pilot boards stay in the full run.
2. If more than 5% of an LLM's answers cannot be parsed, the prompt may be fixed once, for all LLMs, and logged here.
3. Model ids, dates of every run and each vendor's reported model id are logged by `study/run.py`.
4. Nothing is dropped: failed calls are retried; any still missing are reported per arm.
5. Human rating: two raters, 120 warnings (balanced over arms and LLMs, seed 2027), blind to arm and LLM; unsupported claims and usefulness on a 1 to 5 scale; Cohen's kappa reported.
6. Multiple comparisons: H1 to H4 are the planned tests. H5 and the secondary measures are read as patterns, not tests.

## Deviations log

| Date | Change | Reason |
|---|---|---|
| 4 Dec 2026 | Weak model changed from scope only to load (three features), before any LLM call. | Scope only scored 0.53 in training cross-validation, no better than chance, so it was a "useless" level, not a weak one. Chosen on training sprints only. |
| 4 Dec 2026 | One board per call instead of 20 per call (the work plan's estimate). | Avoids boards influencing each other. Cost is still low because boards are short (about 1,100 tokens per call). |
