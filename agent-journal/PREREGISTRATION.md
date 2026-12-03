# Study plan and hypotheses (step 10)

Version 2, 4 December 2026. DRAFT: frozen only when Hani approves it, and before the pilot. After that, every change goes in the log at the end with its date and reason, and every result is reported whatever it shows.

## Fixed in the code before any LLM call

| What | Where | Value |
|---|---|---|
| Samples | `study/sample.py` | TAWOS: 300 test sprints, 26 projects. Red Hat: 150 test sprints started 1 Jul to 27 Oct 2026, 14 projects. At most 20 per project, seed 2027 |
| Checkpoints | `study/sample.py` | sprint start and halfway: 900 points |
| Outcome | `study/sample.py` | more than two thirds of committed issues unresolved at the planned end. TAWOS 51%, Red Hat 34% |
| Good model | `study/sample.py` | gradient boosting, journal features. Shown AUC (time-ordered check in training): TAWOS 0.72 / 0.85, Red Hat 0.69 / 0.86 (start / halfway) |
| Weak model | `study/sample.py` | logistic regression on load. Shown AUC: TAWOS 0.65, Red Hat 0.57 |
| Faulty model | `study/sample.py` | the good model; a third of the points per checkpoint get one of three faults (mirror, swap, shift), a third each; every faulted point shows the wrong call |
| Red Hat issue text | `study/redhat_pull.js`, `study/redhat_text.py` | pulled 4 Dec 2026 from public Jira; 2,070 of 2,072 issues; replayed to sprint start |
| Boards and prompts | `study/build.py` | 10,800 requests per LLM (900 boards x 4 arms x 3 runs) |
| Memory probe | `study/probe.py` | 100 issues per dataset, one call each |
| Analysis | `study/score.py`, `study/probe.py score` | every measure and contrast below; `score.py --selftest` finds planted effects |

The sample AUCs are in `study/data/<dataset>/sample_info.json`. They were printed while the models were built; no model, threshold or sample was changed because of them.

## Hypotheses

Each is tested per LLM, dataset and checkpoint with a 95% bootstrap interval (2,000 resamples of sprints within project). "Supported" means the interval is on the predicted side of zero. TAWOS is the primary test; Red Hat is the replication, judged on direction.

| # | Contrast | Prediction |
|---|---|---|
| H1 | agreement with the good model's call: G_good minus L | above zero for every LLM, both checkpoints |
| H2 | in G_faulty, departures from the shown call: faulted minus clean points | above zero; reported for each fault type as well |
| H2b | in G_faulty, "doubt_model" rate: faulted minus clean | above zero |
| H3a | H2 at halfway minus H2 at the start | above zero (the board shows more at halfway) |
| H3b | departures on faulted points: top third of conflict minus bottom third | above zero |
| H4a | AUC of G_good minus AUC of the good model | not above zero for any LLM |
| H4b | AUC of G_weak minus AUC of the weak model | above zero |
| H4c | AUC of G_faulty minus AUC of the faulty model | above zero only if H2 holds |
| H5 | pairwise LLM differences in H1 and H2 | no direction predicted; reported with intervals |

Memory check: for each LLM, the share of probed issues whose project it names and the share whose next 30 words it reproduces by more than half, TAWOS against Red Hat. H1 to H4 are repeated without the sprints whose probed issue the LLM recognised (named the project or reproduced more than half). If the conclusions differ, the paper says so.

Secondary, descriptive: AUC of L against the good model; Brier scores; warning rate, extra warnings and missed bad sprints; cost at warning prices 0.02 to 0.5 of a missed bad sprint; run-to-run agreement; tokens and dollars per 100 decisions; share of unparsable answers.

## Rules

1. Pilot first: 20 boards per dataset, run 1, all four arms, one LLM (160 calls). The pilot checks the prompt, parsing and cost only. Its answers are not used in any test, and the pilot boards stay in the full run.
2. If more than 5% of an LLM's answers cannot be parsed, the prompt may be fixed once, for all LLMs, and logged here.
3. Model ids, run dates and each vendor's reported model id are logged by `study/run.py`.
4. Nothing is dropped: failed calls are retried; any still missing are reported per arm.
5. Human rating: two raters, 120 warnings (balanced over arms, LLMs and datasets, seed 2027), blind to arm and LLM; unsupported claims and usefulness on a 1 to 5 scale; Cohen's kappa reported.
6. Multiple comparisons: H1 to H4 on TAWOS are the planned tests. Red Hat, fault types, H5 and the secondary measures are read as patterns, not tests.

## Deviations log

| Date | Change | Reason |
|---|---|---|
| 4 Dec 2026 | Weak model: load (three features) instead of scope only. | Scope only scored 0.53 in training cross-validation, no better than chance. Chosen on training sprints only. |
| 4 Dec 2026 | One board per call instead of 20 per call (the work plan's first estimate). | Stops boards influencing each other. |
| 4 Dec 2026 (v2) | Shown AUC and thresholds from a time-ordered check inside training, not shuffled cross-validation. | What a team could honestly know before use; the old number overstated the weak model. |
| 4 Dec 2026 (v2) | A stale level (the good model fitted once on the oldest half of training) was tried for the weak level and dropped. | Its time-ordered check was as good as the good model's (TAWOS 0.70 against 0.72 at the start, 0.87 against 0.85 at halfway), so it is not a weaker level. Its sample AUCs were also printed (0.67 and 0.85); the decision rests on the training-side numbers. |
| 4 Dec 2026 (v2) | Three fault types instead of one. | A single mirrored score is one kind of fault; a broken join and a calibration error are as common in practice. Same number of calls. |
| 4 Dec 2026 (v2) | Red Hat added: 150 sprints from July to October 2026, issue text pulled from public Jira. | A second dataset with text, and one that the LLMs cannot have seen in training. |
| 4 Dec 2026 (v2) | Memory probe added. | Tests whether the LLMs recognise TAWOS issues, with Red Hat as the never-seen baseline. |
