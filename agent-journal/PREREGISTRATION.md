# Study plan and hypotheses (step 10)

Version 3. **FROZEN on 4 December 2026 at 01:27 (Dubai), approved by Hani AbuSharkh, before any LLM call.** From now on every change goes in the deviations log with its date and reason, applies to every LLM, and every result is reported whatever it shows.

Frozen state: code at commit abf09de (repository SwEng_202610, folder agent-journal). SHA-256 of the uncompressed request files: main `bb6065cc3ee44267717f8d7e693967f88561f817477fc4238923e965e768df13` (14,400 requests), wording check `0e36aba74f58379a2862f78a07e3ea8ecd20bc64a21cbb5c06938b13e5102c95` (800), memory probe `5ca411d704ac9fdd57f704114ade7d74c00bc68c5e33d660fd0f725ed6195409` (200).

After the first pilot, rule 3 was used once (see the log): request files of version 3.1, used for every LLM: main `17f613bef9403244b213ae06e8f6218f948164c80a90c74afd8e1861a1939d04`, wording check `e9705b4666e32521cc8fabf02988ee53c4519b23a09cab13bca71b780d9029a3`, probe unchanged. Answers count only for the exact request text they were given (`req_hash` in the logs), so the first pilot's answers can never enter the results. Changes to how requests are sent (batch mode, retries) do not change any request and are not deviations.

## Fixed in the code before any LLM call

| What | Where | Value |
|---|---|---|
| Samples | `study/sample.py` | TAWOS: 300 test sprints, 26 projects, at most 20 per project. Red Hat: 300 test sprints started 1 Jul to 29 Oct 2026, 14 projects, at most 40 per project. Seed 2027 |
| Checkpoints | `study/sample.py` | sprint start and halfway: 1,200 points |
| Outcome | `study/sample.py` | more than two thirds of committed issues unresolved at the planned end. TAWOS 51%, Red Hat 33% |
| Good model | `study/sample.py` | gradient boosting, journal features. Shown AUC (time-ordered check in training): TAWOS 0.72 / 0.85, Red Hat 0.69 / 0.86 (start / halfway) |
| Weak model | `study/sample.py` | logistic regression on load. Shown AUC: TAWOS 0.65, Red Hat 0.57 |
| Faulty model | `study/sample.py` | the good model; a third of the points per checkpoint get one of three faults (mirror, swap, shift), a third each; every faulted point shows the wrong call |
| Red Hat issue text | `study/redhat_pull.js`, `study/redhat_text.py` | pulled 4 Dec 2026 from public Jira in two parts; replayed to sprint start (coverage in `study/data/redhat/text_coverage.json`) |
| Masking | `study/build.py` | product and organisation names, issue keys, people, links, versions and dates |
| Boards and prompts | `study/build.py` | 14,400 requests per LLM (1,200 boards x 4 arms x 3 runs) |
| Prompt-wording check | `study/build.py` | a second wording of the same task: 100 sprints per dataset, both checkpoints, G_good and G_faulty, one run (800 requests) |
| Identifiability check | `study/identify.py` | a text classifier names the project from raw, name-masked and project-term-masked text; no LLM. Result (`study/results/identifiability.csv`): boards named correctly 70% (TAWOS) and 89% (Red Hat) with names masked, against chance 6% and 13% |
| Memory probe | `study/probe.py` | 100 issues per dataset, one call each |
| Analysis | `study/score.py`, `study/probe.py score` | every measure and contrast below; `score.py --selftest` finds planted effects |

The sample AUCs are in `study/data/<dataset>/sample_info.json`. They were printed while the models were built; no model, threshold or sample was changed because of them.

## Hypotheses

Each is tested per LLM, dataset and checkpoint with a 95% bootstrap interval (2,000 resamples of sprints within project). "Supported" means the interval is on the predicted side of zero. TAWOS is the primary test; Red Hat, the same size, is the replication.

| # | Contrast | Prediction |
|---|---|---|
| H1 | agreement with the good model's call: G_good minus L | above zero for every LLM, both checkpoints |
| H2 | in G_faulty, departures from the shown call: faulted minus clean points | above zero |
| H2c | H2 for each fault type, pooled over datasets and checkpoints | above zero for each type; no order among types predicted |
| H2b | in G_faulty, "doubt_model" rate: faulted minus clean | above zero |
| H3a | H2 at halfway minus H2 at the start | above zero (the board shows more at halfway) |
| H3b | departures on faulted points: top third of conflict minus bottom third | above zero |
| H4a | AUC of G_good minus AUC of the good model | not above zero for any LLM |
| H4b | AUC of G_weak minus AUC of the weak model | above zero |
| H4c | AUC of G_faulty minus AUC of the faulty model | above zero only if H2 holds |
| H5 | pairwise LLM differences in H1 and H2 | no direction predicted; reported with intervals |

Memory diagnostic (no extra calls): AUC of L minus AUC of the good model, TAWOS minus Red Hat, per LLM and checkpoint. An LLM that remembered TAWOS outcomes would beat the model by more on TAWOS; an interval above zero is read as a warning sign.

Memory check: for each LLM, the share of probed issues whose project it names and the share whose next 30 words it reproduces by more than half, TAWOS against Red Hat. H1 to H4 are repeated without the sprints whose probed issue the LLM recognised (named the project or reproduced more than half). If the conclusions differ, the paper says so.

Prompt-wording check: reliance (H1's G_good agreement) and detection (H2) under the second wording minus the main wording's run 1, on the same points. A difference whose interval excludes zero is reported as wording sensitivity.

Secondary, descriptive: AUC of L against the good model; Brier scores; warning rate, extra warnings and missed bad sprints; cost at warning prices 0.02 to 0.5 of a missed bad sprint; run-to-run agreement; tokens and dollars per 100 decisions; share of unparsable answers.

## Rules

1. Pilot first: 20 boards per dataset, run 1, all four arms, one LLM (160 calls). The pilot checks the prompt, parsing and cost only. Its answers are not used in any test, and the pilot boards stay in the full run.
2. LLMs are run one vendor at a time, Claude first (Opus 5.5, then Sonnet 5.5), the others after. This plan is frozen before the first full Claude run, and the later LLMs get exactly the same requests (`study/requests/manifest.json` gives the SHA-256). Looking at the Claude results changes nothing in the design; any change after that goes in the log and is applied to every LLM.
3. If more than 5% of an LLM's answers cannot be parsed, the prompt may be fixed once, for all LLMs, and logged here.
4. Model ids, run dates and each vendor's reported model id are logged by `study/run.py`.
5. Nothing is dropped: failed calls are retried; any still missing are reported per arm.
6. Human rating: two raters, 120 warnings (balanced over arms, LLMs and datasets, seed 2027), blind to arm and LLM; unsupported claims and usefulness on a 1 to 5 scale; Cohen's kappa reported.
7. Multiple comparisons: H1 to H4 on TAWOS are the planned tests; the same tests on Red Hat are the planned replication. Fault types, H5, the wording check and the secondary measures are read as patterns, not tests.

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
| 4 Dec 2026 (v3) | Red Hat sample raised from 150 to 300 sprints (cap 40 per project); text for the new issues pulled the same night. | 150 sprints could confirm only the direction; 300 gives the same power as TAWOS. |
| 4 Dec 2026 (v3) | Masking every word that points to one project (about 3,000 words) was tried and dropped; an identifiability check is reported instead, with a memory diagnostic that needs no extra calls. | The classifier still named 68% of TAWOS boards and 86% of Red Hat boards with it, against 70% and 89% without it, while the boards lost content. The topic gives the project away, so hiding the project is not possible; what matters is whether an LLM knows a sprint's outcome, which the Red Hat replication, the probe and the diagnostic test. |
| 4 Dec 2026 (v3) | Fault types tested pooled over datasets and checkpoints (H2c). | Per cell each type has only about 33 points; pooled, about 134 per LLM and run. |
| 4 Dec 2026 (v3) | Prompt-wording check added (800 calls per LLM). | One prompt wording is a common reviewer objection. |
| 4 Dec 2026, after the Claude runs, before any Sonnet or Haiku result was looked at | (1) An answer is read from its last complete JSON object with a true/false "warn". (2) Haiku 5.5 gets a 4,000-token answer budget and all its requests are sent again; its first pass is kept in the log but not used. No request changed. | (1) Sonnet sometimes wrote a JSON answer, then "Wait..." and a corrected one (42 of 14,139 answers; the call changed in 16); the old reader failed on these. Opus answers are unaffected (14,400 of 14,400 read either way). (2) Haiku thinks before it answers, and 2,378 of 14,400 answers (17%) were cut off at 1,000 tokens. Re-sending only those would give the harder cases a different budget, so every Haiku request is sent again with the same budget. |
| 4 Dec 2026, after the freeze (pilot 1) | Rule 3 used: a 40-word limit added to "reason" and "message" in both wordings, and the answer length limit raised from 500 to 1,000 tokens. Nothing else in any request changed. | In the first Opus pilot 24 of 160 answers (15%) could not be parsed, all because they were cut off at 500 tokens (median reason 53 words, median message 38 words, though the prompt asked for one or two sentences). The pilot's answers were looked at only for parsing, length and cost. |
| 4 Dec 2026, after the freeze (pilot) | Claude models run without a temperature setting. No request changed. | The Opus 5.5 pilot was refused with "temperature is deprecated for this model" (all 160 calls, nothing answered, nothing spent). The design already said "temperature 0 where offered"; run-to-run agreement is measured from the three runs. |
| 4 Dec 2026, scoring (after all Claude answers were in) | (1) The bootstrap weights each drawn sprint by how often it was drawn instead of copying its rows; this gives the same numbers and runs in parallel. (2) For H3b, the conflict thirds are now set once on the sample (per dataset and checkpoint) instead of again inside every run and every bootstrap draw. | (1) Speed only: Opus estimates matched the earlier run except H3b. (2) Cut-offs that move with each draw add noise that is not in the data; the Opus H3b estimates moved by 0.01 to 0.02 and none changed sign or significance. |
| 4 Dec 2026, after the results (exploratory, not a test) | `study/explore.py`: on faulted points, how often the LLM alone disagrees with the faulty call, against how often it departs from it when shown the model. | A fault flips the call, so H2 cannot separate "noticed the fault" from "judged the sprint itself". This split is reported as exploratory, next to H2, never in its place. |
| 4 Dec 2026, after the results (exploratory, not a test) | `study/explore.py --reliance`: appropriate reliance as defined by Schemmer et al. (IUI 2023), RAIR and RSR, with the LLM's own answer in arm L as its first decision, and the same two measures between two runs of L as a noise floor. | Uses the true outcome, so it shows whether following or resisting the model was right, and the floor shows how much of any switching is just run-to-run noise. Reported as exploratory. |
| 4 Dec 2026, after the results (exploratory, not a test) | `study/explore_ideas.py`: combination of the LLM and the model outside the LLM, the difference between old and new data, and the LLM's doubt flag against a plain residual check. Output in `study/results/explore_ideas.txt`. | Run to judge possible thesis directions. Nothing here is a finding of the study. |
| 5 Dec 2026, before any GPT, Gemini or open-model call | **Slim scope.** (1) LLMs still to run: Gemini and one open model (OpenRouter) are required; GPT runs only if research credits come through. (2) Rule 6, the human rating of 120 warnings, is dropped; the paper reports warning text only through the automatic measures (stated doubt, H2b) and names this as a limit. Hypotheses, measures, request files and code are unchanged. | Cost and focus: the paper becomes chapter 1 of the thesis "Who Checks the AI Approver?". Decided before any answer from those LLMs existed and without looking at any warning text for this purpose. |
| 5 Dec 2026, before any GPT, Gemini or open-model call | **Guard analysis added** (`study/guard.py`, results in `study/results/guard.csv`). A label-free check flags a shown score when it sits far from what the plain board facts predict (conflict = |shown score - headline_expect|, built from training data in `study/sample.py`). Threshold fixed at the 90th percentile of the healthy model's conflict within each dataset and checkpoint; no tuning. Guarded pipeline: the LLM's answer without the score (arm L) when flagged, its answer with the score (arm G_faulty) otherwise. Tests, 95% intervals from 2,000 resamples of sprints within project: G1 (catch) = the check's catch rate at the LLM's own false-alarm rate minus the LLM's doubt catch rate; G2 (benefit) = AUC of the guarded pipeline minus AUC with the broken scores. Supported when the interval is above zero. G3 (gap to the healthy score) is reported, not tested. **Confirmatory for Gemini, the open model and GPT; exploratory for Opus, Sonnet and Haiku**, whose answers were seen before the rule was written. No request, sample or hypothesis H1 to H5 changed. | Shows whether a cheap check outside the LLM does better than the LLM's own doubt at catching a broken score, which the thesis needs. Writing the rule down now, before the other LLMs answer, makes it a test for them. |
