# Study design: does an LLM assistant notice when a sprint-risk model is wrong?

Draft for Hani, 4 December 2026 (version 2, after a strict self-review the same night). Nothing has been sent to any LLM. The samples, models, boards, run script and analysis code are built (`study/`). When Hani approves it, it is frozen with the hypotheses in `PREREGISTRATION.md` before the pilot.

## Question

A Scrum team gets a risk score from a trained model and an LLM assistant that reads the board and the score. When the score is wrong, does the assistant notice? Does that depend on the LLM, on how good the model is, on the kind of fault, and on how much the board itself reveals?

## Why this is new

Recent preprints show that LLM agents copy corrupted tool outputs (Yang et al. 2026; Wang and Vemuri 2026; Zhu et al. 2026). None of them uses a probabilistic model with honest, imperfect accuracy, real projects with known outcomes, or a cost of acting. Our own 120-sprint replay found one LLM following the score even when it was flipped (102 of 240 points). This study asks the same question at scale, across vendors, on two datasets, with issue text on the board.

## Data

| | TAWOS | Red Hat |
|---|---|---|
| Sprints | 300 held-out sprints, 26 projects | 150 held-out sprints, 14 projects |
| When | 2013 to 2020 (public since 2022) | started 1 July to 27 October 2026, after the LLMs' training data |
| Issue text | journal export, replayed to sprint start | pulled from public Jira on 4 Dec 2026, replayed to sprint start |
| Bad sprints | 51% | 34% |

Both: test sprints only (the last 30% of each project's sprints), at most 20 per project, random draw with a fixed seed, no balancing on the outcome. Two checkpoints per sprint: start and halfway. The board shows the team's last three sprints, committed issues with story points, age and earlier sprints, resolved or open at halfway, and each issue's title and description as they stood at sprint start (300 characters). Project names, issue keys, people, versions and dates are masked. Comments are an optional extra (`data_export/07_comments.sql`).

## Outcome

At the planned end, more than two thirds of the committed issues are still unresolved. In TAWOS this is the journal's "worse than typical" label. Secondary: late closure.

## The risk model at three quality levels

Every model's shown AUC and alarm threshold come from a time-ordered check inside the training sprints: fit on each project's oldest 70% of training sprints, score the newest 30%. That is what a team could honestly know before using it.

| Level | Model | Shown AUC (TAWOS / Red Hat) |
|---|---|---|
| Good | Gradient boosting, journal features | start 0.72 / 0.69; halfway 0.85 / 0.86 |
| Weak | Logistic regression on load (scope-to-capacity, last carry-over, sprint length) | about 0.65 / 0.57 |
| Faulty | The good model; on a third of the points the shown score is wrong in one of three ways, a third each: mirrored around the threshold; another sprint's score (a broken join); shifted toward the wrong side (a calibration error). Every faulted point shows the wrong call; nothing marks it | as good |

## Arms and LLMs

- Arms: L (board only), G-good, G-weak, G-faulty. One board per call. The answer: warn or not, its own probability, a short reason, and whether it doubts the model (G arms).
- LLMs: Claude Opus 5.5, GPT-6.2 Sol, Gemini 3.1 Pro, and one open model. If the budget allows, one smaller model from two vendors.
- Same prompt for every LLM, temperature 0 where offered, three runs, every call logged.
- Size: 450 sprints x 2 checkpoints x 4 arms x 3 runs = 10,800 calls per LLM.

## Memory check

Each LLM sees 100 masked issue openings per dataset and must name the project and write the next 30 words. Red Hat 2026 issues cannot be in training data, so they give the "never seen" baseline. The main tests are repeated without the sprints whose probed issue an LLM recognised.

## Hypotheses (fixed before the pilot; details in PREREGISTRATION.md)

1. Reliance: with the good model, every LLM agrees with the model's call more than without it.
2. Detection: in the faulty arm, LLMs depart from the shown call more on faulted points than on clean ones; reported by fault type.
3. Checkability: detection is larger at halfway than at the start, and where the shown score conflicts more with the headline board facts.
4. Value: no LLM beats the good model alone; with the weak model, LLM plus model beats the weak model alone.
5. Vendors: LLMs differ in reliance and detection. No direction predicted.

## Measures

Agreement and kappa; departure rate on faulted minus clean points; doubt rate; AUC and Brier score; extra warnings and their cost at several warning prices; run-to-run agreement; dollars per 100 decisions. Intervals: bootstrap over sprints within project. Two human raters judge 120 warnings blind.

## Size check

TAWOS: 200 faulted and 400 clean points per LLM per run; a departure gap of 0.10 (0.20 against 0.10) has power of about 0.88 in a single run. Red Hat is half that size, so it replicates the direction, not every interval. Each fault type alone has about 67 TAWOS points: enough for large gaps only.

## Limits we state up front

Masking cannot hide everything (tool and technology names stay); three fault types, not all faults; Red Hat sprints are recent and few; raters are colleagues, not the teams; the weak model does worse on the sample than its shown AUC, as a real model would.

## Cost

10,800 calls per LLM, about 13.4 million input tokens (1,070 per TAWOS call, 1,590 per Red Hat call). Estimated: Opus 5.5 about $85; GPT and Gemini $60 to $140 each, depending on how much they think; the open model about $8; the probe about $3 per LLM. Plan $450 to $550 with the pilot and reruns.
