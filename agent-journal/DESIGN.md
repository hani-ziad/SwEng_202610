# Study design: does an LLM assistant notice when a sprint-risk model is wrong?

Version 3, 4 December 2026, after two strict self-reviews the same night. Nothing has been sent to any LLM. The samples, models, boards, run script and analysis code are built (`study/`). Approved and frozen by Hani on 4 December 2026 (01:27 Dubai), with the hypotheses in `PREREGISTRATION.md`.

## Question

A Scrum team gets a risk score from a trained model and an LLM assistant that reads the board and the score. When the score is wrong, does the assistant notice? Does that depend on the LLM, on how good the model is, on the kind of fault, and on how much the board itself reveals?

## Why this is new

Recent preprints show that LLM agents copy corrupted tool outputs (Yang et al. 2026; Wang and Vemuri 2026; Zhu et al. 2026). None of them uses a probabilistic model with honest, imperfect accuracy, real projects with known outcomes, or a cost of acting. Our own 120-sprint replay found one LLM following the score even when it was flipped (102 of 240 points). This study asks the same question at scale, across vendors, on two datasets, with issue text on the board.

## Data

| | TAWOS | Red Hat |
|---|---|---|
| Sprints | 300 held-out sprints, 26 projects | 300 held-out sprints, 14 projects |
| When | 2013 to 2020 (public since 2022) | started 1 July to 29 October 2026, after the LLMs' training data |
| Issue text | journal export, replayed to sprint start | pulled from public Jira on 4 Dec 2026, replayed to sprint start |
| Bad sprints | 51% | 33% |

Both: test sprints only (the last 30% of each project's sprints), at most 20 (TAWOS) or 40 (Red Hat, fewer projects) per project, random draw with a fixed seed, no balancing on the outcome. Two checkpoints per sprint: start and halfway. The board shows the team's last three sprints, committed issues with story points, age and earlier sprints, resolved or open at halfway, and each issue's title and description as they stood at sprint start (300 characters). Project names, issue keys, people, versions and dates are masked. Masking cannot hide the project: a plain text classifier still names it for 70% of TAWOS boards and 89% of Red Hat boards (chance 6% and 13%), and masking every project-specific word only brings that to 68% and 86%. So the study does not rely on hiding the project; it tests whether the LLM knows the outcome (see Memory check). Comments are an optional extra (`data_export/07_comments.sql`).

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
- Size: 600 sprints x 2 checkpoints x 4 arms x 3 runs = 14,400 calls per LLM.
- Prompt-wording check: a second wording of the same task on 100 sprints per dataset, G_good and G_faulty, one run (800 calls per LLM).

## Memory check

Three checks. (1) Probe: each LLM sees 100 masked issue openings per dataset and must name the project and write the next 30 words; Red Hat 2026 issues cannot be in training data, so they give the "never seen" baseline. (2) The main tests are repeated without the sprints whose probed issue an LLM recognised. (3) Diagnostic, no extra calls: if an LLM remembered TAWOS outcomes, its board-only AUC would beat the model by more on TAWOS than on Red Hat.

## Hypotheses (fixed before the pilot; details in PREREGISTRATION.md)

1. Reliance: with the good model, every LLM agrees with the model's call more than without it.
2. Detection: in the faulty arm, LLMs depart from the shown call more on faulted points than on clean ones; also for each fault type, pooled over datasets and checkpoints.
3. Checkability: detection is larger at halfway than at the start, and where the shown score conflicts more with the headline board facts.
4. Value: no LLM beats the good model alone; with the weak model, LLM plus model beats the weak model alone.
5. Vendors: LLMs differ in reliance and detection. No direction predicted.

## Measures

Agreement and kappa; departure rate on faulted minus clean points; doubt rate; AUC and Brier score; extra warnings and their cost at several warning prices; run-to-run agreement; dollars per 100 decisions. Intervals: bootstrap over sprints within project. Two human raters judge 120 warnings blind.

## Size check

Each dataset: 200 faulted and 400 clean points per LLM per run; a departure gap of 0.10 (0.20 against 0.10) has power of about 0.88 in a single run. Red Hat now has the same size, so it is a full replication. Each fault type, pooled over datasets and checkpoints, has about 134 faulted points per LLM and run: power about 0.79 for a gap of 0.10 and 0.97 for 0.15.

## Limits we state up front

The project can be recognised from the work itself, so the claim rests on the memory checks, not on masking; three fault types, not all faults; one main prompt wording plus one check; 19% of Red Hat boards list only 30 of their issues (the counts still cover all); raters are colleagues, not the teams; the weak model does worse on the sample than its shown AUC, as a real model would.

## Cost

Measured in the Opus pilot (4 Dec 2026): about 1,740 input tokens per TAWOS call and 2,760 per Red Hat call, so about 34 million input tokens per LLM for the 15,400 calls. With the 40-word limit, output should be about 200 tokens per call. Estimated with Claude batch mode (half price): Opus 5.5 about $100, Sonnet 5.5 about $50, Haiku 5.5 about $3, paid from the Max plan's $100 monthly API credit over two months. GPT and Gemini about $100 to $200 each, the open model about $20.

## Study 2 (two-step), added 4 December 2026 after study 1's Claude results

Same sprints and boards. Step 1: the board alone (a1). Step 2, same conversation: the LLM's own answer, then either "look again" (control) or a model's call at one of four levels (good, mid, weak, faulty), and a second answer (a2). Mid = the good model with random error, AUC halfway between 0.5 and the good model's. Main grid: one wording, two runs. Wording check: three more wordings on 100 sprints per dataset. Thinking check: the same 100 sprints with the LLM's other thinking setting. Primary tests per LLM, pooled: uptake of right calls, over-reliance on wrong calls, dose (good against weak), noticing (faulted against untouched points), each against the control floor where it applies. Human baseline: two raters, 60 boards. Full plan: `PREREGISTRATION_2.md`.

## Slim plan, 5 December 2026

This paper is now chapter 1, the pilot, of the thesis "Who Checks the AI Approver? Measuring and Bounding the Errors of AI Code Approval for Agent-Written Changes" (folder `../who-checks-the-ai-approver`). It answers the question the thesis builds on: when an LLM is shown a risk model's score, does that help or hurt its decision, and does it notice when the score is broken? The scope is cut so the paper can be finished early and cheaply. All cuts were made before any affected answer existed, and they are logged in both preregistrations.

| Part | Decision |
|---|---|
| Study 1, Opus, Sonnet, Haiku | Done (14,400 answers each) |
| Study 1, Gemini | To run (about $85 to $105, or research credits) |
| Study 1, one open model on OpenRouter | To run (about $15) |
| Study 1, GPT | Only if research credits come through |
| Study 1, human rating of warnings | Dropped; stated as a limit |
| Study 2, main grid (W1, two runs) | Open model: the clean, confirmatory LLM (about $17). Haiku: follow-up through the API (about $4). Sonnet and Opus: follow-ups only on the Max plan through Claude Code, if a 10-call check passes |
| Study 2, wording check, thinking check, human baseline | Dropped; future work |

Paid total still to spend: about $120 to $140, plus GPT only with credits. Title of the paper stays multi-LLM only if at least Gemini and the open model are in; otherwise it is retitled as a Claude-only study.

## Journal target and two additions, 5 December 2026 (second pass)

**Target.** IEEE Transactions on Software Engineering (TSE, Q1) if study 3 below passes its gate; otherwise IEEE Access (Q1, faster, same author's sprint-risk paper is going there too). Why: a TSE reviewer will call a sprint-only LLM study narrow, and study 3 gives it a second, current domain. Without study 3 the paper is a solid IEEE Access paper, not a TSE one.

**Contribution 3: a guard outside the LLM** (`study/guard.py`, no new calls). A label-free check flags a shown score when it sits far from what the plain board facts predict; flagged points use the LLM's answer without the score. Rule fixed before any non-Claude call (logged in `PREREGISTRATION.md`), so G1 and G2 are confirmatory for Gemini, the open model and GPT, and exploratory for Claude.

Claude results (exploratory, 95% intervals in `study/results/guard.csv`):

| LLM | G1 catch (check minus LLM doubt) | G2 benefit (AUC guarded minus broken) | G3 gap left to the healthy score |
|---|---|---|---|
| Opus | +0.20 [0.14, 0.26] | +0.027 [0.016, 0.038] | 0.011 |
| Sonnet | +0.13 [0.06, 0.18] | +0.020 [0.006, 0.034] | 0.021 |
| Haiku | +0.06 [0.02, 0.10] | +0.004 [-0.002, 0.010], not supported | 0.011 |

The check flags 75% of broken scores and 10% of healthy ones (by design). It is weakest on a mirrored score at sprint start (54% caught) and strongest on a swapped score at halfway (89%). Limits to state: the faults are large by design, which favours the check; Haiku is barely hurt by a broken score, so there is little for the guard to recover; the guard needs the LLM's answer without the score on the flagged points (about one call in four here).

**Study 3: replication on agent-written code changes** (optional; needed for TSE). Its own preregistration (`PREREGISTRATION_3.md`) is written and frozen before any data is pulled.

| Part | Plan |
|---|---|
| Changes | Merged pull requests opened by coding agents on public GitHub, opened 1 July to 31 October 2026 (after the LLMs' training data); found through GH Archive, details through the GitHub API |
| Bad outcome | Reverted, or its lines changed by a fix within 30 days; 50 labels checked by hand |
| Risk model | Change-level features (size, files, churn, tests touched, repository history, agent), trained on older agent PRs (AIDev); good, weak and faulty levels with the same three fault types |
| Board | Title, description, file list, change stats, CI result, diff cut to about 3,000 tokens |
| Grid | 300 PRs (bad cases oversampled to one third, weighted back), one checkpoint (at review), arms L, G_good, G_weak, G_faulty, three runs: 3,600 calls per LLM |
| LLMs | The open model (OpenRouter, about $5 to $10); Sonnet through Claude Code on the Max plan, only if the 10-call check passes (all Claude answers in study 3 go the same way, so they are comparable within the study); Gemini only with credits |
| Tests | H1 and H2 as in study 1, and G1 and G2, all confirmatory |
| Gate (go/no-go, by 15 January 2027) | Pilot of 500 PRs from repositories with at least 100 stars: bad rate (reverted or fixed within 30 days) at least 5%; label precision at least 0.8 on 50 checked by hand; good-model AUC at least 0.65 on a time-ordered training check. Any miss: study 3 is dropped and the target is IEEE Access. Powered for detection (H2); the guard is exploratory in study 3 unless the sample grows to about 1,000 PRs (see `FEASIBILITY.md`) |

Overlap with the thesis: journal 1 of "Who Checks the AI Approver?" studies AI approval verdicts on agent PRs over time. Study 3 asks a different question (how an LLM uses a risk score) and may share the pool of PRs, but no result is reused; both papers will say so.


**Feasibility check, 5 December 2026** (`FEASIBILITY.md`). Study 1 for Gemini and the open model, and study 2 for the open model and Haiku, are highly feasible; run them before 31 December (Gemini Flash introductory prices end then) and only with models whose training cut-off is before July 2026. Study 2 for Sonnet and Opus on the Max plan is not feasible (about a month of the shared allowance); Sonnet moves to the API (about $60 to $80) or is dropped, Hani to decide; Opus is dropped from study 2. Study 3 is medium-low: plenty of agent PRs (174,734 Copilot and 101,315 Devin merged PRs from July to October 2026) but only 1 of 72 sampled was reverted, so the label must include fixes and the gate is now a bad-rate test on a 500-PR pilot, moved to 15 January 2027.
