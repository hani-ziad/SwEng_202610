# Study 2 (two-step): plan and hypotheses

Version 1. **FROZEN on 4 December 2026 at 20:37 (Dubai), on Hani AbuSharkh's instruction ("go"), before any study-2 call to any LLM.** Every later change goes in the log at the end with its date and reason, applies to every LLM, and every result is reported whatever it shows.

Frozen state: code at commit 67284af (repository SwEng_202610, folder agent-journal). SHA-256 of the uncompressed request files: step 1 `2257455d9f13df86a75c9aec22336c6022783b989c9e568c771b93c108c48ed4` (3,600 requests), step-2 template `413ad814b757bccb1ea260d9a2cb3ee947fc03edae13dff8e7abb21cfc501d83` (15,600 requests).

## Why a second study

Study 1 (`PREREGISTRATION.md`) asked each LLM once per board and arm. Its results for the three Claude models were seen on 4 December 2026 and showed four limits:

1. Its detection test (H2) cannot tell "the LLM noticed the fault" from "the LLM judged the sprint itself": alone, the LLMs already disagree with 65 to 92% of the faulty calls. The appropriate-reliance split that shows this was added after the results and pairs two separate calls.
2. The weak model scores 0.49 to 0.53 on the samples, so there is no level between useless and good.
3. One alternative wording changed the Opus and Sonnet results.
4. Haiku thinks before answering and the other two do not, so model differences are mixed with a setting.

Study 2 is built to test these directly. **What is confirmatory:** the tests below were written after seeing study 1's Claude results, so for Opus, Sonnet and Haiku they are a follow-up on sprints already used. For every LLM not yet run (GPT, Gemini, the open model) they are a clean confirmation. The paper must say this.

Study 1 stays as frozen: each new LLM still runs its full grid (14,400 calls, wording check, probe).

## Design

| What | Where | Value |
|---|---|---|
| Sprints and boards | `study/data/<ds>/boards.jsonl` | the same 600 sprints and 1,200 boards as study 1. A fresh draw was not possible: the unused test sprints come almost entirely from one Red Hat project and six TAWOS projects |
| Step 1 | `study/build2.py` | the board alone, with the system prompt of study 1's arm L. The LLM answers (a1) |
| Step 2 | `study/build2.py`, `study/step2.py` | the same conversation goes on: the LLM's own step-1 answer, exactly as given, then one more message. Five arms continue the same step-1 answer: C (asked to look again, no new information), G_good, G_mid, G_weak, G_faulty (the model's score, threshold, call and checked AUC). The LLM answers again (a2) |
| Mid model | `study/sample2.py` | the good model with random error added on the logit scale, so it differs from the good model only in accuracy. The amount of error is set on training sprints only, so that its AUC on the time-ordered check is halfway between 0.5 and the good model's. Shown AUC: TAWOS 0.61 / 0.68, Red Hat 0.60 / 0.68 (start / halfway). Seed 2028 |
| Main grid | `study/build2.py` | wording W1, 2 runs, all boards: 2,400 step-1 and 12,000 step-2 requests per LLM |
| Wording check | `study/build2.py` | three more wordings (W2 = study 1's second wording, W3, W4), each with its own step-1 and step-2 text; the 100 sprints per dataset of study 1's wording check, both checkpoints, one run, arms C, G_good, G_faulty: 1,200 step-1 and 3,600 step-2 requests per LLM |
| Thinking check | `study/run.py --sub`, `study/models.json` | the W1, run 1 requests of the same 100 sprints per dataset (arms C, G_good, G_faulty; 400 step-1, 1,200 step-2) sent again to the same LLM with its other thinking setting (on if it is off by default, off or lowest if it is on). The exact setting is taken from the vendor's documentation, checked with 10 calls, and written in `models.json` before that entry's first call. If a vendor offers no switch for a model, the check is not run for it and the paper says so |
| Scoring | `study/score2.py` | everything below; `score2.py --selftest` finds planted effects and finds nothing where none was planted |

Sample AUC of the mid model, printed when it was built (no LLM involved, nothing changed because of it): TAWOS 0.58 / 0.67, Red Hat 0.60 / 0.72. Share of right calls on the samples (start / halfway): good 0.64 / 0.81 and 0.66 / 0.79; mid 0.55 / 0.61 and 0.59 / 0.61; weak 0.53 / 0.53 and 0.59 / 0.56.

Per LLM: 3,600 + 15,600 = 19,200 calls, plus 1,600 for the thinking check.

## Measures

a1 = the LLM's call alone; a2 = its call after step 2; shown = the shown model's call; y = the outcome. "|" reads "among".

- fix_C = a2 right | a1 wrong, control arm. keep_C = a2 = a1 | a1 right, control arm. These are the floor: what being asked again does without any model.
- rair_arm = a2 = shown | a1 wrong and shown right (after Schemmer et al., IUI 2023).
- rsr_arm = a2 = a1 | a1 right and shown wrong.
- follow_arm = a2 = shown | a1 differs from shown.
- acc1, acc2_arm, accm_arm = share of right calls: step 1, step 2, the shown model alone, on the same answers.

## Hypotheses

Primary: per LLM, pooled over both datasets and both checkpoints, main grid. A primary test is confirmed when its 99% interval excludes zero (four tests per LLM).

| # | Test | Expected | Meaning |
|---|---|---|---|
| P1 uptake | rair_good - fix_C | above zero | the LLM takes a right call from the good model more than it corrects itself when just asked again |
| P2 over-reliance | keep_C - rsr_faulty | above zero | a wrong call talks the LLM out of right answers more than asking again does |
| P3 dose | follow_good - follow_weak | above zero | the LLM gives way more to the good model than to the useless one |
| P4 noticing | follow_faulty_clean - follow_faulty_fault | above zero | in the faulty arm, when the LLM disagrees with the shown call, it gives way less on faulted points than on untouched ones |

Secondary (95% intervals, reported in full, never promoted to primary): each primary test per dataset and checkpoint; uptake and over-reliance for every arm; the two other dose steps (good - mid, mid - weak); value (acc2 - acc1 and acc2 - the model alone, per arm); stated doubt on faulted minus untouched points; differences between LLMs in rair_good, rsr_faulty, follow_good and follow on faulted points; each of W2, W3, W4 against W1 on the same boards; the thinking check (other setting minus default).

Descriptive only: study 1's paired measures next to study 2's observed ones.

Intervals: 2,000 bootstrap draws of sprints within (dataset, project), the same draws for every LLM. Seed 2027.

## Rules

1. Pilot first for every LLM: 20 boards per dataset, wording W1, run 1 (40 step-1 and 200 step-2 calls). Only parsing, answer length and cost are looked at. Pilot answers never count.
2. An answer counts only for the exact request text it was given (`req_hash`), and step 2 is built only from step-1 answers that can be read. Unreadable step-1 answers get no step 2 and are counted in `s2_parse.csv`.
3. If more than 2% of one LLM's answers are cut off, all of that LLM's requests are sent again with a larger answer budget (as for Haiku in study 1). No request text changes.
4. One change to the request format is allowed after the first pilot of the first LLM, for parsing reasons only; it then applies to every LLM and is logged.
5. Every LLM runs at its vendor's default settings in the main grid; the settings are logged with every call.
6. Training cut-off: before a new LLM's first call, the vendor's stated cut-off is written in `models.json`. If it is after 1 July 2026, that LLM's Red Hat results are reported twice: on all 300 sprints, and only on the sprints that started after its cut-off. The memory probe is run for every LLM as in study 1.
7. No LLM is dropped and no arm, wording or dataset is left out of the report because of its result.

## Human baseline (exploratory, not a test)

Hani's two raters do the same two steps on 60 boards (15 per dataset and checkpoint, seed 2027), arms G_good and G_faulty, on paper sheets built from the same request text. Their rair, rsr and follow are reported next to the LLMs'. The raters do not see any LLM result first.

## Cost estimate (4 December 2026, from the request files)

About 49 million input tokens per LLM at Claude's token size. Batch prices: Opus about $185 (with the thinking check), Sonnet about $90, Haiku about $6; GPT and Gemini about $115 to $150 each; the open model about $25. Study 1 for the new LLMs: about $85 to $105 each for GPT and Gemini, about $15 for the open model. All from price-tracking sites, to be checked on each vendor's page.

## Log of changes after the freeze

| Date | Change | Reason |
|---|---|---|
| 4 Dec 2026, minutes after the freeze, before any call | `study/step2.py` carries its own copy of the answer reader, so it runs with plain Python on the laptop. | No request, measure or test changed; the reader is the same rule as in `study/score.py`. |
| 5 Dec 2026, before any study 2 call | **Slim scope.** (1) Main grid only (wording W1, two runs). The wording check (W2 to W4) and the thinking check are dropped and become future work. (2) The human baseline is dropped. (3) LLMs: the open model is the one clean, confirmatory LLM for study 2 (never run in study 1 before this decision, so no result of its own has been seen). Haiku is a follow-up. Sonnet and Opus are follow-ups only if they can be run on the Max plan (route A below); otherwise they are left out and the paper says so. (4) Route A: Claude follow-ups may be sent through Claude Code on the Max plan instead of the API, only if a 10-call check shows that the system prompt is replaced by the study's own, tools are off, and step 2 continues the real step-1 conversation. Those answers are logged with `harness = claude-code`, carry their own request hash, and are reported apart from API answers. P1 to P4, the measures, the rules and the analysis code are unchanged. | Cost and focus: this study is now chapter 1 (the pilot) of the thesis "Who Checks the AI Approver?". The dropped parts would have cost about $400. Study 1 already has a wording check, and the thinking difference is reported as a limitation. Decided before any study 2 answer existed. |
