# Multi-LLM agent journal paper

When a sprint-risk model is wrong, does an LLM assistant notice, and does that depend on which LLM it is? Target: IEEE Transactions on Software Engineering if study 3 passes its gate, otherwise IEEE Access. Since 5 December 2026 it is chapter 1, the pilot, of the thesis in `../who-checks-the-ai-approver`, and its scope is slimmed (see the end of this file). It grows out of the 120-sprint replay in `../ccece-2027-ai-scrum-master` (one LLM, no issue text), which will not be submitted on its own.

| File | What it is |
|---|---|
| `Agent_Journal_Work_Plan.pdf`, `plan.tex` | The 16-step work plan and the API-key guide |
| `DESIGN.md` | The study design (step 1) |
| `PREREGISTRATION.md` | Hypotheses and rules, to be frozen before the pilot (step 10). Draft until Hani approves |
| `study/sample.py` | The samples (300 TAWOS, 300 Red Hat 2026 sprints) and the risk model at three levels (steps 6 and 8) |
| `study/redhat_pull.js`, `study/redhat_text.py` | Red Hat issue text: pulled in the browser from public Jira, replayed to sprint start |
| `study/build.py` | Boards with masked issue text, the 14,400 requests per LLM and the 800-request prompt-wording check (step 7) |
| `study/identify.py` | How easily a text classifier names the project from board text (no LLM); result in `study/results/identifiability.csv` |
| `study/probe.py` | Memory probe: does an LLM recognise the issues? (200 calls per LLM) |
| `study/run.py`, `study/models.json` | Sends the requests to one LLM with your key and logs every call (step 9) |
| `study/score.py` | Every number and hypothesis test from the logs (step 13); `--selftest` checks it on made-up answers |
| `study/guard.py` | Contribution 3: a label-free check outside the LLM against broken scores (G1 to G3); results in `study/results/guard.csv`; `--selftest` |
| `data_export/07_comments.sql` | Optional: comments on the sampled issues, to add to the boards |
| `guide/` | `Rebuild_Manual.md` (every step by hand) and `Plain_Explanation.md` (the study in plain words) |

Red Hat issue text is not in git (not redistributed, the journal's rule): `study/data/redhat/redhat_text_pull.json.gz`, `issue_text_frame.csv`, the Red Hat boards, `study/data/masked_terms.csv` and the three request files are kept on the laptop and rebuilt with the commands below. The request files' SHA-256 is in `study/requests/manifest.json`.

The data comes from the journal repository (`journal-ieee-access-2027`), which must sit next to this repository's folder or be named with `JR_REPO`.

## Study 2 (two-step), frozen 4 December 2026

Study 1 asks each LLM once per board. Its Claude results showed that this cannot separate "noticed the fault" from "judged the sprint itself". Study 2 asks twice in one conversation: the LLM answers with the board alone, then sees a risk model's call (or, in a control arm, is only asked to look again) and may change its answer. It adds a mid-quality model, four wordings and a thinking check. Plan and tests: `PREREGISTRATION_2.md`. Code: `study/sample2.py`, `study/build2.py`, `study/step2.py`, `study/score2.py`. Per LLM: 19,200 calls plus 1,600 for the thinking check. Nothing of study 2 has been sent to any LLM yet.

## How to run (from this folder)

```
set JR_REPO=C:\Project\journal-ieee-access-2027
python -m study.sample                     # sample and models, about 1 minute
python -m study.redhat_text               # Red Hat text at sprint start, a few seconds
python -m study.build                      # boards and requests, about 1 minute (needs data\raw\tawos_all and data\raw\redhat_pull)
python -m study.probe build                # memory probe requests
python -m study.identify                   # identifiability check, about 4 minutes
python -m study.score --selftest           # checks the analysis code on made-up answers
python -m study.run --list anthropic       # model ids your key can use
python -m study.run --model opus --pilot   # pilot: 160 calls, about $1.50
python -m study.run --model opus --batch --max-usd 95   # full grid, Claude batch mode (half price): 14,400 calls
python -m study.run --model opus --set variant   # prompt-wording check: 800 calls
python -m study.run --model opus --set probe
python -m study.probe score                # memory check
python -m study.score                      # all results into study/results/
python -m study.guard --selftest           # checks the guard code on made-up data
python -m study.guard                      # guard results (G1 to G3), about 2 to 3 minutes
```

## Status (4 December 2026, version 3)

Steps 1 and 6 to 10 are built; nothing has been sent to any LLM. Two strict self-reviews the same night led to: a second dataset with text (Red Hat, 300 sprints from July to October 2026, after the LLMs' training data); a memory probe and a memory diagnostic; three fault types, also tested pooled; shown AUCs from a time-ordered check; a prompt-wording check; and an identifiability check, which showed that masking cannot hide the project (a text classifier names 70% of TAWOS boards and 89% of Red Hat boards with names masked), so the study relies on the memory checks instead.

Samples: TAWOS 300 sprints, 26 projects, 51% bad; Red Hat 300 sprints, 14 projects, 33% bad. Model AUC on the samples (start / halfway): good 0.70 / 0.87 (TAWOS) and 0.71 / 0.86 (Red Hat); weak 0.53 and 0.49; faulty 0.50 / 0.70 and 0.58 / 0.67. Halfway resolved counts on the boards match the journal frames on all 600 sprints.

**Plan frozen on 4 December 2026 (01:27 Dubai), approved by Hani** (see the top of `PREREGISTRATION.md` for the commit and request hashes). Run order: Claude first (Opus, Sonnet, Haiku, batch mode, paid from the Max plan's monthly API credit), then GPT, Gemini and the open model. First Opus pilot (4 Dec): 15% of answers cut off at 500 tokens, so the plan's rule 3 was used once (40-word limit, 1,000-token answers; request files version 3.1). Answers only count for the exact request text they were given. API keys are read from `STUDY_ANTHROPIC_KEY`, `STUDY_OPENAI_KEY`, `STUDY_GEMINI_KEY`, `STUDY_OPENROUTER_KEY`.

**Claude runs done (4 Dec 2026).** Opus, Sonnet and Haiku: 14,400 main answers each (readable: 14,400, 14,383, 14,393), plus 800 wording-check and 200 probe answers each. Cost about $165 (Opus $100, Sonnet $47, Haiku $4 in the scored logs, plus pilots and the first Haiku pass). Scored with `study.score` and `study.explore`; results in `study/results/`. Main points: detection is clear at halfway and smaller at the start; much of it is the LLM's own view, since alone it already disagrees with 65 to 92% of the faulty calls, and Opus and Sonnet give up 10 to 28 points of those when shown the model (`explore_pull.csv`); no value added to the good model (H4a); the weak model is near chance (0.49 to 0.53), so H4b mostly shows the LLM ignoring a useless model; Opus detection drops by 0.15 under the second wording; Haiku thinks before answering (about 790 output tokens) and the other two do not, so the Claude-to-Claude differences are not clean model comparisons. Appropriate reliance (`explore_reliance.csv`, exploratory): Sonnet takes the model's right call in 53 to 69% of the cases where it was wrong alone but keeps its own right answer against a wrong call in only 51 to 78%; Opus is the reverse (14 to 29% and 66 to 92%); Haiku's uptake is close to its run-to-run noise. Next: GPT, Gemini and an open model.

## Slim plan (5 December 2026)

Decided with Hani: keep the paper, cut it to what is needed. Study 1 adds Gemini and one open model (GPT only with research credits); the human rating is dropped. Study 2 keeps only its main grid: the open model is the clean test, Haiku a follow-up, Sonnet and Opus follow-ups only on the Max plan through Claude Code if a 10-call check shows the study's own system prompt, no tools and a real two-step conversation. Wording and thinking checks and the human baseline become future work. Paid total still to spend: about $120 to $140. Logged in `PREREGISTRATION.md` and `PREREGISTRATION_2.md`; design in `DESIGN.md`; plan in `Agent_Journal_Work_Plan.pdf`. Explainer page: `explainer/index.html`.

## Journal target and additions (5 December 2026, second pass)

Target: IEEE TSE if study 3 passes its gate on 15 January 2027, otherwise IEEE Access. Feasibility check of the remaining work: `FEASIBILITY.md`. Contribution 3, the guard (`study/guard.py`): a simple check outside the LLM catches broken scores better than the LLM's own doubt (Opus +0.20, Sonnet +0.13, Haiku +0.06 in catch rate) and gives back part of the lost accuracy (AUC +0.027 Opus, +0.020 Sonnet; Haiku +0.004, not supported). Exploratory for Claude; the rule was logged before any other LLM's call, so it is a test for them. Study 3 (optional, needed for TSE): the same arms on 300 merged agent pull requests from July to October 2026, with a go/no-go gate. Details in `DESIGN.md`.
