# Rebuild manual: multi-LLM agent study

Every step to rebuild the study by hand. Updated 4 December 2026 (version 3: Red Hat 300 sprints, three fault types, memory probe, wording and identifiability checks).

## 1. What you need

- Python 3.13 with pandas, numpy and scikit-learn (the journal repository's `requirements.txt`).
- The journal repository at `C:\Project\journal-ieee-access-2027`, with `data\tawos_all_clean\` and `data\redhat_clean\` (in git), `data\raw\tawos_all\tawos_issue.csv` (not in git; made by its `data_export\02_export_all_projects.sql`) and `data\raw\redhat_pull\redhat_pull.json.gz` (not in git; its Red Hat pull).
- For the runs: an API key per vendor, set as an environment variable, never typed into a file or a chat:
  `setx STUDY_ANTHROPIC_KEY "..."` (then open a new terminal). Same for `STUDY_OPENAI_KEY`, `STUDY_GEMINI_KEY`, `STUDY_OPENROUTER_KEY`. Do not use the name `ANTHROPIC_API_KEY`: Claude Code would then bill that key instead of the Max plan.

## 2. The samples and the models (`study/sample.py`)

1. For each dataset take the journal's planning frame (nonempty sprints) and its halfway checkpoint frame: TAWOS `tawos_all_clean`, Red Hat `redhat_clean`.
2. Keep sprints in the test part of both (the last 30% of each project's sprints, by start date). Red Hat: only sprints that started on or after 1 July 2026.
3. From each project keep at most 20 (TAWOS) or 40 (Red Hat) at random, then draw 300 sprints from each dataset at random (seed 2027).
4. Outcome: more than two thirds of the committed issues unresolved at the planned end (`carry_ratio > 2/3`).
5. Time-ordered check: split each project's training sprints by start date, oldest 70% and newest 30%. Fit on the oldest part, score the newest part: that AUC is the one shown on the board, and Youden's J on those scores gives the alarm threshold. Then refit on all training sprints and score the sample.
   - good: gradient boosting (depth 3, rate 0.05, 200 rounds), journal features `strict+new` at the start and `ours` at halfway, plus project;
   - weak: logistic regression (balanced) on `scope_to_capacity`, `hist_last_carryover`, `sprint_length_days`.
6. Faulty: copy the good model's score. Pick a third of the points per checkpoint at random and give each one fault, a third each: mirror (2 x threshold - p, clipped to 0.02 to 0.98); swap (the good score of another sampled sprint whose call is the opposite); shift (add or subtract 2 on the logit scale toward the wrong side; if that does not cross the threshold, put it 0.03 past it). Every faulted point shows the wrong call.
7. Conflict: fit a straight-line model of the good model's scores on the newest 30% of training against a few headline facts (see `HEADLINE` in the code). Conflict = |shown probability - that line's value|.

Run: `python -m study.sample`. Output: `study/data/<dataset>/points.csv`, `study/data/<dataset>/sample_info.json`.

## 2b. Red Hat issue text (`study/redhat_pull.js`, `study/redhat_text.py`)

1. List the committed issue ids of the 300 Red Hat sprints (command in the comment at the top of `redhat_pull.js`). We pulled them in two parts on 4 Dec 2026 (the first 150 sprints, then the issues of the added 150) and merged them into one file.
2. Open https://redhat.atlassian.net in a browser (no login), open the console, paste `redhat_pull.js` with the ids, and wait until `window.__RH.done` is true (about 5 to 10 minutes per 2,000 issues).
3. Run the export lines at the end of the file: it downloads `redhat_text_pull.json.gz` (texts cut to 800 characters). Put it in `study/data/redhat/`.
4. `python -m study.redhat_text`: each issue's title and description at the sprint start (the To value of the last change at or before the start; else the From value of the first later change; else the current text).

## 3. The boards and requests (`study/build.py`)

For each of the 1,200 points (600 per dataset) write the board: plan, team record, scope, progress (halfway only), then each committed issue in random order with resolved or open (halfway only: Jira resolution date at or before the checkpoint; TAWOS from `tawos_issue.csv`, Red Hat from the journal's pull), story points at the start, age, earlier sprints, and title plus description at the start, masked (product and organisation names, issue keys, people, links, versions, dates; the extra masking of project-specific words in `project_terms()` is used only by the identifiability check) and cut to 300 characters. At most 30 issues. Issue type, priority and assignee are left out because only their final values exist.

Each board goes out four times per run: L (board only) and G_good, G_weak, G_faulty (board plus one model line). Three runs. The system prompt is in the code (`SYSTEM`).

Run: `python -m study.build`. Output: `study/data/<dataset>/boards.jsonl`, `study/requests/requests.jsonl.gz` (14,400 lines), `study/requests/variant.jsonl.gz` (800 lines: the second wording, 100 sprints per dataset, G_good and G_faulty, run 1), `study/requests/manifest.json`.

## 3c. Identifiability check (`study/identify.py`)

A text classifier (TF-IDF of words and word pairs, logistic regression, 5-fold cross-validation grouped by sprint) names the project of each committed issue from raw, name-masked and project-term-masked text; a board's guess is the most common guess among its issues. `python -m study.identify` writes `study/results/identifiability.csv`.

## 3b. Memory probe (`study/probe.py`)

`python -m study.probe build` picks 100 issues per dataset (one per sprint and issue, title plus description of at least 70 words, seed 2027) and writes the first 30 masked words of each. Each LLM must name the project and write the next 30 words (`python -m study.run --model <tag> --set probe`). `python -m study.probe score` counts a correct project name (aliases in `PROJECT_ALIASES`) and the share of the true next 30 words reproduced in order.

## 4. The runs (`study/run.py`)

1. Put the exact model id for each vendor in `study/models.json` (find it with `python -m study.run --list <vendor>`). Check the prices there against the vendor's page.
2. Pilot: `python -m study.run --model opus --pilot` (20 boards per dataset, run 1, 160 calls).
3. Full run: `python -m study.run --model opus --batch --max-usd 95` (Claude models: batch mode, half price, answers within 24 hours; rerun the same command to keep waiting, to send what the cap held back, or to resend errors). Then `--set variant` and `--set probe` the same way. GPT, Gemini and the open model run without `--batch`. It can be stopped and started again; finished calls are skipped.
4. Every call is in `study/outputs/<tag>/calls.jsonl`.

## 5. The results (`study/score.py`)

`python -m study.probe score`, then `python -m study.score` reads every log, parses each answer, and writes `study/results/summary.csv` (each LLM, arm and checkpoint), `hypotheses.csv` (H1 to H5 with intervals, per dataset), `hypotheses_excluding_recognised.csv` (the same without sprints whose probed issue the LLM recognised), `prompt_variant.csv` (wording check), `model_baselines.csv` and `parse.csv`. Intervals: 2,000 bootstrap resamples of sprints within project. `python -m study.score --selftest` runs the same code on made-up answers with known effects, to show it finds them. It takes about 25 minutes for three LLMs on two cores. If the main tests are already written, `python -m study.score --rest` redoes only the wording check and the memory check.

Then `python -m study.explore` (exploratory, a few minutes) writes `study/results/explore_pull.csv`: on faulted points, how often the LLM alone disagrees with the faulty call, how often it still departs when shown the model, and the difference ("pull"). `python -m study.explore --reliance` (about 20 minutes) writes `study/results/explore_reliance.csv`: RAIR (the LLM was wrong alone and takes the model's right call) and RSR (the LLM was right alone and keeps its answer against the model's wrong call), after Schemmer et al. (IUI 2023), each next to its noise floor from two runs of the LLM alone.

## 6. Optional: comments

Run `data_export/07_comments.sql` in MySQL Workbench, copy `agent_sample_comments.csv` to the journal's `data\raw\tawos_all\`. The board code does not use comments yet.

## 7. Study 2: the two-step study (plan in `PREREGISTRATION_2.md`)

1. Mid model: `python -m study.sample2` (needs `JR_REPO`). It refits the good model, checks that it gives the same scores as `points.csv`, adds the mid model and writes `study/data/<dataset>/points2.csv` and `sample2_info.json`.
2. Requests: `python -m study.build2` writes `study/requests/s2_step1.jsonl.gz` (3,600 step-1 requests) and `s2_step2_template.jsonl.gz` (15,600 step-2 templates). It reuses the boards of study 1.
3. Pilot, per LLM: `python -m study.run --model opus --set s2a --pilot`, then `python -m study.step2 --model opus --pilot`, then `python -m study.run --model opus --set s2b --pilot`, then `python -m study.score2 --pilot` (parse rates and lengths only).
4. Full run, per LLM: `python -m study.run --model opus --set s2a --batch`; when it has finished, `python -m study.step2 --model opus` builds that LLM's step-2 requests from its own step-1 answers (`study/outputs/opus/s2_step2.jsonl.gz`); then `python -m study.run --model opus --set s2b --batch`.
5. Thinking check: put the other thinking setting in the `opus_alt` entry of `study/models.json` (`"extra"`, and the real model id), then the same three commands with `--model opus_alt` and `--sub`.
6. Scoring: `python -m study.score2` writes `study/results/s2_summary.csv` (every rate), `s2_hypotheses.csv` (P1 to P4 and the secondary tests with intervals) and `s2_parse.csv`. `python -m study.score2 --selftest` runs the same code on made-up answers.

## 8. Slim plan (5 December 2026)

This study is now chapter 1, the pilot, of the thesis in `../who-checks-the-ai-approver`. What still has to be run, in order:

1. **Keys.** Set `STUDY_GEMINI_KEY` and `STUDY_OPENROUTER_KEY` on the laptop (never in a chat). In `study/models.json`, replace the `CONFIRM` ids for `gemini` and `open` with the ids that `python -m study.run --list google` and `--list openrouter` print, and write each model's training cut-off.
2. **Study 1 for Gemini and the open model.** Per model, run the pilot (`--pilot`), then the grid, the wording check (`--set variant`) and the probe (`--set probe`), then `python -m study.score`.
3. **Study 2, main grid only.** For the open model and Haiku, run `python -m study.run --model open --set s2a --w1`, then `python -m study.step2 --model open`, then `python -m study.run --model open --set s2b --w1`. Run the pilot first, with `--pilot` added to each of the three commands. Then run `python -m study.score2`; it skips the wording and thinking checks when their answers are missing.
4. **Sonnet and Opus on the Max plan (only if the check passes).** Send 10 study 2 requests through Claude Code. Check three things: the system prompt is the study's own, no tools are used, and step 2 continues the real step-1 conversation. If all three hold, run the W1 main grid that way and log `harness = claude-code`. Otherwise, leave both models out of study 2 and say so in the paper.
5. **Not run (dropped 5 Dec):**
   - human rating;
   - study 2's wording check, thinking check and human baseline;
   - GPT, unless research credits come through.

All cuts are logged in `PREREGISTRATION.md` and `PREREGISTRATION_2.md`.

## 9. The guard (contribution 3) and study 3 (5 December 2026)

**Guard** (`study/guard.py`, no LLM calls). It reads `study/results/points_scored.csv`, so run `python -m study.score` first.

1. `python -m study.guard --selftest` must print `selftest ok`.
2. `python -m study.guard` takes 2 to 3 minutes and writes `study/results/guard.csv`.
3. By hand, for one model: on the faulty arm, a point is flagged when `conflict_faulty` is above the 90th percentile of `conflict_good` for its dataset and checkpoint. The guarded answer is the arm-L answer when flagged and the G_faulty answer otherwise. G1 = the check's catch rate on broken points, at the LLM's own doubt false-alarm rate, minus the LLM's doubt catch rate. G2 = AUC(guarded) minus AUC(G_faulty), averaged over the four dataset and checkpoint cells.
4. Expected for Claude: G1 +0.20 Opus, +0.13 Sonnet, +0.06 Haiku; G2 +0.027, +0.020, +0.004; the flag catches 75% of broken scores and 10% of healthy ones.
5. After each new LLM's study 1 run, rerun steps 1 and 2. G1 and G2 count as tests for that LLM (logged in `PREREGISTRATION.md`); do not change Q = 0.90.

**Study 3** (only if its gate passes on 15 January 2027; design in `DESIGN.md`, feasibility in `FEASIBILITY.md`):

1. Write and freeze `PREREGISTRATION_3.md` before any pull.
2. Pull the merged agent PRs (July to October 2026) and label them.
3. Pull a pilot of 500 PRs from repositories with at least 100 stars, hand-check 50 labels and check the gate: bad rate at least 5%, precision at least 0.8, good-model AUC at least 0.65.
4. If the gate passes, build the boards and run the open model. Run Sonnet only through Claude Code, after the 10-call check.
5. If the gate fails, drop study 3 and switch the target to IEEE Access.


## 10. Feasibility checks (5 December 2026)

Repeat them before spending money. Details are in `FEASIBILITY.md`.

1. **Agent PR volume.** Open `https://api.github.com/search/issues?q=is:pr+is:merged+author:app/copilot-swe-agent+created:2026-07-01..2026-10-31&per_page=1` and read `total_count`. It was 174,734 on 5 Dec. With `app/devin-ai-integration` it was 101,315.
2. **Revert probe.** For each sampled PR, search `repo:<repo> is:pr "Reverts <repo>#<number>"`. Unauthenticated search allows 10 calls a minute, so wait 6 to 7 seconds between calls. On 5 Dec, 1 of 72 PRs had been reverted.
3. **Prices.** Read the Gemini prices on ai.google.dev (pricing page) and the open-model prices from `https://openrouter.ai/api/v1/models`. Write them in `study/models.json` together with each model's training cut-off. Choose only models whose cut-off is before July 2026.
4. **Max harness.** If Claude Code is ever used for runs: `claude -p --system-prompt-file <study prompt> --tools "" --output-format json`, and `--resume <session>` for step 2. Check `/usage` after 10 calls and multiply by the number of calls before starting.
