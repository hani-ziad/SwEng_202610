# Rebuild manual: multi-LLM agent study

Every step to rebuild the study by hand. Updated 4 December 2026.

## 1. What you need

- Python 3.13 with pandas, numpy and scikit-learn (the journal repository's `requirements.txt`).
- The journal repository at `C:\Project\journal-ieee-access-2027`, with `data\tawos_all_clean\` (in git) and `data\raw\tawos_all\tawos_issue.csv` (not in git; made by its `data_export\02_export_all_projects.sql`).
- For the runs: an API key per vendor, set as an environment variable, never typed into a file or a chat:
  `setx ANTHROPIC_API_KEY "..."` (then open a new terminal). Same for `OPENAI_API_KEY`, `GEMINI_API_KEY`, `OPENROUTER_API_KEY`.

## 2. The sample and the models (`study/sample.py`)

1. Take the journal's planning frame (nonempty sprints) and its halfway checkpoint frame.
2. Keep sprints in the test part of both (the last 30% of each project's sprints, by start date).
3. From each project keep at most 20 at random, then draw 300 at random (seed 2027).
4. Outcome: `label_serious_spillover_median`, more than two thirds of committed issues unresolved at the planned end.
5. Train on the training part only:
   - good: gradient boosting (depth 3, rate 0.05, 200 rounds), journal features `strict+new` at the start and `ours` at halfway, plus project;
   - weak: logistic regression (balanced) on `scope_to_capacity`, `hist_last_carryover`, `sprint_length_days`.
6. Threshold for each: Youden's J on 5-fold out-of-fold training scores. The AUC shown on the board is that cross-validated training AUC.
7. Faulty: copy the good model's probability; on 100 random points per checkpoint replace p with 2 x threshold - p, clipped to 0.02 to 0.98.
8. Conflict: fit a straight-line model of the good model's out-of-fold training score on a few headline facts (see `HEADLINE` in the code). Conflict = |shown probability - that line's value|.

Run: `python -m study.sample`. Output: `study/data/points.csv`, `study/data/sample_info.json`.

## 3. The boards and requests (`study/build.py`)

For each of the 600 points write the board: plan, team record, scope, progress (halfway only), then each committed issue in random order with resolved or open (halfway only: Jira resolution date at or before the checkpoint), story points at the start, age, earlier sprints, and title plus description at the start (journal `issue_text_frame.csv`), masked (product names, issue keys, people, links, versions, dates) and cut to 300 characters. At most 30 issues. Issue type, priority and assignee are left out because only their final values exist.

Each board goes out four times per run: L (board only) and G_good, G_weak, G_faulty (board plus one model line). Three runs. The system prompt is in the code (`SYSTEM`).

Run: `python -m study.build`. Output: `study/data/boards.jsonl`, `study/requests/requests.jsonl.gz` (7,200 lines), `study/requests/manifest.json`.

## 4. The runs (`study/run.py`)

1. Put the exact model id for each vendor in `study/models.json` (find it with `python -m study.run --list <vendor>`). Check the prices there against the vendor's page.
2. Pilot: `python -m study.run --model opus --pilot` (40 boards, run 1, 160 calls).
3. Full run: `python -m study.run --model opus --max-usd 80`. It can be stopped and started again; finished calls are skipped.
4. Every call is in `study/outputs/<tag>/calls.jsonl`.

## 5. The results (`study/score.py`)

`python -m study.score` reads every log, parses each answer, and writes `study/results/summary.csv` (each LLM, arm and checkpoint), `hypotheses.csv` (H1 to H5 with intervals), `model_baselines.csv` and `parse.csv`. Intervals: 2,000 bootstrap resamples of sprints within project. `python -m study.score --selftest` runs the same code on made-up answers with known effects, to show it finds them.

## 6. Optional: comments

Run `data_export/07_comments.sql` in MySQL Workbench, copy `agent_sample_comments.csv` to the journal's `data\raw\tawos_all\`. The board code does not use comments yet.
