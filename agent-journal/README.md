# Multi-LLM agent journal paper

When a sprint-risk model is wrong, does an LLM assistant notice, and does that depend on which LLM it is? A new study for an IEEE journal. It grows out of the 120-sprint replay in `../ccece-2027-ai-scrum-master` (one LLM, no issue text), which will not be submitted on its own.

| File | What it is |
|---|---|
| `Agent_Journal_Work_Plan.pdf`, `plan.tex` | The 16-step work plan and the API-key guide |
| `DESIGN.md` | The study design (step 1) |
| `PREREGISTRATION.md` | Hypotheses and rules, to be frozen before the pilot (step 10). Draft until Hani approves |
| `study/sample.py` | 300 TAWOS test sprints and the risk model at three levels (steps 6 and 8) |
| `study/build.py` | Boards with masked issue text, and the 7,200 requests per LLM (step 7) |
| `study/run.py`, `study/models.json` | Sends the requests to one LLM with your key and logs every call (step 9) |
| `study/score.py` | Every number and hypothesis test from the logs (step 13); `--selftest` checks it on made-up answers |
| `data_export/07_comments.sql` | Optional: comments on the sampled issues, to add to the boards |
| `guide/` | `Rebuild_Manual.md` (every step by hand) and `Plain_Explanation.md` (the study in plain words) |

The data comes from the journal repository (`journal-ieee-access-2027`), which must sit next to this repository's folder or be named with `JR_REPO`.

## How to run (from this folder)

```
set JR_REPO=C:\Project\journal-ieee-access-2027
python -m study.sample                     # sample and models, about 1 minute
python -m study.build                      # boards and requests, about 1 minute (needs data\raw\tawos_all)
python -m study.score --selftest           # checks the analysis code on made-up answers
python -m study.run --list anthropic       # model ids your key can use
python -m study.run --model opus --pilot   # pilot: 160 calls, under $1
python -m study.run --model opus           # full grid: 7,200 calls
python -m study.score                      # all results into study/results/
```

## Status (4 December 2026)

Steps 1 and 6 to 10 are built; nothing has been sent to any LLM. Sample: 300 sprints from 26 projects; 51% end with more than two thirds of their committed issues unresolved. Model AUC on the sample: good 0.70 at the start and 0.87 at halfway; weak 0.53; faulty 0.48 and 0.68. Halfway resolved counts on the boards match the journal frame on all 300 sprints.

Waiting for Hani: approve `DESIGN.md` and `PREREGISTRATION.md`; API keys (step 4); exact model ids in `study/models.json`; optionally run `07_comments.sql`.
