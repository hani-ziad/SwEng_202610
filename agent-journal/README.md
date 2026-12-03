# Multi-LLM agent journal paper

When a sprint-risk model is wrong, does an LLM assistant notice, and does that depend on which LLM it is? A new study for an IEEE journal. It grows out of the 120-sprint replay in `../ccece-2027-ai-scrum-master` (one LLM, no issue text), which will not be submitted on its own.

| File | What it is |
|---|---|
| `Agent_Journal_Work_Plan.pdf`, `plan.tex` | The 16-step work plan and the API-key guide |
| `DESIGN.md` | The study design (step 1) |
| `PREREGISTRATION.md` | Hypotheses and rules, to be frozen before the pilot (step 10). Draft until Hani approves |
| `study/sample.py` | The samples (300 TAWOS, 150 Red Hat 2026 sprints) and the risk model at three levels (steps 6 and 8) |
| `study/redhat_pull.js`, `study/redhat_text.py` | Red Hat issue text: pulled in the browser from public Jira, replayed to sprint start |
| `study/build.py` | Boards with masked issue text, and the 10,800 requests per LLM (step 7) |
| `study/probe.py` | Memory probe: does an LLM recognise the issues? (200 calls per LLM) |
| `study/run.py`, `study/models.json` | Sends the requests to one LLM with your key and logs every call (step 9) |
| `study/score.py` | Every number and hypothesis test from the logs (step 13); `--selftest` checks it on made-up answers |
| `data_export/07_comments.sql` | Optional: comments on the sampled issues, to add to the boards |
| `guide/` | `Rebuild_Manual.md` (every step by hand) and `Plain_Explanation.md` (the study in plain words) |

Red Hat issue text is not in git (not redistributed, the journal's rule): `study/data/redhat/redhat_text_pull.json.gz`, the Red Hat boards and the two request files are kept on the laptop and rebuilt with the commands below. The request files' SHA-256 is in `study/requests/manifest.json`.

The data comes from the journal repository (`journal-ieee-access-2027`), which must sit next to this repository's folder or be named with `JR_REPO`.

## How to run (from this folder)

```
set JR_REPO=C:\Project\journal-ieee-access-2027
python -m study.sample                     # sample and models, about 1 minute
python -m study.redhat_text               # Red Hat text at sprint start, a few seconds
python -m study.build                      # boards and requests, about 1 minute (needs data\raw\tawos_all and data\raw\redhat_pull)
python -m study.probe build                # memory probe requests
python -m study.score --selftest           # checks the analysis code on made-up answers
python -m study.run --list anthropic       # model ids your key can use
python -m study.run --model opus --pilot   # pilot: 160 calls, about $1.50
python -m study.run --model opus           # full grid: 10,800 calls
python -m study.run --model opus --set probe
python -m study.probe score                # memory check
python -m study.score                      # all results into study/results/
```

## Status (4 December 2026, version 2)

Steps 1 and 6 to 10 are built; nothing has been sent to any LLM. Version 2 answers four weaknesses found in a strict review the same night: a second dataset with text (Red Hat, sprints from July to October 2026, after the LLMs' training data); a memory probe; three fault types instead of one; and shown AUCs from a time-ordered check, so the board never overstates a model with shuffled cross-validation.

Samples: TAWOS 300 sprints, 26 projects, 51% bad; Red Hat 150 sprints, 14 projects, 34% bad. Model AUC on the samples (start / halfway): good 0.70 / 0.87 (TAWOS) and 0.72 / 0.87 (Red Hat); weak 0.53 and 0.44; faulty 0.50 / 0.70 and 0.62 / 0.72. Halfway resolved counts on the boards match the journal frames on all 450 sprints.

Waiting for Hani: approve `DESIGN.md` and `PREREGISTRATION.md` (tell Dr Salah about the Red Hat set, the three fault types and the memory probe); API keys (step 4); exact model ids in `study/models.json`; optionally run `07_comments.sql`.
