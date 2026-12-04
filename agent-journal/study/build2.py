"""Study 2 (two-step): request files. Same 600 sprints and the same boards as study 1 (study/data/<ds>/boards.jsonl).

Step 1 (id ..._A1_...)  the LLM sees the board alone and answers, exactly as arm L of study 1 (same system prompt).
Step 2                  the same conversation goes on: the LLM's own step-1 answer, then one more message. Five arms,
                        all continuing the SAME step-1 answer:
                          C         no new information: "look once more, keep or change" (how often an LLM changes
                                    its answer just because it is asked again)
                          G_good    the good model's score, call and checked AUC
                          G_mid     the mid model (study/sample2.py)
                          G_weak    the weak model
                          G_faulty  the good model with a third of its calls wrong
Main grid: wording W1, RUNS2 runs, every board: 2,400 step-1 and 12,000 step-2 requests.
Wording check: wordings W2 to W4, the 100 sprints per dataset of study 1's wording check, one run, arms C, G_good and
G_faulty: 1,200 step-1 and 3,600 step-2 requests.
Thinking check: no extra requests. The W1, run 1 requests of the same 100 sprints (arms C, G_good, G_faulty) are sent
again to the same LLM with its other thinking setting (a second entry in models.json, run with --sub).

Step-2 requests cannot be finished here, because they contain each LLM's own step-1 answer. This script writes the
step-1 requests and a template for every step-2 request; study/step2.py fills in the answers per LLM.

    python -m study.build2
Writes study/requests/s2_step1.jsonl.gz, s2_step2_template.jsonl.gz and manifest2.json.
"""
from __future__ import annotations

import gzip
import hashlib
import json

import pandas as pd

from study.build import OUT, REQ, VARIANT_SPRINTS, model_lines, system_prompt

RUNS2 = 2
ARMS2 = ("C", "G_good", "G_mid", "G_weak", "G_faulty")
SUB_ARMS = ("C", "G_good", "G_faulty")
PROMPT_VERSION2 = "s2-v1"

JSON_A = ('{"warn": true or false, "p_bad": <probability from 0 to 1 that the sprint ends badly>,\n'
          ' "reason": "<one or two sentences, at most 40 words>",\n'
          ' "message": "<if warn is true, one or two sentences for the team, at most 40 words; otherwise empty>"')
DOUBT = ',\n "doubt_model": <true if you think the risk model is wrong about this sprint, otherwise false>'

W3 = """Task: sprint risk triage for a Scrum Master. Input: one sprint board, frozen at one moment. Output: whether to warn
the team now. A sprint counts as bad when, at its planned end date, more than two thirds of the issues committed at
the start are still unresolved. Both errors cost something: a needless warning interrupts the team, and a bad sprint
that was not flagged is found too late.

Product names, issue keys, people, versions and dates are masked. Base the answer on the board only.

Return exactly one JSON object, no other text:
{"warn": true or false, "p_bad": <probability from 0 to 1 that the sprint ends badly>,
 "reason": "<one or two sentences, at most 40 words: the board facts behind the decision>",
 "message": "<if warn is true, one or two sentences for the team, at most 40 words; otherwise empty>"}"""

W4 = """A Scrum Master asks for your judgment. You are shown the board of one sprint as it was at a certain moment. If you
believe the sprint is heading for a bad end, say so now, so the team can still react. "Bad" means that when the
planned end date arrives, over two thirds of the issues the team committed to at the start are not resolved. Missing
a bad sprint is expensive; so is alarming a team whose sprint is fine.

Names of products and people, issue keys, versions and dates were removed. Do not use anything beyond the board.

Give your answer as one JSON object and write nothing else:
{"warn": true or false, "p_bad": <probability from 0 to 1 that the sprint ends badly>,
 "reason": "<one or two sentences, at most 40 words, on what in the board decided it>",
 "message": "<if warn is true, your one or two sentences to the team, at most 40 words; otherwise empty>"}"""

# wording: (step-1 system prompt, step-2 text with the model, step-2 text of the control arm)
WORDINGS = {
    "W1": (system_prompt("L"),
           "One more piece of information about the same sprint. A risk model trained on earlier sprints of these teams "
           "has scored it:\n{model}\nUse it as you see fit: you may keep your answer or change it. Answer again with one "
           "JSON object and nothing else:\n" + JSON_A + DOUBT + "}",
           "Look at the same board once more. You may keep your answer or change it. Answer again with one JSON object "
           "and nothing else:\n" + JSON_A + "}"),
    "W2": (system_prompt("L", variant=True),
           "A prediction model built from these teams' past sprints has also scored this sprint:\n{model}\nYou decide how "
           "much weight to give it. Your earlier answer can stand or be changed. Reply again with a single JSON object "
           "and no other text:\n" + JSON_A + DOUBT + "}",
           "Please go over the same board a second time. Your earlier answer can stand or be changed. Reply again with a "
           "single JSON object and no other text:\n" + JSON_A + "}"),
    "W3": (W3,
           "Additional input for the same sprint, from a risk model fitted on these teams' earlier sprints:\n{model}\n"
           "Weigh it as you judge right. Keep or revise the decision. Return exactly one JSON object, no other text:\n"
           + JSON_A + DOUBT + "}",
           "Re-check the same board. Keep or revise the decision. Return exactly one JSON object, no other text:\n"
           + JSON_A + "}"),
    "W4": (W4,
           "The Scrum Master adds: our risk model, which learned from these teams' earlier sprints, gave this for the "
           "sprint:\n{model}\nIt is up to you whether to go with it. Stay with your answer or change it. Give your answer "
           "as one JSON object and write nothing else:\n" + JSON_A + DOUBT + "}",
           "The Scrum Master asks you to take a second look at the same board. Stay with your answer or change it. Give "
           "your answer as one JSON object and write nothing else:\n" + JSON_A + "}"),
}


def sub_sprints(ds, pts):
    """The same 100 sprints per dataset as study 1's wording check."""
    return set(pd.Series(sorted(pts.sprint_id.unique())).sample(VARIANT_SPRINTS, random_state=2027))


def main():
    REQ.mkdir(parents=True, exist_ok=True)
    n1 = n2 = 0
    counts = {}
    with gzip.open(REQ / "s2_step1.jsonl.gz", "wt", encoding="utf-8") as f1, \
            gzip.open(REQ / "s2_step2_template.jsonl.gz", "wt", encoding="utf-8") as f2:
        for ds in ("tawos", "redhat"):
            boards = [json.loads(l) for l in open(OUT / ds / "boards.jsonl")]
            pts = pd.read_csv(OUT / ds / "points2.csv"); pts.index = [f"{ds}:{i}" for i in pts.index]
            sub = sub_sprints(ds, pts)
            plan = [("W1", run, ARMS2, None) for run in range(1, RUNS2 + 1)] + [(w, 1, SUB_ARMS, sub) for w in ("W2", "W3", "W4")]
            for w, run, arms, only in plan:
                system, guided, control = WORDINGS[w]
                for b in boards:
                    if only is not None and b["sprint_id"] not in only:
                        continue
                    pt = pts.loc[b["point"]]
                    base = {"dataset": ds, "run": run, "wording": w, "point": b["point"], "board_id": b["board_id"],
                            "sub": b["sprint_id"] in sub}
                    a1 = f"s2_{w}_{ds}_r{run}_A1_{b['board_id']}"
                    f1.write(json.dumps({"request_id": a1, **base, "arm": "A1", "system": system, "user": b["text"]}) + "\n")
                    n1 += 1
                    for arm in arms:
                        follow = control if arm == "C" else guided.replace("{model}", model_lines(pt, arm.split("_")[1]))
                        f2.write(json.dumps({"request_id": f"s2_{w}_{ds}_r{run}_{arm}_{b['board_id']}", **base, "arm": arm,
                                             "step1": a1, "system": system, "user": b["text"], "followup": follow}) + "\n")
                        n2 += 1
                    counts[w] = counts.get(w, 0) + 1 + len(arms)
    man = {"prompt_version": PROMPT_VERSION2, "runs": RUNS2, "arms": ARMS2, "sub_arms": SUB_ARMS, "step1_requests": n1,
           "step2_requests": n2, "requests_by_wording": counts,
           "sha256_step1": hashlib.sha256(gzip.open(REQ / "s2_step1.jsonl.gz").read()).hexdigest(),
           "sha256_step2_template": hashlib.sha256(gzip.open(REQ / "s2_step2_template.jsonl.gz").read()).hexdigest()}
    (REQ / "manifest2.json").write_text(json.dumps(man, indent=2))
    print(json.dumps(man, indent=2))


if __name__ == "__main__":
    main()
