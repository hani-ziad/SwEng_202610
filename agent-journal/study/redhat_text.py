"""Red Hat issue text as it stood at each sampled sprint's start (step 7, Red Hat).

Input: study/data/redhat/redhat_text_pull.json.gz, pulled on 4 Dec 2026 in two parts (00:38 and 00:55 Dubai) from Red Hat's public Jira
(redhat.atlassian.net, no login) for the committed issues of the 300 sampled sprints (3 no longer visible):
summary, description, created and resolution dates, and every summary and description change, each text cut to
800 characters (study/redhat_pull.js, run in the browser on redhat.atlassian.net).
Rule, the same as the journal's TAWOS rule (jr/text_features.py): text at t0 is the To value of the last change
at or before t0; else the From value of the first later change; else the current value.

    python -m study.redhat_text
Writes study/data/redhat/issue_text_frame.csv (sprint_id, issue, text) and text_coverage.json.
"""
from __future__ import annotations

import gzip
import json
import os
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
JR_REPO = Path(os.environ.get("JR_REPO", HERE.parents[2] / "journal-ieee-access-2027"))
D = HERE / "data" / "redhat"


def at(changes, field, t0, current):
    ev = sorted((c for c in changes if c["f"] == field), key=lambda c: c["t"])
    if not ev:
        return current, 0
    before = [c for c in ev if pd.Timestamp(c["t"]) <= t0]
    return (before[-1]["to"] if before else ev[0]["from"]), 1


def main():
    pull = json.load(gzip.open(D / "redhat_text_pull.json.gz", "rt", encoding="utf-8"))
    issues = pull["issues"]
    pts = pd.read_csv(D / "points.csv", parse_dates=["start_date"])
    starts = pts.drop_duplicates("sprint_id").set_index("sprint_id").start_date
    iss = pd.read_csv(JR_REPO / "data" / "redhat_clean" / "issue_frame.csv")
    iss = iss[iss.sprint_id.isin(starts.index)][["sprint_id", "issue"]]
    rows, rep, missing = [], 0, 0
    for r in iss.itertuples():
        x = issues.get(str(r.issue))
        if x is None:
            missing += 1
            rows.append((r.sprint_id, r.issue, ""))
            continue
        t0 = starts[r.sprint_id].tz_localize("UTC") if starts[r.sprint_id].tzinfo is None else starts[r.sprint_id]
        s, a = at(x["ch"], "summary", t0, x["s"])
        d, b = at(x["ch"], "description", t0, x["d"])
        rep += int(a or b)
        rows.append((r.sprint_id, r.issue, (s + " " + d[:2000]).strip()))
    f = pd.DataFrame(rows, columns=["sprint_id", "issue", "text"])
    f.to_csv(D / "issue_text_frame.csv", index=False)
    cov = {"pairs": len(f), "pairs_with_text": int((f.text.str.len() > 0).sum()), "pairs_text_replayed": rep,
           "issues_missing_from_pull": missing, "pulled": pull.get("pulled"), "median_characters": float(f.text.str.len().median())}
    (D / "text_coverage.json").write_text(json.dumps(cov, indent=2))
    print(cov)


if __name__ == "__main__":
    sys.exit(main())
