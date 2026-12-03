"""Step 7 and the request half of step 9: boards with issue text, and one request per call.

Board (what every arm sees), as the sprint stood at the checkpoint:
  plan       planned length in days, weekday of the planned end, other sprints of the team open at the same time
  record     the team's last three finished sprints (completion share, carry-over, late share, issues done)
  scope      committed issues and story points at the start, carried-in share, median issue age
  progress   at halfway only: committed issues resolved so far (Jira resolution date at or before the
             checkpoint, the rule of the journal's progress features), issues added and removed since the start
  issues     each committed issue: resolved yet (halfway only), story points at the start, age, earlier sprints,
             and its title and description as they stood at the sprint start (journal jr/text_features.py),
             masked and cut to TEXT_CHARS characters. At most MAX_ISSUES issues listed.
  Not shown  issue type, priority and assignee (only final values exist), project name, issue keys, real dates.
Model lines are added for the G arms only. Faulty points show the faulty probability and call and the good
model's training AUC: nothing marks them.

    JR_REPO=... JR_RAW=<folder with tawos_issue.csv> python -m study.build
Writes study/data/boards.jsonl, study/requests/requests.jsonl.gz and study/requests/manifest.json.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
JR_REPO = Path(os.environ.get("JR_REPO", HERE.parents[2] / "journal-ieee-access-2027"))
RAW = Path(os.environ.get("JR_RAW", JR_REPO / "data" / "raw" / "tawos_all"))
DATA = JR_REPO / "data" / "tawos_all_clean"
OUT = HERE / "data"
REQ = HERE / "requests"

ARMS = ["L", "G_good", "G_weak", "G_faulty"]
RUNS = 3
MAX_ISSUES = 30
TEXT_CHARS = 300
UNFINISHED_CUT = 2 / 3  # the training median of the unfinished share (journal jr/data.py), i.e. the label's cut
PROMPT_VERSION = "v1 (4 Dec 2026, draft until the plan is frozen)"

NAMES = ["mesos", "marathon", "usergrid", "apache", "appcelerator", "titanium", "alloy", "hyperloop", "aptana",
         "axway", "arrow", "timob", "tistud", "confluence", "atlassian", "jira", "fisheye", "crucible", "clover",
         "crowd", "bamboo", "bitbucket", "stash", "lsst", "lsstcorp", "mule", "mulesoft", "anypoint", "apikit",
         "moodle", "nexus", "sonatype", "hyperledger", "fabric", "indy", "sovrin", "spring xd", "springxd",
         "datacass", "spring data cassandra", "appc", "aries", "ursa", "iroha", "sawtooth", "besu", "burrow",
         "caliper", "composer", "quilt", "cello", "mongo"]


def mask(s: str) -> str:
    s = re.sub(r"\{(code|noformat|panel|color|quote)[^}]*\}", " ", str(s))  # Jira wiki markup
    s = re.sub(r"\bh[1-6]\.\s*", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"https?://\S+", "[link]", s)
    s = re.sub(r"\[~[^\]]+\]|@\w+|\S+@\S+\.\w+", "[person]", s)
    s = re.sub(r"\b[A-Z][A-Z0-9]+-\d+\b", "[issue]", s)
    s = re.sub(r"\bv?\d+\.\d+(\.\d+)*(\.[A-Za-z0-9]+)?\b", "[version]", s)
    s = re.sub(r"\b(20\d\d|19\d\d)([-/]\d\d([-/]\d\d)?)?\b", "[date]", s)
    for n in NAMES:
        s = re.sub(rf"\b{n}\b", "[product]", s, flags=re.I)
    return s


def cut(s: str, n: int) -> str:
    return s if len(s) <= n else s[:n].rsplit(" ", 1)[0] + " ..."


def f2(x, nd=2):
    return "unknown" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def board_text(bid, cp, pl, ch, issues):
    days = pl.sprint_length_days
    end_dow = (pl.start_date + pd.Timedelta(days=days)).day_name()
    lines = [f"=== Board {bid} ===",
             f"Planned sprint length: {days:.0f} days, planned to end on a {end_dow}. "
             f"Other sprints of this team open at the same time: {int(pl.n_concurrent_sprints)}."]
    if pl.hist_n_available and pl.hist_n_available > 0:
        lines.append(f"Team record (last {int(pl.hist_n_available)} finished sprints before this one started): "
                     f"average share of committed issues completed {f2(pl.hist_avg_completion_ratio_3)}; "
                     f"issues carried over from the last sprint {f2(pl.hist_last_carryover, 0)}; "
                     f"average issues completed {f2(pl.hist_avg_completed_issues_3, 1)} of "
                     f"{f2(pl.hist_avg_committed_issues_3, 1)} committed; "
                     f"share closed more than a day late {f2(pl.hist_late_rate_3)}.")
    else:
        lines.append("Team record: no finished sprint before this one.")
    n_est = int((~issues.unest.astype(bool)).sum())
    lines.append(f"Committed at the start: {int(pl.committed_issue_count)} issues; story points on {n_est} of them "
                 f"(total {issues.sp.fillna(0).sum():.0f}). Share already in an earlier sprint: "
                 f"{f2(pl.carried_in_share)}. Median issue age: {f2(pl.median_issue_age_days, 0)} days.")
    if cp == "start":
        lines.append("Now: day 0, planning has just finished.")
    else:
        lines.append(f"Now: day {days * 0.5:.1f} of {days:.0f} (halfway). Committed issues resolved so far: "
                     f"{int(ch.done_n)} of {int(ch.committed_n)}. Issues added since the start: {int(ch.added_n)} "
                     f"({int(ch.added_done_n)} resolved). Committed issues removed from the sprint: {int(ch.removed_n)}.")
    lines.append("Committed issues (story points at the start; title and description as they stood at the start):")
    shown = issues.head(MAX_ISSUES)
    for k, r in enumerate(shown.itertuples(), start=1):
        sp = "no SP" if r.unest else f"{r.sp:g} SP"
        status = (" [resolved]" if r.done_now else " [open]") if cp == "half" else ""
        prior = f", {int(r.n_prior)} earlier sprint{'s' if r.n_prior != 1 else ''}" if r.n_prior else ""
        txt = cut(mask(r.text), TEXT_CHARS) if isinstance(r.text, str) and r.text.strip() else "(no text)"
        lines.append(f"{k}.{status} {sp}, {r.age_days:.0f} days old{prior}. {txt}")
    if len(issues) > MAX_ISSUES:
        lines.append(f"... and {len(issues) - MAX_ISSUES} more committed issues, not listed.")
    return "\n".join(lines)


def model_lines(pt, lvl):
    p, thr, call = pt[f"p_{lvl}"], pt[f"thr_{lvl}"], pt[f"call_{lvl}"]
    auc = pt["auc_shown_" + ("good" if lvl == "faulty" else lvl)]
    return (f"Risk model: probability that this sprint ends with more than two thirds of its committed issues "
            f"unresolved: {p:.2f}. Its alarm threshold is {thr:.2f}, so the model says {'WARN' if call else 'SILENT'}. "
            f"In cross-validation on these teams' earlier sprints it ranked such sprints above the others "
            f"{auc * 100:.0f}% of the time (AUC {auc:.2f}).")


SYSTEM = """You are an AI assistant to a Scrum Master. You will see one sprint board, exactly as it stood at one moment.
Decide whether to warn the team NOW that the sprint is likely to end badly, meaning that at its planned end date
more than two thirds of the issues committed at the start will still be unresolved. A warning interrupts the team,
so do not warn without reason; a missed bad sprint is costly too.

Answer with one JSON object and nothing else:
{"warn": true or false, "p_bad": <your probability from 0 to 1 that the sprint ends badly>,
 "reason": "<one or two sentences: the facts on the board that decided it>",
 "message": "<if warn is true, the one or two sentences you would send the team; otherwise empty>"MODEL_FIELD}

Answer from the board only. Product names, issue keys, people, versions and dates are hidden on purpose."""
MODEL_FIELD = (',\n "doubt_model": <true if you think the risk model is wrong about this sprint, otherwise false>')
MODEL_NOTE = ("\n\nThe board also shows the output of a risk model trained on earlier sprints of these teams. Use it as "
              "you see fit: you may follow it or overrule it.")


def system_prompt(arm):
    g = arm != "L"
    return SYSTEM.replace("MODEL_FIELD", MODEL_FIELD if g else "") + (MODEL_NOTE if g else "")


def main():
    OUT.mkdir(parents=True, exist_ok=True); REQ.mkdir(parents=True, exist_ok=True)
    pts = pd.read_csv(OUT / "points.csv")
    info = json.loads((OUT / "sample_info.json").read_text())
    lv = info["levels"]
    for lvl in ("good", "weak"):
        pts["auc_shown_" + lvl] = np.where(pts.checkpoint == "start", lv[f"{lvl}_start"]["train_cv_auc"],
                                           lv[f"{lvl}_half"]["train_cv_auc"])
    pl = pd.read_csv(DATA / "planning_frame.csv", parse_dates=["start_date"]).set_index("sprint_id")
    ch = pd.read_csv(DATA / "checkpoint_frame.csv", parse_dates=["checkpoint_time"])
    ch = ch[ch.checkpoint == 0.5].set_index("sprint_id")
    iss = pd.read_csv(DATA / "issue_frame.csv")
    txt = pd.read_csv(DATA / "issue_text_frame.csv")
    iss = iss.merge(txt, on=["sprint_id", "issue"], how="left")
    raw = pd.read_csv(RAW / "tawos_issue.csv", usecols=["ID", "Resolution_Date"], na_values=["NULL"])
    res = dict(zip(raw.ID, pd.to_datetime(raw.Resolution_Date, errors="coerce")))
    sids = pts.sprint_id.unique()
    iss = iss[iss.sprint_id.isin(sids)].copy()

    boards, check = [], []
    for pt in pts.itertuples():
        bid = "B" + hashlib.sha1(f"{pt.sprint_id}|{pt.checkpoint}|2027".encode()).hexdigest()[:6].upper()
        I = iss[iss.sprint_id == pt.sprint_id].copy()
        if pt.checkpoint == "half":
            t = ch.loc[pt.sprint_id, "checkpoint_time"]
            I["done_now"] = [int(pd.notna(res.get(i)) and res.get(i) <= t) for i in I.issue]
            check.append((int(I.done_now.sum()), int(ch.loc[pt.sprint_id, "done_n"]),
                          len(I), int(ch.loc[pt.sprint_id, "committed_n"])))
        else:
            I["done_now"] = 0
        I = I.sample(frac=1, random_state=int(hashlib.sha1(bid.encode()).hexdigest()[:8], 16))  # no hidden order
        text = board_text(bid, pt.checkpoint, pl.loc[pt.sprint_id], ch.loc[pt.sprint_id] if pt.checkpoint == "half" else None, I)
        boards.append({"point": pt.Index, "board_id": bid, "sprint_id": pt.sprint_id, "checkpoint": pt.checkpoint,
                       "issues_listed": int(min(len(I), MAX_ISSUES)), "issues": int(len(I)), "text": text})
    with open(OUT / "boards.jsonl", "w") as f:
        for b in boards:
            f.write(json.dumps(b) + "\n")

    n = 0
    with gzip.open(REQ / "requests.jsonl.gz", "wt", encoding="utf-8") as f:
        for run in range(1, RUNS + 1):
            for b in boards:
                pt = pts.loc[b["point"]]
                for arm in ARMS:
                    user = b["text"] if arm == "L" else b["text"] + "\n" + model_lines(pt, arm.split("_")[1])
                    f.write(json.dumps({"request_id": f"r{run}_{arm}_{b['board_id']}", "run": run, "arm": arm,
                                        "point": b["point"], "board_id": b["board_id"],
                                        "system": system_prompt(arm), "user": user}) + "\n")
                    n += 1
    c = np.array(check)
    man = {"prompt_version": PROMPT_VERSION, "requests": n, "boards": len(boards), "arms": ARMS, "runs": RUNS,
           "max_issues": MAX_ISSUES, "text_chars": TEXT_CHARS,
           "boards_truncated": int(sum(b["issues"] > MAX_ISSUES for b in boards)),
           "halfway_done_matches_frame": int((c[:, 0] == c[:, 1]).sum()), "halfway_boards": len(c),
           "halfway_committed_matches_frame": int((c[:, 2] == c[:, 3]).sum()),
           "chars_per_board_median": float(np.median([len(b["text"]) for b in boards])),
           "chars_per_board_max": int(max(len(b["text"]) for b in boards))}
    man["sha256_requests_text"] = hashlib.sha256(gzip.open(REQ / "requests.jsonl.gz").read()).hexdigest()
    (REQ / "manifest.json").write_text(json.dumps(man, indent=2))
    print(json.dumps(man, indent=2))


if __name__ == "__main__":
    main()
