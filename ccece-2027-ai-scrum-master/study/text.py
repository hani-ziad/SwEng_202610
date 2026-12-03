"""Issue-title replay (added 3 Dec 2026, after the strict review).

The main study's boards carry no issue text, so the agent saw nothing the tabular model lacked. Here the
same 120 boards are shown again with each issue's title as it stood at the replay point, and the agent
is run with (GT) and without (LT) the model lines, three runs each, exactly as L and G were.

  Titles    TAWOS issue titles (journal export data_export/06_issue_text.sql). The title at the replay
            point is the To value of the last title change at or before it; else the From value of the
            first later change; else the exported title.
  Masking   issue keys, version numbers and the product and organisation names of the eight projects
            are replaced by placeholders, so the board still hides which project it is.
  Length    titles are cut at 120 characters.

Usage (from the ccece-2027-ai-scrum-master folder):
  python -m study.text build <folder with tawos_issue_text.csv and tawos_text_log.csv>
  python -m study.text collect <folder with the sub-agent transcripts>
  python -m study.text score
Writes study/text/{prompts,outputs,titles.csv,manifest.json,audit.json,points.csv} and results/text_summary.json.
"""
from __future__ import annotations

import json
import re
import sys
from bisect import bisect_right
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import study
from pilot import build as pb
from study.build import BATCH, CHECKPOINTS, GROUNDED_NOTE, INSTRUCTIONS

HERE = study.HERE
TD = HERE / "text"
SEED = 2027 + 300
RUNS = (1, 2, 3)
BOX = Path("/home/claude/agentbox_text")
TITLE_NOTE = """Each issue line ends with the issue's title as it stood at the replay point. Product names, issue
keys and version numbers in titles are replaced by placeholders."""
NAMES = ["mesos", "apache", "appcelerator", "titanium", "alloy", "studio", "confluence", "atlassian", "jira",
         "lsst", "mule", "mulesoft", "anypoint", "axway", "arrow", "timob", "tistud", "dm", "aptana"]


def mask(s: str) -> str:
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"\b[A-Z][A-Z0-9]+-\d+\b", "[issue]", s)
    s = re.sub(r"\bv?\d+\.\d+(\.\d+)*(\.[A-Za-z0-9]+)?\b", "[version]", s)
    s = re.sub(r"\b(20\d\d|19\d\d)([-/]\d\d([-/]\d\d)?)?\b", "[date]", s)
    for n in NAMES:
        s = re.sub(rf"\b{n}\b", "[product]", s, flags=re.I)
    return s[:120] + ("..." if len(s) > 120 else "")


def build(raw: str):
    raw = Path(raw)
    rp = pd.read_csv(HERE / "results" / "replay_points.csv")
    old = {(b["board_id"], b["checkpoint"]): b for b in map(json.loads, open(HERE / "results" / "boards.jsonl"))}
    base, te0, ck, m = pb.model_arm()
    mid = ck[ck.checkpoint == 0.5].set_index("sprint_id")
    s0 = rp[rp.checkpoint == 0.0]
    sample = base.set_index("sprint_id").loc[list(s0.sprint_id)].reset_index()
    sample["board_id"] = list(s0.board_id)
    letters = {p: chr(65 + i) for i, p in enumerate(sorted(base.project.unique()))}
    start = {r.sprint_id: mid.loc[r.sprint_id, "start_date"].value for r in sample.itertuples()}
    end = {r.sprint_id: mid.loc[r.sprint_id, "end_date"].value for r in sample.itertuples()}
    boards = pb.issue_boards(sample["sprint_id"], start, end)

    final = pd.read_csv(raw / "tawos_issue_text.csv", header=None, names=["issue", "title", "desc"], dtype=str,
                        keep_default_na=False, usecols=[0, 1])
    final["issue"] = final.issue.astype(int)
    final = final.set_index("issue").title
    log = pd.read_csv(raw / "tawos_text_log.csv", header=None, names=["issue", "field", "frm", "to", "t"], dtype=str,
                      keep_default_na=False)
    log = log[log.field == "summary"].copy()
    log["issue"] = log.issue.astype(int)
    log["t"] = pd.to_datetime(log.t, errors="coerce").dt.as_unit("ns")
    log = log.dropna(subset=["t"]).sort_values(["issue", "t"])
    ev = {k: (list(g.t.astype("int64")), list(g.frm), list(g.to)) for k, g in log.groupby("issue")}

    def title_at(issue, t):
        if issue in ev:
            ts, fr, to = ev[issue]
            k = bisect_right(ts, t)
            return (to[k - 1] if k else fr[0]), 1
        return (final.get(issue, ""), 0)

    texts, rows_out, n_rows, n_title, n_replayed = {}, [], 0, 0, 0
    for r in sample.to_dict("records"):
        sid, b = r["sprint_id"], boards[r["sprint_id"]]
        for c in CHECKPOINTS:
            t = pb.board_text(r, b, c, letters[r["project"]])
            assert t == old[(r["board_id"], c)]["text"], (r["board_id"], c)   # same boards as the main study
            tq = start[sid] + int(c * (end[sid] - start[sid]))
            issues = b["committed"] + (b["added"] if c == 0.5 else [])
            head, body = t.split("\nIssues:\n")
            lines = body.split("\n")
            for i, x in enumerate(issues[:40]):
                raw_t, rep = title_at(int(x["issue_id"]), tq)
                tt = mask(raw_t)
                n_rows += 1; n_title += bool(tt); n_replayed += rep
                lines[i] = lines[i] + (f' | "{tt}"' if tt else " | (no title recorded)")
                rows_out.append({"board_id": r["board_id"], "checkpoint": c, "row": i, "issue_id": int(x["issue_id"]),
                                 "title_shown": tt, "title_from_change_log": rep})
            texts[(r["board_id"], c)] = head + "\nIssues:\n" + "\n".join(lines)
    TD.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows_out).to_csv(TD / "titles.csv", index=False)

    ids = sorted(s0.board_id)
    man = []
    for run in RUNS:
        rr = np.random.default_rng(SEED + run)
        d = TD / "prompts" / f"run{run}"
        d.mkdir(parents=True, exist_ok=True)
        (BOX / f"run{run}").mkdir(parents=True, exist_ok=True)
        for arm in ("LT", "GT"):
            for c in CHECKPOINTS:
                order = list(rr.permutation(ids))
                for k in range(0, len(order), BATCH):
                    part = order[k:k + BATCH]
                    head = INSTRUCTIONS + "\n" + TITLE_NOTE + "\n" + ("\n" + GROUNDED_NOTE + "\n" if arm == "GT" else "")
                    body = "\n\n".join(
                        f"=== Board {i} ===\n{texts[(i, c)]}" + ("\n" + old[(i, c)]["model_text"] if arm == "GT" else "")
                        for i in part)
                    name = f"{arm}_c{int(c * 100):02d}_b{k // BATCH + 1}"
                    (d / f"{name}.txt").write_text(head + "\n" + body + "\n")
                    (BOX / f"run{run}" / f"{name}.txt").write_text(head + "\n" + body + "\n")
                    man.append({"run": run, "prompt": name, "arm": arm, "checkpoint": c, "boards": part})
    (TD / "manifest.json").write_text(json.dumps(man, indent=1))
    info = {"issue_rows_shown": n_rows, "rows_with_title": n_title, "rows_title_from_change_log": n_replayed,
            "prompts": len(man)}
    (TD / "build_info.json").write_text(json.dumps(info, indent=1))
    print(info)


M2 = HERE / "model2"
M2BOX = Path("/home/claude/agentbox_m2")


def _transcripts(folder):
    out = {}
    for meta in sorted(Path(folder).glob("agent-*.meta.json")):
        desc = json.loads(meta.read_text()).get("description", "")
        tr = meta.with_name(meta.name.replace(".meta.json", ".jsonl"))
        calls, models = [], set()
        for line in tr.read_text().splitlines():
            m = json.loads(line).get("message")
            if not isinstance(m, dict):
                continue
            if m.get("model"):
                models.add(m["model"])
            for c in m.get("content") or []:
                if isinstance(c, dict) and c.get("type") == "tool_use" and c["name"] != "SubagentHandback":
                    calls.append({"tool": c["name"], "path": c["input"].get("file_path")})
        out[desc] = (calls, sorted(models))
    return out


def _collect_one(desc, src_prompt, src_out, boards, tr, dest):
    calls, models = tr.get(desc, ([], []))
    reads = [c for c in calls if c["tool"] == "Read"]
    writes = [c for c in calls if c["tool"] == "Write"]
    clean = (len(reads) >= 1 and len(writes) == 1 and len(reads) + len(writes) == len(calls)
             and all(c["path"] == str(src_prompt) for c in reads) and writes[0]["path"] == str(src_out))
    lines = [l for l in src_out.read_text().splitlines() if l.strip()] if src_out.exists() else []
    try:
        ids = sorted(json.loads(l)["id"] for l in lines)
    except (json.JSONDecodeError, KeyError):
        ids = None
    complete = ids == sorted(boards)
    if clean and complete:
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text("\n".join(lines) + "\n")
    return {"agent": desc, "models": models, "reads_of_own_prompt": len(reads), "tool_calls": calls,
            "only_own_prompt_and_answer": clean, "answers_complete": complete}


def collect(folder):
    """Each agent read its own prompt file and wrote its answer to its own file; nothing else is allowed."""
    tr = _transcripts(folder)
    audit = []
    for m in json.loads((TD / "manifest.json").read_text()):
        audit.append(_collect_one(f"text run{m['run']} {m['prompt']}", BOX / f"run{m['run']}" / f"{m['prompt']}.txt",
                                  BOX / "out" / f"run{m['run']}" / f"{m['prompt']}.jsonl", m["boards"], tr,
                                  TD / "outputs" / f"run{m['run']}" / f"{m['prompt']}.jsonl"))
    (TD / "audit.json").write_text(json.dumps(audit, indent=1))
    audit2 = []
    for m in json.loads((HERE / "prompts" / "manifest.json").read_text()):
        if m["run"] != 1:
            continue
        audit2.append(_collect_one(f"model2 {m['prompt']}", M2BOX / f"{m['prompt']}.txt",
                                   M2BOX / "out" / f"{m['prompt']}.jsonl", m["boards"], tr,
                                   M2 / "outputs" / f"{m['prompt']}.jsonl"))
    M2.mkdir(exist_ok=True)
    (M2 / "audit.json").write_text(json.dumps(audit2, indent=1))
    for name, a in (("text", audit), ("model2", audit2)):
        bad = [x["agent"] for x in a if not (x["only_own_prompt_and_answer"] and x["answers_complete"])]
        print(name, len(a), "agents; problems:", bad, "; models:", sorted({mm for x in a for mm in x["models"]}))


def kappa(a, b):
    a, b = np.asarray(a), np.asarray(b)
    po = (a == b).mean()
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return float((po - pe) / (1 - pe))


def within_auc(g, col):
    v = [roc_auc_score(x.late, x[col]) for _, x in g.groupby("project")
         if x.late.sum() >= 2 and (1 - x.late).sum() >= 2]
    return float(np.mean(v))


def _read(folder, man, prefix):
    rows = []
    for m in man:
        for l in (folder / f"{m['prompt']}.jsonl").read_text().splitlines():
            a = json.loads(l)
            rows.append({"board_id": a["id"], "checkpoint": m["checkpoint"],
                         f"{prefix}_warn": int(bool(a["warn"])), f"{prefix}_p": float(a["p_late"]),
                         f"{prefix}_unf": float(a["unfinished"]), f"{prefix}_msg": a.get("message", "")})
    return pd.DataFrame(rows)


def score(n_boot=2000):
    d = pd.read_csv(HERE / "results" / "replay_all_arms.csv")
    man = json.loads((TD / "manifest.json").read_text())
    for run in RUNS:
        for arm in ("LT", "GT"):
            part = [m for m in man if m["run"] == run and m["arm"] == arm]
            d = d.merge(_read(TD / "outputs" / f"run{run}", part, f"{arm}{run}"), on=["board_id", "checkpoint"])
    man1 = [m for m in json.loads((HERE / "prompts" / "manifest.json").read_text()) if m["run"] == 1]
    for arm in ("L", "G"):
        d = d.merge(_read(M2 / "outputs", [m for m in man1 if m["arm"] == arm], f"{arm}s"), on=["board_id", "checkpoint"])
    assert len(d) == 240
    d.drop(columns=[c for c in d.columns if c.endswith("_msg") and c[0] in "LG" and c[1].isdigit()]).to_csv(
        TD / "points.csv", index=False)

    def arm_stats(g, cols):
        """cols: list of column prefixes (one per run). Means over runs."""
        o = {}
        for c in (0.0, 0.5):
            x = g[g.checkpoint == c]
            sc = x[x.unf_scored == 1]
            o[f"c{int(c * 100)}"] = {
                "warn_rate": float(np.mean([x[f"{p}_warn"].mean() for p in cols])),
                "sensitivity": float(np.mean([x.loc[x.late == 1, f"{p}_warn"].mean() for p in cols])),
                "specificity": float(np.mean([1 - x.loc[x.late == 0, f"{p}_warn"].mean() for p in cols])),
                "auc": float(np.mean([roc_auc_score(x.late, x[f"{p}_p"]) for p in cols])),
                "auc_within_project": float(np.mean([within_auc(x, f"{p}_p") for p in cols])),
                "agree_M": float(np.mean([(x[f"{p}_warn"] == x.m_warn).mean() for p in cols])),
                "kappa_M": float(np.mean([kappa(x[f"{p}_warn"], x.m_warn) for p in cols])),
                "brier": float(np.mean([((x[f"{p}_p"] - x.late) ** 2).mean() for p in cols])),
                "unf_spearman": float(np.mean([sc[f"{p}_unf"].corr(sc.unfinished, method="spearman") for p in cols])),
            }
        o["agree_M_pooled"] = float(np.mean([(g[f"{p}_warn"] == g.m_warn).mean() for p in cols]))
        o["kappa_M_pooled"] = float(np.mean([kappa(g[f"{p}_warn"], g.m_warn) for p in cols]))
        return o

    arms = {"L": [f"L{r}" for r in RUNS], "G": [f"G{r}" for r in RUNS], "LT": [f"LT{r}" for r in RUNS],
            "GT": [f"GT{r}" for r in RUNS], "L_sonnet": ["Ls"], "G_sonnet": ["Gs"]}
    out = {"by_arm": {a: arm_stats(d, c) for a, c in arms.items()}}
    g0 = d[d.checkpoint == 0.0]

    def departures(pref):
        res = []
        for p in pref:
            ex = d[(d[f"{p}_warn"] == 1) & (d.m_warn == 0)]
            si = d[(d[f"{p}_warn"] == 0) & (d.m_warn == 1)]
            res.append({"extra_warnings": int(len(ex)), "extra_on_late_sprints": int(ex.late.sum()),
                        "extra_sprints": int(ex.sprint_id.nunique()), "silences": int(len(si)),
                        "silences_right": int((si.late == 0).sum())})
        return res

    out["departures_from_M"] = {a: departures(arms[a]) for a in ("G", "GT", "G_sonnet")}
    out["rule_agree_planning"] = {a: [int((g0[f"{p}_warn"] == g0.rule_warn).sum()) for p in arms[a]]
                                  for a in ("L", "LT", "L_sonnet")}
    out["same_call_all_runs"] = {a: float((d[[f"{p}_warn" for p in arms[a]]].nunique(axis=1) == 1).mean())
                                 for a in ("LT", "GT")}
    out["title_vs_no_title_same_call"] = {
        "L": float(np.mean([(d[f"LT{r}_warn"] == d[f"L{r}_warn"]).mean() for r in RUNS])),
        "G": float(np.mean([(d[f"GT{r}_warn"] == d[f"G{r}_warn"]).mean() for r in RUNS]))}
    out["sonnet_vs_opus_same_call"] = {
        "L": float(np.mean([(d["Ls_warn"] == d[f"L{r}_warn"]).mean() for r in RUNS])),
        "G": float(np.mean([(d["Gs_warn"] == d[f"G{r}_warn"]).mean() for r in RUNS]))}
    out["n_warnings"] = {a: int(sum(d[f"{p}_warn"].sum() for p in arms[a])) for a in arms}

    def contrasts(x):
        def auc(cols, c):
            y = x[x.checkpoint == c]
            return float(np.mean([roc_auc_score(y.late, y[f"{p}_p"]) for p in cols]))

        def agree(cols):
            return float(np.mean([(x[f"{p}_warn"] == x.m_warn).mean() for p in cols]))
        y0, y5 = x[x.checkpoint == 0.0], x[x.checkpoint == 0.5]
        s5 = y5[y5.unf_scored == 1]

        def rho(cols):
            return float(np.mean([s5[f"{p}_unf"].corr(s5.unfinished, method="spearman") for p in cols]))
        return {
            "LT_minus_L_auc_c0": auc(arms["LT"], 0.0) - auc(arms["L"], 0.0),
            "LT_minus_L_auc_c50": auc(arms["LT"], 0.5) - auc(arms["L"], 0.5),
            "GT_minus_G_auc_c0": auc(arms["GT"], 0.0) - auc(arms["G"], 0.0),
            "GT_minus_G_auc_c50": auc(arms["GT"], 0.5) - auc(arms["G"], 0.5),
            "GT_minus_M_auc_c0": auc(arms["GT"], 0.0) - roc_auc_score(y0.late, y0.m_score),
            "GT_minus_M_auc_c50": auc(arms["GT"], 0.5) - roc_auc_score(y5.late, y5.m_score),
            "LT_minus_M_auc_c0": auc(arms["LT"], 0.0) - roc_auc_score(y0.late, y0.m_score),
            "GT_minus_G_agree_M": agree(arms["GT"]) - agree(arms["G"]),
            "GT_minus_LT_agree_M": agree(arms["GT"]) - agree(arms["LT"]),
            "LT_minus_L_unf_rho_c50": rho(arms["LT"]) - rho(arms["L"]),
            "GT_minus_G_unf_rho_c50": rho(arms["GT"]) - rho(arms["G"]),
            "Gs_minus_G_agree_M": agree(arms["G_sonnet"]) - agree(arms["G"]),
            "Gs_minus_M_auc_c0": auc(arms["G_sonnet"], 0.0) - roc_auc_score(y0.late, y0.m_score),
        }

    point = contrasts(d)
    rng = np.random.default_rng(SEED)
    by_proj = {p: list(g.sprint_id.unique()) for p, g in d.groupby("project")}
    idx = {s: g for s, g in d.groupby("sprint_id")}
    boots = []
    for _ in range(n_boot):
        pick = [s for p, ids in by_proj.items() for s in rng.choice(ids, len(ids), replace=True)]
        x = pd.concat([idx[s] for s in pick], ignore_index=True)
        try:
            boots.append(contrasts(x))
        except ValueError:
            continue
    b = pd.DataFrame(boots)
    out["contrasts"] = {k: {"point": float(v), "lo": float(b[k].quantile(0.025)), "hi": float(b[k].quantile(0.975))}
                        for k, v in point.items()}
    out["n_boot_used"] = len(b)
    out["build"] = json.loads((TD / "build_info.json").read_text())
    (HERE / "results" / "text_summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build(sys.argv[2])
    elif sys.argv[1] == "collect":
        collect(sys.argv[2])
    else:
        score()
