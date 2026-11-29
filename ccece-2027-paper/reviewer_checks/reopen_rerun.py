"""Rerun the CCECE count-versus-model comparisons with issue completion read from the replayed
resolution history instead of the final resolution date (added 29 Nov 2026, after an outside review).

The TAWOS resolution events (exported with the journal repository's data_export/03_resolution_log.sql,
310,122 rows, no header: Issue_ID, Field, From_String, To_String, Creation_Date) are replayed for every
issue. Each issue's resolution_date is replaced by an object that answers "was the issue resolved at time t?"
from that history, so the unchanged Phase 1-3 code rebuilds commitments (resolved-before-start exclusion),
labels, history features and checkpoint progress counts from the state at each moment. Issues with no
resolution event keep their exported date. Both runs (exported and replayed) go through the same code.

Usage (from the SwEng_202610 folder):
  python ccece-2027-paper/reviewer_checks/reopen_rerun.py <tawos_resolution_log.csv> ccece-2027-paper/reviewer_checks/reopen_rerun.csv
"""
import sys
from bisect import bisect_left, bisect_right
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score as auc
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "phase-3-in-sprint-early-warning"))
import phase3  # noqa: E402  (makes phase2 and the Phase 1 ``src`` importable)
import phase2.data as p2d  # noqa: E402
import phase3.data as p3d  # noqa: E402
import src.data.load_tawos as lt  # noqa: E402

STRICT = ["committed_issue_count", "committed_story_points", "sprint_length_days", "n_concurrent_sprints",
          "hist_avg_completion_ratio_3", "hist_last_carryover", "hist_avg_delivered_sp_3", "hist_n_available",
          "hist_avg_completed_issues_3", "hist_avg_committed_issues_3", "scope_to_capacity",
          "hist_avg_late_days_3", "hist_late_rate_3"]
PROGRESS = ["elapsed_frac", "remaining_days", "done_share", "done_n", "remaining_n", "remaining_sp", "burn_gap",
            "required_rate", "observed_rate", "added_ratio", "added_done_n", "removed_ratio", "sp_change_ratio"]
SC = ["committed_issue_count", "committed_story_points", "sprint_length_days"]


def _ns(t):
    return int(t) if isinstance(t, (int, np.integer)) else pd.Timestamp(t).as_unit("ns").value


class Replayed:
    """Stands in for an issue's resolution_date: comparisons ask for the replayed state."""
    def __init__(self, ts, st):
        self.ts, self.st = ts, st

    def _at(self, t, strict):
        k = (bisect_left if strict else bisect_right)(self.ts, _ns(t))
        return k > 0 and self.st[k - 1]

    def __lt__(self, t): return self._at(t, True)      # resolved strictly before t
    def __le__(self, t): return self._at(t, False)     # resolved at or before t
    def __gt__(self, t): return not self._at(t, False)
    def __ge__(self, t): return not self._at(t, True)

    @property
    def value(self):
        return self


def replay_loader(log_path):
    log = pd.read_csv(log_path, header=None, names=["issue", "field", "frm", "to", "t"],
                      dtype={"frm": str, "to": str}, keep_default_na=False)
    log = log[pd.to_numeric(log["issue"], errors="coerce").notna()].copy()
    log["issue"] = log["issue"].astype(int)
    log["t"] = pd.to_datetime(log["t"], errors="coerce")
    log = log.dropna(subset=["t"]).sort_values(["issue", "t"])
    log["state"] = (log["to"].str.strip() != "") & (log["to"].str.upper() != "NULL")
    log["t"] = log["t"].dt.as_unit("ns")  # pandas 3 may parse to microseconds; Timestamp.value is nanoseconds
    ev = {k: Replayed([int(x) for x in g["t"].astype("int64")], list(g["state"])) for k, g in log.groupby("issue")}
    original = lt.load_issues

    def load_issues(raw_dir):
        df = original(raw_dir)
        ids = pd.to_numeric(df["raw_issue_id"], errors="coerce")
        rd = df["resolution_date"].astype(object)
        hit = ids.isin(ev.keys())
        rd[hit] = [ev[int(i)] for i in ids[hit]]
        df["resolution_date"] = rd
        return df
    return load_issues


def frames():
    base = p2d.load_phase2_frame()
    cp = p3d.load_checkpoint_frame()
    return base, cp


def tsplit(df):
    df = df.sort_values(["project", "start_date"]).copy()
    df["rk"] = df.groupby("project").cumcount(); df["np_"] = df.groupby("project").project.transform("size")
    return df[df.rk < np.floor(df.np_ * .7)], df[df.rk >= np.floor(df.np_ * .7)]


def gb(num):
    pre = ColumnTransformer([("num", Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler())]), num),
                             ("cat", OneHotEncoder(handle_unknown="ignore"), ["project"])])
    return Pipeline([("p", pre), ("m", HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200,
                                                                       random_state=42))])


def lr():
    return Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler()),
                     ("m", LogisticRegression(max_iter=1000, class_weight="balanced"))])


def boot(te, a, b, y, n=2000, seed=42):
    rng = np.random.default_rng(seed)
    te = te.reset_index(drop=True)
    ps = te.project.unique(); g = {p: te.index[te.project == p].to_numpy() for p in ps}
    d = []
    for _ in range(n):
        idx = np.concatenate([g[p] for p in rng.choice(ps, len(ps), replace=True)])
        yy = te.loc[idx, y]
        if yy.nunique() < 2:
            continue
        d.append(auc(yy, te.loc[idx, a]) - auc(yy, te.loc[idx, b]))
    return np.percentile(d, [2.5, 97.5])


def evaluate(tag, base, cp):
    rows = []
    def add(k, v): rows.append({"labels": tag, "check": k, "value": v}); print(tag, k, v, flush=True)
    ne = base[base.nonempty]
    add("nonempty_sprints", len(ne)); add("spillover_rate", round(ne.label_spillover.mean(), 4))
    tr, te = tsplit(ne); te = te.copy()
    add("spill_test_n", len(te)); add("spill_test_neg", int((te.label_spillover == 0).sum()))
    te["count"] = te.committed_issue_count
    te["scope_lr"] = lr().fit(tr[SC], tr.label_spillover).predict_proba(te[SC])[:, 1]
    te["gb"] = gb(STRICT).fit(tr[STRICT + ["project"]], tr.label_spillover).predict_proba(te[STRICT + ["project"]])[:, 1]
    for k in ("count", "scope_lr", "gb"):
        add(f"spill_plan_auc_{k}", round(auc(te.label_spillover, te[k]), 3))
    lo, hi = boot(te, "gb", "count", "label_spillover")
    add("spill_plan_gb_minus_count", round(auc(te.label_spillover, te.gb) - auc(te.label_spillover, te["count"]), 3))
    add("spill_plan_gb_minus_count_lo", round(lo, 3)); add("spill_plan_gb_minus_count_hi", round(hi, 3))
    # late closure: label unchanged, issue-derived inputs replayed
    tr, te = tsplit(base); te = te.copy()
    te["gb"] = gb(STRICT).fit(tr[STRICT + ["project"]], tr.label_delay).predict_proba(te[STRICT + ["project"]])[:, 1]
    add("late_plan_auc_gb", round(auc(te.label_delay, te.gb), 3))
    # mid-sprint: GB with progress against the open-issue count
    x = cp[(cp.checkpoint == 0.5) & cp.nonempty & cp.open_at_checkpoint]
    tr, te = x[x.split_nonempty == "train"], x[x.split_nonempty == "test"].copy()
    num = STRICT + PROGRESS
    te["gb"] = gb(num).fit(tr[num + ["project"]], tr.label_spillover).predict_proba(te[num + ["project"]])[:, 1]
    te["open"] = te.remaining_n
    add("spill_mid_n", len(te)); add("spill_mid_auc_gb", round(auc(te.label_spillover, te.gb), 3))
    add("spill_mid_auc_open_count", round(auc(te.label_spillover, te.open), 3))
    lo, hi = boot(te, "gb", "open", "label_spillover")
    add("spill_mid_gb_minus_open", round(auc(te.label_spillover, te.gb) - auc(te.label_spillover, te.open), 3))
    add("spill_mid_gb_minus_open_lo", round(lo, 3)); add("spill_mid_gb_minus_open_hi", round(hi, 3))
    return rows, base[["sprint_id", "project", "nonempty", "label_spillover", "committed_issue_count", "completed_issue_count"]]


def main():
    log_path, out = sys.argv[1], sys.argv[2]
    rows, b0 = evaluate("exported", *frames())
    patched = replay_loader(log_path)
    for mod in (lt, p2d, p3d):
        if hasattr(mod, "load_issues"):
            mod.load_issues = patched
    import src.data.planning_snapshot as ps
    if hasattr(ps, "load_issues"):
        ps.load_issues = patched
    r1, b1 = evaluate("replayed", *frames())
    rows += r1
    m = b0.merge(b1, on="sprint_id", suffixes=("", "_h"))
    ne = m[m.nonempty & m.nonempty_h]
    extra = {"sprints_spillover_label_changed": int((ne.label_spillover != ne.label_spillover_h).sum()),
             "sprints_nonempty_both": len(ne),
             "commitments_exported": int(m.committed_issue_count.sum()), "commitments_replayed": int(m.committed_issue_count_h.sum()),
             "completed_exported": int(m.completed_issue_count.sum()), "completed_replayed": int(m.completed_issue_count_h.sum())}
    bp = m.groupby("project").agg(commitments=("committed_issue_count", "sum"), commitments_h=("committed_issue_count_h", "sum"),
                                  completed=("completed_issue_count", "sum"), completed_h=("completed_issue_count_h", "sum"))
    bp["added_completions_pct"] = (100 * (bp.completed_h - bp.completed) / bp.commitments).round(1)
    bp.to_csv(Path(out).with_name("reopen_rerun_by_project.csv"))
    print(bp)
    for k, v in extra.items():
        rows.append({"labels": "both", "check": k, "value": v}); print(k, v)
    pd.DataFrame(rows).to_csv(out, index=False)


if __name__ == "__main__":
    main()
