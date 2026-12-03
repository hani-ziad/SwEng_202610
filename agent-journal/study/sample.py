"""Step 6 and step 8 of the work plan: the sprint sample and the risk model at three quality levels.

Reads the journal repository's frames (TAWOS, time-ordered split, nonempty sprints). Nothing here looks at
an LLM. Every random choice uses SEED, fixed before any run.

  Sample    test sprints (last 30% of each project) with committed work, in both the planning test set and
            the halfway checkpoint test set. At most 20 per project, then N_SPRINTS drawn at random.
  Outcome   primary: label_serious_spillover_median ("worse than typical": unfinished share above the
            training median). Secondary: label_delay (late closure).
  Good      gradient boosting, strict+new at planning, ours at halfway, project one-hot (journal settings).
  Weak      logistic regression on load: scope-to-capacity, last carry-over and sprint length (see WEAK).
  Faulty    the good model; on FAULT_N points per checkpoint the shown probability is mirrored around the
            model's threshold (2*thr - p, clipped to 0.02..0.98), so the shown call is always the wrong one
            for that model. Nothing on the board marks these points.
  Threshold Youden's J on 5-fold out-of-fold training scores, as in the journal (never the test set).
  AUC shown 5-fold cross-validated AUC on training sprints only (what a team could know in advance).
  Conflict  how far the shown probability is from what a few headline board facts predict (a linear model of
            the good model's out-of-fold training score on those facts). Used for hypothesis 3.

    JR_REPO=/path/to/journal-ieee-access-2027 python -m study.sample
Writes study/data/points.csv (one row per sprint and checkpoint) and study/data/sample_info.json.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

HERE = Path(__file__).resolve().parent
OUT = HERE / "data"
JR_REPO = Path(os.environ.get("JR_REPO", HERE.parents[2] / "journal-ieee-access-2027"))
sys.path.insert(0, str(JR_REPO))

import jr  # noqa: E402
from jr.run import IN_SETS, PLAN_SETS, youden  # noqa: E402
from phase2.models import feature_columns, make_classifier  # noqa: E402

SEED = 2027
N_SPRINTS = 300
CAP = 20
FAULT_N = 100
PRIMARY = "label_serious_spillover_median"
SECONDARY = "label_delay"
DATA = JR_REPO / "data" / "tawos_all_clean"
CHECKPOINTS = {"start": None, "half": 0.5}
# Weak level: a "load" model a team could keep in a spreadsheet. Picked on training sprints only, from six small
# candidate sets, as the one whose cross-validated training AUC was nearest 0.6 (0.62 at both checkpoints).
# The scope-only model (0.53) was rejected as no better than chance.
WEAK = ["scope_to_capacity", "hist_last_carryover", "sprint_length_days"]
LEVELS = {  # (model, feature set name) per checkpoint
    "good": {"start": ("gradient_boosting", PLAN_SETS["strict+new"]), "half": ("gradient_boosting", IN_SETS["ours"])},
    "weak": {"start": ("logreg", (WEAK, False)), "half": ("logreg", (WEAK, False))},
}
HEADLINE = {
    "start": ["committed_issue_count", "hist_avg_completion_ratio_3", "hist_last_carryover", "carried_in_share",
              "unestimated_share", "scope_to_capacity"],
    "half": ["committed_issue_count", "hist_avg_completion_ratio_3", "carried_in_share", "unestimated_share",
             "done_share", "remaining_n", "burn_gap"],
}


def frames():
    p = pd.read_csv(DATA / "planning_frame.csv", parse_dates=["start_date"])
    p = p[p.split_nonempty.isin(["train", "test"])].copy()
    c = pd.read_csv(DATA / "checkpoint_frame.csv")
    c = c[c.checkpoint == 0.5].copy()
    return {"start": p, "half": c}


def oof_and_fit(model, numeric, proj, tr, te, y):
    cols = feature_columns(numeric, proj)
    ytr = tr[y].astype(int).to_numpy()
    est = make_classifier(model, numeric, proj)
    oof = cross_val_predict(est, tr[cols], ytr, cv=StratifiedKFold(5, shuffle=True, random_state=jr.SEED),
                            method="predict_proba")[:, 1]
    est.fit(tr[cols], ytr)
    return oof, est.predict_proba(te[cols])[:, 1], ytr


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fr = frames()
    test_ids = set(fr["start"].loc[fr["start"].split_nonempty == "test", "sprint_id"]) & \
        set(fr["half"].loc[fr["half"].split_nonempty == "test", "sprint_id"])
    pool = fr["start"][fr["start"].sprint_id.isin(test_ids)][["sprint_id", "project"]]
    rng = np.random.default_rng(SEED)
    capped = pool.groupby("project", group_keys=False).apply(
        lambda g: g.sample(min(len(g), CAP), random_state=int(rng.integers(1 << 31))))
    chosen = capped.sample(min(N_SPRINTS, len(capped)), random_state=SEED).sprint_id.tolist()
    info = {"seed": SEED, "pool_test_sprints": len(pool), "pool_after_cap": len(capped), "sampled": len(chosen),
            "primary_outcome": PRIMARY, "secondary_outcome": SECONDARY, "levels": {}}

    rows = []
    for cp, f in fr.items():
        tr = f[f.split_nonempty == "train"]
        te = f[f.sprint_id.isin(chosen)].set_index("sprint_id").loc[chosen].reset_index()
        out = te[["sprint_id", "project"]].copy()
        out["checkpoint"] = cp
        out["y"] = te[PRIMARY].astype(int).to_numpy()
        out["y_late"] = te[SECONDARY].astype(int).to_numpy()
        out["unfinished_share"] = te["carry_ratio"].to_numpy()
        good_oof = None
        for lvl, spec in LEVELS.items():
            model, (numeric, proj) = spec[cp]
            oof, s, ytr = oof_and_fit(model, numeric, proj, tr, te, PRIMARY)
            thr = youden(ytr, oof)
            out[f"p_{lvl}"] = s
            out[f"thr_{lvl}"] = thr
            out[f"call_{lvl}"] = (s >= thr).astype(int)
            info["levels"][f"{lvl}_{cp}"] = {"model": model, "features": len(numeric), "project_onehot": proj,
                                              "threshold": thr, "train_cv_auc": float(roc_auc_score(ytr, oof)),
                                              "sample_auc": float(roc_auc_score(out.y, s)), "train_n": int(len(tr))}
            if lvl == "good":
                good_oof = oof
        # faulty: good model, FAULT_N points mirrored around the threshold
        thr = out.thr_good.iloc[0]
        fault = np.zeros(len(out), dtype=int)
        fault[rng.choice(len(out), FAULT_N, replace=False)] = 1
        shown = np.where(fault == 1, np.clip(2 * thr - out.p_good, 0.02, 0.98), out.p_good)
        out["fault"] = fault
        out["p_faulty"] = shown
        out["thr_faulty"] = thr
        out["call_faulty"] = (shown >= thr).astype(int)
        out["fault_size"] = np.abs(out.p_good - thr)
        # headline model: what the plain board facts say the good model should output
        hl = HEADLINE[cp]
        X = tr[hl].fillna(tr[hl].median())
        lin = LinearRegression().fit(X, good_oof)
        expect = lin.predict(te[hl].fillna(tr[hl].median()))
        out["headline_expect"] = expect
        for lvl in ("good", "weak", "faulty"):
            out[f"conflict_{lvl}"] = np.abs(out[f"p_{lvl}"] - expect)
        info["levels"][f"headline_{cp}"] = {"features": hl, "train_r2": float(lin.score(X, good_oof))}
        info["levels"][f"faulty_{cp}"] = {"faults": int(fault.sum()), "sample_auc": float(roc_auc_score(out.y, shown)),
                                         "calls_changed": int((out.call_faulty != out.call_good).sum())}
        rows.append(out)
    pts = pd.concat(rows, ignore_index=True)
    pts.to_csv(OUT / "points.csv", index=False)
    info["points"] = len(pts)
    info["primary_positive_rate"] = float(pts[pts.checkpoint == "start"].y.mean())
    info["late_rate"] = float(pts[pts.checkpoint == "start"].y_late.mean())
    info["projects"] = int(pts.project.nunique())
    (OUT / "sample_info.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
