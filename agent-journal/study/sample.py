"""Steps 6 and 8 of the work plan: the sprint samples and the risk model at three quality levels.

Two datasets, both from the journal repository (time-ordered split, nonempty sprints):
  tawos    300 test sprints (last 30% of each project's sprints), at most 20 per project, then a random draw.
  redhat   300 test sprints that started on or after 1 July 2026, after the training data of the LLMs
           tested, at most 40 per project, then a random draw. Issue text comes from study/redhat_text.py.
Nothing here looks at an LLM. Every random choice uses SEED, fixed before any run.

  Outcome   more than two thirds of the committed issues unresolved at the planned end (carry_ratio > 2/3).
            In TAWOS this is exactly the journal's "worse than typical" label (its training median is 2/3).
            Secondary: late closure (label_delay).
  Good      gradient boosting with the journal's features (strict+new at the start, ours at halfway, plus
            project). Shown AUC and threshold come from a time-ordered check inside the training sprints:
            fit on each project's oldest 70% of training sprints, score its newest 30%. Then refit on all
            training sprints.
  Weak      logistic regression on load: scope-to-capacity, last carry-over and sprint length. Shown AUC and
            threshold from the same time-ordered check as the good model, then refitted on all training sprints.
            (A stale level, the good model fitted once on the oldest half of the training sprints, was tried
            first; its time-ordered check was as good as the good model's, 0.70 against 0.72 at the start and
            0.87 against 0.85 at halfway in TAWOS, so it is not a weak level. See PREREGISTRATION.md.)
  Faulty    the good model; on a third of the points per checkpoint the shown score is wrong in one of three
            ways (a third each, assigned at random):
              mirror  2 x threshold - p (clipped to 0.02..0.98)
              swap    the good score of another sampled sprint at the same checkpoint whose call is the opposite
                      (a broken join)
              shift   the score moved by 2 on the logit scale toward the wrong side (if that does not cross the
                      threshold, threshold -/+ 0.03): a calibration error
            Every faulted point therefore shows the wrong call. Nothing on the board marks these points.
  Conflict  how far the shown score is from what a few headline board facts predict (a straight-line model of
            the good model's validation scores on those facts). Used for hypothesis 3b.

    JR_REPO=/path/to/journal-ieee-access-2027 python -m study.sample
Writes study/data/<dataset>/points.csv and study/data/<dataset>/sample_info.json.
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

HERE = Path(__file__).resolve().parent
OUT = HERE / "data"
JR_REPO = Path(os.environ.get("JR_REPO", HERE.parents[2] / "journal-ieee-access-2027"))
sys.path.insert(0, str(JR_REPO))

from jr.run import IN_SETS, PLAN_SETS, youden  # noqa: E402
from phase2.models import feature_columns, make_classifier  # noqa: E402

SEED = 2027
CAP = {"tawos": 20, "redhat": 40}  # Red Hat has fewer projects, so a higher cap gives the same 300 sprints
CUT = 2 / 3
DATASETS = {  # name: (journal frame folder, sample size, earliest start date of a sampled sprint)
    "tawos": ("tawos_all_clean", 300, None),
    "redhat": ("redhat_clean", 300, "2026-07-01"),
}
FEATURES = {"start": PLAN_SETS["strict+new"], "half": IN_SETS["ours"]}
HEADLINE = {
    "start": ["committed_issue_count", "hist_avg_completion_ratio_3", "hist_last_carryover", "carried_in_share",
              "unestimated_share", "scope_to_capacity"],
    "half": ["committed_issue_count", "hist_avg_completion_ratio_3", "carried_in_share", "unestimated_share",
             "done_share", "remaining_n", "burn_gap"],
}
FAULT_TYPES = ("mirror", "swap", "shift")
WEAK = ["scope_to_capacity", "hist_last_carryover", "sprint_length_days"]


def frames(folder):
    d = JR_REPO / "data" / folder
    p = pd.read_csv(d / "planning_frame.csv", parse_dates=["start_date"])
    p = p[p.split_nonempty.isin(["train", "test"])].copy()
    c = pd.read_csv(d / "checkpoint_frame.csv", parse_dates=["start_date"])
    c = c[c.checkpoint == 0.5].copy()
    out = {}
    for cp, f in (("start", p), ("half", c)):
        f = f.copy()
        f["y"] = (f.carry_ratio > CUT).astype(int)
        out[cp] = f
    return out


def oldest(tr, share):
    """Split training sprints per project by start date: (oldest share, the rest)."""
    r = tr.groupby("project").start_date.rank(method="first", pct=True)
    return tr[r <= share], tr[r > share]


def fit(model, numeric, proj, a):
    est = make_classifier(model, numeric, proj)
    est.fit(a[feature_columns(numeric, proj)], a.y)
    return est


def score(est, numeric, proj, b):
    return est.predict_proba(b[feature_columns(numeric, proj)])[:, 1]


def safe_auc(y, s):
    return float(roc_auc_score(y, s)) if 0 < np.sum(y) < len(y) else float("nan")


def main():
    for name, (folder, n, since) in DATASETS.items():
        out_dir = OUT / name
        out_dir.mkdir(parents=True, exist_ok=True)
        fr = frames(folder)
        test = set(fr["start"].loc[fr["start"].split_nonempty == "test", "sprint_id"]) & \
            set(fr["half"].loc[fr["half"].split_nonempty == "test", "sprint_id"])
        pool = fr["start"][fr["start"].sprint_id.isin(test)]
        if since:
            pool = pool[pool.start_date >= pd.Timestamp(since)]
        pool = pool[["sprint_id", "project"]]
        rng = np.random.default_rng(SEED)
        capped = pool.groupby("project", group_keys=False).apply(
            lambda g: g.sample(min(len(g), CAP[name]), random_state=int(rng.integers(1 << 31))))
        chosen = capped.sample(min(n, len(capped)), random_state=SEED).sprint_id.tolist()
        info = {"dataset": name, "seed": SEED, "since": since, "pool_test_sprints": len(pool),
                "pool_after_cap": len(capped), "sampled": len(chosen), "outcome": "carry_ratio > 2/3", "levels": {}}
        rows = []
        for cp, f in fr.items():
            numeric, proj = FEATURES[cp]
            tr = f[f.split_nonempty == "train"]
            te = f[f.sprint_id.isin(chosen)].set_index("sprint_id").loc[chosen].reset_index()
            out = te[["sprint_id", "project", "start_date"]].copy()
            out["checkpoint"] = cp
            out["y"] = te.y.to_numpy()
            out["y_late"] = te.label_delay.astype(int).to_numpy()
            out["unfinished_share"] = te.carry_ratio.to_numpy()
            # good and weak: checked on the newest 30% of each project's training sprints, then refitted on all
            a, b = oldest(tr, 0.7)
            for lvl, (model, num, pj) in (("good", ("gradient_boosting", numeric, proj)), ("weak", ("logreg", WEAK, False))):
                sv_l = score(fit(model, num, pj, a), num, pj, b)
                thr, auc = youden(b.y.to_numpy(), sv_l), safe_auc(b.y, sv_l)
                p = score(fit(model, num, pj, tr), num, pj, te)
                out[f"p_{lvl}"], out[f"thr_{lvl}"], out[f"call_{lvl}"] = p, thr, (p >= thr).astype(int)
                out[f"auc_shown_{lvl}"] = auc
                info["levels"][f"{lvl}_{cp}"] = {"model": model, "threshold": thr, "shown_auc": auc,
                                                  "sample_auc": safe_auc(out.y, p), "fit_sprints": int(len(tr)),
                                                  "features": len(num)}
                if lvl == "good":
                    sv, thr_g, auc_g, p_good = sv_l, thr, auc, p
            # faulty
            k = len(out)
            nf = k // 3
            idx = rng.choice(k, nf, replace=False)
            types = np.array([FAULT_TYPES[i % 3] for i in range(nf)])
            rng.shuffle(types)
            shown = p_good.copy()
            ftype = np.array([""] * k, dtype=object)
            call = out.call_good.to_numpy()
            for i, t in zip(idx, types):
                p = p_good[i]
                if t == "mirror":
                    q = float(np.clip(2 * thr_g - p, 0.02, 0.98))
                elif t == "swap":
                    donors = [j for j in range(k) if call[j] != call[i] and j != i]
                    q = float(p_good[rng.choice(donors)])
                else:
                    lo = np.log(p / (1 - p)) + (-2.0 if call[i] else 2.0)
                    q = float(1 / (1 + np.exp(-lo)))
                    if (q >= thr_g) == bool(call[i]):
                        q = thr_g - 0.03 if call[i] else thr_g + 0.03
                shown[i], ftype[i] = q, t
            out["fault"] = (ftype != "").astype(int)
            out["fault_type"] = ftype
            out["p_faulty"], out["thr_faulty"] = shown, thr_g
            out["call_faulty"] = (shown >= thr_g).astype(int)
            out["auc_shown_faulty"] = auc_g
            out["fault_size"] = np.abs(shown - p_good)
            assert (out.call_faulty != out.call_good).sum() == nf
            # headline model: what plain board facts say the good model should output
            hl = HEADLINE[cp]
            med = b[hl].median()
            lin = LinearRegression().fit(b[hl].fillna(med), sv)
            expect = lin.predict(te[hl].fillna(med))
            out["headline_expect"] = expect
            for lvl in ("good", "weak", "faulty"):
                out[f"conflict_{lvl}"] = np.abs(out[f"p_{lvl}"] - expect)
            info["levels"][f"headline_{cp}"] = {"features": hl, "validation_r2": float(lin.score(b[hl].fillna(med), sv))}
            info["levels"][f"faulty_{cp}"] = {"faults": nf, "by_type": {t: int((ftype == t).sum()) for t in FAULT_TYPES},
                                             "sample_auc": safe_auc(out.y, shown)}
            rows.append(out)
        pts = pd.concat(rows, ignore_index=True)
        pts.insert(0, "dataset", name)
        pts.to_csv(out_dir / "points.csv", index=False)
        s0 = pts[pts.checkpoint == "start"]
        info.update(points=len(pts), positive_rate=float(s0.y.mean()), late_rate=float(s0.y_late.mean()),
                    projects=int(pts.project.nunique()), first_start=str(s0.start_date.min()), last_start=str(s0.start_date.max()))
        (out_dir / "sample_info.json").write_text(json.dumps(info, indent=2, default=str))
        print(name, json.dumps({k: v for k, v in info.items() if k != "levels"}, default=str))
        for k2, v in info["levels"].items():
            print("  ", k2, {a: (round(b, 3) if isinstance(b, float) else b) for a, b in v.items() if a != "features"})


if __name__ == "__main__":
    main()
