"""Study 2: adds a mid-quality level to the same sampled sprints. Nothing here looks at an LLM.

  Mid   the good model with random error added to its score on the logit scale, so it differs from the good
        model only in accuracy. The amount of error (sd) is set on the training sprints alone: on the same
        time-ordered check as the good model (fit on each project's oldest 70% of training sprints, score its
        newest 30%), the sd whose AUC, averaged over 200 noise draws, is closest to the midpoint between 0.5
        and the good model's AUC on that check. Shown AUC = that average. The noisy score is then recalibrated on the check
        (logistic, one line), so the shown probabilities stay believable; threshold = Youden cut on the 200
        recalibrated noisy copies of the check, pooled. The noise drawn for the sampled sprints uses SEED2.

Reads study/data/<dataset>/points.csv (unchanged) and writes study/data/<dataset>/points2.csv (the same rows and
columns plus p_mid, thr_mid, call_mid, auc_shown_mid, conflict_mid) and sample2_info.json. It refits the good
model and stops if its scores differ from points.csv.

    JR_REPO=/path/to/journal-ieee-access-2027 python -m study.sample2
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from study.sample import DATASETS, FEATURES, OUT, fit, frames, oldest, safe_auc, score, youden

SEED2 = 2028
DRAWS = 200
GRID = np.round(np.arange(0.1, 6.01, 0.05), 2)


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def main():
    for name, (folder, _, _) in DATASETS.items():
        pts = pd.read_csv(OUT / name / "points.csv")
        fr = frames(folder)
        info = {"dataset": name, "seed": SEED2, "levels": {}}
        parts = []
        for cp, f in fr.items():
            numeric, proj = FEATURES[cp]
            tr = f[f.split_nonempty == "train"]
            out = pts[pts.checkpoint == cp].copy()
            te = f.set_index("sprint_id").loc[out.sprint_id].reset_index()
            a, b = oldest(tr, 0.7)
            sv = score(fit("gradient_boosting", numeric, proj, a), numeric, proj, b)
            p_good = score(fit("gradient_boosting", numeric, proj, tr), numeric, proj, te)
            assert np.allclose(p_good, out.p_good.to_numpy(), atol=1e-9), "good model does not reproduce points.csv"
            auc_good = safe_auc(b.y, sv)
            target = (0.5 + auc_good) / 2
            rng = np.random.default_rng(SEED2)
            z = rng.standard_normal((DRAWS, len(sv)))
            yb = b.y.to_numpy()
            mean_auc = {sd: float(np.mean([safe_auc(yb, logit(sv) + sd * z[i]) for i in range(DRAWS)])) for sd in GRID}
            sd = min(GRID, key=lambda s: abs(mean_auc[s] - target))
            # recalibrate on the check (one straight line on the logit scale), so the shown probabilities stay
            # believable; this does not change the ranking, so the AUC is the same
            cal = LogisticRegression(C=1e6).fit((logit(sv)[None, :] + sd * z).reshape(-1, 1), np.tile(yb, DRAWS))
            noisy = cal.predict_proba((logit(sv)[None, :] + sd * z).reshape(-1, 1))[:, 1]
            thr = youden(np.tile(yb, DRAWS), noisy)
            zs = np.random.default_rng([SEED2, 0 if cp == "start" else 1]).standard_normal(len(out))
            p_mid = cal.predict_proba((logit(p_good) + sd * zs).reshape(-1, 1))[:, 1]
            out["p_mid"], out["thr_mid"], out["call_mid"] = p_mid, thr, (p_mid >= thr).astype(int)
            out["auc_shown_mid"] = mean_auc[sd]
            out["conflict_mid"] = np.abs(p_mid - out.headline_expect)
            info["levels"][f"mid_{cp}"] = {"noise_sd": float(sd), "target_auc": target, "shown_auc": mean_auc[sd],
                                           "threshold": float(thr), "good_check_auc": auc_good,
                                           "sample_auc": safe_auc(out.y, p_mid), "p_min": float(p_mid.min()), "p_max": float(p_mid.max()),
                                           "sample_agrees_with_good_call": float((out.call_mid == out.call_good).mean()),
                                           "sample_call_right": float((out.call_mid == out.y).mean())}
            parts.append(out)
        p2 = pd.concat(parts).loc[pts.index]
        assert (p2[pts.columns].fillna("") == pts.fillna("")).all().all()
        p2.to_csv(OUT / name / "points2.csv", index=False)
        (OUT / name / "sample2_info.json").write_text(json.dumps(info, indent=2))
        for k, v in info["levels"].items():
            print(name, k, {a: round(b, 3) for a, b in v.items()})
        for lvl in ("good", "mid", "weak", "faulty"):
            print("   call right:", lvl, {cp: round(float((g[f"call_{lvl}"] == g.y).mean()), 3) for cp, g in p2.groupby("checkpoint")})


if __name__ == "__main__":
    main()
