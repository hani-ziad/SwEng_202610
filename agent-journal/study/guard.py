"""Contribution 3 of the journal: can a simple consistency check guard the assistant against a broken score?

Added 5 December 2026 (see PREREGISTRATION.md, deviation log). For the three Claude models this is exploratory: their
answers were seen before the analysis was written. For every LLM run after this commit (Gemini, the open model, GPT
if credits come) G1 to G3 are confirmatory, with the rules below fixed before their first call.

The check ("residual"): how far the shown score sits from what the plain board facts predict
(conflict = |shown score - headline_expect|, built in study/sample.py from the training data only). It needs no
outcome label and no LLM.

Threshold, fixed without labels: the 90th percentile of the HEALTHY model's conflict (conflict_good) within each
dataset and checkpoint, so about 10% of healthy scores are flagged by design.

Guarded pipeline: if the check flags the shown score, use the assistant's answer WITHOUT the score (arm L);
otherwise use its answer WITH the score (arm G_faulty). Every number below comes from the faulty arm, where one
score in three is broken (study 1 design).

Tests (95% intervals, 2,000 bootstrap resamples of sprints within project, paired across arms):
  G1  catch:   TPR of the check minus TPR of the assistant's own doubt flag, at the assistant's false-alarm rate.
  G2  benefit: AUC of the guarded pipeline minus AUC of the assistant shown the broken scores.
  G3  gap:     AUC of the assistant shown the healthy scores minus AUC of the guarded pipeline (how much is left).
A test counts as supported when its interval lies above zero (G1, G2). G3 is reported, not tested.
Also reported: the share of broken scores the check flags, and its false-alarm rate on healthy points.

    python -m study.guard            all models in study/results/points_scored.csv -> study/results/guard.csv
    python -m study.guard --selftest made-up data with a known answer
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
N_BOOT, SEED, Q = 2000, 2027, 0.90


def _auc(y, s, w):
    k = w > 0
    if k.sum() < 3 or len(np.unique(y[k])) < 2:
        return np.nan
    return roc_auc_score(y[k], s[k], sample_weight=w[k])


def _wmean(x, w):
    k = (w > 0) & ~np.isnan(x)
    return float(np.average(x[k], weights=w[k])) if k.any() else np.nan


def prepare(d):
    """Point-level table for the faulty and healthy arms, one row per (model, point)."""
    d = d[d.warn.notna()].copy()
    d["pp"] = d.p_bad.fillna(d.warn.astype(float))
    keys = ["model_tag", "dataset", "project", "sprint_id", "checkpoint", "point"]
    pp = d.pivot_table(index=keys, columns="arm", values="pp", aggfunc="mean")
    fa = d[d.arm == "G_faulty"].groupby(keys).agg(doubt=("doubt", "mean"), n_doubt=("doubt", "count"))
    t = pp.join(fa).reset_index()
    base = d.drop_duplicates("point").set_index("point")[["y", "fault", "conflict_good", "conflict_faulty"]]
    t = t.join(base, on="point")
    t["thr"] = t.groupby(["model_tag", "dataset", "checkpoint"]).conflict_good.transform(lambda s: s.quantile(Q))
    t["flag"] = (t.conflict_faulty > t.thr).astype(float)
    t["guard"] = np.where(t.flag == 1, t.L, t.G_faulty)
    t["skey"] = t.dataset + "|" + t.sprint_id.astype(str)
    return t


def stats(t, w):
    """All measures for one weighting w (one weight per row of t)."""
    out = {}
    for m, z in t.groupby("model_tag"):
        ww = w[z.index.to_numpy()]
        y, f = z.y.to_numpy(), z.fault.to_numpy()
        # G1: the assistant's doubt rate on broken vs healthy points, and the check's catch at that same false-alarm rate
        dbt = z.doubt.to_numpy()
        tpr_llm, fpr_llm = _wmean(dbt[f == 1], ww[f == 1]), _wmean(dbt[f == 0], ww[f == 0])
        cf = z.conflict_faulty.to_numpy()
        k0 = (f == 0) & (ww > 0)
        thr = np.quantile(np.repeat(cf[k0], ww[k0].astype(int)), 1 - fpr_llm) if k0.any() and fpr_llm == fpr_llm else np.nan
        tpr_chk = _wmean((cf[f == 1] > thr).astype(float), ww[f == 1])
        r = dict(llm_doubt_tpr=tpr_llm, llm_doubt_fpr=fpr_llm, check_tpr_at_llm_fpr=tpr_chk,
                 flag_tpr=_wmean(z.flag.to_numpy()[f == 1], ww[f == 1]), flag_fpr=_wmean(z.flag.to_numpy()[f == 0], ww[f == 0]))
        # AUCs per dataset and checkpoint, then averaged (as in the main analysis)
        acc = {k: [] for k in ("auc_alone", "auc_broken", "auc_guard", "auc_healthy")}
        for _, c in z.groupby(["dataset", "checkpoint"]):
            cw = w[c.index.to_numpy()]
            for k, col in (("auc_alone", "L"), ("auc_broken", "G_faulty"), ("auc_guard", "guard"), ("auc_healthy", "G_good")):
                acc[k].append(_auc(c.y.to_numpy(), c[col].to_numpy(), cw))
        r.update({k: float(np.nanmean(v)) for k, v in acc.items()})
        r["G1_catch"] = r["check_tpr_at_llm_fpr"] - r["llm_doubt_tpr"]
        r["G2_benefit"] = r["auc_guard"] - r["auc_broken"]
        r["G3_gap"] = r["auc_healthy"] - r["auc_guard"]
        out[m] = r
    return out


def boot(t, n=N_BOOT, seed=SEED):
    rng = np.random.default_rng(seed)
    sk = t.drop_duplicates("skey")[["skey", "dataset", "project"]]
    groups = [g.skey.to_numpy() for _, g in sk.groupby(["dataset", "project"])]
    pos = {k: i for i, k in enumerate(sk.skey)}
    row_key = t.skey.map(pos).to_numpy()
    draws = []
    for _ in range(n):
        cnt = np.zeros(len(pos))
        for g in groups:
            for k in rng.choice(g, len(g)):
                cnt[pos[k]] += 1
        draws.append(stats(t, cnt[row_key]))
    return draws


def table(t, n=N_BOOT):
    est = stats(t, np.ones(len(t)))
    draws = boot(t, n)
    rows = []
    for m, r in est.items():
        for k, v in r.items():
            b = np.array([d[m][k] for d in draws if m in d], dtype=float)
            lo, hi = np.nanpercentile(b, [2.5, 97.5])
            rows.append(dict(model=m, measure=k, estimate=v, lo=lo, hi=hi,
                             supported=(k in ("G1_catch", "G2_benefit")) and lo > 0))
    return pd.DataFrame(rows)


def selftest():
    """Made-up points: the check sees the fault perfectly, the assistant ignores the score. G1 and G2 must be positive."""
    rng = np.random.default_rng(1)
    rows = []
    for m in ("a", "b"):
        for i in range(600):
            proj = f"p{i % 12}"
            y = int(rng.random() < .4)
            fault = int(i % 3 == 0)
            alone = np.clip(.5 + (.25 if y else -.25) + rng.normal(0, .25), 0, 1)
            healthy = np.clip(.5 + (.3 if y else -.3) + rng.normal(0, .2), 0, 1)
            shown = 1 - healthy if fault else healthy
            cg, cfz = abs(rng.normal(0, .1)), (.6 + abs(rng.normal(0, .1))) if fault else abs(rng.normal(0, .1))
            for arm, p in (("L", alone), ("G_good", (alone + healthy) / 2), ("G_faulty", (alone + shown) / 2)):
                rows.append(dict(model_tag=m, dataset="ds", project=proj, sprint_id=i, checkpoint="half", point=f"{m}{i}",
                                 arm=arm, warn=float(p > .5), p_bad=p, doubt=float(rng.random() < .3) if arm == "G_faulty" else np.nan,
                                 y=y, fault=fault, conflict_good=cg, conflict_faulty=cfz))
    d = pd.DataFrame(rows)
    d["point"] = d.point  # each (model, i) is its own point
    tab = table(prepare(d), n=60)
    g = tab.set_index(["model", "measure"]).estimate
    assert all(g[(m, "G1_catch")] > .3 for m in ("a", "b")), g
    assert all(g[(m, "G2_benefit")] > 0 for m in ("a", "b")), g
    print("selftest ok")
    print(tab[tab.measure.isin(["G1_catch", "G2_benefit", "G3_gap"])].round(3).to_string(index=False))


def main():
    d = pd.read_csv(RES / "points_scored.csv")
    tab = table(prepare(d))
    tab.to_csv(RES / "guard.csv", index=False)
    show = tab[tab.measure.isin(["llm_doubt_tpr", "check_tpr_at_llm_fpr", "flag_tpr", "flag_fpr", "auc_alone",
                                 "auc_broken", "auc_guard", "auc_healthy", "G1_catch", "G2_benefit", "G3_gap"])]
    print(show.round(3).to_string(index=False))


if __name__ == "__main__":
    selftest() if "--selftest" in sys.argv else main()
