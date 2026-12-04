"""Exploratory check, added after the results were in (not pre-registered).

The H2 contrast compares how often the LLM departs from the faulty call on faulted points and on clean points. A fault
flips the call, so on faulted points the LLM's own view (arm L) already disagrees with the shown call most of the time.
H2 therefore cannot tell "it noticed the fault" from "it judged the sprint itself and the call happened to be wrong".

This script splits the two. On the same faulted points:
  alone   = share where the LLM alone (arm L) disagrees with the faulty call
  guided  = share where the LLM shown the faulty model (arm G_faulty) departs from it
  pull    = alone - guided: how many of its own correct objections the wrong model talks it out of
  kept    = guided / alone
95% intervals: 2000 bootstrap draws of sprints within project, same scheme as score.py.

Run: python -m study.explore, then python -m study.explore --reliance   (needs study/results/points_scored.csv from study.score)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
SEED, N = 2027, 2000


def stats(f, w):
    """f: faulted rows of one model x dataset x checkpoint (arms L and G_faulty, all runs); w: weight per sprint."""
    ww = f.sprint_id.map(w).fillna(0).to_numpy()
    dis = (f.warn != f.call_faulty).to_numpy(float)
    a, g = (f.arm == "L").to_numpy(), (f.arm == "G_faulty").to_numpy()
    alone = np.sum(dis[a] * ww[a]) / np.sum(ww[a])
    guided = np.sum(dis[g] * ww[g]) / np.sum(ww[g])
    return alone, guided


def main():
    d = pd.read_csv(RES / "points_scored.csv",
                    usecols=["model_tag", "dataset", "project", "checkpoint", "arm", "sprint_id", "fault", "warn", "call_faulty"])
    d = d[(d.fault == 1) & d.arm.isin(["L", "G_faulty"]) & d.warn.notna()]
    rng = np.random.default_rng(SEED)
    rows = []
    for (tag, ds, cp), f in d.groupby(["model_tag", "dataset", "checkpoint"]):
        sid = f.groupby("project").sprint_id.unique()
        a0, g0 = stats(f, pd.Series(1.0, index=f.sprint_id.unique()))
        bs = []
        for _ in range(N):
            w = pd.Series(np.concatenate([rng.choice(s, len(s)) for s in sid])).value_counts()
            a, g = stats(f, w)
            bs.append((a - g, g / a))
        bs = np.array(bs)
        rows.append({"model": tag, "dataset": ds, "checkpoint": cp, "faulted_answers": len(f),
                     "alone_disagrees": a0, "guided_departs": g0,
                     "pull": a0 - g0, "pull_lo": np.percentile(bs[:, 0], 2.5), "pull_hi": np.percentile(bs[:, 0], 97.5),
                     "kept": g0 / a0, "kept_lo": np.percentile(bs[:, 1], 2.5), "kept_hi": np.percentile(bs[:, 1], 97.5)})
    out = pd.DataFrame(rows)
    out.to_csv(RES / "explore_pull.csv", index=False)
    print(out.round(3).to_string(index=False))


def reliance():
    """Appropriate reliance (Schemmer et al., IUI 2023), with the LLM's own answer on the same sprint and run (arm L)
    as its "initial decision" and the shown call as the advice. Uses the true outcome, so it says whether going with
    or against the model was right.
      RAIR = among cases where the LLM alone was wrong and the shown call was right: share where it now follows the call
      RSR  = among cases where the LLM alone was right and the shown call was wrong: share where it keeps its own answer
    Caveat: L and the guided arm are separate calls, not one decision revised, so this is a paired comparison, not an
    observed change of mind. rair_noise and rsr_noise give the same measures between two runs of L with no model, the
    level reached by chance alone."""
    d = pd.read_csv(RES / "points_scored.csv", usecols=["model_tag", "dataset", "project", "checkpoint", "arm", "run", "point",
                                                         "sprint_id", "y", "warn", "call_good", "call_weak", "call_faulty"])
    d = d[d.warn.notna()]
    a = d[d.arm == "L"][["model_tag", "run", "point", "warn"]].rename(columns={"warn": "alone"})
    g = d[d.arm != "L"].merge(a, on=["model_tag", "run", "point"])
    g["shown"] = np.select([g.arm == "G_good", g.arm == "G_weak"], [g.call_good, g.call_weak], g.call_faulty)
    g["case"] = np.select([(g.alone != g.y) & (g.shown == g.y), (g.alone == g.y) & (g.shown != g.y)], ["rair", "rsr"], "")
    g = g[g.case != ""]
    g["ok"] = np.where(g.case == "rair", g.warn == g.shown, g.warn == g.alone).astype(float)
    rng = np.random.default_rng(SEED)
    rows = []
    groups = [(k, x) for k, x in g.groupby(["model_tag", "dataset", "checkpoint", "arm"])]
    groups += [((t, ds, cp, "all guided"), x) for (t, ds, cp), x in g.groupby(["model_tag", "dataset", "checkpoint"])]
    for (tag, ds, cp, arm), x in groups:
        sid = x.groupby("project").sprint_id.unique()
        def est(w):
            ww = x.sprint_id.map(w).fillna(0).to_numpy()
            out = []
            for c in ("rair", "rsr"):
                m = (x.case == c).to_numpy()
                out.append(np.sum(x.ok.to_numpy()[m] * ww[m]) / np.sum(ww[m]) if np.sum(ww[m]) else np.nan)
            return out
        e = est(pd.Series(1.0, index=x.sprint_id.unique()))
        bs = np.array([est(pd.Series(np.concatenate([rng.choice(q, len(q)) for q in sid])).value_counts()) for _ in range(N)])
        rows.append({"model": tag, "dataset": ds, "checkpoint": cp, "arm": arm,
                     "n_rair": int((x.case == "rair").sum()), "rair": e[0],
                     "rair_lo": np.nanpercentile(bs[:, 0], 2.5), "rair_hi": np.nanpercentile(bs[:, 0], 97.5),
                     "n_rsr": int((x.case == "rsr").sum()), "rsr": e[1],
                     "rsr_lo": np.nanpercentile(bs[:, 1], 2.5), "rsr_hi": np.nanpercentile(bs[:, 1], 97.5)})
    out = pd.DataFrame(rows)
    # Noise floor: the same two measures between two runs of arm L (no model shown). An LLM that answers differently
    # from run to run "switches" by chance; RAIR and RSR mean something only against this floor.
    w = d[d.arm == "L"].pivot_table(index=["model_tag", "dataset", "checkpoint", "point", "y"], columns="run", values="warn").reset_index()
    fl = []
    for r1, r2 in ((1, 2), (1, 3), (2, 3)):
        z = w.dropna(subset=[r1, r2])
        fl.append(pd.DataFrame({"model": z.model_tag, "dataset": z.dataset, "checkpoint": z.checkpoint,
                                "wrong": z[r1] != z.y, "fix": z[r2] == z.y, "keep": z[r2] == z[r1]}))
    fl = pd.concat(fl)
    floor = fl.groupby(["model", "dataset", "checkpoint"]).apply(
        lambda z: pd.Series({"rair_noise": z[z.wrong].fix.mean(), "rsr_noise": z[~z.wrong].keep.mean()})).reset_index()
    out = out.merge(floor, on=["model", "dataset", "checkpoint"])
    out.to_csv(RES / "explore_reliance.csv", index=False)
    print(out[out.arm == "all guided"][["model", "dataset", "checkpoint", "rair", "rair_lo", "rair_hi", "rair_noise", "rsr", "rsr_lo", "rsr_hi", "rsr_noise"]].round(3).to_string(index=False))


if __name__ == "__main__":
    import sys
    reliance() if "--reliance" in sys.argv else main()
