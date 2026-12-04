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

Run: python -m study.explore   (needs study/results/points_scored.csv from study.score)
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


if __name__ == "__main__":
    main()
