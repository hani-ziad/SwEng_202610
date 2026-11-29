"""How many test sprints of the per-project time split start before a training sprint of another project
(added 29 Nov 2026, after an outside review). Pooled training mixes projects, so a test sprint can be older
than some training data even though each project's own split keeps time order.

Usage (from the SwEng_202610 folder):  python ccece-2027-paper/reviewer_checks/cross_project_chronology.py out.csv
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "phase-3-in-sprint-early-warning"))
import phase3  # noqa: E402,F401
from phase2.data import load_phase2_frame  # noqa: E402


def tsplit(df):
    df = df.sort_values(["project", "start_date"]).copy()
    df["rk"] = df.groupby("project").cumcount(); df["np_"] = df.groupby("project").project.transform("size")
    return df[df.rk < np.floor(df.np_ * .7)], df[df.rk >= np.floor(df.np_ * .7)]


d = load_phase2_frame()
rows = []
for task, pop in (("late_closure", d), ("spillover", d[d.nonempty])):
    tr, te = tsplit(pop)
    last_other = {p: tr[tr.project != p].start_date.max() for p in te.project.unique()}
    early = te.start_date.values < te.project.map(last_other).values
    rows.append({"task": task, "test_sprints": len(te), "start_before_a_later_training_sprint": int(early.sum()),
                 "share": round(float(early.mean()), 3)})
    print(rows[-1])
pd.DataFrame(rows).to_csv(sys.argv[1], index=False)
