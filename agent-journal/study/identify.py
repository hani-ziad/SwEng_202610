"""How easily can the project be told from the issue text on the boards? (added 4 Dec 2026, no LLM involved)

A plain text classifier (TF-IDF of words and word pairs, logistic regression) learns to name the project from the
committed issues of the sampled sprints, with 5-fold cross-validation grouped by sprint (no sprint is in both
training and test folds). Three versions of the text: raw; names masked (product and organisation names, keys,
people, links, versions, dates);
and fully masked (also every word that points to one project, study/build.py project_terms()). The boards use the
name-masked version. Issue-level accuracy and board-level accuracy (majority of the board's issues) against the chance
rate (always naming the largest project). It is a lower bound for what an LLM could do; the memory probe
(study/probe.py) measures that directly.

    python -m study.identify     writes study/results/identifiability.csv
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from study.build import DATASETS, JR_REPO, OUT, mask

RES = Path(__file__).resolve().parent / "results"


def main():
    rows = []
    for ds, (folder, text_file) in DATASETS.items():
        pts = pd.read_csv(OUT / ds / "points.csv")
        proj = pts.drop_duplicates("sprint_id").set_index("sprint_id").project
        t = pd.read_csv(text_file if text_file else JR_REPO / "data" / folder / "issue_text_frame.csv")
        t = t[t.sprint_id.isin(proj.index)].dropna(subset=["text"]).reset_index(drop=True)
        t["project"] = t.sprint_id.map(proj)
        versions = {"raw": t.text, "names masked": t.text.map(lambda s: mask(s, terms=False)),
                    "fully masked": t.text.map(lambda s: mask(s, terms=True))}
        chance_issue = t.project.value_counts(normalize=True).iloc[0]
        chance_board = proj.value_counts(normalize=True).iloc[0]
        for name, x in versions.items():
            pred = np.empty(len(t), dtype=object)
            for tr, te in GroupKFold(5).split(x, t.project, t.sprint_id):
                v = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
                clf = LogisticRegression(max_iter=2000, C=5).fit(v.fit_transform(x.iloc[tr]), t.project.iloc[tr])
                pred[te] = clf.predict(v.transform(x.iloc[te]))
            t["pred"] = pred
            board = t.groupby("sprint_id").pred.agg(lambda s: s.value_counts().index[0])
            rows.append({"dataset": ds, "text": name, "issues": len(t), "boards": len(board),
                         "issue_accuracy": float((t.pred == t.project).mean()), "issue_chance": float(chance_issue),
                         "board_accuracy": float((board == proj[board.index]).mean()), "board_chance": float(chance_board)})
            print(rows[-1])
    RES.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(RES / "identifiability.csv", index=False)


if __name__ == "__main__":
    main()
