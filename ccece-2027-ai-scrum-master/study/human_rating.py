"""Human rating sheet (added 3 Dec 2026, after the strict review).

Draws 60 of the 395 warnings (30 from each arm, seed 2027) and writes a blind Excel sheet for a human
rater: the board with the model lines shown for every item (as in the masked re-rating), the warning,
and two questions with the raters' wording. Arm, run and outcome are kept in a separate key file.

Usage (from the ccece-2027-ai-scrum-master folder):
  python -m study.human_rating build      # writes study/human/Human_Rating_Sheet.xlsx and human_key.csv
  python -m study.human_rating score      # after the sheet is filled in: agreement with the Claude raters
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

import study

HD = study.HERE / "human"
R = study.HERE / "results"
SEED, PER_ARM = 2027, 30


def kappa(a, b):
    a, b = np.asarray(a), np.asarray(b)
    po = (a == b).mean()
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return float((po - pe) / (1 - pe)) if pe < 1 else float("nan")


def build():
    m = pd.read_csv(R / "ratings_masked.csv").merge(
        pd.read_csv(R / "messages.csv")[["run", "arm", "board_id", "checkpoint", "board_text", "model_text"]],
        on=["run", "arm", "board_id", "checkpoint"])
    rng = np.random.default_rng(SEED)
    pick = pd.concat([m[m.arm == a].sample(PER_ARM, random_state=int(rng.integers(1 << 30))) for a in ("L", "G")])
    pick = pick.sample(frac=1, random_state=SEED).reset_index(drop=True)
    pick["sheet_id"] = [f"H{i + 1:02d}" for i in range(len(pick))]
    HD.mkdir(parents=True, exist_ok=True)
    pick[["sheet_id", "item", "run", "arm", "board_id", "checkpoint", "late", "uns_both", "uns_either",
          "close_both", "close_either"]].to_csv(HD / "human_key.csv", index=False)

    wb = Workbook()
    ws = wb.active
    ws.title = "How to rate"
    for i, line in enumerate([
        "Human rating of 60 warnings (blind)",
        "",
        "Each row on the 'Rate' tab shows a sprint board exactly as the AI assistant saw it, and the warning it sent.",
        "The two model lines are shown for every board, whether or not the assistant saw them. Ignore them when judging.",
        "You do not know which arm wrote the warning or how the sprint ended. Please do not look at the key file.",
        "",
        "Question 1 (yellow column): does the warning state anything the board does not support?",
        "  Y = at least one claim is not supported by the board (a wrong number, or an overstatement).",
        "  N = every claim can be traced to the board. Advice and opinions are not claims.",
        "Question 2 (yellow column): does the warning advise closing the sprint on its planned date with work left over",
        "  (for example moving unfinished issues to the backlog or the next sprint)?  Y or N.",
        "If you answer Y to Question 1, write the unsupported claim in the note column.",
        "",
        "Fill in only the yellow cells. Rate every row, then save the file and send it back.",
        "Example: board says 'average days late 2.1'; warning says 'every recent sprint ran two weeks late' -> Q1 = Y.",
    ], 1):
        ws.cell(row=i, column=1, value=line).font = Font(name="Arial", bold=(i == 1), size=12 if i == 1 else 10)
    ws.column_dimensions["A"].width = 120

    rs = wb.create_sheet("Rate")
    heads = ["ID", "Board (as the assistant saw it)", "Warning sent", "Q1 unsupported claim? (Y/N)",
             "Q2 advises closing on the date with work left? (Y/N)", "Note (the unsupported claim, if any)"]
    for j, h in enumerate(heads, 1):
        c = rs.cell(row=1, column=j, value=h)
        c.font = Font(name="Arial", bold=True)
        c.alignment = Alignment(wrap_text=True, vertical="top")
    yellow = PatternFill("solid", fgColor="FFFF00")
    for i, r in enumerate(pick.itertuples(), 2):
        vals = [r.sheet_id, r.board_text + "\n" + r.model_text, r.message, None, None, None]
        for j, v in enumerate(vals, 1):
            c = rs.cell(row=i, column=j, value=v)
            c.font = Font(name="Arial", size=9)
            c.alignment = Alignment(wrap_text=True, vertical="top")
            if j in (4, 5):
                c.fill = yellow
    dv = DataValidation(type="list", formula1='"Y,N"', allow_blank=True)
    rs.add_data_validation(dv)
    dv.add(f"D2:E{len(pick) + 1}")
    for col, w in zip("ABCDEF", (6, 90, 60, 16, 20, 40)):
        rs.column_dimensions[col].width = w
    rs.freeze_panes = "A2"
    wb.save(HD / "Human_Rating_Sheet.xlsx")
    print(len(pick), "warnings written;", pick.arm.value_counts().to_dict())


def score():
    key = pd.read_csv(HD / "human_key.csv").set_index("sheet_id")
    ws = load_workbook(HD / "Human_Rating_Sheet.xlsx")["Rate"]
    rows = [(r[0].value, r[3].value, r[4].value) for r in ws.iter_rows(min_row=2) if r[0].value]
    h = pd.DataFrame(rows, columns=["sheet_id", "q1", "q2"]).set_index("sheet_id")
    assert h.q1.isin(["Y", "N"]).all() and h.q2.isin(["Y", "N"]).all(), "every yellow cell needs Y or N"
    d = key.join(h)
    d["h_uns"], d["h_close"] = (d.q1 == "Y").astype(int), (d.q2 == "Y").astype(int)
    out = {"n": len(d),
           "human_unsupported": {a: int(g.h_uns.sum()) for a, g in d.groupby("arm")},
           "human_close": {a: int(g.h_close.sum()) for a, g in d.groupby("arm")},
           "kappa_unsupported_vs_both": kappa(d.h_uns, d.uns_both),
           "kappa_unsupported_vs_either": kappa(d.h_uns, d.uns_either),
           "kappa_close_vs_both": kappa(d.h_close, d.close_both),
           "agree_unsupported_vs_both": float((d.h_uns == d.uns_both).mean()),
           "agree_close_vs_both": float((d.h_close == d.close_both).mean())}
    (R / "human_rating_summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    {"build": build, "score": score}[sys.argv[1]]()
