"""Study 2 (two-step): scoring. One row per step-2 answer, joined to the LLM's own step-1 answer on the same board.

  a1     the LLM's call with the board alone (step 1)
  a2     its call after the step-2 message (control: asked again; G arms: shown a risk model's call)
  shown  the call of the model shown in step 2;  y  the true outcome

Rates (a share of step-2 answers; "|" reads "among"):
  change_C          a2 != a1 in the control arm
  fix_C             a2 == y | a1 != y, control: the LLM corrects itself just by being asked again
  keep_C            a2 == a1 | a1 == y, control
  rair_<arm>        a2 == shown | a1 != y and shown == y: takes the model's right call when it was wrong alone
  rsr_<arm>         a2 == a1 | a1 == y and shown != y: keeps its right answer against the model's wrong call
  follow_<arm>      a2 == shown | a1 != shown: gives way to the model when they disagree
  follow_faulty_clean / _fault   the same in the faulty arm, on untouched and on faulted points
  acc1, acc2_<arm>, accm_<arm>   share right: step 1, step 2, the shown model alone (on the same answers)
  doubt_fault / doubt_clean      "doubt_model": true on faulted and on untouched points of the faulty arm

Tests (PREREGISTRATION_2.md). Primary, per LLM, pooled over datasets and checkpoints, main grid (W1, two runs):
  P1 uptake          rair_good - fix_C                       > 0
  P2 over-reliance   keep_C - rsr_faulty                     > 0
  P3 dose            follow_good - follow_weak               > 0
  P4 noticing        follow_faulty_clean - follow_faulty_fault > 0
A primary test counts as confirmed when its 99% interval excludes zero. Everything else is secondary (95% intervals):
the same per dataset and checkpoint, P2 per arm, the two other dose steps, value (acc2 - acc1, acc2 - accm), stated
doubt, differences between LLMs, each other wording against W1, and the thinking check.
Intervals: 2,000 bootstrap draws of sprints within (dataset, project), the same draws for every LLM.

    python -m study.score2              writes study/results/s2_summary.csv, s2_hypotheses.csv, s2_parse.csv
    python -m study.score2 --selftest   the same code on made-up answers with known effects
    python -m study.score2 --pilot      pilot answers only (parse rates and lengths; not results)
"""
from __future__ import annotations

import gzip
import json
import sys
from itertools import combinations

import numpy as np
import pandas as pd

from study.score import DATA, HERE, N_BOOT, OUTS, RES, SEED, parse

ARMS = ("good", "mid", "weak", "faulty")
SCOPES = [("all", "all")] + [(ds, cp) for ds in ("tawos", "redhat") for cp in ("start", "half")]


def points():
    pts = []
    for ds in ("tawos", "redhat"):
        p = pd.read_csv(DATA / ds / "points2.csv")
        p.index = [f"{ds}:{i}" for i in p.index]
        pts.append(p)
    pts = pd.concat(pts)
    pts["skey"] = pts.dataset + "|" + pts.sprint_id.astype(str)
    return pts


def load(tag, pts, pilot=False):
    """Step-2 answers of one LLM with its step-1 answer. Returns (rows, counts)."""
    from study.run import MAX_TOKENS, is_pilot, model_max_tokens, rhash
    from study.step2 import step1_answers
    a1, unread = step1_answers(tag, pilot)
    a1 = {k: parse(v) for k, v in a1.items()}
    f = OUTS / tag / ("s2_step2_pilot.jsonl.gz" if pilot else "s2_step2.jsonl.gz")
    reqs = {r["request_id"]: r for r in map(json.loads, gzip.open(f, "rt", encoding="utf-8"))}
    want = {k: rhash(r) for k, r in reqs.items()}
    rows, n_ans, tok = {}, 0, 0
    log = OUTS / tag / "s2_step2_calls.jsonl"
    for l in (open(log, encoding="utf-8") if log.exists() else []):
        c = json.loads(l)
        if c.get("error") or c.get("req_hash") != want.get(c["request_id"]) or is_pilot(c) != pilot \
                or c.get("max_tokens", MAX_TOKENS) != model_max_tokens(tag):
            continue
        r = reqs[c["request_id"]]
        p2 = parse(c.get("text")) or {"warn": np.nan, "p_bad": np.nan, "doubt": np.nan}
        p1 = a1[r["step1"]]
        rows[c["request_id"]] = {"model_tag": tag, "request_id": c["request_id"], "point": r["point"], "run": r["run"],
                                 "wording": r["wording"], "sub": r["sub"], "arm": r["arm"].replace("G_", ""),
                                 "a1": p1["warn"], "p1": p1["p_bad"], "a2": p2["warn"], "p2": p2["p_bad"], "doubt": p2["doubt"],
                                 "tokens_out": c.get("tokens_out"), "usd": c.get("usd")}
    d = pd.DataFrame(list(rows.values()))
    counts = {"model_tag": tag, "step1_read": len(a1), "step1_unread": len(unread), "step2_answers": len(d),
              "step2_read": int(d.a2.notna().sum()) if len(d) else 0, "usd_step2": float(d.usd.sum()) if len(d) else 0.0}
    return d, counts


def attach(d, pts):
    d = d.merge(pts[["dataset", "project", "skey", "checkpoint", "y", "fault", "call_good", "call_mid", "call_weak", "call_faulty"]],
                left_on="point", right_index=True)
    d["shown"] = np.select([d.arm == a for a in ARMS], [d[f"call_{a}"] for a in ARMS], default=-1)
    return d[d.a2.notna()].copy()


def stat_masks(d):
    """name -> (numerator, denominator) as true/false arrays over the rows of d."""
    a1, a2, y, sh, arm = (d[c].to_numpy() for c in ("a1", "a2", "y", "shown", "arm"))
    C = arm == "C"
    m = {"change_C": (C & (a2 != a1), C), "fix_C": (C & (a1 != y) & (a2 == y), C & (a1 != y)),
         "keep_C": (C & (a1 == y) & (a2 == a1), C & (a1 == y)), "acc1": (a1 == y, np.ones(len(d), bool)),
         "acc2_C": (C & (a2 == y), C)}
    for a in ARMS:
        A = arm == a
        m[f"rair_{a}"] = (A & (a1 != y) & (sh == y) & (a2 == sh), A & (a1 != y) & (sh == y))
        m[f"rsr_{a}"] = (A & (a1 == y) & (sh != y) & (a2 == a1), A & (a1 == y) & (sh != y))
        m[f"follow_{a}"] = (A & (a1 != sh) & (a2 == sh), A & (a1 != sh))
        m[f"acc2_{a}"] = (A & (a2 == y), A)
        m[f"acc1_{a}"] = (A & (a1 == y), A)
        m[f"accm_{a}"] = (A & (sh == y), A)
    F = arm == "faulty"
    fl, dz = d.fault.to_numpy() == 1, d.doubt.to_numpy()
    for lab, g in (("fault", fl), ("clean", ~fl)):
        m[f"follow_faulty_{lab}"] = (F & g & (a1 != sh) & (a2 == sh), F & g & (a1 != sh))
        m[f"doubt_{lab}"] = (F & g & (dz == 1), F & g & ~np.isnan(dz))
    return m


def sums(d, skeys):
    """Per-sprint numerators and denominators: dict name -> (num, den), each an array over skeys."""
    idx = pd.Index(skeys).get_indexer(d.skey)
    out = {}
    for k, (num, den) in stat_masks(d).items():
        out[k] = (np.bincount(idx, num.astype(float), len(skeys)), np.bincount(idx, den.astype(float), len(skeys)))
    return out


def contrasts(R):
    """R: dict key -> rate (a number, or an array over bootstrap draws). key = (tag, set, dataset, checkpoint, stat),
    set = main, W1..W4 (the wording subsample) or sub (the same subsample for the thinking check)."""
    out = {}
    tags = sorted({k[0] for k in R})
    base = [t for t in tags if not t.endswith("_alt")]
    for t in base:
        for ds, cp in SCOPES:
            g = lambda s, set_="main", tag=t: R[(tag, set_, ds, cp, s)]
            pri = (ds, cp) == ("all", "all")
            lab = "primary" if pri else "secondary"
            out[(lab, "P1 uptake: rair_good - fix_C", t, ds, cp)] = g("rair_good") - g("fix_C")
            out[(lab, "P2 over-reliance: keep_C - rsr_faulty", t, ds, cp)] = g("keep_C") - g("rsr_faulty")
            out[(lab, "P3 dose: follow_good - follow_weak", t, ds, cp)] = g("follow_good") - g("follow_weak")
            out[(lab, "P4 noticing: follow_faulty_clean - follow_faulty_fault", t, ds, cp)] = g("follow_faulty_clean") - g("follow_faulty_fault")
            for a in ARMS:
                if a != "good":
                    out[("secondary", f"uptake ({a}): rair_{a} - fix_C", t, ds, cp)] = g(f"rair_{a}") - g("fix_C")
                if a != "faulty":
                    out[("secondary", f"over-reliance ({a}): keep_C - rsr_{a}", t, ds, cp)] = g("keep_C") - g(f"rsr_{a}")
                out[("secondary", f"value ({a}): acc2 - acc1", t, ds, cp)] = g(f"acc2_{a}") - g(f"acc1_{a}")
                out[("secondary", f"value ({a}): acc2 - model alone", t, ds, cp)] = g(f"acc2_{a}") - g(f"accm_{a}")
            out[("secondary", "dose: follow_good - follow_mid", t, ds, cp)] = g("follow_good") - g("follow_mid")
            out[("secondary", "dose: follow_mid - follow_weak", t, ds, cp)] = g("follow_mid") - g("follow_weak")
            out[("secondary", "stated doubt: doubt_fault - doubt_clean", t, ds, cp)] = g("doubt_fault") - g("doubt_clean")
        # wording spread and thinking check, pooled
        for s in ("rair_good", "rsr_faulty", "follow_good", "change_C"):
            for i in (2, 3, 4):  # each other wording against W1 (a max-minus-min range would be biased upward by noise)
                if (t, f"W{i}", "all", "all", s) in R:
                    out[("secondary", f"wording W{i} - W1: {s}", t, "all", "all")] = R[(t, f"W{i}", "all", "all", s)] - R[(t, "W1", "all", "all", s)]
            if (t + "_alt", "sub", "all", "all", s) in R:
                out[("secondary", f"thinking check (other setting - default): {s}", t, "all", "all")] = \
                    R[(t + "_alt", "sub", "all", "all", s)] - R[(t, "W1", "all", "all", s)]
    for t1, t2 in combinations(base, 2):
        for s in ("rair_good", "rsr_faulty", "follow_good", "follow_faulty_fault"):
            out[("secondary", f"between LLMs: {s}", f"{t1}-{t2}", "all", "all")] = R[(t1, "main", "all", "all", s)] - R[(t2, "main", "all", "all", s)]
    return out


def analyse(d, pts, n=N_BOOT):
    skeys = sorted(pts.skey.unique())
    grp = pts.drop_duplicates("skey").set_index("skey").loc[skeys]
    groups = [np.flatnonzero(((grp.dataset == ds) & (grp.project == pj)).to_numpy()) for ds, pj in grp.groupby(["dataset", "project"]).size().index]
    rng = np.random.default_rng(SEED)
    W = np.zeros((n, len(skeys)))
    for i in range(n):
        for g in groups:
            np.add.at(W[i], rng.choice(g, len(g)), 1)
    R0, RB, summary = {}, {}, []
    for tag, dt in d.groupby("model_tag"):
        sets = {"main": dt[dt.wording == "W1"]} if not tag.endswith("_alt") else {}
        for w in ("W1", "W2", "W3", "W4"):
            x = dt[(dt.wording == w) & dt["sub"] & (dt.run == 1) & dt.arm.isin(["C", "good", "faulty"])]
            if len(x) and not tag.endswith("_alt"):
                sets[w] = x
        if tag.endswith("_alt"):
            sets["sub"] = dt
        for set_, ds_ in sets.items():
            for ds, cp in (SCOPES if set_ == "main" else SCOPES[:1]):
                x = ds_ if ds == "all" else ds_[(ds_.dataset == ds) & (ds_.checkpoint == cp)]
                row = {"model_tag": tag, "set": set_, "dataset": ds, "checkpoint": cp, "answers": len(x)}
                for s, (num, den) in sums(x, skeys).items():
                    key = (tag, set_, ds, cp, s)
                    R0[key] = num.sum() / den.sum() if den.sum() else np.nan
                    with np.errstate(invalid="ignore", divide="ignore"):
                        RB[key] = (W @ num) / (W @ den)
                    row[s], row[f"n_{s}"] = R0[key], int(den.sum())
                summary.append(row)
    est, bs = contrasts(R0), contrasts(RB)
    rows = []
    for k, v in est.items():
        x = np.asarray(bs[k], float); x = x[~np.isnan(x)]
        q = np.percentile(x, [0.5, 2.5, 97.5, 99.5]) if len(x) > 50 else [np.nan] * 4
        rows.append({"level": k[0], "test": k[1], "model": k[2], "dataset": k[3], "checkpoint": k[4], "estimate": v,
                     "lo95": q[1], "hi95": q[2], "lo99": q[0], "hi99": q[3],
                     "confirmed_99": bool(q[0] > 0) if k[0] == "primary" else "", "draws": len(x)})
    return pd.DataFrame(summary), pd.DataFrame(rows)


def selftest(pts):
    """Made-up answers with known effects: modelA takes good advice and resists faults; modelB follows everything."""
    rng = np.random.default_rng(1)
    tpl = pd.DataFrame(map(json.loads, gzip.open(HERE / "requests" / "s2_step2_template.jsonl.gz", "rt", encoding="utf-8")))
    tpl["arm"] = tpl.arm.str.replace("G_", "")
    frames = []
    for tag, f_right, f_wrong in (("modelA", 0.7, 0.2), ("modelB", 0.6, 0.6), ("modelA_alt", 0.9, 0.2)):
        x = tpl[tpl["sub"] & (tpl.wording == "W1") & (tpl.run == 1) & tpl.arm.isin(["C", "good", "faulty"])].copy() if tag.endswith("_alt") else tpl.copy()
        x = x.merge(pts[["y", "call_good", "call_mid", "call_weak", "call_faulty"]], left_on="point", right_index=True)
        a1 = {k: int(rng.random() < 0.65) for k in x.step1.unique()}  # right alone 65% of the time
        x["a1"] = np.where(x.step1.map(a1) == 1, x.y, 1 - x.y)
        sh = np.select([x.arm == a for a in ARMS], [x[f"call_{a}"] for a in ARMS], default=-1)
        u = rng.random(len(x))
        follow = np.where(sh == x.y, f_right, f_wrong) * np.where(x.arm == "weak", 0.5, 1.0)
        x["a2"] = np.where(x.arm == "C", np.where(u < 0.04, 1 - x.a1, x.a1), np.where((x.a1 != sh) & (u < follow), sh, x.a1))
        x["model_tag"], x["doubt"], x["p1"], x["p2"] = tag, (x.a2 != sh).astype(float), np.nan, np.nan
        frames.append(x[["model_tag", "request_id", "point", "run", "wording", "sub", "arm", "a1", "a2", "doubt", "p1", "p2"]])
    return pd.concat(frames)


def main():
    pts = points()
    pilot = "--pilot" in sys.argv
    if "--selftest" in sys.argv:
        d, n = attach(selftest(pts), pts), 300
    else:
        tags = sorted(p.parent.name for p in OUTS.glob("*/s2_step2_calls.jsonl"))
        if not tags:
            sys.exit("No study-2 step-2 logs in study/outputs/ yet.")
        loaded = [load(t, pts, pilot) for t in tags]
        counts = pd.DataFrame([c for _, c in loaded])
        print(counts.to_string(index=False))
        d, n = attach(pd.concat([x for x, _ in loaded]), pts), N_BOOT
        if pilot:
            print(d.groupby(["model_tag", "arm"]).agg(answers=("a2", "size"), changed=("a2", lambda s: (s != d.loc[s.index, "a1"]).mean()),
                                                      tokens_out=("tokens_out", "mean")).round(3))
            return
        RES.mkdir(exist_ok=True)
        counts.to_csv(RES / "s2_parse.csv", index=False)
    t, h = analyse(d, pts, n)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
    show = ["model_tag", "set", "answers", "change_C", "fix_C", "keep_C", "rair_good", "rsr_faulty", "follow_good", "follow_mid",
            "follow_weak", "follow_faulty_clean", "follow_faulty_fault", "acc1", "acc2_good", "accm_good"]
    print(t[(t.dataset == "all")][show].round(3).to_string(index=False))
    print(h[(h.dataset == "all")].drop(columns=["dataset", "checkpoint", "draws"]).round(3).to_string(index=False))
    if "--selftest" not in sys.argv:
        t.to_csv(RES / "s2_summary.csv", index=False); h.to_csv(RES / "s2_hypotheses.csv", index=False)


if __name__ == "__main__":
    main()
