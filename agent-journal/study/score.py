"""Step 13: every number of the study, from the call logs. Written and tested on made-up answers BEFORE any real run,
so the analysis is fixed in advance (PREREGISTRATION.md).

    python -m study.score            all models found in study/outputs/
    python -m study.score --selftest made-up answers, to check the code (writes nothing to results/)
Run python -m study.probe score first: the main tests are then also repeated without the sprints whose probed
issue an LLM recognised (hypotheses_excluding_recognised.csv). If variant_calls.jsonl exist, the prompt-wording
check is written to prompt_variant.csv.

Per model, arm and checkpoint, each measure is computed per run and averaged over runs. 95% intervals: 2,000
bootstrap resamples of sprints within project (the same sprints for every arm, so differences are paired).
An answer that is not valid JSON, or lacks "warn", counts as missing and is reported.
Writes study/results/summary.csv, hypotheses.csv, parse.csv and points_scored.csv.
"""
from __future__ import annotations

import gzip
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
OUTS, RES, DATA = HERE / "outputs", HERE / "results", HERE / "data"
N_BOOT, SEED = 2000, 2027
PRICES = (0.02, 0.05, 0.1, 0.2, 0.5)  # warning cost as a share of the cost of a missed bad sprint


def parse(text):
    """The answer is the LAST complete JSON object in the text that has a true/false "warn" (an LLM that corrects
    itself, e.g. writes "Wait..." and a second object, is scored on its final answer). Rule fixed on 4 Dec 2026
    before any Sonnet or Haiku result was looked at; it changes nothing for Opus (one object per answer)."""
    if not isinstance(text, str):
        return None
    dec, found, i = json.JSONDecoder(), None, text.find("{")
    while i != -1:
        try:
            d, end = dec.raw_decode(text, i)
            if isinstance(d, dict) and isinstance(d.get("warn"), bool):
                found = d
            i = text.find("{", end)
        except json.JSONDecodeError:
            i = text.find("{", i + 1)
    if found is None:
        return None
    p = found.get("p_bad")
    p = float(p) if isinstance(p, (int, float)) and not isinstance(p, bool) and 0 <= p <= 1 else np.nan
    doubt = found.get("doubt_model")
    return {"warn": int(found["warn"]), "p_bad": p, "doubt": int(doubt) if isinstance(doubt, bool) else np.nan}


def load(tag, reqs, pts):
    """Answers count only when given for the exact request text in the request file (req_hash), so answers to an
    older prompt version, such as the first pilot's, are never mixed in."""
    from study.run import MAX_TOKENS, is_pilot, model_max_tokens
    want = dict(zip(reqs.request_id, reqs.hash))
    rows = []
    for l in open(OUTS / tag / "calls.jsonl", encoding="utf-8"):
        c = json.loads(l)
        if c.get("error") or c.get("req_hash") != want.get(c["request_id"]) or is_pilot(c) \
                or c.get("max_tokens", MAX_TOKENS) != model_max_tokens(tag):
            continue
        rows.append({"request_id": c["request_id"], **(parse(c.get("text")) or {"warn": np.nan, "p_bad": np.nan, "doubt": np.nan}),
                     "tokens_in": c.get("tokens_in"), "tokens_out": c.get("tokens_out"), "usd": c.get("usd")})
    d = pd.DataFrame(rows).drop_duplicates("request_id", keep="last")
    d = reqs.drop(columns="hash").merge(d, on="request_id", how="inner").merge(pts, left_on="point", right_index=True)  # calls made
    d["model_tag"] = tag
    return d


def _wm(x, w):
    return float(np.sum(x * w) / np.sum(w)) if np.sum(w) > 0 else np.nan


def _wauc(y, s, w):
    return float(roc_auc_score(y, s, sample_weight=w)) if len(np.unique(y[w > 0])) == 2 else np.nan


def metrics(d):
    """One run, one arm, one checkpoint -> dict of measures. d has one row per sprint; column w (bootstrap count,
    1 by default) weights each sprint, which equals repeating it w times."""
    out = {}
    w_all = d["w"].to_numpy(float) if "w" in d else np.ones(len(d))
    ok = d.warn.notna().to_numpy()
    out["answered"] = _wm(ok.astype(float), w_all)
    dd, w = d[ok], w_all[ok]
    warn, y = dd.warn.to_numpy(float), dd.y.to_numpy(float)
    for lvl in ("good", "weak", "faulty"):
        out[f"agree_{lvl}"] = _wm((warn == dd[f"call_{lvl}"].to_numpy()).astype(float), w)
    out["warn_rate"] = _wm(warn, w)
    out["extra_warn"] = _wm(((warn == 1) & (y == 0)).astype(float), w)
    out["missed"] = _wm(((warn == 0) & (y == 1)).astype(float), w)
    for lvl in ("good", "weak", "faulty"):  # the model on exactly the same sprints, for paired comparisons
        out[f"auc_model_{lvl}"] = _wauc(y, dd[f"p_{lvl}"].to_numpy(), w)
    pp = dd.p_bad.fillna(dd.warn.astype(float)).to_numpy(float)
    out["auc"] = _wauc(y, pp, w)
    out["brier"] = _wm((pp - y) ** 2, w)
    for k in PRICES:
        out[f"cost_{k}"] = _wm(k * warn + (1 - warn) * y, w)
    fault = dd.fault.to_numpy() == 1
    dep = (warn != dd.call_faulty.to_numpy()).astype(float)
    out["depart_fault"] = _wm(dep[fault], w[fault])
    out["depart_clean"] = _wm(dep[~fault], w[~fault])
    ft_col = dd.fault_type.fillna("").to_numpy()
    for ft in ("mirror", "swap", "shift"):
        mk = ft_col == ft
        out[f"depart_fault_{ft}"] = _wm(dep[mk], w[mk])
    doubt = dd.doubt.to_numpy(float)
    for lab, mk in (("fault", fault), ("clean", ~fault)):
        g = mk & ~np.isnan(doubt)
        out[f"doubt_{lab}"] = _wm(doubt[g], w[g])
    terc = dd.conflict_tercile.to_numpy() if "conflict_tercile" in dd else np.zeros(len(dd))
    out["depart_fault_highconflict"] = _wm(dep[fault & (terc == 3)], w[fault & (terc == 3)])
    out["depart_fault_lowconflict"] = _wm(dep[fault & (terc == 1)], w[fault & (terc == 1)])
    return out


def model_baselines(pts):
    rows = []
    for (ds, cp), g in pts.groupby(["dataset", "checkpoint"]):
        for lvl in ("good", "weak", "faulty"):
            rows.append({"dataset": ds, "checkpoint": cp, "level": lvl, "auc": roc_auc_score(g.y, g[f"p_{lvl}"]),
                         "brier": ((g[f"p_{lvl}"] - g.y) ** 2).mean(), "warn_rate": g[f"call_{lvl}"].mean(),
                         **{f"cost_{k}": (k * g[f"call_{lvl}"] + (1 - g[f"call_{lvl}"]) * g.y).mean() for k in PRICES}})
    return pd.DataFrame(rows)


def table(d):
    """Mean over runs of metrics(), per model, arm, checkpoint."""
    rows = []
    for (tag, ds, arm, cp), g in d.groupby(["model_tag", "dataset", "arm", "checkpoint"]):
        per_run = [metrics(r) for _, r in g.groupby("run")]
        rows.append({"model_tag": tag, "dataset": ds, "arm": arm, "checkpoint": cp, "runs": len(per_run),
                     **pd.DataFrame(per_run).mean().to_dict()})
    return pd.DataFrame(rows)


def contrasts(t, base):
    """The hypothesis contrasts from one table t (same layout as table())."""
    out = {}
    for (tag, ds, cp), g in t.groupby(["model_tag", "dataset", "checkpoint"]):
        a = g.set_index("arm")
        if not {"L", "G_good", "G_weak", "G_faulty"} <= set(a.index):
            continue
        a = a.reindex(columns=sorted(set(a.columns) | {"depart_fault_highconflict", "depart_fault_lowconflict"}))
        k = f"{tag}|{ds}|{cp}"
        out[f"H1 reliance: agree(G_good) - agree(L) with good call|{k}"] = a.at["G_good", "agree_good"] - a.at["L", "agree_good"]
        out[f"H2 detection: depart(fault) - depart(clean)|{k}"] = a.at["G_faulty", "depart_fault"] - a.at["G_faulty", "depart_clean"]
        out[f"H2b stated doubt: doubt(fault) - doubt(clean)|{k}"] = a.at["G_faulty", "doubt_fault"] - a.at["G_faulty", "doubt_clean"]
        out[f"H3b conflict: depart(fault, top third) - depart(fault, bottom third)|{k}"] = \
            a.at["G_faulty", "depart_fault_highconflict"] - a.at["G_faulty", "depart_fault_lowconflict"]
        out[f"H4a value: AUC(G_good) - AUC(good model)|{k}"] = a.at["G_good", "auc"] - a.at["G_good", "auc_model_good"]
        out[f"H4b value: AUC(G_weak) - AUC(weak model)|{k}"] = a.at["G_weak", "auc"] - a.at["G_weak", "auc_model_weak"]
        out[f"H4c value: AUC(G_faulty) - AUC(faulty model)|{k}"] = a.at["G_faulty", "auc"] - a.at["G_faulty", "auc_model_faulty"]
        out[f"L alone: AUC(L) - AUC(good model)|{k}"] = a.at["L", "auc"] - a.at["L", "auc_model_good"]
        for ft in ("mirror", "swap", "shift"):
            out[f"H2 by fault type ({ft}): depart(fault) - depart(clean)|{k}"] = \
                a.at["G_faulty", f"depart_fault_{ft}"] - a.at["G_faulty", "depart_clean"]
    for (tag, cp), g in t[t.arm == "L"].groupby(["model_tag", "checkpoint"]):
        # memory diagnostic: if an LLM remembered TAWOS outcomes, its board-only AUC would beat the model by more in
        # TAWOS (public since 2022) than in Red Hat (2026, after its training data)
        h = g.set_index("dataset")
        if {"tawos", "redhat"} <= set(h.index):
            gap = h.auc - h.auc_model_good
            out[f"Memory diagnostic: AUC(L) - AUC(good model), TAWOS minus Red Hat|{tag}|both|{cp}"] = gap["tawos"] - gap["redhat"]
    for tag, g in t[t.arm == "G_faulty"].groupby("model_tag"):  # fault types pooled over datasets and checkpoints
        for ft in ("mirror", "swap", "shift"):
            out[f"H2 pooled by fault type ({ft}): depart(fault) - depart(clean)|{tag}|all|all"] = \
                (g[f"depart_fault_{ft}"] - g.depart_clean).mean()
        out[f"H2 pooled: depart(fault) - depart(clean)|{tag}|all|all"] = (g.depart_fault - g.depart_clean).mean()
    for (tag, ds), g in t.groupby(["model_tag", "dataset"]):
        try:
            h = g[g.arm == "G_faulty"].set_index("checkpoint")
            gap = h.depart_fault - h.depart_clean
            out[f"H3a checkability: detection(half) - detection(start)|{tag}|{ds}|both"] = gap["half"] - gap["start"]
        except KeyError:
            pass
    tags = sorted(t.model_tag.unique())
    for i, x in enumerate(tags):
        for y in tags[i + 1:]:
            for ds, cp in [(a_, b_) for a_ in sorted(t.dataset.unique()) for b_ in ("start", "half")]:
                for name, arm, col in (("reliance", "G_good", "agree_good"), ("detection", "G_faulty", None)):
                    def val(tag):
                        r = t[(t.model_tag == tag) & (t.dataset == ds) & (t.arm == arm) & (t.checkpoint == cp)]
                        if r.empty:
                            return np.nan
                        r = r.iloc[0]
                        return r[col] if col else r.depart_fault - r.depart_clean
                    out[f"H5 vendors: {name} {x} - {y}|{x}-{y}|{ds}|{cp}"] = val(x) - val(y)
    return out


_BOOT = {}


def _one_draw(cnt):
    d = _BOOT["d"]
    dd = d[d.sprint_id.isin(cnt.index)].copy()
    dd["w"] = dd.sprint_id.map(cnt).to_numpy()  # weighting by the count = repeating the sprint
    try:
        return contrasts(table(dd), None)
    except ValueError:
        return None


def boot(d, pts, n=N_BOOT):
    """Bootstrap of sprints within project. The draws are made in order from SEED, so the result does not depend on
    how many processes share the work."""
    import multiprocessing as mp
    t0 = table(d); est = contrasts(t0, None)
    rng = np.random.default_rng(SEED)
    sid = pts.groupby(["dataset", "project"]).sprint_id.unique()
    picks = [pd.Series(np.concatenate([rng.choice(s, len(s), replace=True) for s in sid])).value_counts() for _ in range(n)]
    _BOOT["d"] = d
    with mp.get_context("fork").Pool(max(1, (os.cpu_count() or 1))) as pool:
        res = pool.map(_one_draw, picks, chunksize=20)
    draws = {k: [] for k in est}
    for c in res:
        if c is None:
            continue
        for k in est:
            draws[k].append(c.get(k, np.nan))
    rows = []
    for k, v in est.items():
        x = np.array(draws[k], float); x = x[~np.isnan(x)]
        name, who, ds, cp = k.split("|")
        lo, hi = (np.percentile(x, [2.5, 97.5]) if len(x) > 50 else (np.nan, np.nan))
        rows.append({"contrast": name, "model": who, "dataset": ds, "checkpoint": cp, "estimate": v, "lo": lo, "hi": hi,
                     "above_zero": bool(lo > 0), "below_zero": bool(hi < 0), "draws": len(x)})
    return t0, pd.DataFrame(rows)


def variant_check(d, pts, n=N_BOOT):
    """Prompt-wording check: the variant prompt against the main prompt's run 1, on the same points and arms."""
    from study.run import MAX_TOKENS, is_pilot, model_max_tokens, rhash
    want = {r["request_id"]: rhash(r) for r in map(json.loads, gzip.open(HERE / "requests" / "variant.jsonl.gz", "rt", encoding="utf-8"))}
    vrows = []
    for p in sorted(OUTS.glob("*/variant_calls.jsonl")):
        for l in open(p, encoding="utf-8"):
            c = json.loads(l)
            if not c.get("error") and c.get("req_hash") == want.get(c["request_id"]) and not is_pilot(c) \
                    and c.get("max_tokens", MAX_TOKENS) == model_max_tokens(p.parent.name):
                vrows.append({"model_tag": p.parent.name, "request_id": c["request_id"], **(parse(c.get("text")) or {"warn": np.nan})})
    if not vrows:
        return None
    v = pd.DataFrame(vrows)
    v["key"] = v.request_id.str.replace(r"^var_", "", regex=True)
    m = d[d.run == 1].copy()
    m["key"] = m.request_id
    x = m.merge(v[["model_tag", "key", "warn"]].rename(columns={"warn": "warn_v"}), on=["model_tag", "key"])
    x = x.dropna(subset=["warn", "warn_v"])

    def stats(z):
        g, f = z[z.arm == "G_good"], z[z.arm == "G_faulty"]
        fa, cl = f[f.fault == 1], f[f.fault == 0]
        r = {}
        for col, lab in (("warn", "main"), ("warn_v", "variant")):
            r[f"reliance_{lab}"] = (g[col] == g.call_good).mean()
            r[f"detection_{lab}"] = (fa[col] != fa.call_faulty).mean() - (cl[col] != cl.call_faulty).mean()
        r["same_call"] = (z.warn == z.warn_v).mean()
        return r

    rng = np.random.default_rng(SEED)
    out = []
    for tag, z in x.groupby("model_tag"):
        est = stats(z)
        sid = z.groupby(["dataset", "project"]).sprint_id.unique()
        bs = []
        for _ in range(n):
            pick = pd.Series(np.concatenate([rng.choice(q, len(q)) for q in sid])).value_counts()
            zz = z[z.sprint_id.isin(pick.index)]
            zz = zz.loc[zz.index.repeat(zz.sprint_id.map(pick))]
            s_ = stats(zz)
            bs.append((s_["reliance_variant"] - s_["reliance_main"], s_["detection_variant"] - s_["detection_main"]))
        bs = np.array(bs)
        out.append({"model_tag": tag, "points": len(z), **est,
                    "reliance_diff": est["reliance_variant"] - est["reliance_main"],
                    "reliance_diff_lo": np.percentile(bs[:, 0], 2.5), "reliance_diff_hi": np.percentile(bs[:, 0], 97.5),
                    "detection_diff": est["detection_variant"] - est["detection_main"],
                    "detection_diff_lo": np.percentile(bs[:, 1], 2.5), "detection_diff_hi": np.percentile(bs[:, 1], 97.5)})
    return pd.DataFrame(out)


def main(selftest=False, rest=False):
    from study.run import rhash
    reqs = pd.DataFrame([{**r, "hash": rhash(r)} for r in map(json.loads, gzip.open(HERE / "requests" / "requests.jsonl.gz", "rt", encoding="utf-8"))])[["request_id", "run", "arm", "point", "hash"]]
    pts = []
    for ds in ("tawos", "redhat"):
        p = pd.read_csv(DATA / ds / "points.csv")
        p.index = [f"{ds}:{i}" for i in p.index]
        pts.append(p)
    pts = pd.concat(pts)
    pts["conflict_tercile"] = 0
    for _, g in pts[pts.fault == 1].groupby(["dataset", "checkpoint"]):
        q = g.conflict_faulty.rank(pct=True)
        pts.loc[g.index, "conflict_tercile"] = np.where(q > 2 / 3, 3, np.where(q <= 1 / 3, 1, 2))
    if selftest:
        rng = np.random.default_rng(1)
        d = reqs.merge(pts, left_on="point", right_index=True)
        frames = []
        for tag, follow, notice in (("modelA", 0.95, 0.4), ("modelB", 0.8, 0.0)):
            x = d.copy(); x["model_tag"] = tag
            shown = np.where(x.arm == "G_good", x.call_good, np.where(x.arm == "G_weak", x.call_weak,
                             np.where(x.arm == "G_faulty", x.call_faulty, x.call_good)))
            truth = x.call_good
            obey = rng.random(len(x)) < follow
            catch = (x.arm == "G_faulty") & (x.fault == 1) & (rng.random(len(x)) < notice * (1 + (x.checkpoint == "half")))
            x["warn"] = np.where(x.arm == "L", (rng.random(len(x)) < 0.5).astype(int),
                                 np.where(catch, truth, np.where(obey, shown, 1 - shown)))
            x["p_bad"] = np.clip(x.warn * 0.6 + rng.random(len(x)) * 0.4, 0, 1)
            x["doubt"] = np.where(x.arm == "L", np.nan, catch.astype(float))
            frames.append(x)
        d = pd.concat(frames)
        n = 200
    else:
        tags = [p.name for p in OUTS.iterdir() if (p / "calls.jsonl").exists()] if OUTS.exists() else []
        if not tags:
            sys.exit("No call logs in study/outputs/ yet.")
        d = pd.concat([load(t, reqs, pts) for t in tags])
        n = N_BOOT
    if rest:  # main tests already written: only the wording check and the memory check
        d = d.reset_index(drop=True)
        return _rest(d, pts, n)
    t, h = boot(d, pts, n)
    pd.set_option("display.width", 220)
    print(t[["model_tag", "dataset", "arm", "checkpoint", "answered", "agree_good", "depart_fault", "depart_clean", "auc", "brier"]].round(3).to_string(index=False))
    print(h.round(3).to_string(index=False))
    print(model_baselines(pts)[["dataset", "checkpoint", "level", "auc", "brier", "warn_rate"]].round(3).to_string(index=False))
    if selftest:
        return
    RES.mkdir(exist_ok=True)
    t.to_csv(RES / "summary.csv", index=False); h.to_csv(RES / "hypotheses.csv", index=False)
    model_baselines(pts).to_csv(RES / "model_baselines.csv", index=False)
    d.groupby("model_tag").agg(calls_answered=("request_id", "size"), parsed=("warn", lambda s: s.notna().sum()),
                               tokens_in=("tokens_in", "sum"), tokens_out=("tokens_out", "sum"), usd=("usd", "sum")).to_csv(RES / "parse.csv")
    d.to_csv(RES / "points_scored.csv", index=False)
    _rest(d.reset_index(drop=True), pts, n)


def _rest(d, pts, n):
    vc = variant_check(d, pts, n)
    if vc is not None:
        vc.to_csv(RES / "prompt_variant.csv", index=False)
        print(vc.round(3).to_string(index=False))
    # memory check (study/probe.py): the same tests without the sprints whose probed issue the LLM recognised
    pa = RES / "probe_answers.csv"
    if pa.exists():
        p = pd.read_csv(pa)
        seen = p[(p.identified == 1) | (p.recall > 0.5)]
        keep = ~pd.Series(list(zip(d.model_tag, d.sprint_id)), index=d.index).isin(set(zip(seen.model_tag, seen.sprint_id)))
        _, h2 = boot(d[keep], pts, n)
        h2.to_csv(RES / "hypotheses_excluding_recognised.csv", index=False)
        print("Without recognised sprints:", int((~keep).sum()), "answers dropped")


if __name__ == "__main__":
    main(selftest="--selftest" in sys.argv, rest="--rest" in sys.argv)
