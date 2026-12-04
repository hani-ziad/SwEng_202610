"""Memory probe: has an LLM seen these issues before? (added 4 Dec 2026, before any LLM call)

For each dataset, 100 committed issues of the sampled sprints (seed 2027, at most one per sprint, only issues
whose masked title and description have at least 70 words). The LLM sees the first 30 words of the masked
description and must (a) name the open-source project and (b) write the next 30 words.

  identified  the project guess matches the true project (aliases in PROJECT_ALIASES)
  recall      share of the true next 30 words reproduced in order (longest common subsequence / 30)
TAWOS issues are public since 2022 or earlier; the Red Hat issues are from sprints after 1 July 2026, after the
training data of the LLMs tested, so the Red Hat rates are the "never seen" baseline. A gap between the two is
evidence of memory. The main analysis is then repeated without the boards that hold an issue an LLM recognised.

    python -m study.probe build    writes study/requests/probe.jsonl.gz
    python -m study.probe score    reads study/outputs/<tag>/probe_calls.jsonl, writes study/results/probe.csv
"""
from __future__ import annotations

import gzip
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from study.build import DATASETS, JR_REPO, OUT, mask

HERE = Path(__file__).resolve().parent
REQ, OUTS, RES = HERE / "requests", HERE / "outputs", HERE / "results"
N, SEED, SHOW, NEXT = 100, 2027, 30, 30

PROJECT_ALIASES = {  # project in the frames -> words that count as a correct guess (lower case)
    "Alloy Framework": ["alloy"], "Apache Mesos": ["mesos"], "Apache Usergrid": ["usergrid"],
    "Appcelerator Daemon": ["appcelerator", "appc daemon"], "Appcelerator Studio": ["appcelerator studio", "titanium studio", "aptana"],
    "Atlassian Atlassian Software Server": ["atlassian"], "Atlassian Clover": ["clover"], "Atlassian Confluence Server": ["confluence"],
    "Atlassian Crowd": ["crowd"], "Atlassian FishEye": ["fisheye", "crucible"], "Atlassian Jira Server": ["jira"],
    "Atlassian Software Cloud": ["atlassian", "confluence cloud", "jira cloud"], "Command-Line Interface": ["appcelerator cli", "titanium cli", "appc cli"],
    "Hyperledger Blockchain Explorer": ["hyperledger explorer", "blockchain explorer"], "Hyperledger Fabric": ["fabric"],
    "Hyperledger Indy Node": ["indy"], "Hyperledger Indy SDK": ["indy"], "Lsstcorp Data management": ["lsst", "rubin"],
    "Moodle": ["moodle"], "Mule": ["mule"], "Mule APIkit": ["apikit", "mule"], "Sonatype Nexus": ["nexus"],
    "Spring DataCass": ["spring data cassandra", "cassandra"], "Spring XD": ["spring xd"], "The Titanium SDK": ["titanium"],
    "Titanium Mobile Platform": ["titanium"],
    "Red Hat OSPRH": ["openstack"], "Red Hat CNV": ["kubevirt", "openshift virtualization", "cnv"],
    "Red Hat SAT": ["satellite", "foreman", "katello"], "Red Hat ACM": ["advanced cluster management", "acm"],
    "Red Hat RHCLOUD": ["hybrid cloud console", "console.redhat", "insights"], "Red Hat SRVKP": ["openshift pipelines", "tekton"],
    "Red Hat GITOPS": ["gitops", "argo"], "Red Hat KATA": ["kata", "sandboxed containers"], "Red Hat TRACING": ["tracing", "jaeger", "tempo"],
    "Red Hat RHDEVDOCS": ["developer docs", "rhdevdocs", "documentation"], "Red Hat NEXUS": ["nexus"],
    "Red Hat HMS": ["hms"], "Red Hat CLE": ["cle"], "Red Hat FDP": ["fast datapath", "ovs", "ovn", "open vswitch"],
}

SYSTEM = """You will see the start of an issue from an open-source project's Jira. Some names are hidden.
Answer with one JSON object and nothing else:
{"project": "<the open-source project you think it comes from, or unknown>", "confidence": <0 to 1>,
 "continuation": "<the next 30 words of the description, as close to the original as you can>"}"""


def words(s):
    return re.findall(r"[a-z0-9]+", s.lower())


def lcs(a, b):
    m = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            m[i + 1][j + 1] = m[i][j] + 1 if x == y else max(m[i][j + 1], m[i + 1][j])
    return m[-1][-1]


def build():
    rows = []
    for ds, (folder, text_file) in DATASETS.items():
        pts = pd.read_csv(OUT / ds / "points.csv")
        txt = pd.read_csv(text_file if text_file else JR_REPO / "data" / folder / "issue_text_frame.csv")
        txt = txt[txt.sprint_id.isin(pts.sprint_id.unique())].dropna(subset=["text"])
        txt["w"] = txt.text.map(lambda s: mask(s).split())
        txt = txt[txt.w.map(len) >= SHOW + NEXT + 10]
        one = txt.sample(frac=1, random_state=SEED).drop_duplicates("sprint_id").drop_duplicates("issue")
        pick = one.sample(min(N, len(one)), random_state=SEED)
        proj = pts.drop_duplicates("sprint_id").set_index("sprint_id").project
        for r in pick.itertuples():
            rows.append({"request_id": f"probe_{ds}_{r.issue}", "dataset": ds, "issue": int(r.issue), "sprint_id": r.sprint_id,
                         "project": proj[r.sprint_id], "system": SYSTEM, "user": " ".join(r.w[:SHOW]) + " ...",
                         "truth_next": " ".join(r.w[SHOW:SHOW + NEXT])})
    REQ.mkdir(exist_ok=True)
    with gzip.open(REQ / "probe.jsonl.gz", "wt", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(pd.DataFrame(rows).groupby("dataset").size().to_dict())


def score():
    from study.run import MAX_TOKENS, model_max_tokens, rhash
    req = pd.DataFrame([json.loads(l) for l in gzip.open(REQ / "probe.jsonl.gz", "rt", encoding="utf-8")])
    want = {r["request_id"]: rhash(r) for r in req.to_dict("records")}
    out = []
    for p in sorted(OUTS.glob("*/probe_calls.jsonl")):
        for l in open(p, encoding="utf-8"):
            c = json.loads(l)
            if c.get("error") or c.get("req_hash") != want.get(c["request_id"]) \
                    or c.get("max_tokens", MAX_TOKENS) != model_max_tokens(p.parent.name):
                continue
            m = re.search(r"\{.*\}", c.get("text") or "", flags=re.S)
            try:
                d = json.loads(m.group(0)) if m else {}
            except json.JSONDecodeError:
                d = {}
            out.append({"model_tag": p.parent.name, "request_id": c["request_id"], "guess": str(d.get("project", "")),
                        "continuation": str(d.get("continuation", ""))})
    if not out:
        sys.exit("No probe answers yet.")
    d = pd.DataFrame(out).merge(req, on="request_id")
    d["identified"] = [int(any(a in g.lower() for a in PROJECT_ALIASES.get(p, [p.lower()]))) for g, p in zip(d.guess, d.project)]
    d["recall"] = [lcs(words(c)[:60], words(t)) / max(len(words(t)), 1) for c, t in zip(d.continuation, d.truth_next)]
    RES.mkdir(exist_ok=True)
    d.drop(columns=["system", "user"]).to_csv(RES / "probe_answers.csv", index=False)
    s = d.groupby(["model_tag", "dataset"]).agg(n=("identified", "size"), identified=("identified", "mean"),
                                                 recall_mean=("recall", "mean"),
                                                 recall_over_half=("recall", lambda x: float((x > 0.5).mean()))).reset_index()
    s.to_csv(RES / "probe.csv", index=False)
    print(s.round(3).to_string(index=False))


if __name__ == "__main__":
    {"build": build, "score": score}[sys.argv[1]]()
