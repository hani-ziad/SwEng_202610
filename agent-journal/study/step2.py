"""Study 2: builds one LLM's step-2 requests from its own step-1 answers.

Every step-2 request is the step-1 conversation (system prompt, board, the LLM's answer exactly as it gave it) plus
one more user message from the template (study/build2.py). A step-1 answer is used only if it was given to the exact
step-1 request text, is not a pilot answer (unless --pilot), and can be read (a JSON object with a true/false "warn").
Step-1 answers that cannot be read get no step 2; they are counted here and in the results.

    python -m study.step2 --model opus            writes study/outputs/opus/s2_step2.jsonl.gz
    python -m study.step2 --model opus --pilot    the same from pilot answers (s2_step2_pilot.jsonl.gz)
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys

from study.run import HERE, MAX_TOKENS, OUTS, is_pilot, model_max_tokens, rhash

def parse(text):
    """Readable = the text holds a complete JSON object with a true/false "warn" (the rule of study/score.py, kept
    here without numpy so this script runs with plain Python on the laptop)."""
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
    return found


def step1_answers(tag, pilot=False):
    """request_id -> raw text of the valid step-1 answer (the last one logged)."""
    want = {r["request_id"]: rhash(r) for r in map(json.loads, gzip.open(HERE / "requests" / "s2_step1.jsonl.gz", "rt", encoding="utf-8"))}
    log = OUTS / tag / "s2_step1_calls.jsonl"
    if not log.exists():
        sys.exit(f"No step-1 answers for {tag} yet: python -m study.run --model {tag} --set s2a")
    out, unread = {}, set()
    for l in open(log, encoding="utf-8"):
        c = json.loads(l)
        if c.get("error") or c.get("req_hash") != want.get(c["request_id"]) or is_pilot(c) != pilot \
                or c.get("max_tokens", MAX_TOKENS) != model_max_tokens(tag):
            continue
        if parse(c.get("text")) is None:
            unread.add(c["request_id"]); continue
        out[c["request_id"]] = c["text"]; unread.discard(c["request_id"])
    return out, unread - set(out)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--pilot", action="store_true")
    a = ap.parse_args()
    ans, unread = step1_answers(a.model, a.pilot)
    dest = OUTS / a.model / ("s2_step2_pilot.jsonl.gz" if a.pilot else "s2_step2.jsonl.gz")
    n = miss = 0
    with gzip.open(dest, "wt", encoding="utf-8") as f:
        for t in map(json.loads, gzip.open(HERE / "requests" / "s2_step2_template.jsonl.gz", "rt", encoding="utf-8")):
            if t["step1"] not in ans:
                miss += 1; continue
            r = {k: v for k, v in t.items() if k not in ("user", "followup")}
            r["messages"] = [{"role": "user", "content": t["user"]}, {"role": "assistant", "content": ans[t["step1"]]},
                             {"role": "user", "content": t["followup"]}]
            f.write(json.dumps(r, ensure_ascii=False) + "\n"); n += 1
    print(f"{a.model}: {len(ans)} step-1 answers used, {len(unread)} could not be read. Step-2 requests written: {n} "
          f"({miss} left out because their step-1 answer is missing). File: {dest}")


if __name__ == "__main__":
    main()
