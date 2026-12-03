"""Step 11 runner: sends every request to one LLM and logs every call. Run on the laptop with your own API keys.

Uses only the Python standard library, so nothing needs installing. Keys are read from environment variables
and never written to any file:
  STUDY_ANTHROPIC_KEY, STUDY_OPENAI_KEY, STUDY_GEMINI_KEY, STUDY_OPENROUTER_KEY
(own names on purpose: if ANTHROPIC_API_KEY is set, Claude Code bills that key instead of the Max plan).

Models are listed in study/models.json (tag, vendor, exact model id, temperature, prices). Check each id with
--list first: vendors rename models, and the id must match the vendor's own list.

    python -m study.run --list anthropic                 show the model ids your key can use
    python -m study.run --model opus --pilot             pilot: 20 boards per dataset x 4 arms, run 1 (160 calls)
    python -m study.run --model opus                     the full grid for that model (10,800 calls)
    python -m study.run --model opus --set probe         the memory probe (200 calls)
    python -m study.run --model opus --set variant       the prompt-wording check (800 calls)
    python -m study.run --model opus --max-usd 40        stop when the estimated spend passes 40 dollars

Safe to stop and restart: requests already answered are skipped. Every call is written to
study/outputs/<tag>/calls.jsonl (probe: probe_calls.jsonl): request id, the exact model id the vendor reports, time, seconds, input and
output tokens, the raw text, and any error. Nothing is parsed or scored here (that is study/score.py).
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import random
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
SETS = {"main": (HERE / "requests" / "requests.jsonl.gz", "calls.jsonl"),
        "probe": (HERE / "requests" / "probe.jsonl.gz", "probe_calls.jsonl"),
        "variant": (HERE / "requests" / "variant.jsonl.gz", "variant_calls.jsonl")}
OUTS = HERE / "outputs"
MAX_TOKENS = 500
PILOT_BOARDS = 20  # per dataset
PILOT_SEED = 7
KEYS = {"anthropic": "STUDY_ANTHROPIC_KEY", "openai": "STUDY_OPENAI_KEY", "google": "STUDY_GEMINI_KEY",
        "openrouter": "STUDY_OPENROUTER_KEY"}


def key(vendor):
    k = os.environ.get(KEYS[vendor])
    if not k:
        sys.exit(f"Set {KEYS[vendor]} first (see agent-journal/README.md, step 4).")
    return k


def post(url, headers, body, timeout=180):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"content-type": "application/json", **headers})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def get(url, headers):
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as r:
        return json.loads(r.read().decode())


def call(m, system, user):
    """One request. Returns (text, model id reported, input tokens, output tokens)."""
    v, mid, temp = m["vendor"], m["id"], m.get("temperature")
    if v == "anthropic":
        body = {"model": mid, "max_tokens": MAX_TOKENS, "system": system, "messages": [{"role": "user", "content": user}]}
        if temp is not None:
            body["temperature"] = temp
        r = post("https://api.anthropic.com/v1/messages", {"x-api-key": key(v), "anthropic-version": "2023-06-01"}, body)
        text = "".join(c.get("text", "") for c in r.get("content", []) if c.get("type") == "text")
        return text, r.get("model"), r["usage"]["input_tokens"], r["usage"]["output_tokens"]
    if v in ("openai", "openrouter"):
        url = "https://api.openai.com/v1/chat/completions" if v == "openai" else "https://openrouter.ai/api/v1/chat/completions"
        body = {"model": mid, "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "max_completion_tokens" if v == "openai" else "max_tokens": MAX_TOKENS * (8 if m.get("reasoning") else 1)}
        if temp is not None:
            body["temperature"] = temp
        r = post(url, {"authorization": f"Bearer {key(v)}"}, body)
        u = r.get("usage", {})
        return r["choices"][0]["message"].get("content") or "", r.get("model"), u.get("prompt_tokens"), u.get("completion_tokens")
    if v == "google":
        body = {"systemInstruction": {"parts": [{"text": system}]}, "contents": [{"role": "user", "parts": [{"text": user}]}],
                "generationConfig": {"maxOutputTokens": MAX_TOKENS * (8 if m.get("reasoning") else 1)}}
        if temp is not None:
            body["generationConfig"]["temperature"] = temp
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{mid}:generateContent"
        r = post(url, {"x-goog-api-key": key(v)}, body)
        parts = r.get("candidates", [{}])[0].get("content", {}).get("parts", [])
        u = r.get("usageMetadata", {})
        return "".join(p.get("text", "") for p in parts if not p.get("thought")), r.get("modelVersion", mid), \
            u.get("promptTokenCount"), (u.get("candidatesTokenCount") or 0) + (u.get("thoughtsTokenCount") or 0)
    raise ValueError(v)


def list_models(vendor):
    k = key(vendor)
    if vendor == "anthropic":
        r = get("https://api.anthropic.com/v1/models?limit=100", {"x-api-key": k, "anthropic-version": "2023-06-01"})
        ids = [x["id"] for x in r["data"]]
    elif vendor == "openai":
        ids = sorted(x["id"] for x in get("https://api.openai.com/v1/models", {"authorization": f"Bearer {k}"})["data"])
    elif vendor == "openrouter":
        ids = sorted(x["id"] for x in get("https://openrouter.ai/api/v1/models", {"authorization": f"Bearer {k}"})["data"])
    else:
        ids = [x["name"].split("/")[-1] for x in get("https://generativelanguage.googleapis.com/v1beta/models?pageSize=200",
                                                     {"x-goog-api-key": k})["models"]]
    print("\n".join(ids))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model"); ap.add_argument("--list"); ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--max-usd", type=float, default=None); ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--set", choices=sorted(SETS), default="main")
    a = ap.parse_args()
    if a.list:
        return list_models(a.list)
    models = {m["tag"]: m for m in json.loads((HERE / "models.json").read_text())["models"]}
    if a.model not in models:
        sys.exit(f"--model must be one of {sorted(models)}")
    m = models[a.model]
    if "CONFIRM" in m["id"]:
        sys.exit(f"Set the exact model id for {a.model} in study/models.json first (python -m study.run --list {m['vendor']}).")
    req_file, log_name = SETS[a.set]
    reqs = [json.loads(l) for l in gzip.open(req_file, "rt", encoding="utf-8")]
    if a.pilot and a.set == "main":
        keep = set()
        for ds in sorted({r["dataset"] for r in reqs}):
            boards = sorted({r["board_id"] for r in reqs if r["dataset"] == ds})
            keep |= set(random.Random(PILOT_SEED).sample(boards, PILOT_BOARDS))
        reqs = [r for r in reqs if r["run"] == 1 and r["board_id"] in keep]
    out = OUTS / a.model; out.mkdir(parents=True, exist_ok=True)
    log = out / log_name
    done = set()
    spent = 0.0
    if log.exists():
        for l in open(log):
            c = json.loads(l)
            if not c.get("error"):
                done.add(c["request_id"])
            spent += c.get("usd") or 0.0
    todo = [r for r in reqs if r["request_id"] not in done]
    print(f"{a.model}: {len(reqs)} requests, {len(done & {r['request_id'] for r in reqs})} already done, "
          f"{len(todo)} to send. Spent so far (estimate): ${spent:.2f}", flush=True)
    lock = threading.Lock()
    state = {"spent": spent, "n": 0, "stop": False}

    def one(r):
        if state["stop"]:
            return
        rec = {"request_id": r["request_id"], "model_tag": a.model, "model_requested": m["id"],
               "time": datetime.now(timezone.utc).isoformat()}
        t0 = time.time()
        for attempt in range(6):
            try:
                text, reported, tin, tout = call(m, r["system"], r["user"])
                usd = ((tin or 0) * m["usd_in"] + (tout or 0) * m["usd_out"]) / 1e6
                rec.update(model_reported=reported, seconds=round(time.time() - t0, 2), tokens_in=tin, tokens_out=tout,
                           usd=round(usd, 6), text=text, error=None, attempts=attempt + 1)
                break
            except urllib.error.HTTPError as e:
                msg = e.read().decode(errors="replace")[:500]
                if e.code in (429, 500, 502, 503, 504, 529) and attempt < 5:
                    time.sleep(min(60, 2 ** attempt * 3)); continue
                rec.update(error=f"HTTP {e.code}: {msg}", attempts=attempt + 1); break
            except Exception as e:  # network trouble: retry, then log
                if attempt < 5:
                    time.sleep(2 ** attempt * 3); continue
                rec.update(error=f"{type(e).__name__}: {e}", attempts=attempt + 1)
        with lock:
            with open(log, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            state["spent"] += rec.get("usd") or 0.0; state["n"] += 1
            if state["n"] % 50 == 0:
                print(f"  {state['n']}/{len(todo)} sent, about ${state['spent']:.2f}", flush=True)
            if a.max_usd is not None and state["spent"] >= a.max_usd:
                state["stop"] = True

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(one, todo))
    errs = sum(1 for l in open(log) if json.loads(l).get("error"))
    print(f"Finished. Calls logged: {sum(1 for _ in open(log))}, with errors: {errs}. "
          f"Spent (estimate): ${state['spent']:.2f}." + (" Stopped at the spending cap." if state["stop"] else ""))


if __name__ == "__main__":
    main()
