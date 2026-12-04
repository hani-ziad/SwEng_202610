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
    python -m study.run --model opus --set s2a --batch   study 2, step 1 (3,600 calls); then python -m study.step2 --model opus
    python -m study.run --model opus --set s2b --batch   study 2, step 2 (15,600 calls, each continues the LLM's own step-1 answer)
    python -m study.run --model opus_alt --set s2a --sub --batch   thinking check (then step2 and --set s2b --sub)
    python -m study.run --model open --set s2a --w1               study 2 slim scope: main grid only (then step2 and --set s2b --w1)
    python -m study.run --model sonnet --batch --key-env FRIEND_ANTHROPIC_KEY   use a key from another account
    python -m study.run --model opus --max-usd 40        stop when the estimated spend passes 40 dollars
    python -m study.run --model opus --batch --max-usd 95   Claude batch mode: half price, answers within 24 hours;
                                                         rerun the same command to keep waiting or to send the rest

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
        "variant": (HERE / "requests" / "variant.jsonl.gz", "variant_calls.jsonl"),
        # study 2 (two-step): s2a = step 1, the same for every LLM; s2b = step 2, built per LLM by study/step2.py
        "s2a": (HERE / "requests" / "s2_step1.jsonl.gz", "s2_step1_calls.jsonl"),
        "s2b": (None, "s2_step2_calls.jsonl")}
OUTS = HERE / "outputs"
MAX_TOKENS = 1000  # raised from 500 after the pilot, where 31 of 160 Opus answers were cut off
PILOT_BOARDS = 20  # per dataset
PILOT_SEED = 7
KEYS = {"anthropic": "STUDY_ANTHROPIC_KEY", "openai": "STUDY_OPENAI_KEY", "google": "STUDY_GEMINI_KEY",
        "openrouter": "STUDY_OPENROUTER_KEY"}


def is_pilot(c):
    """Pilot answers never count for the full grid (plan, rule 1). Calls before this flag existed (Opus, 4 Dec 2026)
    were pilot calls exactly when they were not sent in a batch."""
    return c["pilot"] if "pilot" in c else "batch" not in c


def model_max_tokens(tag):
    """Answer budget of one model: MAX_TOKENS unless models.json gives max_tokens (models that think first)."""
    for m in json.loads((HERE / "models.json").read_text())["models"]:
        if m["tag"] == tag:
            return m.get("max_tokens", MAX_TOKENS)
    return MAX_TOKENS


def rhash(r):
    """Fingerprint of the exact text sent; an answer counts only for the request text it was given."""
    import hashlib
    return hashlib.sha1((r["system"] + "\n" + "\n".join(x["content"] for x in msgs(r))).encode("utf-8")).hexdigest()[:12]


def msgs(r):
    """The conversation of one request: one user message, or (study 2, step 2) user, the LLM's own answer, user."""
    return r.get("messages") or [{"role": "user", "content": r["user"]}]


def chars(r):
    return len(r["system"]) + sum(len(x["content"]) for x in msgs(r))


KEY_ENV = {}  # vendor -> environment variable name given with --key-env (a key from another account)


def key(vendor):
    name = KEY_ENV.get(vendor, KEYS[vendor])
    k = os.environ.get(name)
    if not k:
        sys.exit(f"Set {name} first (see agent-journal/README.md, step 4).")
    return k


def post(url, headers, body, timeout=180):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"content-type": "application/json", **headers})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def get(url, headers):
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as r:
        return json.loads(r.read().decode())


def call(m, system, messages):
    """One request. Returns (text, model id reported, input tokens, output tokens). "extra" in models.json is merged
    into the request body (for example a thinking setting); it is logged with every call."""
    v, mid, temp, extra = m["vendor"], m["id"], m.get("temperature"), m.get("extra") or {}
    if v == "anthropic":
        body = {"model": mid, "max_tokens": m.get("max_tokens", MAX_TOKENS), "system": system, "messages": messages, **extra}
        if temp is not None:
            body["temperature"] = temp
        r = post("https://api.anthropic.com/v1/messages", {"x-api-key": key(v), "anthropic-version": "2023-06-01"}, body)
        text = "".join(c.get("text", "") for c in r.get("content", []) if c.get("type") == "text")
        return text, r.get("model"), r["usage"]["input_tokens"], r["usage"]["output_tokens"]
    if v in ("openai", "openrouter"):
        url = "https://api.openai.com/v1/chat/completions" if v == "openai" else "https://openrouter.ai/api/v1/chat/completions"
        body = {"model": mid, "messages": [{"role": "system", "content": system}, *messages],
                "max_completion_tokens" if v == "openai" else "max_tokens": MAX_TOKENS * (8 if m.get("reasoning") else 1), **extra}
        if temp is not None:
            body["temperature"] = temp
        r = post(url, {"authorization": f"Bearer {key(v)}"}, body)
        u = r.get("usage", {})
        return r["choices"][0]["message"].get("content") or "", r.get("model"), u.get("prompt_tokens"), u.get("completion_tokens")
    if v == "google":
        body = {"systemInstruction": {"parts": [{"text": system}]},
                "contents": [{"role": "model" if x["role"] == "assistant" else "user", "parts": [{"text": x["content"]}]} for x in messages],
                "generationConfig": {"maxOutputTokens": MAX_TOKENS * (8 if m.get("reasoning") else 1), **extra}}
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


BATCH_CHUNK = 4000          # requests per Anthropic batch (limit: 100,000 or 256 MB)
BATCH_DISCOUNT = 0.5        # Anthropic batch price: half the standard rate
EST_OUT_TOKENS = 330        # output tokens per call assumed for --max-usd (Opus pilot 2, 4 Dec 2026: mean 325)
CHARS_PER_TOKEN = 2.3       # request characters per input token (Opus pilot 2: TAWOS 1,755 tokens, Red Hat 2,770)
API = "https://api.anthropic.com/v1/messages/batches"


def _hdr():
    return {"x-api-key": key("anthropic"), "anthropic-version": "2023-06-01"}


def run_batch(a, m, todo, log, spent):
    """Anthropic Message Batches: half price, answers within 24 hours (usually under one hour).
    Safe to stop and rerun the same command: batches already sent are tracked in batches_<set>.json and only polled."""
    if m["vendor"] != "anthropic":
        sys.exit("--batch is for the Claude models only so far; run the others without --batch.")
    state_file = log.parent / f"batches_{a.set}.json"
    state = json.loads(state_file.read_text()) if state_file.exists() else []
    pending_ids = {cid for b in state if b["status"] != "ended" and b.get("max_tokens", MAX_TOKENS) == m.get("max_tokens", MAX_TOKENS)
                   for cid in b["custom_ids"]}
    send = [r for r in todo if r["request_id"] not in pending_ids]
    if send:
        rate_in, rate_out = m["usd_in"] * BATCH_DISCOUNT, m["usd_out"] * BATCH_DISCOUNT
        cost = lambda r: (chars(r) / CHARS_PER_TOKEN * rate_in + EST_OUT_TOKENS * rate_out) / 1e6
        if a.max_usd is not None:
            room, keep = a.max_usd - spent - sum(b["est_usd"] for b in state if b["status"] != "ended"), []
            for r in send:  # requests are ordered run 1, then run 2, then run 3, so a cut keeps whole runs first
                if room - cost(r) < 0:
                    break
                room -= cost(r); keep.append(r)
            if len(keep) < len(send):
                print(f"Spending cap: sending {len(keep)} of {len(send)} requests now; rerun later for the rest.")
            send = keep
        for i in range(0, len(send), BATCH_CHUNK):
            part = send[i:i + BATCH_CHUNK]
            body = {"requests": [{"custom_id": r["request_id"], "params": {
                "model": m["id"], "max_tokens": m.get("max_tokens", MAX_TOKENS), "system": r["system"],
                "messages": msgs(r), **(m.get("extra") or {}),
                **({"temperature": m["temperature"]} if m.get("temperature") is not None else {})}} for r in part]}
            res = post(API, _hdr(), body, timeout=600)
            state.append({"id": res["id"], "status": res.get("processing_status", "in_progress"),
                          "submitted": datetime.now(timezone.utc).isoformat(), "custom_ids": [r["request_id"] for r in part],
                          "req_hash": {r["request_id"]: rhash(r) for r in part}, "pilot": a.pilot,
                          "max_tokens": m.get("max_tokens", MAX_TOKENS),
                          "est_usd": round(sum(cost(r) for r in part), 2)})
            state_file.write_text(json.dumps(state, indent=1))
            print(f"Sent batch {res['id']}: {len(part)} requests, about ${state[-1]['est_usd']:.2f}", flush=True)
    waiting = [b for b in state if b["status"] != "ended"]
    if not waiting:
        print("Nothing waiting.")
    while waiting:
        for b in waiting:
            info = get(f"{API}/{b['id']}", _hdr())
            b["status"] = info["processing_status"]
            c = info.get("request_counts", {})
            print(f"  batch {b['id']}: {b['status']}, done {c.get('succeeded', 0)}, errors {c.get('errored', 0)}, "
                  f"still running {c.get('processing', 0)}", flush=True)
            if b["status"] == "ended":
                req = urllib.request.Request(info["results_url"], headers=_hdr())
                n_ok = 0
                with urllib.request.urlopen(req, timeout=600) as resp, open(log, "a", encoding="utf-8") as f:
                    for line in resp:
                        x = json.loads(line)
                        rec = {"request_id": x["custom_id"], "req_hash": b.get("req_hash", {}).get(x["custom_id"]), "pilot": b.get("pilot", False),
                               "max_tokens": b.get("max_tokens", MAX_TOKENS),
                               "model_tag": a.model, "model_requested": m["id"], "extra": m.get("extra"), "time": b["submitted"], "batch": b["id"]}
                        res = x["result"]
                        if res["type"] == "succeeded":
                            msg = res["message"]; u = msg["usage"]
                            usd = (u["input_tokens"] * m["usd_in"] + u["output_tokens"] * m["usd_out"]) * BATCH_DISCOUNT / 1e6
                            rec.update(model_reported=msg.get("model"), tokens_in=u["input_tokens"], tokens_out=u["output_tokens"],
                                       usd=round(usd, 6), error=None,
                                       text="".join(c_.get("text", "") for c_ in msg.get("content", []) if c_.get("type") == "text"))
                            n_ok += 1
                        else:
                            rec.update(error=f"batch {res['type']}: {json.dumps(res.get('error', ''))[:300]}")
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                print(f"  batch {b['id']} saved: {n_ok} answers", flush=True)
            state_file.write_text(json.dumps(state, indent=1))
        waiting = [b for b in state if b["status"] != "ended"]
        if waiting:
            time.sleep(60)
    calls = [json.loads(l) for l in open(log)] if log.exists() else []
    print(f"Finished. Calls logged: {len(calls)}, with errors: {sum(1 for c in calls if c.get('error'))}. "
          f"Spent (estimate): ${sum(c.get('usd') or 0 for c in calls):.2f}. Rerun the same command to resend any errors.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model"); ap.add_argument("--list"); ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--max-usd", type=float, default=None); ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--set", choices=sorted(SETS), default="main")
    ap.add_argument("--sub", action="store_true", help="study 2 thinking check: only wording W1, run 1, the 100 sprints "
                                                       "per dataset of the wording check, arms C, G_good, G_faulty")
    ap.add_argument("--w1", action="store_true", help="study 2 slim scope (5 Dec 2026): only the main grid, wording W1")
    ap.add_argument("--batch", action="store_true", help="Claude only: half price, answers within 24 hours")
    ap.add_argument("--key-env", help="read the API key from this environment variable instead, e.g. a key made in "
                                      "a friend's account that you were added to")
    a = ap.parse_args()
    if a.list:
        return list_models(a.list)
    models = {m["tag"]: m for m in json.loads((HERE / "models.json").read_text())["models"]}
    if a.model not in models:
        sys.exit(f"--model must be one of {sorted(models)}")
    m = models[a.model]
    if a.key_env:
        KEY_ENV[m["vendor"]] = a.key_env
    if "CONFIRM" in m["id"]:
        sys.exit(f"Set the exact model id for {a.model} in study/models.json first (python -m study.run --list {m['vendor']}).")
    req_file, log_name = SETS[a.set]
    if a.set == "s2b":
        req_file = OUTS / a.model / ("s2_step2_pilot.jsonl.gz" if a.pilot else "s2_step2.jsonl.gz")
        if not req_file.exists():
            sys.exit(f"Build the step-2 requests first: python -m study.step2 --model {a.model}" + (" --pilot" if a.pilot else ""))
    reqs = [json.loads(l) for l in gzip.open(req_file, "rt", encoding="utf-8")]
    if m.get("sub_only") and not a.sub and a.set in ("s2a", "s2b"):
        sys.exit(f"{a.model} is a thinking-check entry: run it with --sub.")
    if a.sub:
        reqs = [r for r in reqs if r.get("sub") and r.get("wording") == "W1" and r["run"] == 1
                and r["arm"] in ("A1", "C", "G_good", "G_faulty")]
    if a.w1:
        if a.set not in ("s2a", "s2b"):
            sys.exit("--w1 is for study 2 only (--set s2a or s2b).")
        reqs = [r for r in reqs if r.get("wording") == "W1"]
    if a.pilot and a.set in ("s2a", "s2b"):
        keep = set()
        for ds in sorted({r["dataset"] for r in reqs}):
            boards = sorted({r["board_id"] for r in reqs if r["dataset"] == ds})
            keep |= set(random.Random(PILOT_SEED).sample(boards, PILOT_BOARDS))
        reqs = [r for r in reqs if r["run"] == 1 and r["wording"] == "W1" and r["board_id"] in keep]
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
    want = {r["request_id"]: rhash(r) for r in reqs}
    if log.exists():
        for l in open(log):
            c = json.loads(l)
            if not c.get("error") and c.get("req_hash") == want.get(c["request_id"]) and is_pilot(c) == a.pilot \
                    and c.get("max_tokens", MAX_TOKENS) == m.get("max_tokens", MAX_TOKENS):
                done.add(c["request_id"])
            spent += c.get("usd") or 0.0
    todo = [r for r in reqs if r["request_id"] not in done]
    print(f"{a.model}: {len(reqs)} requests, {len(done & {r['request_id'] for r in reqs})} already done, "
          f"{len(todo)} to send. Spent so far (estimate): ${spent:.2f}", flush=True)
    if a.batch:
        return run_batch(a, m, todo, log, spent)
    lock = threading.Lock()
    state = {"spent": spent, "n": 0, "stop": False}

    def one(r):
        if state["stop"]:
            return
        rec = {"request_id": r["request_id"], "req_hash": rhash(r), "pilot": a.pilot, "max_tokens": m.get("max_tokens", MAX_TOKENS),
               "model_tag": a.model, "model_requested": m["id"], "extra": m.get("extra"),
               "time": datetime.now(timezone.utc).isoformat()}
        t0 = time.time()
        for attempt in range(6):
            try:
                text, reported, tin, tout = call(m, r["system"], msgs(r))
                usd = ((tin or 0) * m["usd_in"] + (tout or 0) * m["usd_out"]) / 1e6
                rec.update(model_reported=reported, seconds=round(time.time() - t0, 2), tokens_in=tin, tokens_out=tout,
                           usd=round(usd, 6), text=text, error=None, attempts=attempt + 1)
                break
            except urllib.error.HTTPError as e:
                msg = e.read().decode(errors="replace")[:500]
                if e.code == 400 and "temperature" in msg and m.get("temperature") is not None:
                    m["temperature"] = None  # the model refuses a temperature: run at its default, and say so
                    rec["temperature_dropped"] = True
                    continue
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
