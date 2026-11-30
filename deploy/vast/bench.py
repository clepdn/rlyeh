#!/usr/bin/env python3
"""Measure an Inkling 2 deployment: per-replica prefill and decode at 1k/10k/32k,
then the aggregate of one client per replica through the router.

    ./deploy/vast/bench.py                        # all replicas, all lengths
    ./deploy/vast/bench.py --tokens 1024 --decode 128
    ./deploy/vast/bench.py --json results.json

Standard library only, so it runs in the container as-is.

Two measurement notes that decide whether the numbers mean anything:

* Every prompt is prefixed with a random nonce. The runtime reuses the live
  sequence and the prompt-boundary snapshot for a repeated prompt, so a second
  identical request would measure the reuse path (fast, and not prefill).
* `max_tokens=1` measures prefill plus one decode step, which is what the
  "prefill" rows report; decode tokens/s is measured separately on a request
  that keeps generating, so the two are not confused.
"""

from __future__ import annotations

import argparse
import json
import random
import string
import sys
import threading
import time
import urllib.error
import urllib.request

FILLER = (
    "The quick brown fox crosses the frozen river at dawn while the ferry waits for the "
    "ice to break. A bell rings twice over the water and the crew answers with a shout. "
)


def get_json(url: str, timeout: float = 4.0) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return json.loads(response.read())


def request(url: str, payload: dict, timeout: float = 1800.0) -> tuple[float, dict]:
    body = json.dumps(payload).encode()
    http = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    started = time.perf_counter()
    with urllib.request.urlopen(http, timeout=timeout) as response:
        data = response.read()
    return time.perf_counter() - started, json.loads(data)


def tokenize(base: str, model: str, text: str) -> int:
    _, reply = request(base + "/v1/tokenize", {"model": model, "text": text})
    return int(reply["count"])


def prompt_for(base: str, model: str, tokens: int, nonce: str) -> str:
    """Text of about `tokens` tokens that starts with a fresh nonce."""
    head = f"Session {nonce}. "
    scale = max(1.0, tokens * 4.0 / len(FILLER))
    text = head + FILLER * int(scale)
    # Trim to the requested length using the server's own tokenizer, so a row
    # labelled 1024 really is 1024 prompt tokens.
    words = text.split(" ")
    lo, hi = 1, len(words)
    while lo < hi:
        mid = (lo + hi) // 2
        if tokenize(base, model, " ".join(words[:mid])) < tokens:
            lo = mid + 1
        else:
            hi = mid
    return " ".join(words[:lo])


def measure_prefill(base: str, model: str, tokens: int) -> dict:
    nonce = "".join(random.choices(string.ascii_lowercase, k=8))
    text = prompt_for(base, model, tokens, nonce)
    actual = tokenize(base, model, text)
    elapsed, _ = request(base + "/v1/completions",
                         {"model": model, "prompt": text, "max_tokens": 1,
                          "temperature": 0, "stream": False})
    return {"prompt_tokens": actual, "seconds": elapsed, "prefill_tokens_per_s": actual / elapsed}


def measure_decode(base: str, model: str, prompt_tokens: int, decode_tokens: int) -> dict:
    nonce = "".join(random.choices(string.ascii_lowercase, k=8))
    text = prompt_for(base, model, prompt_tokens, nonce)
    started = time.perf_counter()
    elapsed, reply = request(base + "/v1/completions",
                             {"model": model, "prompt": text, "max_tokens": decode_tokens,
                              "temperature": 0, "stream": False})
    produced = len(reply["choices"][0].get("text", ""))
    return {"prompt_tokens": prompt_tokens, "max_tokens": decode_tokens,
            "seconds": elapsed, "reply_bytes": produced,
            "decode_tokens_per_s": decode_tokens / max(elapsed, 1e-9)}


def aggregate(router: str, model: str, clients: int, prompt_tokens: int, decode_tokens: int) -> dict:
    """One conversation per client, all at once, through the router."""
    results: list[dict] = []
    lock = threading.Lock()

    def worker(index: int) -> None:
        nonce = "".join(random.choices(string.ascii_lowercase, k=8))
        text = prompt_for(router, model, prompt_tokens, nonce)
        payload = {"model": model, "prompt": text, "max_tokens": decode_tokens,
                   "temperature": 0, "stream": False}
        body = json.dumps(payload).encode()
        http = urllib.request.Request(
            router + "/v1/completions", data=body,
            headers={"Content-Type": "application/json",
                     "X-Strata-Conversation": f"bench-{index}-{nonce}"})
        started = time.perf_counter()
        with urllib.request.urlopen(http, timeout=1800) as response:
            response.read()
        elapsed = time.perf_counter() - started
        with lock:
            results.append({"client": index, "seconds": elapsed,
                            "tokens": decode_tokens + prompt_tokens})

    started = time.perf_counter()
    threads = [threading.Thread(target=worker, args=(i,)) for i in range(clients)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    wall = time.perf_counter() - started
    total_decode = sum(r["seconds"] for r in results)
    return {"clients": clients, "wall_seconds": wall,
            "decode_tokens": clients * decode_tokens,
            "aggregate_decode_tokens_per_s": clients * decode_tokens / wall,
            "per_client_seconds": [round(r["seconds"], 3) for r in results],
            "mean_client_seconds": total_decode / max(len(results), 1)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replicas", default="http://127.0.0.1:8080,http://127.0.0.1:8081,"
                                            "http://127.0.0.1:8082,http://127.0.0.1:8083")
    parser.add_argument("--router", default="http://127.0.0.1:8020")
    parser.add_argument("--model", default="inkling2-mini")
    parser.add_argument("--tokens", default="1024,10240,32768",
                        help="comma-separated prompt lengths for the prefill rows")
    parser.add_argument("--decode", type=int, default=128, help="tokens per decode row")
    parser.add_argument("--decode-prompt", type=int, default=1024)
    parser.add_argument("--clients", type=int, default=4)
    parser.add_argument("--json", default="", help="write the raw results here")
    args = parser.parse_args()

    replicas = [r.strip().rstrip("/") for r in args.replicas.split(",") if r.strip()]
    lengths = [int(v) for v in args.tokens.split(",") if v.strip()]
    report: dict = {"model": args.model, "replicas": {}, "aggregate": {}}

    for base in replicas:
        row: dict = {"prefill": [], "decode": []}
        try:
            get_json(base + "/v1/health")
        except (urllib.error.URLError, ConnectionError) as error:
            print(f"{base}: unreachable ({error})", file=sys.stderr)
            report["replicas"][base] = {"error": str(error)}
            continue
        for tokens in lengths:
            measured = measure_prefill(base, args.model, tokens)
            row["prefill"].append(measured)
            print(f"{base}  prefill {measured['prompt_tokens']:>6} tok  "
                  f"{measured['seconds']:7.2f} s  {measured['prefill_tokens_per_s']:8.2f} tok/s")
        measured = measure_decode(base, args.model, args.decode_prompt, args.decode)
        row["decode"].append(measured)
        print(f"{base}  decode  {args.decode:>6} tok  {measured['seconds']:7.2f} s  "
              f"{measured['decode_tokens_per_s']:8.2f} tok/s")
        report["replicas"][base] = row

    if args.clients > 0:
        try:
            report["aggregate"] = aggregate(args.router, args.model, args.clients,
                                            args.decode_prompt, args.decode)
            agg = report["aggregate"]
            print(f"router  {agg['clients']} clients  wall {agg['wall_seconds']:.2f} s  "
                  f"aggregate {agg['aggregate_decode_tokens_per_s']:.2f} tok/s")
        except (urllib.error.URLError, ConnectionError, KeyError) as error:
            print(f"aggregate: router unreachable ({error})", file=sys.stderr)

    if args.json:
        with open(args.json, "w", encoding="utf-8") as out:
            json.dump(report, out, indent=2)
        print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
