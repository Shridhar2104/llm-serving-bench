#!/usr/bin/env python3
"""Async load generator for an OpenAI-compatible endpoint (vLLM/SGLang).

Measures what the resume needs:
  - TTFT (time to first token), p50/p95/p99
  - TPOT (time per output token) after the first token
  - aggregate output tokens/sec and requests/sec
  - wall time of the whole run

    python bench/loadtest.py --concurrency 10 --requests 50 \
        --prompt-tokens 512 --max-tokens 128 --out results/c10.csv

Design notes
------------
* Closed-loop: N workers loop until the request budget is exhausted. This is
  the "1 / 10 / 50 concurrent users" sweep from the roadmap.
* Counts one SSE chunk as one token. That is an approximation -- vLLM usually
  emits one delta per token, but verify against `usage` on a single request.
* Fails loudly on HTTP errors instead of silently dropping rows.
"""

import argparse
import asyncio
import csv
import json
import os
import statistics
import sys
import time

import aiohttp

FILLER = (
    "Inference engineering is the discipline of turning model weights into a "
    "service with predictable latency, throughput and cost. The KV cache holds "
    "attention keys and values for every token in flight, which is why memory "
    "bandwidth, not compute, usually limits decode. "
)


def approx_prompt(target_tokens: int) -> str:
    """Roughly target_tokens worth of text; ~1.3 tokens per whitespace word."""
    words = max(1, int(target_tokens / 1.3))
    base = FILLER.split()
    out = []
    while len(out) < words:
        out.extend(base)
    return " ".join(out[:words])


async def one_request(session, url, model, prompt, max_tokens, idx, results, sem):
    async with sem:
        payload = {
            "model": model,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "stream": True,
            "ignore_eos": True,
        }
        t0 = time.perf_counter()
        ttft = None
        tokens = 0
        try:
            async with session.post(url, json=payload) as resp:
                if resp.status != 200:
                    body = await resp.text()
                    raise RuntimeError(f"HTTP {resp.status}: {body[:300]}")
                async for raw in resp.content:
                    line = raw.decode("utf-8", "ignore").strip()
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    try:
                        obj = json.loads(data)
                    except json.JSONDecodeError:
                        continue
                    choices = obj.get("choices") or []
                    if not choices:
                        continue
                    text = choices[0].get("text", "")
                    if not text:
                        continue
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    tokens += 1
            total = time.perf_counter() - t0
            if ttft is None or tokens == 0:
                raise RuntimeError("no tokens received")
            tpot = (total - ttft) / max(1, tokens - 1)
            results.append(dict(
                request=idx,
                ttft_ms=round(ttft * 1000, 2),
                total_ms=round(total * 1000, 2),
                out_tokens=tokens,
                tpot_ms=round(tpot * 1000, 3),
                ok=1,
            ))
        except Exception as e:  # noqa: BLE001
            results.append(dict(
                request=idx, ttft_ms="", total_ms="", out_tokens="",
                tpot_ms="", ok=0, error=str(e)[:200],
            ))


async def run(a):
    url = a.base_url.rstrip("/") + "/completions"
    prompt = approx_prompt(a.prompt_tokens)
    sem = asyncio.Semaphore(a.concurrency)
    results = []

    connector = aiohttp.TCPConnector(limit=a.concurrency + 10)
    timeout = aiohttp.ClientTimeout(total=a.timeout)
    async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
        t0 = time.perf_counter()
        tasks = [
            one_request(session, url, a.model, prompt, a.max_tokens, i, results, sem)
            for i in range(a.requests)
        ]
        await asyncio.gather(*tasks)
        wall = time.perf_counter() - t0

    ok = [r for r in results if r["ok"]]
    failed = len(results) - len(ok)
    if not ok:
        print("all requests failed", file=sys.stderr)
        for r in results[:3]:
            print("  ", r.get("error"), file=sys.stderr)
        return 1

    def pct(vals, q):
        vals = sorted(vals)
        if len(vals) == 1:
            return vals[0]
        k = (len(vals) - 1) * q
        lo, hi = int(k), min(int(k) + 1, len(vals) - 1)
        return vals[lo] + (vals[hi] - vals[lo]) * (k - lo)

    ttfts = [r["ttft_ms"] for r in ok]
    tpots = [r["tpot_ms"] for r in ok]
    out_tokens = sum(r["out_tokens"] for r in ok)

    print(f"concurrency      : {a.concurrency}")
    print(f"requests         : {a.requests}  ({failed} failed)")
    print(f"wall             : {wall:.2f} s")
    print(f"throughput       : {out_tokens / wall:,.1f} output tok/s")
    print(f"request rate     : {len(ok) / wall:,.2f} req/s")
    print(f"TTFT  p50/p95/p99: {pct(ttfts,.50):.0f} / {pct(ttfts,.95):.0f} / {pct(ttfts,.99):.0f} ms")
    print(f"TPOT  p50/p95    : {pct(tpots,.50):.1f} / {pct(tpots,.95):.1f} ms")

    if a.cost_per_hour:
        tok_per_hour = (out_tokens / wall) * 3600
        cost_1m = a.cost_per_hour / tok_per_hour * 1_000_000
        print(f"cost / 1M tokens : ${cost_1m:.3f}  (at ${a.cost_per_hour:.2f}/h)")

    summary = dict(
        concurrency=a.concurrency,
        requests=a.requests,
        failed=failed,
        wall_s=round(wall, 3),
        out_tokens=out_tokens,
        throughput_tok_s=round(out_tokens / wall, 2),
        req_per_s=round(len(ok) / wall, 3),
        ttft_p50_ms=round(pct(ttfts, .50), 2),
        ttft_p95_ms=round(pct(ttfts, .95), 2),
        ttft_p99_ms=round(pct(ttfts, .99), 2),
        tpot_p50_ms=round(pct(tpots, .50), 3),
        tpot_p95_ms=round(pct(tpots, .95), 3),
        cost_per_1m_tokens=round(
            a.cost_per_hour / ((out_tokens / wall) * 3600) * 1_000_000, 4
        ) if a.cost_per_hour else None,
        model=a.model,
        prompt_tokens=a.prompt_tokens,
        max_tokens=a.max_tokens,
    )

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["request", "ttft_ms", "total_ms",
                                          "out_tokens", "tpot_ms", "ok", "error"])
        w.writeheader()
        for r in results:
            w.writerow(r)
    with open(a.out + ".summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nwrote {a.out} (+ summary.json)")
    return 0


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--base-url", default="http://localhost:8000/v1")
    p.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--concurrency", type=int, default=1)
    p.add_argument("--requests", type=int, default=20)
    p.add_argument("--prompt-tokens", type=int, default=512)
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument("--timeout", type=float, default=600)
    p.add_argument("--cost-per-hour", type=float, default=0.0,
                   help="GPU $/hr, for cost per 1M tokens (0 disables)")
    p.add_argument("--out", default="results/run.csv")
    return p.parse_args()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(run(parse_args())))
