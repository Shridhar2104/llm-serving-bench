#!/usr/bin/env python3
"""Turn the benchmark's summary.json files into the table that goes in your README.

    python bench/analyze.py results/*.summary.json

Prints a markdown table sorted by concurrency -- paste it straight into the
repo README. This table is the artefact a recruiter will actually read.
"""

import glob
import json
import sys


def load(paths):
    rows = []
    for p in paths:
        for f in sorted(glob.glob(p)):
            with open(f) as fh:
                rows.append(json.load(fh))
    return sorted(rows, key=lambda r: (r["concurrency"], r["prompt_tokens"]))


def fmt(v, nd=0):
    if v is None:
        return "—"
    return f"{v:,.{nd}f}"


def main():
    paths = sys.argv[1:] or ["results/*.summary.json"]
    rows = load(paths)
    if not rows:
        print("no summary files found", file=sys.stderr)
        return 1

    print("| Concurrency | Throughput (tok/s) | req/s | TTFT p50 (ms) | TTFT p95 (ms) | TPOT p50 (ms) | Cost / 1M tok |")
    print("|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        cost = f"${r['cost_per_1m_tokens']:.3f}" if r.get("cost_per_1m_tokens") else "—"
        print(f"| {r['concurrency']} | {fmt(r['throughput_tok_s'],1)} | "
              f"{fmt(r['req_per_s'],2)} | {fmt(r['ttft_p50_ms'])} | "
              f"{fmt(r['ttft_p95_ms'])} | {fmt(r['tpot_p50_ms'],1)} | {cost} |")

    print()
    base = rows[0]
    peak = max(rows, key=lambda r: r["throughput_tok_s"])
    if base["throughput_tok_s"] > 0:
        scale = peak["throughput_tok_s"] / base["throughput_tok_s"]
        print(f"Throughput scaling, concurrency {base['concurrency']} → {peak['concurrency']}: "
              f"**{scale:.2f}×**")
    if base.get("cost_per_1m_tokens") and peak.get("cost_per_1m_tokens"):
        drop = 1 - peak["cost_per_1m_tokens"] / base["cost_per_1m_tokens"]
        print(f"Cost per 1M tokens, same range: **−{drop*100:.0f}%**")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
