#!/usr/bin/env python3
"""KV-cache capacity model.

Predicts how many concurrent sessions fit on a GPU *before* you rent one,
then lets you compare the prediction against what vLLM actually serves.

    python bench/kv_math.py --model llama31-8b --gpu-gb 48 --context 8192

The number this prints is the one you test in the benchmark. The gap between
predicted and measured is the interesting result: runtime overhead (CUDA
graphs, activations, fragmentation) is what the arithmetic always misses.
"""

import argparse

GIB = 1024**3

# layers, kv_heads, head_dim, total_params_b
MODELS = {
    "llama31-8b":  dict(layers=32, kv_heads=8,  head_dim=128, params_b=8.03),
    "qwen25-7b":   dict(layers=28, kv_heads=4,  head_dim=128, params_b=7.62),
    "llama31-70b": dict(layers=80, kv_heads=8,  head_dim=128, params_b=70.6),
    "mistral-7b":  dict(layers=32, kv_heads=8,  head_dim=128, params_b=7.24),
    "qwen3-8b":    dict(layers=36, kv_heads=8,  head_dim=128, params_b=8.2),
}

BPW = {  # bytes per weight element
    "fp16": 2.0,
    "bf16": 2.0,
    "fp8": 1.0,
    "int8": 1.0,
    "int4": 0.5,
}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="llama31-8b", choices=sorted(MODELS))
    p.add_argument("--gpu-gb", type=float, default=48.0, help="GPU memory in GB (decimal)")
    p.add_argument("--util", type=float, default=0.90, help="gpu_memory_utilization")
    p.add_argument("--context", type=int, default=8192, help="tokens per session")
    p.add_argument("--dtype", default="fp16", choices=sorted(BPW))
    p.add_argument("--kv-dtype", default="fp16", choices=sorted(BPW))
    p.add_argument("--overhead-gb", type=float, default=2.0,
                   help="runtime overhead: CUDA graphs, activations, fragmentation")
    return p.parse_args()


def main():
    a = parse_args()
    m = MODELS[a.model]

    weights_gb = m["params_b"] * 1e9 * BPW[a.dtype] / GIB
    kv_bytes_per_token = (
        2 * m["layers"] * m["kv_heads"] * m["head_dim"] * BPW[a.kv_dtype]
    )
    kv_gb_per_session = kv_bytes_per_token * a.context / GIB

    usable_gb = a.gpu_gb * a.util
    kv_budget_gb = usable_gb - weights_gb - a.overhead_gb
    sessions = max(0, int(kv_budget_gb // kv_gb_per_session)) if kv_gb_per_session else 0

    print(f"model                : {a.model}  ({m['params_b']}B params)")
    print(f"dtype / kv dtype     : {a.dtype} / {a.kv_dtype}")
    print(f"gpu                  : {a.gpu_gb:.0f} GB @ util {a.util}")
    print()
    print(f"weights              : {weights_gb:8.2f} GiB")
    print(f"runtime overhead     : {a.overhead_gb:8.2f} GiB")
    print(f"KV bytes / token     : {kv_bytes_per_token/1024:8.1f} KiB")
    print(f"KV per {a.context:>6} tok   : {kv_gb_per_session:8.3f} GiB")
    print(f"KV budget            : {kv_budget_gb:8.2f} GiB")
    print()
    print(f"=> predicted max concurrent {a.context}-token sessions: {sessions}")
    print()
    print("Now measure it: ramp concurrency in loadtest.py until you hit")
    print("vllm:gpu_cache_usage_perc ~0.95 or p95 TTFT breaks your SLO.")


if __name__ == "__main__":
    main()
