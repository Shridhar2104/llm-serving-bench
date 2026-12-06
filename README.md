# llm-serving-bench

**What does a 7B model actually cost to serve?** TTFT, TPOT, throughput and cost per million tokens across concurrency — plus a KV-cache capacity model that predicts the answer *before* you rent a GPU.

> **Status: scaffolding.** The harness runs; the results table is empty until the first GPU run. Every `<...>` below gets replaced with a measured number.

---

## The two questions

1. **How does cost per million tokens change with concurrency** when you serve a 7–8B model on a single GPU?
2. **Can weights + KV-cache arithmetic predict how many concurrent 32K-token sessions fit — and by how much is it wrong?**

The second is the interesting one. The arithmetic is easy; the gap between prediction and reality (CUDA graphs, activations, fragmentation) is where the real engineering lives.

## Why this exists

Inference isn't hard to *run* — `vllm serve` is one line. It's hard to *measure*: most benchmarks report averages, skip the hardware, and never state what the quality cost was. This repo is an attempt at the opposite: one fixed workload, one change at a time, percentiles not means, and a number you can reproduce.

## Setup

| | |
|---|---|
| Model | `<Qwen/Qwen2.5-7B-Instruct>` |
| GPU | `<NVIDIA L40S 48GB>`, `<RunPod>` |
| vLLM | `<0.11.x>` |
| CUDA / driver | `<12.x / 5xx.xx>` |
| Precision | `<bf16>` |
| Max context | `<8192>` tokens |
| GPU cost | `<$0.79/hr>` |

## Method

- **Fixed workload:** prompt ≈ `<512>` tokens, `max_tokens <128>`, `temperature 0`, `ignore_eos` — every run does identical work.
- **Sweep:** concurrency `1, 10, 50`; `<50>` requests per level.
- **One change at a time.** Same model, engine build, prompt and seed.
- **Cold vs warm** runs recorded separately.

## Run it

On the GPU host:

```bash
pip install "vllm==<version>"
MODEL=Qwen/Qwen2.5-7B-Instruct GPU_UTIL=0.90 ./scripts/serve.sh
```

Predict *before* you measure:

```bash
python bench/kv_math.py --model llama31-8b --gpu-gb 48 --util 0.90 --context 32768
# => predicted max concurrent 32K-token sessions: <N>
```

From the client machine:

```bash
pip install -r requirements.txt
for c in 1 10 50; do
  python bench/loadtest.py --concurrency $c --requests 50 \
    --prompt-tokens 512 --max-tokens 128 \
    --cost-per-hour 0.79 --out results/c$c.csv
done
python bench/analyze.py results/*.summary.json
```

## Results

| Concurrency | Throughput (tok/s) | req/s | TTFT p50 (ms) | TTFT p95 (ms) | TPOT p50 (ms) | Cost / 1M tok |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | | | | | | |
| 10 | | | | | | |
| 50 | | | | | | |

## Capacity model: predicted vs measured

| | Predicted (arithmetic) | Measured |
|---|---:|---:|
| Weights | `<16.0>` GiB | `<16.0>` GiB |
| KV per 32K session | `<4.0>` GiB | — |
| Max concurrent 32K sessions | `<6>` | `<5>` |
| Error | — | `<17%>` |

**Why they differ:** `<...>`

## What surprised me

- `<...>`

## What this proves

That I can define a workload, measure it honestly at the 95th percentile, and turn GPU cost into a per-token number a business can act on — the core loop of an inference engineer.

## Reproduce

```bash
git clone https://github.com/Shridhar2104/llm-serving-bench.git
cd llm-serving-bench && pip install -r requirements.txt
# follow "Run it" above; results/ is regenerated
```

## Layout

```
bench/kv_math.py     # weights + KV-cache capacity model (runs anywhere, no GPU)
bench/loadtest.py    # async closed-loop load generator, TTFT/TPOT percentiles
bench/analyze.py     # summary JSON -> markdown table
scripts/serve.sh     # pinned-version vLLM launch
results/             # per-run CSVs + summary JSON
```

MIT licensed.
