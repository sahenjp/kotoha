# Baseline measurements (Phase 0)

Reference numbers for the Kotoha project, measured with `ml/bench/eval_runner.py`.
These are the yardsticks Phase 1 (Rust conversion pipeline) has to beat.

## What is measured

| Metric | Definition |
| --- | --- |
| `Acc@1` | share of items whose single top conversion equals one of the accepted references |
| `CER` | micro-averaged `sum(min edit distance) / sum(reference length)` over the suite |
| `p50_ms`, `p95_ms` | wall-clock latency per conversion, linear-interpolated percentiles |
| `ms_per_char` | `sum(latency) / sum(reference length)` |

Latency is the end-to-end HTTP round trip to `llama-server` for one conversion:
prompt processing, decode and detokenisation, excluding model load. Each run does
5 untimed warmup conversions (short and long prompts) before measuring.

Exact match is intentionally strict. Variants that the katakana reading genuinely
cannot determine (ASCII case such as `Rust`/`rust`, `gzip`/`GZIP`) are listed as
separate accepted references; everything else must match the canonical surface.

## Environment

- `llama-server` build 12359 (`b1b770d90d`) with the Vulkan backend
- GPU: RTX 3070 8 GiB, offloaded via `--device Vulkan0 --ngl 99`
- CPU baseline: `--ngl 0 --threads 4`, mirroring the mozkey-ibg style CPU configuration
- generation: `n_ctx 512`, `temperature 0`, `top_k 1`, `cache_prompt true`,
  `n_predict = max(len(reading) * 2, 32)`, stop tokens `\uEE00 \uEE01 \uEE02 \n </s>`
- prompt format (zenz-v3): `\uEE02 + context + \uEE00 + reading + \uEE01`,
  or `\uEE00 + reading + \uEE01` when the item has no context

## How to reproduce

```bash
cd ml
uv run pytest -v

uv run python -m bench.eval_runner --suite all --backend llama_zenz \
  --model "$ZENZ_SMALL" --ngl 0 --threads 4 --ajimee-path "$AJIMEE_ITEMS" \
  --out results/baseline_small_cpu.json

uv run python -m bench.eval_runner --suite all --backend llama_zenz \
  --model "$ZENZ_SMALL" --ngl 99 --threads 4 --device Vulkan0 --ajimee-path "$AJIMEE_ITEMS" \
  --out results/baseline_small_vulkan.json

uv run python -m bench.eval_runner --suite all --backend llama_zenz \
  --model "$ZENZ_MEDIUM" --ngl 99 --threads 4 --device Vulkan0 --ajimee-path "$AJIMEE_ITEMS" \
  --out results/baseline_medium_vulkan.json

uv run python -m bench.baseline_report results/baseline_*.json --title "Measured baselines"
```

`$ZENZ_SMALL` is `zenz-v3.2-small-Q5_K_M.gguf`, `$ZENZ_MEDIUM` is
`zenz-v3-medium-ultra-Q8_0.gguf`, and `$AJIMEE_ITEMS` is the AJIMEE-Bench
`evaluation_items.json`. The corpus is not vendored in this repository; the runner
also accepts `AJIMEE_BENCH_PATH`. Full result JSONs land in `ml/results/`, which is
gitignored, so this file is the committed artifact.

## Measured baselines

### zenz-v3.2-small-Q5_K_M.gguf (CPU, 4 threads)

backend `llama_zenz` · ngl 0 · threads 4 · warmup 5 conversions · server startup 336 ms · run wall 24.2 s

| Suite | Subgroup | N | Acc@1 | CER | p50 ms | p95 ms | ms/char |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ajimee | overall | 200 | 0.845 | 0.0255 | 53.8 | 154.1 | 3.81 |
| kotoha_hard | overall | 60 | 0.683 | 0.0571 | 37.6 | 53.5 | 3.70 |
| ajimee | ajimee_with_ctx | 100 | 0.810 | 0.0376 | 51.0 | 166.3 | 4.68 |
| ajimee | ajimee_no_ctx | 100 | 0.880 | 0.0145 | 56.3 | 151.2 | 3.01 |
| kotoha_hard | homophone_context | 20 | 0.800 | 0.0296 | 33.1 | 43.2 | 3.98 |
| kotoha_hard | code_mix | 15 | 0.800 | 0.0437 | 43.6 | 54.5 | 3.20 |
| kotoha_hard | history_retention | 10 | 0.300 | 0.1019 | 36.4 | 42.6 | 3.43 |
| kotoha_hard | history_interference | 5 | 1.000 | 0.0000 | 37.5 | 49.0 | 4.84 |
| kotoha_hard | app_domain | 10 | 0.500 | 0.1028 | 38.4 | 59.8 | 4.06 |

### zenz-v3.2-small-Q5_K_M.gguf (Vulkan0, ngl 99)

backend `llama_zenz` · ngl 99 · threads 4 · device `Vulkan0` · warmup 5 conversions · server startup 1380 ms · run wall 11.0 s

| Suite | Subgroup | N | Acc@1 | CER | p50 ms | p95 ms | ms/char |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ajimee | overall | 200 | 0.855 | 0.0177 | 21.5 | 62.1 | 1.88 |
| kotoha_hard | overall | 60 | 0.667 | 0.0587 | 15.1 | 21.9 | 1.44 |
| ajimee | ajimee_with_ctx | 100 | 0.820 | 0.0218 | 19.3 | 65.7 | 1.29 |
| ajimee | ajimee_no_ctx | 100 | 0.890 | 0.0140 | 24.0 | 60.7 | 2.42 |
| kotoha_hard | homophone_context | 20 | 0.750 | 0.0355 | 12.8 | 17.5 | 1.54 |
| kotoha_hard | code_mix | 15 | 0.800 | 0.0437 | 18.5 | 22.3 | 1.35 |
| kotoha_hard | history_retention | 10 | 0.300 | 0.1019 | 15.9 | 20.8 | 1.48 |
| kotoha_hard | history_interference | 5 | 1.000 | 0.0000 | 13.0 | 15.1 | 1.55 |
| kotoha_hard | app_domain | 10 | 0.500 | 0.1028 | 12.9 | 21.8 | 1.39 |

### zenz-v3-medium-ultra-Q8_0.gguf (Vulkan0, ngl 99)

backend `llama_zenz` · ngl 99 · threads 4 · device `Vulkan0` · warmup 5 conversions · server startup 650 ms · run wall 20.5 s

| Suite | Subgroup | N | Acc@1 | CER | p50 ms | p95 ms | ms/char |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ajimee | overall | 200 | 0.885 | 0.0284 | 47.0 | 130.9 | 3.58 |
| kotoha_hard | overall | 60 | 0.683 | 0.0603 | 32.0 | 48.1 | 3.05 |
| ajimee | ajimee_with_ctx | 100 | 0.880 | 0.0485 | 41.5 | 120.8 | 4.33 |
| ajimee | ajimee_no_ctx | 100 | 0.890 | 0.0100 | 49.2 | 138.0 | 2.90 |
| kotoha_hard | homophone_context | 20 | 0.800 | 0.0414 | 27.0 | 34.4 | 3.20 |
| kotoha_hard | code_mix | 15 | 0.800 | 0.0437 | 40.9 | 49.7 | 2.96 |
| kotoha_hard | history_retention | 10 | 0.300 | 0.1019 | 32.5 | 43.8 | 3.09 |
| kotoha_hard | history_interference | 5 | 1.000 | 0.0000 | 24.3 | 31.7 | 3.15 |
| kotoha_hard | app_domain | 10 | 0.500 | 0.1028 | 28.4 | 44.1 | 2.92 |

## Readings

- **CPU small baseline is usable but slow.** AJIMEE `Acc@1` 0.845 at `p50` 53.8 ms
  on 4 threads. Rows with context are the hard half (0.810) and cost more per
  character, which matches the extra prompt tokens being processed.
- **Vulkan is a 2.5x latency win for free.** The same model on `Vulkan0` drops `p50`
  from 53.8 ms to 21.5 ms and `p95` from 154.1 ms to 62.1 ms, with a small accuracy
  gain. Startup cost rises to 1.4 s, which is the price of the Vulkan backend init.
- **The medium model buys exact matches, not lower error.** AJIMEE `Acc@1` rises
  0.855 -> 0.885 but `CER` degrades 0.0177 -> 0.0284: it converts more items exactly
  and its misses are longer. It is also 2x slower than the small model on the same
  GPU, so it is not an automatic upgrade for a keystroke-latency budget.
- **`kotoha_hard` separates the models far less than AJIMEE does** (0.667-0.683 for
  all three). It is aimed at capabilities the current prompt cannot express, so a
  flat score is the expected outcome rather than a measurement error.
- **`history_retention` 0.30 is a floor, not a capability.** The zenz prompt has no
  channel for user corrections, so the 10 items are scored on context alone. This is
  the clearest Phase 1 headroom: the pipeline gets `history` in the item and the
  `kotoha_cli` backend can forward it.
- **`app_domain` 0.50** shows the same gap for register: nothing in the prompt
  distinguishes chat from mail from code Japanese.
- **`history_interference` 1.00 is a guardrail, not a win.** No history is applied
  today, so nothing can interfere. It only becomes meaningful once corrections are
  wired in, and it must stay near 1.00.

## Caveats

- One run per configuration. Latency on a desktop GPU/CPU pair has jitter; treat
  `p95` differences under ~15% as noise. Cold page cache produced a single 658 ms
  outlier on an earlier scratch run, which is why warmup is part of the protocol.
- `kotoha_hard` has 60 items, 5-20 per category: one item moves
  `history_interference` by 20 points. Category numbers are directional until the
  suite grows.
- AJIMEE split follows the presence of `context_text` in the corpus, giving an even
  100/100 split rather than a curated difficulty split.
- Exact match is strict by design. For example the model renders `ギットデコミットシテプッシュスル`
  as `gitでコミットしてpushする`; that is scored wrong against the committed
  reference `プッシュ`.
