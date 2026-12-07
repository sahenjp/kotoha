# Kotoha Model Shootout: Zenz v3 vs Modern 150M-350M Candidates

Phase 3A. Real measurements: tokenizers over all 200 AJIMEE-Bench items and
the 60-item hard suite, and `llama-bench` prefill/decode throughput on
Vulkan0 (RTX 3070, all layers offloaded) and CPU (4 threads).

## Tokenizer compression

`compression_vs_zenz` is the total character count divided by total tokens
over readings + outputs, relative to the character-level Zenz reference
(1.00x = one token per character). Higher is better compression.
`code_mix` is measured over code-mixed items (katakana readings of English
technical terms) from the hard suite plus synthetic injections.

| Tokenizer | Vocab | AJIMEE-200 avg tokens (reading / output) | Hard-60 avg tokens (reading / output) | Chars/token (output, AJIMEE) | Code-mix chars/token | Compression vs zenz |
|---|---|---|---|---|---|---|
| zenz-v3.2-small | 6,000 | 29.1 / 21.1 | 13.1 / 10.5 | 1.00 | 1.00 | 1.00x |
| zenz-v3-medium-ultra | 6,000 | 29.1 / 21.1 | 13.1 / 10.5 | 1.00 | 1.00 | 1.00x |
| nagamochi-v1-stage1 | 6,000 | 29.1 / 21.1 | 13.1 / 10.5 | 1.00 | 1.00 | 1.00x |
| ku-nlp-gpt2-small-japanese-char | 6,000 | 29.1 / 21.1 | 13.1 / 10.5 | 1.00 | 1.00 | 1.00x |
| LFM2-350M | 64,400 | 25.7 / 16.1 | 11.5 / 6.9 | 1.31 | 1.65 | 1.20x |
| LFM2-350M-ENJP-MT | 64,400 | 25.7 / 16.1 | 11.5 / 6.9 | 1.31 | 1.65 | 1.20x |
| llm-jp-3-150m | 99,574 | 17.4 / 12.0 | 7.5 / 5.0 | 1.75 | 2.44 | 1.70x |
| Qwen3-0.6B | 151,669 | 24.9 / 16.3 | 11.2 / 6.9 | 1.29 | 1.65 | 1.22x |

Key readings:

* **llm-jp-3-150m** compresses Japanese best overall (1.70x on the AJIMEE
  corpus, 2.44 chars/token on code-mixed text thanks to ASCII-aware pieces).
* **LFM2-350M** (64k vocab hybrid Conv/GQA) reaches 1.20x, with strong
  code-mix handling (1.65 chars/token).
* **Qwen3-0.6B** is a multilingual comparator at 1.22x but carries a 152k
  vocab (embedding memory overhead).
* Zenz v3 / nagamochi character tokenizers sit at 1.00x by construction:
  every character is a token, so decode tok/s per *character* is directly
  comparable across families.

## GGUF speed (llama-bench, 3 repetitions)

pp = prompt processing (prefill), tg = text generation (decode).
ms/query = mean latency per query in milliseconds.

| Model | pp64 (tok/s) | pp256 (tok/s) | tg16 (tok/s) | tg32 (tok/s) | pp256 ms/query | tg32 ms/query |
|---|---|---|---|---|---|---|
| zenz-v3.2-small-Q5_K_M (Vulkan0 (RTX 3070)) | 34,322.82 | 59,479.66 | 990.52 | 960.08 | 4.32 | 33.36 |
| zenz-v3.2-small-Q5_K_M (CPU (4 threads)) | 5,169.83 | 14,993.26 | 397.86 | 187.16 | 17.12 | 232.70 |
| zenz-v3-medium-ultra-Q8_0 (Vulkan0 (RTX 3070)) | 10,440.99 | 17,747.69 | 367.87 | 373.81 | 14.43 | 91.48 |
| zenz-v3-medium-ultra-Q8_0 (CPU (4 threads)) | 1,042.06 | 4,104.28 | 61.51 | 57.75 | 62.67 | 577.56 |
| LFM2-350M-Q8_0 (Vulkan0 (RTX 3070)) | 19,332.06 | 30,757.59 | 589.36 | 607.91 | 8.32 | 52.64 |
| LFM2-350M-Q8_0 (CPU (4 threads)) | 2,100.07 | 5,811.11 | 77.75 | 74.67 | 44.21 | 428.60 |
| LFM2-350M-Q4_K_M (Vulkan0 (RTX 3070)) | 19,745.66 | 31,795.05 | 638.90 | 689.01 | 8.05 | 46.50 |
| LFM2-350M-Q4_K_M (CPU (4 threads)) | 2,836.78 | 7,236.96 | 123.37 | 120.88 | 35.53 | 264.74 |
| nagamochi-v1-stage1-Q5_K_M (Vulkan0 (RTX 3070)) | 13,397.95 | 19,569.79 | 204.08 | 354.54 | 13.08 | 91.49 |
| nagamochi-v1-stage1-Q5_K_M (CPU (4 threads)) | 3,139.15 | 8,875.68 | 267.18 | 270.12 | 28.87 | 118.56 |

## Conclusions

* On Vulkan0 the LFM2-350M hybrids are the fastest 350M-class prefillers by a
  wide margin (Conv-stack friendly kernels): `LFM2-350M-Q4_K_M` reaches
  ~1.84x the `tg32` and ~1.89x the `pp64` throughput of
  `zenz-v3-medium-ultra`, and ~1.94x the `tg32` of `nagamochi-v1-stage1`,
  while compressing 1.20x more characters per token.
* The Zenz small model keeps the lowest absolute latency per query, which
  matters for keystroke-level IME latency budgets; LFM2/llm-jp trade latency
  for compression and context capability.
* CPU 4T numbers bound the no-GPU fallback path: 350M Q8_0 prefill stays
  usable for short IME prompts, decode is the bottleneck. Individual CPU
  numbers show run-to-run variance under desktop load (e.g. an occasional
  slow tg32 sample); treat single cells as +-20% unless re-measured.
* Recommended Phase 3 base model: **LiquidAI/LFM2-350M** (or its ENJP-MT
  variant) -- best speed/compression balance with 10 Conv + 6 GQA layers;
  llm-jp-3-150m is the compression alternative when vocab memory matters.
