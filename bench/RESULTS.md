# Benchmark results

Measured on an Apple M2 MacBook Air with 24 GB of unified memory (about 16 GB usable by the GPU), Ollama 0.40.19, a
32k context and each model's default thinking level. Each run is one localcode session on one task, graded afterwards
by hidden tests (see [README.md](../README.md#development) and `bench/tasks/`). Raw results are in
`results/results.jsonl`; `python3 bench/report.py --label <label>` rebuilds these tables.

## Recommendation

**`gemma4:26b-a4b-it-qat` is localcode's default.** It passed all 22 runs of the final round, every task twice. It
is a mixture-of-experts model with about 4B parameters active per token, so although 40% of it runs on the CPU on
this machine, it generated faster (25 tok/s) than every model that fits entirely on the GPU.

`gpt-oss:20b`, the previous default, passed 19/22 and finishes tasks faster (222 s against 359 s on average), because
it thinks less. It remains a good choice when speed matters more than the last few percent.

For machines with less than about 14 GB of GPU memory, localcode recommends `gemma4:12b-it-qat` (8/11 in the screen,
but slow at 11 tok/s on this machine).

## Final round: harness v3, every task twice

| model | pass | js-router | shop-backorder | shop-cli-crash | shop-env-override | shop-paging-bug | shop-receipt | shop-rename | shop-where | textstats-fix | todo-due | ttl-cache | avg s | tok/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gemma4:26b-a4b-it-qat | **22/22** | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 359 | 25.0 |
| gpt-oss:20b | 19/22 | 2/2 | 0/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 1/2 | 2/2 | 222 | 19.2 |

gpt-oss failed shop-backorder both times the same way: it changed what `in_stock` means although the task says to
keep it.

## Screen: harness v2, every task once

| model | pass | avg s | tok/s | notes |
|---|---|---|---|---|
| gemma4:26b-a4b-it-qat | 9/11 | 332 | 25.9 | 40% on the CPU |
| gemma4:12b-it-qat | 8/11 | 534 | 11.2 | thinks at length; two timeouts |
| gpt-oss:20b | 7/9 | 270 | 19.6 | screened before the last two tasks existed |
| mimo-v2.6:9b | 7/11 | 296 | 13.9 | often sends tool calls with empty arguments |
| ornith-1.5:9b | 6/11 | 450 | 15.3 | |
| nemotron-3.5-bolt:e4b | 6/11 | 205 | 27.5 | fast, weak on multi-file features |
| lfm2.5:24b | 6/11 | 248 | 41.4 | fastest; two runs hit the step limit |
| bonsai-2:27b | 2/5 | 817 | 6.7 | stopped early: most tasks hit the 15-minute limit |
| qwen3.8:27b | 0/11 | | | runs out of GPU memory at a 32k context |

Models of 18 GB and more don't work on a 24 GB Mac: `nemotron-3.5-lightning:30b` (needs 17.7 GiB) and
`inkling-2-mini:26b-a5b` (18.8 GiB) don't load, and `muse-glimmer:30b` loads but generates 4.8 tok/s.

## What the harness changes did

gemma4:26b went from 9/11 in the screen to 22/22 with harness v3, and gpt-oss:20b from 7/9 (baseline: 7/9) to 19/22.
Single runs are noisy, but the traces show the failures that went away: a model announcing a step and stopping,
replies that looped until the time limit, an edit that replaced a function the model meant to add next to, copied
line-number separators, empty tool calls ending the task, invented absolute paths, and whole-file rewrites refused
one file at a time.
