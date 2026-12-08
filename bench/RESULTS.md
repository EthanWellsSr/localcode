# Benchmark results

Two machines so far: a Linux workstation with an NVIDIA RTX 5060 Ti 16 GB (first section) and an Apple M2 MacBook
Air (the sections after it). Each run is one localcode session on one task, graded afterwards by hidden tests (see
[README.md](../README.md#development) and `bench/tasks/`). Raw results are in `results/results.jsonl`;
`python3 bench/report.py --label <label>` rebuilds these tables.

## RTX 5060 Ti 16 GB (Linux)

Dell Precision T5610: two Xeon E5-2687W v2, 30 GB of DDR3, PCIe 3.0 (the card runs at x8), Ubuntu 26.04, NVIDIA
driver 620, Ollama 0.40.21 with `OLLAMA_FLASH_ATTENTION=1` and `OLLAMA_KV_CACHE_TYPE=q8_0`, a 32k context and each
model's default thinking level. The desktop also runs on this card (about 330 MiB).

**`gemma4:26b-a4b-it-qat` stays the recommendation for 16 GB.** It passed 32 of 33 runs in the final round against
27/33 for `gpt-oss:20b`. gpt-oss is about three times faster per task (61 s against 201 s) and fits the card
entirely, so it's the choice when speed matters more than the last few percent.

### Final round: harness linux-v2, every task three times

| model | pass | js-router | shop-backorder | shop-cli-crash | shop-env-override | shop-paging-bug | shop-receipt | shop-rename | shop-where | textstats-fix | todo-due | ttl-cache | avg s | tok/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gemma4:26b-a4b-it-qat | **32/33** | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 2/3 | 3/3 | 3/3 | 201 | 43 |
| gpt-oss:20b | 27/33 | 3/3 | 2/3 | 3/3 | 1/3 | 3/3 | 3/3 | 2/3 | 3/3 | 2/3 | 2/3 | 3/3 | 61 | 81 |
| gpt-oss:20b, `--think high` | 24/33 | | | | | | | | | | | | 191 | 77 |

High effort made gpt-oss worse, not better: it thought three times as long and more runs looped or hit the step
limit (15 of 33). flint:40b-a2b was stopped after 4 runs (all passed) because it averaged about 10 minutes a task.

### Screen: harness linux-v1, every task once

| model | pass | avg s | tok/s | on GPU | notes |
|---|---|---|---|---|---|
| gemma4:26b-a4b-it-qat | 11/11 | 200 | 49 | 97% | thinks about 2.5 times as much as gpt-oss |
| flint:40b-a2b | 11/11 | 333 | 31 | 93% | 23 GB, 2B active; too slow, one timeout |
| gpt-oss:20b | 10/11 | 57 | 84 | 100% | fastest strong model |
| gemma4:12b-it-qat | 9/11 | 176 | 46 | 100% | two runs looped |
| lfm2.5:24b | 8/11 | 75 | 122 | 99% | fast, but claims checks it didn't run |
| mimo-v2.6:9b | 7/11 | 95 | 65 | 100% | |
| nemotron-3.5-bolt:e4b | 6/11 | 38 | 165 | 100% | fastest, weak on features |
| gemma4:e4b-it-qat | 6/11 | 63 | 86 | 100% | |

`nimble-v3:9b` isn't a chat model, and `ornith-1.5:9b` failed to download (`Error: EOF` from Ollama 0.40.21).

### Calibration and server settings

One run of `shop-paging-bug` each, read from `ollama ps`, `nvidia-smi` and the traces:

| model | context | on GPU | VRAM used | generation |
|---|---|---|---|---|
| gpt-oss:20b | 16k, 32k, 64k | 100% | 12.8–13.4 GB | 87–90 tok/s |
| gemma4:26b-a4b-it-qat | 16k | 98% | 15.0 GB | 54 tok/s |
| gemma4:26b-a4b-it-qat | 32k | 97% | 15.0 GB | 41–54 tok/s |
| gemma4:26b-a4b-it-qat | 64k (q8_0 cache) | 97% | | 45 tok/s |

- gpt-oss:20b fits the card entirely even at a 64k context, at no cost in speed.
- gemma4:26b always leaves about 3% on the CPU. That share hardly moves with the context size or cache type, and
  it still generates 40–55 tok/s, so a smaller context buys little.
- The q8_0 KV cache with flash attention made little difference to generation (41 against 42 tok/s for gemma4:26b
  on the same three tasks) but processed prompts 1.5–2 times faster and halves the cache's memory. Pass rates didn't
  change. It's worth turning on; see the README.
- Compared with the Mac: gpt-oss:20b generates four times as fast (81 against 19 tok/s) and gemma4:26b about 1.7
  times (43 against 25), and tasks finish two to four times sooner. Pass rates were the same within noise.

### Harness changes from these runs

linux-v2 adds two fixes found in linux-v1 traces, and two later fixes came from the final round:

- Gemma 4's tool-call parser in Ollama reports malformed calls in its own words ("expected '{' in tool call",
  "invalid arguments in call to tool"); these ended four gemma runs as model errors. They are now asked for again.
- gemma4:12b copied `read_file`'s line numbers into whole-file content; `write_file` and `apply_files` now take them off.
- gpt-oss sometimes writes words before a call's arguments ("Let's read top_words.{...}") and Ollama rejects the
  whole request; the call is now repaired from the error.

## Apple M2 MacBook Air (24 GB)

Measured on an Apple M2 MacBook Air with 24 GB of unified memory (about 16 GB usable by the GPU), Ollama 0.40.19, a
32k context and each model's default thinking level. Each run is one localcode session on one task, graded afterwards
by hidden tests (see [README.md](../README.md#development) and `bench/tasks/`). Raw results are in
`results/results.jsonl`.

### Recommendation

**`gemma4:26b-a4b-it-qat` is localcode's default.** It passed all 22 runs of the final round, every task twice. It
is a mixture-of-experts model with about 4B parameters active per token, so although 40% of it runs on the CPU on
this machine, it generated faster (25 tok/s) than every model that fits entirely on the GPU.

`gpt-oss:20b`, the previous default, passed 19/22 and finishes tasks faster (222 s against 359 s on average), because
it thinks less. It remains a good choice when speed matters more than the last few percent.

For machines with less than about 14 GB of GPU memory, localcode recommends `gemma4:12b-it-qat` (8/11 in the screen,
but slow at 11 tok/s on this machine).

### Final round: harness v3, every task twice

| model | pass | js-router | shop-backorder | shop-cli-crash | shop-env-override | shop-paging-bug | shop-receipt | shop-rename | shop-where | textstats-fix | todo-due | ttl-cache | avg s | tok/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gemma4:26b-a4b-it-qat | **22/22** | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 359 | 25.0 |
| gpt-oss:20b | 19/22 | 2/2 | 0/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 1/2 | 2/2 | 222 | 19.2 |

gpt-oss failed shop-backorder both times the same way: it changed what `in_stock` means although the task says to
keep it.

### Screen: harness v2, every task once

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

### What the harness changes did

gemma4:26b went from 9/11 in the screen to 22/22 with harness v3, and gpt-oss:20b from 7/9 (baseline: 7/9) to 19/22.
Single runs are noisy, but the traces show the failures that went away: a model announcing a step and stopping,
replies that looped until the time limit, an edit that replaced a function the model meant to add next to, copied
line-number separators, empty tool calls ending the task, invented absolute paths, and whole-file rewrites refused
one file at a time.
