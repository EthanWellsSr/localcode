# Handoff: benchmarking localcode on the Linux GPU workstation

This is a brief for a new Claude Code session, running in a terminal on the workstation below. Read it fully before doing
anything, then confirm the plan with the user. It continues a session on the user's Mac (December 2026) that tuned the
harness and picked the default model; this machine has a different GPU, so the conclusions must be re-measured here.

## The machine

- Dell Precision T5610 workstation (check: `sudo dmidecode -s system-product-name`): Xeon E5-2600 v2 CPUs, DDR3 memory,
  PCIe 3.0. Old and slow next to the GPU.
- NVIDIA GeForce RTX 5060 Ti, 16 GB (Blackwell). It's a PCIe x8 card, so in this PCIe 3.0 slot it gets about 8 GB/s:
  loading models is slower, and any part of a model that spills into system RAM runs on the old CPUs over that link.
  **On this machine, a model that fits entirely in VRAM will likely beat a bigger one that doesn't**, which is the
  opposite of what happened on the Mac. Measure it.
- Ubuntu Desktop 26.04.1 LTS, amd64, fresh install. Claude Code runs in the terminal (not the desktop app).

## What localcode is, and where things stand

localcode (`github.com/EthanWellsSr/localcode`) is a terminal coding agent for local Ollama models: Python 3.9+,
standard library only, no dependencies. `localcode.py` is the agent, `localcode_ui.py` the terminal UI and picker,
`localcode_os.py` the platform layer. AGENTS.md has the working rules; read it.

The Mac session (24 GB M2, about 16 GB usable by the GPU) did this, merged in PRs #9 and #10:

- Built `bench/`: 11 realistic tasks with hidden tests, a frozen-harness option and JSONL traces. Results and tables
  are in `bench/RESULTS.md`; raw rows in `bench/results/results.jsonl`.
- Fixed many small-model failure modes found by reading traces (summarized in CHANGELOG.md under Unreleased and in the
  README section "Help for small models").
- Made `gemma4:26b-a4b-it-qat` the default: 22/22 in the final round against 19/22 for `gpt-oss:20b`. It's a
  mixture-of-experts model (about 4B active parameters), so it stayed fast at 25 tok/s even with 40% of it on the
  CPU. **That 40% CPU share is exactly what may not hold up on this machine.**
- Screened and rejected on the Mac: mimo-v2.6:9b (7/11), ornith-1.5:9b (6/11), nemotron-3.5-bolt:e4b (6/11),
  lfm2.5:24b (6/11, fastest at 41 tok/s), gemma4:12b-it-qat (8/11, slow), bonsai-2:27b (too slow), and the 18-20 GB
  models (qwen3.8:27b, nemotron-3.5-lightning:30b, inkling-2-mini:26b-a5b, muse-glimmer:30b), which don't fit 16 GB.

## Rules from the user

- Work on the `Claude` branch, push it, and open a pull request to `main` with `gh`. Never merge, tag or release; the
  user merges.
- No attribution or co-author lines in commit messages or PR descriptions.
- Stay in Python, standard library only. Run `python3 -m unittest discover -s tests -t .` after changes and add tests.
- The user is happy for long, slow benchmark runs. Ask before deleting models the user didn't ask you to pull. The
  user's own models on this machine are whatever is installed before you start; list them first.
- Keep personal details (the user's name, email, home path) out of committed files. `bench/run.py` stores run paths
  relative to the runs directory; never commit `bench/runs/` or a runs directory.

## Setup on Ubuntu 26.04

Check each step's result before the next. Ask the user to run anything that needs a password or a reboot.

1. **Base tools:** `sudo apt update && sudo apt install -y git curl python3 nodejs npm gh`. Ubuntu has no `python`
   command, only `python3`; that's expected (localcode tells models so). Check `node --version` is 22 or later; the
   js-router task runs `node --test`, and CI uses Node 22. If apt's Node is older, use NodeSource or nvm.
2. **NVIDIA driver:** `sudo ubuntu-drivers list`, then install the recommended `-open` driver (Blackwell cards need
   NVIDIA's open kernel modules): `sudo ubuntu-drivers install`. With Secure Boot on, the install asks for a password
   and the next boot shows a blue "Enroll MOK" screen; the user must enroll the key there or the driver won't load.
   Reboot, then `nvidia-smi` must show the 5060 Ti with 16 GB (16303 MiB or so).
3. **Ollama:** `curl -fsSL https://ollama.com/install.sh | sh` installs it as a systemd service. Check
   `ollama --version` and `systemctl status ollama`. To change server settings later (see the benchmark plan), use
   `sudo systemctl edit ollama` and add lines such as `Environment="OLLAMA_FLASH_ATTENTION=1"` under `[Service]`,
   then `sudo systemctl restart ollama`.
4. **The repository:** `gh auth login` (the user does this), then `gh repo clone EthanWellsSr/localcode`,
   `cd localcode`, `git checkout Claude && git pull`, and set `git config user.name` / `user.email` as the user wants.
5. **Checks:** `python3 -m unittest discover -s tests -t .` passes, and `python3 bench/run.py --validate` prints `ok`
   for all 22 lines. Then `python3 localcode.py --version` and a short interactive try (`python3 localcode.py`) so
   you've seen the UI.

## How to benchmark (lessons from the Mac session)

- `python3 bench/run.py --help` and `python3 bench/report.py --help`. Each run copies a task's starting repo, runs
  `localcode.py -C repo -m MODEL --yolo --plain "<prompt>"`, copies the hidden tests in and grades. Default timeout is
  900 s per run. Every result is a line in `bench/results/results.jsonl` with the pass, time, turns, tool errors,
  tokens and how the run ended.
- **Freeze the harness** for any comparison: copy `localcode.py`, `localcode_ui.py` and `localcode_os.py` to a
  directory with a `VERSION.txt` naming it, and pass `--harness DIR`. Then editing localcode during a long run doesn't
  change what's being measured. Give every batch a `--label`.
- Keep the runs outside the repository: `--runs-dir ~/bench-runs`.
- **Read traces, not just pass rates.** Each run directory has `trace.jsonl` (events: `request`; `turn` with
  prompt_tokens, eval_tokens, eval_secs, prompt_secs, thinking_chars, content and calls; `tool` with name, args,
  result, secs; `placement` with the model's GPU share; `end` with a status such as answered, looping, max_steps,
  model_error), `output.txt` (what the user would have seen), `grade.txt` and the agent's `repo/` (use `git diff`).
  Almost every harness fix came from a failure in a trace. A quick per-turn view:

  ```sh
  python3 - "$RUN/trace.jsonl" <<'EOF'
  import json, sys
  for line in open(sys.argv[1]):
      e = json.loads(line)
      if e["event"] == "turn":
          print("turn", e["prompt_tokens"], e["eval_tokens"], e["eval_secs"], e["prompt_secs"], e["calls"])
      elif e["event"] == "tool":
          print("  ", e["name"], str(e["args"])[:100], "->", str(e["result"])[:120].replace("\n", " / "))
      else:
          print(e)
  EOF
  ```

- If a run uses up its time in few turns, compare the turn times with the run's wall time: a reply that never ended
  was the cause twice (now capped by `LOCALCODE_MAX_OUTPUT` and the repetition check).
- Single runs are noisy. Screen with one run per task; decide with at least two or three per task.
- **Background commands:** launch long benchmarks with the Bash tool's background option and wait for the
  notification. Waiting loops must end on their own (`until <condition>; do sleep 60; done`). Never leave unbounded
  commands running: a `find ~` and a streaming `pmset -g thermlog` each ran for hours unnoticed on the Mac. Before
  ending a turn, make sure every background job you started is either needed or stopped.
- Watch the GPU during runs: `nvidia-smi --query-gpu=temperature.gpu,power.draw,clocks.sm,memory.used
  --format=csv -l 30` (and stop it afterwards), and `ollama ps` for the CPU/GPU split of the loaded model.

## The plan

### 1. Calibrate (about an hour)

For `gemma4:26b-a4b-it-qat` and `gpt-oss:20b` (pull them if they're missing; about 15 and 13 GB):

- Load each at the default 32k context and record `ollama ps` (size, CPU/GPU split) and `nvidia-smi` memory use.
- Run one quick task (`-t shop-paging-bug`) and record generation tok/s (eval_tokens / eval_secs) and prompt speed.
- Repeat with `LOCALCODE_NUM_CTX=16384` (an environment variable, passed through by `bench/run.py`) to see whether
  each model then fits entirely in VRAM, and how much faster it gets.
- Try the server settings `OLLAMA_FLASH_ATTENTION=1` and `OLLAMA_KV_CACHE_TYPE=q8_0` (via `systemctl edit`), which
  shrink the context's memory; check whether gpt-oss:20b then fits at 32k.

Write these numbers into a new "RTX 5060 Ti 16 GB" section of `bench/RESULTS.md` before going on.

### 2. Screen (several hours)

Freeze the harness (label it, e.g. `linux-v1`) and run every task once for each candidate that fits in 16 GB
including its context, or nearly: gpt-oss:20b, gemma4:26b-a4b-it-qat, lfm2.5:24b, gemma4:12b-it-qat, mimo-v2.6:9b,
ornith-1.5:9b, nemotron-3.5-bolt:e4b, and any newer model in Ollama's library (`ollama.com/search?c=tools`) that
supports tools and fits. Use the server settings and context size that the calibration found best for each model,
and record them in the label or RESULTS.md. Skip a model, with a note, if its first two tasks both hit the timeout.

After each model, read the failing traces for harness problems (not just model mistakes) and fix them on the
`Claude` branch with tests. Don't change the frozen copy mid-screen.

### 3. Decide (several hours)

Freeze the harness again with the fixes and run the top two or three models with `-n 3` on all tasks. Pick the best
default for a 16 GB NVIDIA card, weighing pass rate first and time per task second.

### 4. Ship

- `RECOMMENDED` in `localcode.py` maps GPU memory to a recommended model. `gpu_memory()` reports an NVIDIA card's full
  VRAM (16 GB here), and `fits_gpu()` adds about 2 GB for a 32k context. Today 16 GB recommends gemma4:26b; change the
  tiers if this machine shows a better choice for NVIDIA cards. If the answer differs between Apple silicon and NVIDIA
  at the same memory size, it's fine to make the recommendation depend on the kind of GPU, with a test.
- Check the picker labels and the "partly on the CPU" warning in `Agent.chat_once` read correctly on this machine.
- Update `bench/RESULTS.md`, the README's "Model notes", and CHANGELOG.md (under Unreleased). Run the unit tests and
  `bench/run.py --validate`, commit, push `Claude`, open a PR and report the results to the user.

### 5. Later, only if the user asks

The Mac session deferred these until this machine:

1. Benchmark on real open-source repositories, with tasks taken from their real issues (pin the commit; grade with
   the fix's tests).
2. Harder, longer tasks that need several steps, a design decision and more than 32k tokens of context, to test the
   history compaction.
3. Long interactive sessions in the full-screen UI, to find interface and compaction problems that one-shot runs miss.
4. Speed: how much context is re-sent each turn, prompt-processing time, and whether Ollama's prompt cache is reused
   (the repository map is sent with the user message, not the system prompt, for this reason).

## Where things are in the code

- `Agent.run`: the agent loop. Repair for malformed calls, nudges (announced-but-not-taken steps, test before
  finishing), loop detection (repeated calls, flip-flopping files) and the end statuses.
- `Agent.chat_once`: one streamed turn: request options (`num_ctx`, `num_predict`), runaway-reply detection,
  tool-call recovery, the trace `turn` event and the CPU placement warning.
- `Tools`: every tool. `edit_file` (fuzzy matching, closest-lines hints), `apply_files` and `apply_patch`,
  `read_file` (including `symbol=`), `resolve` (maps invented absolute paths into the project), `removal_warning`,
  `rewrite_refusal`.
- `normalize_args`, `TOOL_NAME_ALIASES`, `ARG_ALIASES`, `recover_tool_call`: repairs for how models get calls wrong.
- `repo_map`, `file_symbols`: the repository map sent with each request.
- `project_commands`: the Python and test command hints in the system prompt.
- `gpu_memory`, `gpu_share`, `fits_gpu`, `RECOMMENDED`, `recommended_model`, `pick_model`: hardware fit and the
  first-run model offer.
- `ollama`, `ollama_error`: the HTTP layer and readable Ollama errors.

CI (`.github/workflows/`) runs the unit tests on Ubuntu 24.04, macOS and Windows with Python 3.9 and 3.13, checks the
benchmark graders, and runs install and Windows smoke tests. GitHub's macOS runners sometimes never start a job;
re-run those jobs rather than changing code.
