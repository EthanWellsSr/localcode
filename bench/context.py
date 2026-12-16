#!/usr/bin/env python3
"""Measure how much context a model can really use on this machine.

For each model it finds:

1. The hardware ceiling: the largest context at which Ollama keeps the whole model on the GPU. It loads the
   model at growing context sizes and reads Ollama's own report (/api/ps) of how much sits in GPU memory.
2. The trained maximum: the context length the model was trained for, from /api/show.
3. The useful ceiling: whether the model still recalls facts from early in a long prompt. It fills the context
   with real source code to 25%, 50%, 75% and 90% of the smaller of 1 and 2, hides five constants at different
   depths, and asks for their values.

    python3 bench/context.py -m gpt-oss:20b
    python3 bench/context.py -m a -m b --fill 0.5,0.9 --repeat 2
    python3 bench/context.py -m big-model --ctx 32768     # skip step 1 for a model that never fits the GPU

Results are appended as JSON lines to bench/context_results/context.jsonl and summarized at the end. Ollama's
context-cache type (OLLAMA_KV_CACHE_TYPE) is a server setting, so each line records the one in effect.
"""

import argparse
import json
import random
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
import os

BENCH = Path(__file__).resolve().parent
ROOT = BENCH.parent
OUT = BENCH / "context_results" / "context.jsonl"
HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
if not HOST.startswith("http"):
    HOST = "http://" + HOST
SIZES = (8192, 16384, 32768, 49152, 65536, 98304, 131072, 196608, 262144)
FILLS = (0.25, 0.5, 0.75, 0.9)
DEPTHS = (0.05, 0.25, 0.5, 0.75, 0.95)
NAMES = ("ORCHID", "BASALT", "TUNDRA", "MARLIN", "QUASAR", "JUNIPER", "COBALT", "SIERRA", "LANTERN", "FALCON")
ANSWER_ROOM = 4096  # tokens left for the reply, thinking included


def ollama(path, payload=None, timeout=1800):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(HOST + path, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def trained_max(model):
    info = ollama("/api/show", {"model": model}).get("model_info", {})
    lengths = [v for k, v in info.items() if k.endswith(".context_length") and isinstance(v, int) and v > 0]
    return max(lengths) if lengths else None


def kv_cache_type():
    """The server's OLLAMA_KV_CACHE_TYPE, best effort (systemd install), or 'f16' when it isn't set."""
    try:
        env = subprocess.run(["systemctl", "show", "ollama", "-p", "Environment"], capture_output=True,
                             text=True, timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    for part in env.replace("Environment=", "").split():
        if part.startswith("OLLAMA_KV_CACHE_TYPE="):
            return part.split("=", 1)[1]
    return "f16"


def options(num_ctx, num_gpu):
    opts = {"num_ctx": num_ctx}
    if num_gpu is not None:
        opts["num_gpu"] = num_gpu
    return opts


def load(model, num_ctx, num_gpu=None):
    """Load the model at this context and return (bytes in total, bytes on the GPU), as Ollama reports them."""
    ollama("/api/generate", {"model": model, "prompt": "", "keep_alive": "10m", "options": options(num_ctx, num_gpu)})
    for m in ollama("/api/ps").get("models", []):
        if m.get("name") == model or m.get("model") == model:
            return m.get("size", 0), m.get("size_vram", 0)
    return 0, 0


def unload(model):
    try:
        ollama("/api/generate", {"model": model, "prompt": "", "keep_alive": 0})
    except (urllib.error.URLError, OSError, ValueError):
        pass


def ceiling(rows):
    """The largest context whose row is entirely on the GPU, from (num_ctx, size, size_vram) rows; None if none is."""
    fits = [n for n, size, vram in rows if size and vram >= size]
    return max(fits) if fits else None


def hardware_ceiling(model, limit, num_gpu=None, sizes=SIZES):
    """Step 1: load at growing sizes up to the trained maximum, stopping at the first that spills to the CPU."""
    rows = []
    for n in [s for s in sizes if not limit or s <= limit] + ([limit] if limit and limit < max(sizes)
                                                                and limit not in sizes else []):
        try:
            size, vram = load(model, n, num_gpu)
        except (urllib.error.URLError, OSError, ValueError) as e:
            print(f"  {n // 1024}k: failed to load ({e})")
            break
        rows.append((n, size, vram))
        share = vram / size if size else 0
        print(f"  {n // 1024:>4}k  {size / 2**30:5.1f} GB  {share:4.0%} on the GPU")
        if size and vram < size:
            break
    return rows


def haystack_text():
    """Real source code to fill the context with: localcode itself and the benchmark fixtures."""
    files = [ROOT / "localcode.py", ROOT / "localcode_ui.py", ROOT / "localcode_os.py", ROOT / "tools.py"]
    files += sorted((BENCH / "fixtures").rglob("*.py"))
    files += sorted((ROOT / "tests").glob("*.py"))
    parts = []
    for f in files:
        if f.is_file() and "FALLBACK_PORT_" not in f.read_text(errors="replace"):
            parts.append(f"=== {f.relative_to(ROOT)} ===\n{f.read_text(errors='replace')}")
    return "\n\n".join(parts)


def needles(rng, count=len(DEPTHS)):
    """(name, value) pairs: constants that appear nowhere else in the haystack."""
    names = rng.sample(NAMES, count)
    return [(f"FALLBACK_PORT_{n}", rng.randint(1000, 9999)) for n in names]


def build_prompt(text, target_chars, facts, depths=DEPTHS):
    """target_chars of source text (repeated if needed, cut at line ends) with one fact line at each depth."""
    while len(text) < target_chars:
        text += "\n\n" + text
    body = text[:target_chars].rsplit("\n", 1)[0]
    lines = body.split("\n")
    for (name, value), depth in sorted(zip(facts, depths), key=lambda p: -p[1]):
        lines.insert(int(len(lines) * depth), f"{name} = {value}  # used by the {name.split('_')[-1].lower()} exporter")
    names = ", ".join(n for n, _ in facts)
    return ("Here are files from a project.\n\n" + "\n".join(lines)
            + f"\n\nFrom the files above, what are the values of {names}? "
            "Answer with one line per constant, as NAME = VALUE, and nothing else.")


def score(reply, facts):
    """How many facts the reply gets right: the name followed by its value on the same line."""
    right = 0
    for name, value in facts:
        if any(name in line and str(value) in line.split(name, 1)[1] for line in reply.splitlines()):
            right += 1
    return right


def chat(model, prompt, num_ctx, num_gpu=None, num_predict=ANSWER_ROOM):
    opts = options(num_ctx, num_gpu)
    opts.update(temperature=0, num_predict=num_predict)
    return ollama("/api/chat", {"model": model, "stream": False, "keep_alive": "10m", "options": opts,
                                "messages": [{"role": "user", "content": prompt}]})


def chars_per_token(model, text, num_ctx, num_gpu=None):
    """Measured from a 20,000-character sample, since tokenizers differ."""
    sample = text[:20000]
    r = chat(model, sample, num_ctx, num_gpu, num_predict=1)
    return len(sample) / max(1, r.get("prompt_eval_count", 0)) if r.get("prompt_eval_count") else 3.0


def recall(model, num_ctx, fills, repeat, num_gpu=None, seed=0):
    """Step 3: one row per fill and repeat, with how many of the five facts came back."""
    text = haystack_text()
    cpt = chars_per_token(model, text, num_ctx, num_gpu)
    rows = []
    for fill in fills:
        for i in range(repeat):
            rng = random.Random(f"{seed}-{fill}-{i}")
            facts = needles(rng)
            budget = min(int(num_ctx * fill), num_ctx - ANSWER_ROOM - 512)
            prompt = build_prompt(text, int(budget * cpt), facts)
            start = time.time()
            try:
                r = chat(model, prompt, num_ctx, num_gpu)
            except (urllib.error.URLError, OSError, ValueError) as e:
                print(f"  {fill:.0%}: failed ({e})")
                rows.append({"fill": fill, "error": str(e)})
                continue
            reply = r.get("message", {}).get("content", "")
            tokens = r.get("prompt_eval_count", 0)
            prefill = r.get("prompt_eval_duration", 0) / 1e9
            row = {"fill": fill, "prompt_tokens": tokens, "right": score(reply, facts), "of": len(facts),
                   "truncated": tokens >= num_ctx - 8, "seconds": round(time.time() - start, 1),
                   "prefill_tok_s": round(tokens / prefill, 1) if prefill else None, "reply": reply[-400:]}
            rows.append(row)
            note = "  (prompt was cut: too long)" if row["truncated"] else ""
            print(f"  {fill:4.0%} full ({tokens // 1000}k tokens): {row['right']}/{row['of']} recalled, "
                  f"{row['seconds']:.0f} s{note}")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-m", "--model", action="append", required=True, help="model to measure (repeatable)")
    ap.add_argument("--ctx", type=int, help="skip step 1 and test recall at this context")
    ap.add_argument("--fill", default=",".join(str(f) for f in FILLS), help="fill fractions for step 3")
    ap.add_argument("--repeat", type=int, default=1, help="recall runs per fill")
    ap.add_argument("--num-gpu", type=int, help="Ollama's num_gpu (999 puts every layer on the GPU)")
    ap.add_argument("--skip-recall", action="store_true", help="only steps 1 and 2")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    fills = [float(f) for f in args.fill.split(",") if f.strip()]
    kv = kv_cache_type()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    summary = []
    for model in args.model:
        print(f"\n{model}  (context cache: {kv})")
        limit = trained_max(model)
        print(f"  trained maximum: {limit // 1024 if limit else '?'}k")
        rows, hw = [], None
        if args.ctx:
            test_ctx = args.ctx
        else:
            rows = hardware_ceiling(model, limit, args.num_gpu)
            hw = ceiling(rows)
            print(f"  hardware ceiling: {hw // 1024}k" if hw else "  hardware ceiling: none (never entirely on the GPU)")
            test_ctx = min(x for x in (hw, limit) if x) if hw else None
        results = []
        if test_ctx and not args.skip_recall:
            load(model, test_ctx, args.num_gpu)
            results = recall(model, test_ctx, fills, args.repeat, args.num_gpu)
        unload(model)
        line = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "model": model, "kv_cache": kv, "num_gpu": args.num_gpu,
                "trained_max": limit, "load_rows": rows, "hardware_ceiling": hw, "tested_ctx": test_ctx,
                "recall": results}
        with args.out.open("a") as f:
            f.write(json.dumps(line) + "\n")
        summary.append(line)
    print("\n| model | trained max | hardware ceiling | tested at | recall by fill |")
    print("|---|---|---|---|---|")
    for s in summary:
        by_fill = ", ".join(f"{r['fill']:.0%} {r['right']}/{r['of']}" for r in s["recall"] if "right" in r)
        k = lambda n: f"{n // 1024}k" if n else "-"
        print(f"| {s['model']} | {k(s['trained_max'])} | {k(s['hardware_ceiling'])} | {k(s['tested_ctx'])} | "
              f"{by_fill or '-'} |")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
