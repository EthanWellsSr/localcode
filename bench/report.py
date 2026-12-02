#!/usr/bin/env python3
"""Summarize bench/results/results.jsonl as Markdown tables.

    python3 bench/report.py                    # every result
    python3 bench/report.py --label baseline   # only runs with this label
    python3 bench/report.py --since 2026-12-01
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results" / "results.jsonl"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", type=Path, default=RESULTS)
    ap.add_argument("--label", action="append", default=[])
    ap.add_argument("--model", action="append", default=[])
    ap.add_argument("--since", default="")
    args = ap.parse_args()
    rows = [json.loads(line) for line in args.file.read_text().splitlines() if line.strip()]
    rows = [r for r in rows if (not args.label or r.get("label") in args.label)
            and (not args.model or r["model"] in args.model) and r["date"] >= args.since]
    if not rows:
        print("No results.")
        return
    tasks = sorted({r["task"] for r in rows})
    groups = defaultdict(list)
    for r in rows:
        groups[(r["model"], r.get("label", ""))].append(r)

    header = ["model", "label", "pass", *tasks, "avg s", "avg tok", "tool err"]
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    ordered = sorted(groups.items(), key=lambda kv: -sum(r["passed"] for r in kv[1]) / len(kv[1]))
    for (model, label), runs in ordered:
        cells = []
        for task in tasks:
            done = [r for r in runs if r["task"] == task]
            cells.append(f"{sum(r['passed'] for r in done)}/{len(done)}" if done else "")
        passed = sum(r["passed"] for r in runs)
        avg_secs = sum(r["secs"] for r in runs) / len(runs)
        avg_tok = sum(r.get("eval_tokens", 0) for r in runs) / len(runs)
        errors = sum(r.get("tool_errors", 0) for r in runs)
        print(f"| {model} | {label} | {passed}/{len(runs)} | " + " | ".join(cells)
              + f" | {avg_secs:.0f} | {avg_tok:.0f} | {errors} |")

    print("\nEndings:")
    for (model, label), runs in ordered:
        ends = defaultdict(int)
        for r in runs:
            ends[r.get("end", "?") if r["exit"] != "timeout" else "timeout"] += 1
        print(f"- {model} [{label}]: " + ", ".join(f"{k} {v}" for k, v in sorted(ends.items())))


if __name__ == "__main__":
    main()
