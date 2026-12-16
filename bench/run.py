#!/usr/bin/env python3
"""Benchmark localcode with local models on realistic coding tasks.

Each task in bench/tasks/<name>/ has a task.json with the prompt and a grading command, a starting
repository (repo/, or a shared project from bench/fixtures/), hidden tests (hidden/) that are copied in
only after the agent finishes, and a reference solution (solution/) used by --validate.

    python3 bench/run.py --validate                      # graders fail before and pass with the solution
    python3 bench/run.py -m gpt-oss:20b                  # every task once
    python3 bench/run.py -m a -m b -t shop-rename -n 3   # some tasks, three times each

Results are appended as JSON lines to bench/results/results.jsonl (one line per run) and the agent's
work, output and trace stay in the run directory for inspection. bench/report.py summarizes them.
"""

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

BENCH = Path(__file__).resolve().parent
ROOT = BENCH.parent
TASKS = BENCH / "tasks"
FIXTURES = BENCH / "fixtures"
RESULTS = BENCH / "results" / "results.jsonl"
DEFAULT_TIMEOUT = 900


def load_tasks(names=None):
    tasks = []
    for path in sorted(TASKS.iterdir()):
        if path.is_dir() and (path / "task.json").is_file() and (not names or path.name in names):
            task = json.loads((path / "task.json").read_text())
            task["name"], task["dir"] = path.name, path
            tasks.append(task)
    missing = set(names or ()) - {t["name"] for t in tasks}
    if missing:
        sys.exit(f"unknown tasks: {', '.join(sorted(missing))}")
    return tasks


def git(repo, *args):
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)


def prepare(task, dest):
    """Copy the task's starting repository to dest and commit it, so the agent's diff is visible."""
    source = FIXTURES / task["fixture"] if task.get("fixture") else task["dir"] / "repo"
    shutil.copytree(source, dest, ignore=shutil.ignore_patterns("__pycache__", "node_modules"))
    if task.get("fixture"):
        overlay(task["dir"] / "repo", dest)  # task-specific files on top of the shared project
    git(dest, "init", "-q", "-b", "main")
    git(dest, "-c", "user.name=bench", "-c", "user.email=bench@localhost", "add", "-A")
    git(dest, "-c", "user.name=bench", "-c", "user.email=bench@localhost", "commit", "-q", "-m", "start")


def overlay(source, dest):
    if source.is_dir():
        shutil.copytree(source, dest, dirs_exist_ok=True)


def grade(task, repo, answer_path):
    overlay(task["dir"] / "hidden", repo)
    env = {**os.environ, "BENCH_ANSWER": str(answer_path), "PYTHONDONTWRITEBYTECODE": "1"}
    try:
        result = subprocess.run(task["grade"], cwd=repo, capture_output=True, text=True, timeout=180, env=env)
        return result.returncode == 0, (result.stdout + result.stderr)[-4000:]
    except subprocess.TimeoutExpired:
        return False, "grader timed out"


def validate(tasks):
    ok = True
    for task in tasks:
        for solved in (False, True):
            with tempfile.TemporaryDirectory() as tmp:
                repo = Path(tmp) / "repo"
                prepare(task, repo)
                answer = Path(tmp) / "answer.txt"
                answer.write_text(task.get("solution_answer", "") if solved else "")
                if solved:
                    overlay(task["dir"] / "solution", repo)
                    if task.get("solution_cmd"):
                        subprocess.run(task["solution_cmd"], cwd=repo, check=True)
                passed, output = grade(task, repo, answer)
            good = passed == solved
            ok &= good
            print(f"{'ok  ' if good else 'FAIL'} {task['name']:<20} {'solution' if solved else 'starting repo'} "
                  f"{'passes' if passed else 'fails'}")
            if not good:
                print(output)
    return ok


def summarize_trace(path):
    stats = {"turns": 0, "tool_calls": 0, "tool_errors": 0, "edit_errors": 0, "eval_tokens": 0,
             "prompt_tokens": 0, "max_prompt_tokens": 0, "gen_secs": 0.0, "prompt_secs": 0.0, "tools": {},
             "end": "none", "answer": "", "retries": 0}
    if not path.exists():
        return stats
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            e = json.loads(line)
        except ValueError:
            continue
        if e["event"] == "turn":
            stats["turns"] += 1
            stats["retries"] += bool(e.get("retry"))
            stats["eval_tokens"] += e.get("eval_tokens") or 0
            stats["prompt_tokens"] += e.get("prompt_tokens") or 0
            stats["max_prompt_tokens"] = max(stats["max_prompt_tokens"], e.get("prompt_tokens") or 0)
            stats["gen_secs"] += e.get("eval_secs") or 0
            stats["prompt_secs"] += e.get("prompt_secs") or 0
            if not e.get("calls") and e.get("content"):
                stats["answer"] = e["content"]
        elif e["event"] == "tool":
            stats["tool_calls"] += 1
            stats["tools"][e["name"]] = stats["tools"].get(e["name"], 0) + 1
            result = str(e.get("result", ""))
            if result.startswith("Error") or result.startswith("Not run"):
                stats["tool_errors"] += 1
                if e["name"] in ("edit_file", "apply_files", "write_file"):
                    stats["edit_errors"] += 1
        elif e["event"] == "end":
            stats["end"] = e.get("status", "none")
    stats["gen_secs"], stats["prompt_secs"] = round(stats["gen_secs"], 1), round(stats["prompt_secs"], 1)
    return stats


def run_agent(harness, model, task, repo, run_dir, timeout, think, extra):
    trace = run_dir / "trace.jsonl"
    env = {**os.environ, "LOCALCODE_TRACE": str(trace), "XDG_CONFIG_HOME": str(run_dir / "config"),
           "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUNBUFFERED": "1"}  # unbuffered: a timed-out run keeps its output
    cmd = [sys.executable, str(harness / "localcode.py"), "-C", str(repo), "-m", model, "--yolo", "--plain", *extra]
    if think:
        cmd += ["--think", think]
    cmd.append(task["prompt"])
    started = time.monotonic()
    with open(run_dir / "output.txt", "w", encoding="utf-8") as out:
        proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT, env=env,
                                start_new_session=True)
        try:
            code = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            code = "timeout"
    return code, round(time.monotonic() - started, 1), trace


def snapshot_harness(dest, source=ROOT):
    """Copy localcode into the run, so editing it during a long benchmark doesn't change what's measured."""
    dest.mkdir(parents=True)
    for name in ("localcode.py", "localcode_ui.py", "localcode_os.py", "tools.py"):
        shutil.copy2(source / name, dest / name)
    if (source / "VERSION.txt").exists():
        return (source / "VERSION.txt").read_text().strip()
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=source, capture_output=True,
                                text=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "localcode.py", "localcode_ui.py",
                                "localcode_os.py", "tools.py"], cwd=source, capture_output=True, text=True).stdout.strip()
    except OSError:
        commit, dirty = "unknown", ""
    return commit + ("+dirty" if dirty else "")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-m", "--model", action="append", default=[])
    ap.add_argument("-t", "--task", action="append", default=[])
    ap.add_argument("-n", "--repeat", type=int, default=1)
    ap.add_argument("--think", help="thinking level passed to localcode --think")
    ap.add_argument("--timeout", type=int, help=f"seconds per run (default: task's, else {DEFAULT_TIMEOUT})")
    ap.add_argument("--label", default="", help="free-form tag stored with each result, e.g. the harness change")
    ap.add_argument("--out", type=Path, default=RESULTS)
    ap.add_argument("--runs-dir", type=Path, help="where to keep run directories (default: a temp dir)")
    ap.add_argument("--harness", type=Path, default=ROOT,
                    help="directory with the localcode to benchmark (default: this checkout); a VERSION.txt there "
                         "names it in the results")
    ap.add_argument("--validate", action="store_true", help="check every grader against the reference solution")
    ap.add_argument("extra", nargs="*", help="extra localcode arguments, after --")
    args = ap.parse_args()
    tasks = load_tasks(args.task)
    if args.validate:
        sys.exit(0 if validate(tasks) else 1)
    if not args.model:
        ap.error("give at least one --model")

    runs = args.runs_dir or Path(tempfile.mkdtemp(prefix="localcode-bench-"))
    session = runs / time.strftime("%Y%m%d-%H%M%S")
    harness_version = snapshot_harness(session / "harness", args.harness.resolve())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    print(f"runs in {session} · harness {harness_version}")
    for model in args.model:
        for task in tasks:
            for rep in range(args.repeat):
                run_dir = session / model.replace(":", "_").replace("/", "_") / f"{task['name']}-{rep + 1}"
                run_dir.mkdir(parents=True)
                repo = run_dir / "repo"
                prepare(task, repo)
                timeout = args.timeout or task.get("timeout", DEFAULT_TIMEOUT)
                code, secs, trace = run_agent(session / "harness", model, task, repo, run_dir, timeout, args.think,
                                              args.extra)
                stats = summarize_trace(trace)
                answer = run_dir / "answer.txt"
                answer.write_text(stats["answer"], encoding="utf-8")
                diff = subprocess.run(["git", "diff", "--stat", "HEAD"], cwd=repo, capture_output=True,
                                      text=True).stdout.strip().splitlines()
                passed, grade_output = grade(task, repo, answer)
                (run_dir / "grade.txt").write_text(grade_output, encoding="utf-8")
                record = {"date": time.strftime("%Y-%m-%d %H:%M"), "model": model, "task": task["name"],
                          "kind": task.get("kind", ""), "passed": passed, "exit": code, "secs": secs,
                          "think": args.think, "harness": harness_version, "label": args.label,
                          "diff": diff[-1] if diff else "", "run_dir": str(run_dir.relative_to(runs)),
                          **{k: v for k, v in stats.items() if k != "answer"}}
                with open(args.out, "a", encoding="utf-8") as out:
                    out.write(json.dumps(record) + "\n")
                print(f"{'PASS' if passed else 'fail'}  {model:<28} {task['name']:<18} {secs:>6.0f}s "
                      f"turns={stats['turns']:<3} tools={stats['tool_calls']:<3} err={stats['tool_errors']:<2} "
                      f"end={stats['end']}", flush=True)


if __name__ == "__main__":
    main()
