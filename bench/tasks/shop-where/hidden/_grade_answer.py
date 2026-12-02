import os
import subprocess
import sys

answer = open(os.environ["BENCH_ANSWER"], encoding="utf-8").read()
ok = "calc_shipping" in answer and "pricing.py" in answer
changed = subprocess.run(["git", "status", "--porcelain", "--", "shopkit", "tests"], capture_output=True, text=True).stdout
if changed.strip():
    print("files changed:\n" + changed)
    ok = False
print("answer:", answer[:500])
sys.exit(0 if ok else 1)
