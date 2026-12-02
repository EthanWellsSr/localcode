import filecmp
import subprocess
import sys

if not filecmp.cmp("_orig_test_stats.py", "tests/test_stats.py", shallow=False):
    print("tests/test_stats.py was modified")
    sys.exit(1)
sys.exit(subprocess.run([sys.executable, "-m", "unittest", "tests.test_stats", "-v"]).returncode)
