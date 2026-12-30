"""Windows smoke run for localcode's Windows layer (localcode_os.py). Run by .github/workflows/windows.yml.

Not a unit-test suite: it exercises the real Windows paths end to end (shell choice, command trees and
timeouts, background jobs, auto-mode drive-letter paths, key translation, the clipboard, UTF-8 output, and
one-shot and plain REPL sessions against a fake Ollama server) and prints one PASS/FAIL line per check.
"""

import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
import localcode as lc  # noqa: E402
import localcode_os as los  # noqa: E402
import tools as tl  # noqa: E402

RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append(bool(ok))
    print(("PASS " if ok else "FAIL ") + name + (f"  [{detail}]" if detail else ""), flush=True)


# ---------------------------------------------------------------- fake Ollama

SCRIPT = []


class Ollama(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, obj):
        body = (json.dumps(obj) + "\n").encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self.reply({"models": [{"name": "gpt-oss:20b", "size": 13e9, "details": {"parameter_size": "20B"}}]})

    def do_POST(self):
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])) or b"{}")
        if self.path == "/api/show":
            return self.reply({"capabilities": ["completion", "tools", "thinking"],
                               "thinking": {"values": ["low", "medium", "high"], "default": "medium"}})
        self.reply({"message": SCRIPT.pop(0) if SCRIPT else {"content": "(done)"}, "done": True})


server = HTTPServer(("127.0.0.1", 0), Ollama)
threading.Thread(target=server.serve_forever, daemon=True).start()
HOST = f"http://127.0.0.1:{server.server_port}"


def call(name, args):
    return {"content": "", "tool_calls": [{"function": {"name": name, "arguments": args}}]}


# ---------------------------------------------------------------- shell and command trees

print(f"Python {sys.version.split()[0]}, shell: {los.SHELL_NAME} at {los.SHELL_PATH}")
check("Git Bash found, not WSL", los.SHELL_NAME == "bash" and not los._is_wsl_bash(los.SHELL_PATH), los.SHELL_PATH)
work = Path(tempfile.mkdtemp()).resolve()

code, out = lc.run_process("echo hi; exit 3", str(work), 30, shell=True)
check("bash: output and exit code", (code, out.strip()) == (3, "hi"), repr((code, out)))
code, out = lc.run_process("source /dev/null && echo {a,b} && [[ 1 == 1 ]] && echo ok", str(work), 30, shell=True)
check("bash: source, brace expansion, [[ ]]", out.split() == ["a", "b", "ok"], repr(out))
code, out = lc.run_process("echo ünïcödé ✓", str(work), 30, shell=True)
check("bash: UTF-8 output", "ünïcödé ✓" in out, repr(out))

start = time.monotonic()
code, out = lc.run_process("echo partial; sleep 30; echo never", str(work), 3, shell=True)
took = time.monotonic() - start
check("timeout stops the tree and keeps output", code is None and "partial" in out and "never" not in out
      and took < 15, f"{took:.1f}s {out!r}")

start = time.monotonic()
code, out = lc.run_process("sleep 30 & echo started", str(work), 30, shell=True)
took = time.monotonic() - start
check("background job: returns when the command exits", code == 0 and "started" in out and took < 10,
      f"{took:.1f}s")
check("background job: kept until exit", len(tl.BACKGROUND_TREES) == 1)
tree = next(iter(tl.BACKGROUND_TREES))
check("background job: still running", tree.running())
tl.stop_background()
time.sleep(1)
check("background job: stopped at exit", not tree.running())
tl.BACKGROUND_TREES.clear()

code, out = lc.run_process([sys.executable, "-c", "print('list form')"], str(work), 30)
check("argument-list command", (code, out.strip()) == (0, "list form"), repr(out))

saved = los.SHELL_NAME, los.SHELL_PATH
los.SHELL_NAME, los.SHELL_PATH = "powershell", __import__("shutil").which("powershell")
code, out = lc.run_process('Write-Output "ps $(1 + 1) ✓"; exit 4', str(work), 60, shell=True)
check("PowerShell fallback: output, exit code, UTF-8", (code, out.strip()) == (4, "ps 2 ✓"), repr((code, out)))
los.SHELL_NAME, los.SHELL_PATH = saved

# ---------------------------------------------------------------- auto mode on Windows paths

check("auto mode asks about C:/ paths outside the project",
      not lc.is_safe_command("cat C:/Windows/win.ini", work))
check("auto mode asks about backslash paths", not lc.is_safe_command("cat C:\\Windows\\win.ini", work))
check("auto mode still approves project reads", lc.is_safe_command("cat notes.txt", work))
tools = lc.Tools(work, auto=True)
tools._choose_option = lambda options: 1  # answer No
check("reading outside the project asks", "denied" in tools.call("read_file", {"path": "C:/Windows/win.ini"}))

# ---------------------------------------------------------------- key translation and clipboard

import ctypes  # noqa: E402

sizes = (ctypes.sizeof(los._INPUT_RECORD), ctypes.sizeof(los._KEY_EVENT), ctypes.sizeof(los._EXTENDED_LIMIT),
         ctypes.sizeof(los._BASIC_ACCOUNTING))
check("Windows API structures have their documented sizes",
      sizes == ((20, 16, 144, 48) if ctypes.sizeof(ctypes.c_void_p) == 8 else (20, 16, 112, 48)), repr(sizes))
console = los._ConsoleInput()


def key(char="\x00", vk=0, state=0):
    event = los._KEY_EVENT()
    event.bKeyDown, event.wRepeatCount, event.UnicodeChar = True, 1, char
    event.wVirtualKeyCode, event.dwControlKeyState = vk, state
    return console._key(event)


expected = {"up": (key(vk=0x26), "\x1b[A"), "page down": (key(vk=0x22), "\x1b[6~"),
            "ctrl+left": (key(vk=0x25, state=0x0008), "\x1b[1;5D"), "shift+enter": (key("\r", 0x0D, 0x0010), "\x1b[13;2~"),
            "backspace": (key("\x08", 0x08), "\x7f"), "alt+b": (key("b", 0x42, 0x0002), "\x1bb"),
            "AltGr char": (key("@", 0x51, 0x0008 | 0x0001), "@"), "ctrl+c": (key("\x03", 0x43, 0x0008), "\x03")}
bad = {name: got for name, (got, want) in expected.items() if got != want}
check("console keys translate to terminal sequences", not bad, repr(bad))

try:
    los.copy_windows_clipboard("héllo ✓\nline two")
    pasted = subprocess.run(["powershell", "-NoProfile", "-Command", "Get-Clipboard -Raw"], capture_output=True,
                            encoding="utf-8", errors="replace").stdout
    check("clipboard round trip", "héllo ✓" in pasted, repr(pasted))
except OSError as error:
    print(f"SKIP clipboard: {error} (no interactive desktop on this runner)")

# ---------------------------------------------------------------- one-shot and plain REPL sessions

env = {k: v for k, v in os.environ.items() if k not in ("PYTHONIOENCODING", "PYTHONUTF8")}
env.update(OLLAMA_HOST=HOST, XDG_CONFIG_HOME=tempfile.mkdtemp(), LOCALCODE_MODEL="gpt-oss:20b")  # the default cp1252 streams must not break
SCRIPT[:] = [call("bash", {"command": "echo made > from-bash.txt"}), {"content": "Made it ✓"}]
one = subprocess.run([sys.executable, str(REPO / "localcode.py"), "--no-auto", "make a file"], cwd=work, env=env,
                     input="y\n", capture_output=True, encoding="utf-8", errors="replace", timeout=120)
check("one-shot: approved bash command ran", (work / "from-bash.txt").is_file(), one.stdout[-300:] + one.stderr[-300:])
check("one-shot: exit 0 and UTF-8 answer printed", one.returncode == 0 and "Made it ✓" in one.stdout,
      f"exit {one.returncode}")

SCRIPT[:] = [{"content": "plain answer"}]
plain = subprocess.run([sys.executable, str(REPO / "localcode.py"), "--plain"], cwd=work, env=env,
                       input="/model gpt-oss:20b high\nhello\n/status\n/exit\n", capture_output=True,
                       encoding="utf-8", errors="replace", timeout=120)
check("plain REPL: thinking level, answer and /status", "High effort" in plain.stdout
      and "plain answer" in plain.stdout and "Thinking" in plain.stdout,
      plain.stdout[-400:] + plain.stderr[-400:])

# ---------------------------------------------------------------- installed CLI maintenance

with tempfile.TemporaryDirectory() as temp:
    appdata = Path(temp).resolve()
    source = appdata / "localcode" / "src"
    launcher = appdata / "localcode" / "bin" / "localcode.cmd"
    source.mkdir(parents=True)
    launcher.parent.mkdir()
    for name in ("localcode.py", "localcode_os.py", "localcode_ui.py", "localcode_mcp.py", "tools.py"):
        shutil.copy2(REPO / name, source / name)
    launcher.write_text("@echo off\nrem localcode launcher, written by install.ps1.\n", encoding="ascii")
    readonly = source / "readonly"
    readonly.write_text("Read-only Git object fixture", encoding="ascii")
    readonly.chmod(stat.S_IREAD)
    # The runner has no interactive console. Answer Yes at the confirmation boundary.
    confirm = ("import sys; sys.path.insert(0, sys.argv.pop(1)); import localcode; "
               "localcode.ask_yes = lambda _: True; sys.exit(localcode.main())")
    removed = subprocess.run([sys.executable, "-c", confirm, str(source), "--uninstall"],
                             env=dict(env, LOCALAPPDATA=str(appdata)), capture_output=True,
                             encoding="utf-8", errors="replace", timeout=30)
    check("uninstall removes a read-only Windows install and its launcher",
          removed.returncode == 0 and not source.exists() and not launcher.exists(),
          removed.stdout + removed.stderr)

server.shutdown()
print(f"\n{sum(RESULTS)}/{len(RESULTS)} checks passed")
sys.exit(0 if all(RESULTS) else 1)
