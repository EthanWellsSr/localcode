"""Operating-system differences for localcode: the shell, starting and stopping command trees, raw keyboard
input, resize notices, console setup and the Windows clipboard.

POSIX keeps localcode's original behavior (process groups, termios, select, SIGWINCH). Windows uses job
objects and the console API through ctypes, so localcode stays standard library only.
"""

import os
import shutil
import subprocess
import sys
import threading
from contextlib import contextmanager

WINDOWS = os.name == "nt"


# ---------------------------------------------------------------- shell


def _is_wsl_bash(path):
    """WSL's bash.exe runs inside Linux, where the project's Windows paths don't match."""
    lower = os.path.normcase(os.path.abspath(path))
    return "\\windows\\system32\\" in lower or "\\windowsapps\\" in lower


def find_shell():
    """(name, path) of the shell for commands: bash where it exists, else /bin/sh on POSIX.

    On Windows: Git for Windows' bash (never WSL's), else PowerShell, else cmd."""
    if not WINDOWS:
        path = shutil.which("bash")
        return ("bash", path) if path else ("sh", "/bin/sh")
    candidates = []
    git = shutil.which("git")
    if git:  # Git\cmd\git.exe or Git\mingw64\bin\git.exe: bash.exe is in Git\bin
        folder = os.path.dirname(os.path.realpath(git))
        for _ in range(3):
            folder = os.path.dirname(folder)
            candidates.append(os.path.join(folder, "bin", "bash.exe"))
    for base in (os.environ.get("ProgramFiles"), os.environ.get("ProgramW6432"),
                 os.environ.get("ProgramFiles(x86)"),
                 os.path.join(os.environ["LOCALAPPDATA"], "Programs") if os.environ.get("LOCALAPPDATA") else None):
        if base:
            candidates.append(os.path.join(base, "Git", "bin", "bash.exe"))
    candidates.append(shutil.which("bash"))
    for path in candidates:
        if path and os.path.isfile(path) and not _is_wsl_bash(path):
            return "bash", path
    for name in ("pwsh", "powershell"):
        path = shutil.which(name)
        if path:
            return "powershell", path
    return "cmd", os.environ.get("COMSPEC") or "cmd.exe"


SHELL_NAME, SHELL_PATH = find_shell()


def shell_command(command):
    """The argument list (or, for cmd, the command line) that runs command in the shell."""
    if SHELL_NAME == "powershell":
        import base64
        # -EncodedCommand avoids Windows command-line quoting; UTF-8 output so it decodes like the other shells.
        script = ("$ProgressPreference = 'SilentlyContinue'; [Console]::OutputEncoding = [Text.Encoding]::UTF8; "
                  + command)
        encoded = base64.b64encode(script.encode("utf-16-le")).decode()
        return [SHELL_PATH, "-NoLogo", "-NoProfile", "-NonInteractive", "-EncodedCommand", encoded]
    if SHELL_NAME == "cmd":
        return f'"{SHELL_PATH}" /d /s /c "{command}"'
    return [SHELL_PATH, "-c", command]


# ---------------------------------------------------------------- Windows API (ctypes)

if WINDOWS:
    import ctypes
    import msvcrt
    from ctypes import wintypes

    _k32 = ctypes.WinDLL("kernel32", use_last_error=True)

    def _api(name, restype, *argtypes):
        fn = getattr(_k32, name)
        fn.restype, fn.argtypes = restype, list(argtypes)
        return fn

    class _IO_COUNTERS(ctypes.Structure):
        _fields_ = [(name, ctypes.c_ulonglong) for name in (
            "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
            "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]

    class _BASIC_LIMIT(ctypes.Structure):
        _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
                    ("SchedulingClass", wintypes.DWORD)]

    class _EXTENDED_LIMIT(ctypes.Structure):
        _fields_ = [("BasicLimitInformation", _BASIC_LIMIT), ("IoInfo", _IO_COUNTERS),
                    ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                    ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]

    class _BASIC_ACCOUNTING(ctypes.Structure):
        _fields_ = [("TotalUserTime", ctypes.c_int64), ("TotalKernelTime", ctypes.c_int64),
                    ("ThisPeriodTotalUserTime", ctypes.c_int64), ("ThisPeriodTotalKernelTime", ctypes.c_int64),
                    ("TotalPageFaultCount", wintypes.DWORD), ("TotalProcesses", wintypes.DWORD),
                    ("ActiveProcesses", wintypes.DWORD), ("TotalTerminatedProcesses", wintypes.DWORD)]

    class _KEY_EVENT(ctypes.Structure):
        _fields_ = [("bKeyDown", wintypes.BOOL), ("wRepeatCount", wintypes.WORD),
                    ("wVirtualKeyCode", wintypes.WORD), ("wVirtualScanCode", wintypes.WORD),
                    ("UnicodeChar", wintypes.WCHAR), ("dwControlKeyState", wintypes.DWORD)]

    class _COORD(ctypes.Structure):
        _fields_ = [("X", wintypes.SHORT), ("Y", wintypes.SHORT)]

    class _MOUSE_EVENT(ctypes.Structure):
        _fields_ = [("dwMousePosition", _COORD), ("dwButtonState", wintypes.DWORD),
                    ("dwControlKeyState", wintypes.DWORD), ("dwEventFlags", wintypes.DWORD)]

    class _EVENT(ctypes.Union):
        _fields_ = [("KeyEvent", _KEY_EVENT), ("MouseEvent", _MOUSE_EVENT), ("Padding", ctypes.c_byte * 16)]

    class _INPUT_RECORD(ctypes.Structure):
        _fields_ = [("EventType", wintypes.WORD), ("Event", _EVENT)]

    _CreateJobObject = _api("CreateJobObjectW", wintypes.HANDLE, wintypes.LPVOID, wintypes.LPCWSTR)
    _SetInformationJobObject = _api("SetInformationJobObject", wintypes.BOOL, wintypes.HANDLE, ctypes.c_int,
                                    wintypes.LPVOID, wintypes.DWORD)
    _QueryInformationJobObject = _api("QueryInformationJobObject", wintypes.BOOL, wintypes.HANDLE, ctypes.c_int,
                                      wintypes.LPVOID, wintypes.DWORD, wintypes.LPVOID)
    _AssignProcessToJobObject = _api("AssignProcessToJobObject", wintypes.BOOL, wintypes.HANDLE, wintypes.HANDLE)
    _TerminateJobObject = _api("TerminateJobObject", wintypes.BOOL, wintypes.HANDLE, wintypes.UINT)
    _CloseHandle = _api("CloseHandle", wintypes.BOOL, wintypes.HANDLE)
    _GetConsoleMode = _api("GetConsoleMode", wintypes.BOOL, wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD))
    _SetConsoleMode = _api("SetConsoleMode", wintypes.BOOL, wintypes.HANDLE, wintypes.DWORD)
    _SetConsoleOutputCP = _api("SetConsoleOutputCP", wintypes.BOOL, wintypes.UINT)
    _SetConsoleCP = _api("SetConsoleCP", wintypes.BOOL, wintypes.UINT)
    _WaitForSingleObject = _api("WaitForSingleObject", wintypes.DWORD, wintypes.HANDLE, wintypes.DWORD)
    _GetNumberOfConsoleInputEvents = _api("GetNumberOfConsoleInputEvents", wintypes.BOOL, wintypes.HANDLE,
                                          ctypes.POINTER(wintypes.DWORD))
    _ReadConsoleInput = _api("ReadConsoleInputW", wintypes.BOOL, wintypes.HANDLE, ctypes.POINTER(_INPUT_RECORD),
                             wintypes.DWORD, ctypes.POINTER(wintypes.DWORD))
    _GlobalAlloc = _api("GlobalAlloc", wintypes.HGLOBAL, wintypes.UINT, ctypes.c_size_t)
    _GlobalLock = _api("GlobalLock", wintypes.LPVOID, wintypes.HGLOBAL)
    _GlobalUnlock = _api("GlobalUnlock", wintypes.BOOL, wintypes.HGLOBAL)
    _GlobalFree = _api("GlobalFree", wintypes.HGLOBAL, wintypes.HGLOBAL)
    _u32 = ctypes.WinDLL("user32", use_last_error=True)
    _OpenClipboard = _u32.OpenClipboard
    _OpenClipboard.restype, _OpenClipboard.argtypes = wintypes.BOOL, [wintypes.HWND]
    _EmptyClipboard = _u32.EmptyClipboard
    _CloseClipboard = _u32.CloseClipboard
    _SetClipboardData = _u32.SetClipboardData
    _SetClipboardData.restype, _SetClipboardData.argtypes = wintypes.HANDLE, [wintypes.UINT, wintypes.HANDLE]
    try:
        _NtResumeProcess = ctypes.WinDLL("ntdll").NtResumeProcess
        _NtResumeProcess.argtypes = [wintypes.HANDLE]
    except (OSError, AttributeError):
        _NtResumeProcess = None

    _JOB_KILL_ON_CLOSE = 0x2000
    _CREATE_SUSPENDED = 0x4


# ---------------------------------------------------------------- command trees


class ProcessTree:
    """A started command and everything it starts, so the whole tree can be stopped together.

    POSIX: the command leads its own session, so its process group holds the tree. Windows: the command is put
    in a job object before it runs (it starts suspended), so children stay in the job even after their parent
    exits; closing the job stops what is left."""

    def __init__(self, proc, job=None):
        self.proc, self.job = proc, job

    def kill(self):
        if not WINDOWS:
            self._signal(9)
        elif self.job:
            _TerminateJobObject(self.job, 1)
        else:
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(self.proc.pid)], capture_output=True)

    def terminate(self):
        if not WINDOWS:
            self._signal(15)
        else:
            self.kill()

    def _signal(self, number):
        try:
            os.killpg(self.proc.pid, number)
        except OSError:
            pass

    def running(self):
        """Whether anything in the tree is still running (Windows; POSIX callers watch the output pipe)."""
        if not (WINDOWS and self.job):
            return False
        info = _BASIC_ACCOUNTING()
        if not _QueryInformationJobObject(self.job, 1, ctypes.byref(info), ctypes.sizeof(info), None):
            return False
        return info.ActiveProcesses > 0

    def close(self):
        """Release the tree once it's done. On Windows this stops anything left in the job."""
        if WINDOWS and self.job:
            _CloseHandle(self.job)
            self.job = None


def start_process(command, cwd, shell=False, *, pipe_input=False, separate_errors=False):
    """Start a process tree. By default stdin is closed and stderr joins stdout in one pipe.

    Returns (Popen, ProcessTree). With shell=True, command is a string run by the shell from find_shell()."""
    args = shell_command(command) if shell else command
    common = dict(cwd=cwd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if pipe_input:
        common["stdin"] = subprocess.PIPE
    if separate_errors:
        common["stderr"] = subprocess.PIPE
    if not WINDOWS:
        proc = subprocess.Popen(args, start_new_session=True, **common)
        return proc, ProcessTree(proc)
    job = _CreateJobObject(None, None)
    if job:
        info = _EXTENDED_LIMIT()
        info.BasicLimitInformation.LimitFlags = _JOB_KILL_ON_CLOSE
        if not _SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info)):
            _CloseHandle(job)
            job = None
    suspend = _CREATE_SUSPENDED if job and _NtResumeProcess else 0
    # Its own process group keeps the console's Ctrl-C away from the command, as a new session does on POSIX.
    proc = subprocess.Popen(args, creationflags=subprocess.CREATE_NEW_PROCESS_GROUP | suspend, **common)
    if job and not _AssignProcessToJobObject(job, wintypes.HANDLE(int(proc._handle))):
        _CloseHandle(job)
        job = None
    if suspend:
        _NtResumeProcess(wintypes.HANDLE(int(proc._handle)))
    return proc, ProcessTree(proc, job)


# ---------------------------------------------------------------- console setup


def setup_console():
    """Prepare the console for localcode's output. Returns whether it understands ANSI escape sequences.

    POSIX terminals always do. On Windows this turns on virtual-terminal processing (Windows 10 and later) and
    UTF-8, and makes the standard streams UTF-8 so redirected output can't fail on characters like ❯."""
    if not WINDOWS:
        return True
    for stream in (sys.stdout, sys.stderr, sys.stdin):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    _SetConsoleOutputCP(65001)
    _SetConsoleCP(65001)
    try:
        handle = msvcrt.get_osfhandle(sys.stdout.fileno())
    except (OSError, ValueError):
        return False
    mode = wintypes.DWORD()
    if not _GetConsoleMode(handle, ctypes.byref(mode)):
        return False
    return bool(_SetConsoleMode(handle, mode.value | 0x0004 | 0x0001))  # VT processing, processed output


# ---------------------------------------------------------------- raw keyboard input


@contextmanager
def raw_keys(fd, interrupt=False, setraw=False):
    """Read keys one at a time without echo while inside the block; restores the terminal afterwards.

    setraw: the fully raw mode of tty.setraw (pickers and approval prompts). Otherwise the editor's mode: no
    line editing or echo, and Ctrl-C arrives as a key unless interrupt is true, when it still interrupts."""
    if WINDOWS:
        handle = msvcrt.get_osfhandle(fd)
        saved = wintypes.DWORD()
        if not _GetConsoleMode(handle, ctypes.byref(saved)):
            yield
            return
        # Key, mouse-wheel and resize events instead of lines; quick-edit off so the wheel reaches localcode.
        mode = 0x0080 | 0x0010 | 0x0008 | (0x0001 if interrupt else 0)  # extended flags, mouse, window, processed
        _SetConsoleMode(handle, mode)
        try:
            yield
        finally:
            _SetConsoleMode(handle, saved.value)
        return
    import termios
    import tty
    saved = termios.tcgetattr(fd)
    if setraw:
        tty.setraw(fd)
    else:
        raw = termios.tcgetattr(fd)
        raw[3] &= ~(termios.ICANON | termios.ECHO | termios.IEXTEN | (0 if interrupt else termios.ISIG))
        raw[0] &= ~(termios.IXON | termios.ICRNL)
        raw[6][termios.VMIN], raw[6][termios.VTIME] = 1, 0
        termios.tcsetattr(fd, termios.TCSADRAIN, raw)
    try:
        yield
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, saved)


def key_ready(fd, timeout):
    """Whether input is waiting, after up to timeout seconds."""
    if not WINDOWS:
        import select
        return bool(select.select([fd], [], [], timeout)[0])
    return _console.ready(fd, timeout)


def read_keys(fd, size=4096):
    """Up to size bytes of the keys typed next, as UTF-8 in the escape sequences a POSIX terminal sends; b"" at
    end of input. Blocks until at least one byte is available."""
    if not WINDOWS:
        return os.read(fd, size)
    return _console.read(fd, size)


_resize_callbacks = []


def on_resize(callback):
    """Call callback when the terminal changes size. Returns a function that stops the notices.

    POSIX uses SIGWINCH. Windows has no signal: the size is checked while localcode waits for keys."""
    if not WINDOWS:
        import signal
        try:
            previous = signal.signal(signal.SIGWINCH, lambda *_: callback())
        except (AttributeError, ValueError):
            return lambda: None
        return lambda: signal.signal(signal.SIGWINCH, previous)
    _resize_callbacks.append(callback)
    return lambda: _resize_callbacks.remove(callback) if callback in _resize_callbacks else None


if WINDOWS:
    _VK_KEYS = {0x26: "A", 0x28: "B", 0x27: "C", 0x25: "D", 0x24: "H", 0x23: "F",
                0x21: "5~", 0x22: "6~", 0x2E: "3~"}
    _SHIFT, _CTRL, _ALT = 0x0010, 0x0008 | 0x0004, 0x0002 | 0x0001

    class _ConsoleInput:
        """Translates console key, wheel and resize events into what a POSIX terminal would send, so the
        editor's key parser works unchanged: arrows and paging keys as escape sequences, Shift+Enter as the
        kitty newline, Alt+key with an Esc prefix, Backspace as DEL, the wheel as SGR mouse reports, and a
        burst of typed text containing Enter (a paste) as a bracketed paste."""

        def __init__(self):
            self.pending, self.high = b"", ""
            self.lock = threading.Lock()
            self.size = None

        def _check_size(self):
            size = shutil.get_terminal_size()
            if self.size is not None and size != self.size:
                for callback in list(_resize_callbacks):
                    callback()
            self.size = size

        def _key(self, event):
            ch, vk, state = event.UnicodeChar, event.wVirtualKeyCode, event.dwControlKeyState
            if ch and ch != "\x00":
                if "\ud800" <= ch <= "\udbff":
                    self.high = ch
                    return ""
                if "\udc00" <= ch <= "\udfff" and self.high:
                    ch, self.high = (self.high + ch).encode("utf-16-le", "surrogatepass").decode("utf-16-le"), ""
                if ch == "\r":
                    return "\x1b[13;2~" if state & _SHIFT else "\r"
                if ch == "\x08" and vk == 0x08:
                    return "\x7f"
                if state & _ALT and not state & _CTRL:  # AltGr reports Ctrl+Alt and types a character
                    return "\x1b" + ("\x7f" if vk == 0x08 else ch)
                return ch
            seq = _VK_KEYS.get(vk)
            if not seq:
                return ""
            if seq in "AB" and state & _SHIFT:
                return "\x1b[1;2" + seq
            if seq in "CD" and state & _CTRL:
                return "\x1b[1;5" + seq
            return "\x1b[" + seq

        def _pump(self, handle, timeout_ms):
            if _WaitForSingleObject(handle, timeout_ms) != 0:
                self._check_size()
                return
            count = wintypes.DWORD()
            _GetNumberOfConsoleInputEvents(handle, ctypes.byref(count))
            records = (_INPUT_RECORD * max(1, min(count.value, 512)))()
            got = wintypes.DWORD()
            if not _ReadConsoleInput(handle, records, len(records), ctypes.byref(got)):
                return
            keys, sequences = [], False
            for record in records[:got.value]:
                if record.EventType == 1 and record.Event.KeyEvent.bKeyDown:
                    key = self._key(record.Event.KeyEvent)
                    if key:
                        sequences = sequences or key.startswith("\x1b")
                        keys.extend([key] * max(1, record.Event.KeyEvent.wRepeatCount))
                elif record.EventType == 2 and record.Event.MouseEvent.dwEventFlags & 0x0004:  # wheel
                    delta = ctypes.c_short(record.Event.MouseEvent.dwButtonState >> 16).value
                    keys.append("\x1b[<64;1;1M" if delta > 0 else "\x1b[<65;1;1M")
                    sequences = True
                elif record.EventType == 4:
                    self._check_size()
            typed = "".join(keys)
            if not sequences and "\r" in typed and len(typed) >= 3:
                typed = "\x1b[200~" + typed.replace("\r\n", "\n").replace("\r", "\n") + "\x1b[201~"
            self.pending += typed.encode("utf-8", "surrogatepass")
            self._check_size()

        def ready(self, fd, timeout):
            import time
            handle = msvcrt.get_osfhandle(fd)
            deadline = time.monotonic() + max(0.0, timeout)
            with self.lock:
                while not self.pending:
                    left = deadline - time.monotonic()
                    if left <= 0:
                        return False
                    self._pump(handle, max(1, min(100, int(left * 1000))))
                return True

        def read(self, fd, size):
            handle = msvcrt.get_osfhandle(fd)
            with self.lock:
                while not self.pending:
                    self._pump(handle, 100)  # short waits keep Ctrl-C and resizes responsive
                data, self.pending = self.pending[:size], self.pending[size:]
                return data

    _console = _ConsoleInput()


# ---------------------------------------------------------------- clipboard


def copy_windows_clipboard(text):
    """Put text on the Windows clipboard as Unicode. Raises OSError when the clipboard is unavailable."""
    data = (text.replace("\r\n", "\n").replace("\n", "\r\n") + "\0").encode("utf-16-le")
    if not _OpenClipboard(None):
        raise OSError("the clipboard is in use by another program")
    try:
        _EmptyClipboard()
        memory = _GlobalAlloc(0x0002, len(data))  # GMEM_MOVEABLE
        if not memory:
            raise OSError("couldn't allocate clipboard memory")
        target = _GlobalLock(memory)
        ctypes.memmove(target, data, len(data))
        _GlobalUnlock(memory)
        if not _SetClipboardData(13, memory):  # CF_UNICODETEXT; the clipboard owns the memory on success
            _GlobalFree(memory)
            raise OSError("couldn't set the clipboard")
    finally:
        _CloseClipboard()
