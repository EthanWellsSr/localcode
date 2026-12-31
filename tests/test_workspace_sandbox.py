import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools import Tools, workspace_command


class WorkspaceSandboxTests(unittest.TestCase):
    def test_auto_runs_sandboxed_without_prompt(self):
        with tempfile.TemporaryDirectory() as subdir:
            agent_tools = Tools(subdir, auto=True)
            with patch("tools.workspace_command", return_value=["sandbox"]), \
                    patch("tools.run_process", return_value=(0, "ok")) as run, \
                    patch.object(agent_tools, "confirm") as confirm:
                self.assertIn("ok", agent_tools.bash("make custom | tail"))
                run.assert_called_once_with(["sandbox"], agent_tools.root, 120, shell=False)
                confirm.assert_not_called()

    def test_host_request_and_missing_backend_require_approval(self):
        with tempfile.TemporaryDirectory() as subdir:
            agent_tools = Tools(subdir, auto=True)
            agent_tools.always.add("bash")
            with patch("tools.workspace_command", return_value=None), \
                    patch("tools.run_process") as run, \
                    patch.object(agent_tools, "confirm", return_value=False) as confirm:
                for outside in (False, True):
                    result = agent_tools.bash("git push", outside_workspace=outside)
                    self.assertIn("denied", result)
                    self.assertTrue(confirm.call_args.kwargs["mandatory"])
                run.assert_not_called()

    def test_linux_workspace_boundary(self):
        with tempfile.TemporaryDirectory() as subdir:
            host = Path(subdir)
            root = host / "workspace"
            root.mkdir()
            (root / ".git").mkdir()
            (host / "private").write_text("private")
            (root / "escape").symlink_to(host / "private")
            probe = workspace_command("true", root)
            if not probe or subprocess.run(probe, capture_output=True).returncode:
                self.skipTest("Bubblewrap namespaces unavailable")
            script = (
                "set -e; echo build | cat > output; "
                "test ! -e ../private; "
                "! echo overwrite > escape; "
                "! touch .git/blocked; "
                "touch /tmp/sandbox-private; "
                "test ! -e /proc/1/root/../private; "
                "python3 -c 'import socket; "
                "assert not any(name != \"lo\" for _, name in socket.if_nameindex())'"
            )
            result = subprocess.run(workspace_command(script, root), capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual((root / "output").read_text(), "build\n")
            self.assertEqual((host / "private").read_text(), "private")
            self.assertFalse((root / ".git/blocked").exists())

    @unittest.skipUnless(sys.platform == "darwin", "requires macOS Seatbelt")
    def test_macos_workspace_boundary(self):
        import socket
        with tempfile.TemporaryDirectory() as subdir, socket.socket() as listener:
            host = Path(subdir).resolve()
            root = host / "workspace"
            scratch = host / "scratch"
            root.mkdir()
            scratch.mkdir()
            (root / ".git").mkdir()
            secret = host / "private"
            secret.write_text("private")
            (root / "escape").symlink_to(secret)
            listener.bind(("127.0.0.1", 0))
            listener.listen()
            port = listener.getsockname()[1]
            script = (
                "echo build | cat > output && touch \"$TMPDIR/private\" || exit 1; "
                "if cat escape || echo overwrite > escape || touch .git/blocked "
                f"|| /usr/bin/nc -z -w 1 127.0.0.1 {port}; then exit 2; fi"
            )
            args = workspace_command(script, root, scratch=scratch)
            self.assertIsNotNone(args, "Seatbelt must be available on the macOS test runner")
            result = subprocess.run(args, cwd=root, capture_output=True, text=True, timeout=10)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual((root / "output").read_text(), "build\n")
            self.assertEqual(secret.read_text(), "private")
            self.assertTrue((scratch / "private").exists())
            self.assertFalse((root / ".git/blocked").exists())
            args = workspace_command("touch plan-write", root, read_only=True, scratch=scratch)
            result = subprocess.run(args, cwd=root, capture_output=True, timeout=10)
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse((root / "plan-write").exists())
