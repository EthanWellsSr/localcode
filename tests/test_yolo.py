import io
import os
import tempfile
import unittest
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
from unittest.mock import Mock, patch

import localcode as lc
import localcode_ui as ui


class YoloTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.tools = lc.Tools(self.root, auto=True)
        self.screen = lc.Screen(lc.Agent("model", self.tools))
        self.screen.active = True
        self.screen.w = 80

    def test_cancel_does_not_change_approvals(self):
        for auto in (True, False):
            self.tools.auto = auto
            for choice in (None, 0):
                with patch.object(self.screen, "choose", return_value=choice) as choose, redirect_stdout(io.StringIO()):
                    lc.toggle_yolo(self.tools, self.screen)
                self.assertEqual(choose.call_args.args[0], ["Cancel", "Enable YOLO mode"])
                self.assertIn("destructive", choose.call_args.kwargs["title"])
                self.assertTrue(choose.call_args.kwargs["confirm"])
                self.assertEqual((self.tools.auto_approve, self.tools.auto), (False, auto))

    def test_enable_status_and_disable(self):
        with patch.object(self.screen, "choose", return_value=1) as choose, redirect_stdout(io.StringIO()):
            lc.toggle_yolo(self.tools, self.screen)
            self.assertEqual(self.tools.approvals(), "yolo")
            self.assertIn("/yolo to disable", self.screen.hint_text())
            self.screen.images.append("image")
            self.tools.plan = True
            with patch.object(ui, "USE_COLOR", True):
                self.assertIn("\033[1;31m⚠ YOLO MODE", self.screen.status_text())
            lc.toggle_yolo(self.tools, self.screen)
            choose.assert_called_once()
            self.assertEqual(self.tools.approvals(), "ask")
            self.assertTrue(self.tools.plan)
            self.assertNotIn("YOLO", self.screen.status_text())

    def test_picker_requires_navigation(self):
        for keys, expected in ((b"\r", 0), (b"enable\r", 0), (b"\x1b", None), (b"\x1b[B\r", 1)):
            with self.subTest(keys=keys), patch.object(ui.sys, "stdin", Mock()), \
                    patch.object(ui.sys, "stdout", Mock()), patch.object(ui, "raw_keys"), \
                    patch.object(ui, "key_ready", side_effect=lambda fd, timeout: timeout > 0.1), \
                    patch.object(ui, "read_keys", return_value=keys), \
                    patch.object(ui.shutil, "get_terminal_size", return_value=os.terminal_size((80, 24))):
                self.assertEqual(ui.pick(["Cancel", "Enable YOLO mode"], title=lc.yolo_warning(),
                                         confirm=True), expected)

    def test_command_line_warning(self):
        for interactive, prompt in ((True, []), (False, []), (True, ["task"])):
            err = io.StringIO()
            argv = ["localcode", "--plain", "--yolo", "-C", str(self.root), "-m", "model"] + prompt
            with self.subTest(argv=argv), patch.object(lc.sys, "argv", argv), \
                    patch.object(lc.sys.stdin, "isatty", return_value=interactive), \
                    patch.object(lc, "list_models", return_value=["model"]), \
                    patch.object(lc, "thinking_options", return_value=([], None)), \
                    patch.object(lc, "model_max_context", return_value=0), patch.object(lc, "set_context"), \
                    patch.object(lc, "setup_readline"), patch.object(lc, "read_input", return_value="/exit"), \
                    patch.object(lc, "pick", return_value=0) as choose, patch.object(lc.Agent, "run") as run, \
                    redirect_stdout(io.StringIO()), redirect_stderr(err):
                lc.main()
                if interactive and not prompt:
                    choose.assert_called_once()
                else:
                    choose.assert_not_called()
                    self.assertIn("⚠ YOLO MODE", err.getvalue())
                self.assertEqual(run.call_count, len(prompt))
