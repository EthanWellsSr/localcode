import base64
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch, Mock

import localcode as lc
from tests.test_agent import FakeOllama


PNG = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk"
                       "+A8AAQUBAScY42YAAAAASUVORK5CYII=")


@patch.object(lc, "OPENAI", False)
class ImageTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "a b.png").write_bytes(PNG)
        self.agent = lc.Agent("text", lc.Tools(self.root))

    def test_reject_then_switch(self):
        images = [lc.file_image(self.root, "a b.png")]
        before = self.agent.messages.copy()
        with patch.object(lc, "ollama", return_value={"capabilities": ["tools"]}) as api:
            with self.assertRaises(lc.VisionError):
                self.agent.run("describe", images=images)
            api.assert_called_once_with("/api/show", {"model": "text"})
        self.assertEqual(before, self.agent.messages)
        self.assertEqual(len(images), 1)
        self.agent.model = "vision"
        fake = FakeOllama(["a dot"])
        with patch.object(lc, "ollama", side_effect=lambda path, *a, **kw:
                          {"capabilities": ["vision"]} if path == "/api/show" else fake(path, *a, **kw)), \
                patch.object(lc, "gpu_share", return_value=None), redirect_stdout(io.StringIO()):
            self.agent.run("describe", images=images)
        self.assertEqual(images, [])
        sent = fake.payloads[0]["messages"][-1]
        self.assertEqual(base64.b64decode(sent["images"][0]), PNG)
        self.assertTrue(sent["content"].endswith("describe"))

    def test_desktop_clipboards(self):
        for platform, helper in (("darwin", "/usr/bin/osascript"), ("win32", "powershell.exe")):
            with self.subTest(platform=platform), patch("sys.platform", platform), \
                    patch("shutil.which", return_value=helper), patch("subprocess.run") as run:
                run.return_value = Mock(returncode=0, stdout=base64.b64encode(PNG) + b"\n")
                self.assertEqual(base64.b64decode(lc.clipboard_image()), PNG)
                command = run.call_args.args[0]
                self.assertEqual(command[0], helper)
                self.assertIn("-STA" if platform == "win32" else "JavaScript", command)
                for output in (b"", b"\n", b"bad!", base64.b64encode(b"text")):
                    run.return_value.stdout = output
                    with self.assertRaisesRegex(ValueError, "/image <path>"):
                        lc.clipboard_image()

    @patch("sys.platform", "linux")
    def test_paste_keeps_draft(self):
        screen = lc.Screen(self.agent)
        screen.buf, screen.pos = list("why"), 2
        with patch("shutil.which", return_value="wl-paste"), \
                patch("subprocess.run", return_value=Mock(returncode=0, stdout=PNG)):
            screen._handle_key("\x16", [])
        self.assertEqual((screen.text(), screen.pos), ("why", 2))
        self.assertEqual(base64.b64decode(screen.images[0]), PNG)
        self.assertIn("Attached images: 1", screen.hint_text())

    @patch("sys.platform", "linux")
    def test_file_manager_paste(self):
        uri = (self.root / "a b.png").as_uri()
        for helper in ("wl-paste", "xclip"):
            with self.subTest(helper=helper), patch("shutil.which", side_effect=lambda cmd: cmd == helper), \
                    patch("subprocess.run", side_effect=[
                        Mock(returncode=1), Mock(returncode=0, stdout=f"# files\r\n{uri}\r\n".encode())]) as run:
                self.assertEqual(base64.b64decode(lc.clipboard_image()), PNG)
                self.assertEqual(run.call_args.args[0][-1], "text/uri-list")

    def test_reject_unsafe_or_ambiguous_clipboard_files(self):
        uri = (self.root / "a b.png").as_uri()
        for value in ("https://example.com/test.png", "file://remote/a.png", "file:relative.png",
                      "/tmp/a.png", uri + "\n" + uri, "file:///tmp/missing.txt"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                lc.copied_image_file(value.encode())

    def test_explorer_and_finder_paste(self):
        path = self.root / "café #1.PNG"
        path.write_bytes(PNG)
        uri = path.as_uri().encode()
        for platform, helper in (("win32", "powershell.exe"), ("darwin", "/usr/bin/osascript")):
            with self.subTest(platform=platform), patch("sys.platform", platform), \
                    patch("shutil.which", return_value=helper), patch("subprocess.run") as run:
                screen = lc.Screen(self.agent)
                screen.buf, screen.pos = list("draft"), 2
                run.return_value = Mock(returncode=0, stdout=uri + b"\r\n")
                screen._handle_key("\x16", [])
                self.assertEqual(screen.images, [base64.b64encode(PNG).decode()])
                self.assertEqual((screen.text(), screen.pos), ("draft", 2))
                run.return_value.stdout = uri + b"\n" + uri
                with self.assertRaisesRegex(ValueError, "one image"):
                    lc.clipboard_image()
                run.return_value.stdout = b"file://remote/share/photo.png"
                with self.assertRaisesRegex(ValueError, "local PNG"):
                    lc.clipboard_image()

    @unittest.skipUnless(sys.platform == "win32", "requires Windows PowerShell")
    def test_windows_file_drop_helper(self):
        # Use a private DataObject so the test never replaces the desktop clipboard.
        path = self.root / "a b.png"
        quoted = str(path).replace("'", "''")
        script = lc.WINDOWS_PASTE.replace(
            "$files = [System.Windows.Forms.Clipboard]::GetFileDropList()",
            f"""$data = New-Object System.Windows.Forms.DataObject
$paths = New-Object System.Collections.Specialized.StringCollection
[void]$paths.Add('{quoted}')
$data.SetFileDropList($paths)
$files = $data.GetFileDropList()""")
        with patch.object(lc, "WINDOWS_PASTE", script):
            self.assertEqual(base64.b64decode(lc.clipboard_image()), PNG)

    @unittest.skipUnless(sys.platform == "darwin", "requires macOS AppKit")
    def test_finder_file_url_helper(self):
        path = self.root / "a b.png"
        script = lc.MAC_PASTE.replace(
            "const board = $.NSPasteboard.generalPasteboard",
            f"""const board = $.NSPasteboard.pasteboardWithUniqueName
    const file = $.NSURL.fileURLWithPath($({json.dumps(str(path))}))
    board.writeObjects($([file]))""")
        with patch.object(lc, "MAC_PASTE", script):
            self.assertEqual(base64.b64decode(lc.clipboard_image()), PNG)

    def test_ctrl_v_inserts_text_without_submitting(self):
        text = "file:///tmp/a.png\r\n\tλ ☕\n"
        tagged = b"text:" + base64.b64encode(text.encode()) + b"\n"
        for platform, helper in (("linux", "wl-paste"), ("linux", "xclip"), ("linux", "gjs"),
                                 ("win32", "powershell.exe"), ("darwin", "/usr/bin/osascript")):
            def read(command, **kwargs):
                if command[-1] in ("image/png", "text/uri-list"):
                    return Mock(returncode=1)
                data = text.encode() if command[-1] in ("text", "UTF8_STRING") else tagged
                return Mock(returncode=0, stdout=data)

            with self.subTest(helper=helper), patch("sys.platform", platform), \
                    patch("shutil.which", side_effect=lambda name: name == helper), \
                    patch("subprocess.run", side_effect=read):
                screen = lc.Screen(self.agent)
                screen.buf, screen.pos = list("ab"), 1
                screen.images.append("previous")
                screen.image_error = "old error"
                self.assertIsNone(screen._handle_key("\x16", []))
                expected = text.replace("\r\n", "\n")
                self.assertEqual(screen.text(), "a" + expected + "b")
                self.assertEqual(screen.pos, len(expected) + 1)
                self.assertEqual(screen.images, ["previous"])
                self.assertEqual(screen.image_error, "")
                with self.assertRaisesRegex(ValueError, "contains text"):
                    lc.clipboard_image()

    def test_empty_clipboard_preserves_draft(self):
        screen = lc.Screen(self.agent)
        screen.buf, screen.pos = list("draft"), 2
        with patch("shutil.which", return_value=True), patch("subprocess.run", return_value=Mock(returncode=1)):
            self.assertIsNone(screen._handle_key("\x16", []))
        self.assertIn("empty", screen.image_error)
        self.assertEqual((screen.text(), screen.pos), ("draft", 2))

    def test_clipboard_controls_are_not_executed(self):
        screen = lc.Screen(self.agent)
        screen.buf, screen.pos = [], 0
        with patch.object(lc, "clipboard_content", return_value=("text", "a\x1b[2J\x03\r\nb")):
            self.assertIsNone(screen._handle_key("\x16", []))
        self.assertEqual(screen.text(), "a[2J\nb")

    @unittest.skipUnless(sys.platform == "win32", "requires Windows PowerShell")
    def test_windows_text_helper(self):
        script = lc.WINDOWS_PASTE.replace("[System.Windows.Forms.Clipboard]::GetFileDropList()", "@()")
        script = script.replace("[System.Windows.Forms.Clipboard]::GetImage()", "$null")
        script = script.replace("[System.Windows.Forms.Clipboard]::GetText()", '"hello`nworld"')
        with patch.object(lc, "WINDOWS_PASTE", script):
            self.assertEqual(lc.clipboard_content(), ("text", "hello\nworld"))

    @unittest.skipUnless(sys.platform == "darwin", "requires macOS AppKit")
    def test_mac_text_helper(self):
        script = lc.MAC_PASTE.replace(
            "const board = $.NSPasteboard.generalPasteboard",
            """const board = $.NSPasteboard.pasteboardWithUniqueName
    board.setStringForType($('hello\\nworld'), $.NSPasteboardTypeString)""")
        with patch.object(lc, "MAC_PASTE", script):
            self.assertEqual(lc.clipboard_content(), ("text", "hello\nworld"))

    def test_invalid_file(self):
        (self.root / "bad.png").write_text("hello")
        with self.assertRaises(ValueError):
            lc.file_image(self.root, "bad.png")

    def test_context_cost_ignores_encoded_length(self):
        self.assertEqual(lc.message_size({"images": ["a"]}), lc.message_size({"images": ["a" * 500000]}))

    def test_cli_and_plain_retry(self):
        args = ["localcode", "-C", str(self.root), "-m", "text", "--plain", "--image", "a b.png"]
        with patch.object(lc, "list_models", return_value=["text", "vision"]), \
                patch.object(lc, "ollama", return_value={"capabilities": []}), \
                patch.object(lc, "setup_readline"), patch.object(lc, "save_state"), \
                patch.object(lc, "set_context"), redirect_stdout(io.StringIO()):
            with patch("sys.argv", args + ["describe"]), self.assertRaisesRegex(SystemExit, "vision"):
                lc.main()
            with patch("sys.argv", args), patch.object(lc, "read_input", side_effect=[
                    "/image a b.png", "describe", "/model vision", "/retry", "/exit"]), \
                    patch.object(lc, "require_vision", side_effect=[lc.VisionError("no"), None]), \
                    patch.object(lc.Agent, "chat_once", return_value=("ok", [], True)) as chat, \
                    patch.object(lc, "gpu_share", return_value=None):
                lc.main()
                self.assertEqual(chat.call_count, 1)
