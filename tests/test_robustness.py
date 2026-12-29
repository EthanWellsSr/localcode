import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import localcode
import tools
from tools import Tools, apply_hunks, close_json, looks_like_patch, normalize_args, parse_patch, recover_tool_call

SOURCE = "def load(path=None):\n    settings = 1\n    if path is None:\n        return settings\n    return 2\n"

CODEX_PATCH = """*** Begin Patch
*** Update File: config.py
@@ def load(path=None):
     settings = 1
-    if path is None:
-        return settings
+    if path:
+        settings = 3
     return 2
*** End Patch"""

UNIFIED = """--- a/config.py
+++ b/config.py
@@ -2,3 +2,3 @@ def load(path=None):
     settings = 1
-    if path is None:
+    if not path:
         return settings
"""


class PatchTest(unittest.TestCase):
    def test_detect(self):
        self.assertTrue(looks_like_patch(CODEX_PATCH))
        self.assertTrue(looks_like_patch(UNIFIED))
        self.assertTrue(looks_like_patch("@@\n-a\n+b"))
        self.assertFalse(looks_like_patch(SOURCE))
        self.assertFalse(looks_like_patch("--- title ---\nplain text"))

    def test_codex_format(self):
        [(action, path, hunks)] = parse_patch(CODEX_PATCH)
        self.assertEqual((action, path), ("update", "config.py"))
        new, problem = apply_hunks(SOURCE, hunks)
        self.assertIsNone(problem)
        self.assertIn("    if path:\n        settings = 3\n    return 2", new)

    def test_unified(self):
        [(_, path, hunks)] = parse_patch(UNIFIED)
        self.assertEqual(path, "config.py")
        new, _ = apply_hunks(SOURCE, hunks)
        self.assertIn("    if not path:\n        return settings", new)

    def test_bare_hunk_with_default_path(self):
        [(_, path, hunks)] = parse_patch("@@\n-    return 2\n+    return 4", "config.py")
        self.assertEqual(path, "config.py")
        self.assertTrue(apply_hunks(SOURCE, hunks)[0].endswith("    return 4\n"))

    def test_hunk_that_does_not_match(self):
        _, problem = apply_hunks(SOURCE, [("nothing like this", "x")])
        self.assertIn("doesn't match", problem)


class PatchToolsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "config.py").write_text(SOURCE)
        self.tools = Tools(self.root, auto_approve=True)
        self._print_diff = tools.print_diff
        tools.print_diff = lambda *a, **k: None

    def tearDown(self):
        tools.print_diff = self._print_diff
        self.tmp.cleanup()

    def test_write_file_with_a_diff_applies_it(self):
        result = self.tools.write_file("config.py", UNIFIED)
        self.assertTrue(result.startswith("Patched config.py"), result)
        self.assertIn("if not path:", (self.root / "config.py").read_text())
        self.assertNotIn("+++", (self.root / "config.py").read_text())

    def test_apply_files_with_a_diff_applies_it(self):
        result = self.tools.apply_files([{"path": "config.py", "content": "@@\n-    return 2\n+    return 5"}])
        self.assertTrue(result.startswith("Applied 1 files"), result)
        self.assertTrue((self.root / "config.py").read_text().endswith("    return 5\n"))

    def test_whole_file_content_with_read_line_numbers_is_cleaned(self):
        numbered = "    1| def f():\n    2|     return 1\n"
        self.assertTrue(self.tools.apply_files([{"path": "a.py", "content": numbered}]).startswith("Applied"))
        self.assertEqual((self.root / "a.py").read_text(), "def f():\n    return 1\n")
        self.assertTrue(self.tools.write_file("b.py", numbered).startswith("Wrote 2 lines"))
        self.assertEqual((self.root / "b.py").read_text(), "def f():\n    return 1\n")

    def test_hidden_apply_patch_tool_and_alias(self):
        result = self.tools.call("apply_patch", {"input": CODEX_PATCH})
        self.assertTrue(result.startswith("Patched config.py"), result)
        result = self.tools.call("str_replace", {"file_path": "config.py", "old_str": "return 2", "new_str": "return 9"})
        self.assertTrue(result.startswith("Edited config.py"), result)

    def test_patch_adds_file(self):
        result = self.tools.apply_patch("*** Begin Patch\n*** Add File: new.py\n+x = 1\n+y = 2\n*** End Patch")
        self.assertTrue(result.startswith("Patched new.py"), result)
        self.assertEqual((self.root / "new.py").read_text(), "x = 1\ny = 2\n")


class JsonRepairTest(unittest.TestCase):
    def test_close_json(self):
        self.assertEqual(close_json('{"a": [1, {"b": "x'), '{"a": [1, {"b": "x"}]}')
        self.assertEqual(close_json('{"a": "}"}'), '{"a": "}"}')
        self.assertIsNone(close_json('{"a": 1}]'))

    def test_recover_from_ollama_error(self):
        error = ("error parsing tool call: raw='{\"files\":[{\"path\":\"a.py\",\"content\":\"x = 1\\n\"}', "
                 "err=unexpected end of JSON input")
        [call] = recover_tool_call(error)
        self.assertEqual(call["function"]["name"], "apply_files")
        self.assertEqual(call["function"]["arguments"]["files"][0]["content"], "x = 1\n")

    def test_template_literal_content(self):
        error = "error parsing tool call: raw='{\"path\": \"a.js\", \"content\": `let s = \"x\";\n`}', err=invalid character"
        [call] = recover_tool_call(error)
        self.assertEqual(call["function"]["arguments"], {"path": "a.js", "content": 'let s = "x";\n'})

    def test_unrecoverable(self):
        self.assertEqual(recover_tool_call("error parsing tool call: raw='{\"a\": 1}}', err=bad"), [])


class AliasTest(unittest.TestCase):
    def test_read_file_line_range(self):
        args, dropped = normalize_args("read_file", {"file_path": "a", "start_line": 10, "end_line": 19, "x": 1})
        self.assertEqual(args, {"path": "a", "offset": 10, "limit": 10})
        self.assertEqual(dropped, ["x"])

    def test_real_names_win(self):
        args, _ = normalize_args("edit_file", {"path": "a", "file_path": "b", "old_string": "x", "new_string": "y"})
        self.assertEqual(args["path"], "a")


if __name__ == "__main__":
    unittest.main()


HANDLERS = "\n\n".join(f"def handler_{i}(request):\n    value = {i}\n    return value * 2\n" for i in range(8))


class RewriteGuardTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "handlers.py").write_text(HANDLERS)
        self.tools = Tools(self.root, auto_approve=True)
        self._print_diff = tools.print_diff
        tools.print_diff = lambda *a, **k: None

    def tearDown(self):
        tools.print_diff = self._print_diff
        self.tmp.cleanup()

    def test_fragment_over_file_is_refused_once(self):
        fragment = "def receipt(request):\n    return 1\n"
        self.tools.read_file("handlers.py", limit=200)
        result = self.tools.apply_files([{"path": "handlers.py", "content": fragment}])
        self.assertTrue(result.startswith("Error: not written"), result)
        self.assertIn("handler_0", result)
        self.assertEqual((self.root / "handlers.py").read_text(), HANDLERS)
        # Sent again on purpose, it applies.
        self.assertTrue(self.tools.write_file("handlers.py", fragment).startswith("Wrote"))

    def test_full_rewrite_is_allowed(self):
        result = self.tools.write_file("handlers.py", HANDLERS + "\n\ndef extra():\n    return 0\n")
        self.assertTrue(result.startswith("Wrote"), result)


class SearchTest(unittest.TestCase):
    def test_invalid_regex_searches_literally(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "a.py").write_text("x = paginate(items)\n")
            result = Tools(tmp).search("paginate(")
        self.assertIn("literal text", result)
        self.assertIn("a.py:1:", result)


class PathTest(unittest.TestCase):
    def test_invented_absolute_prefix_maps_into_the_project(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "pkg").mkdir()
            (root / "pkg" / "config.py").write_text("X = 1\n")
            tools = Tools(root, auto_approve=True)
            result = tools.call("read_file", {"path": "/Users/dev/workspace-1/pkg/config.py"})
            self.assertIn("X = 1", result)
            self.assertIn("used pkg/config.py", result)
            self.assertTrue(tools.call("read_file", {"path": "/nope/missing.py"}).startswith("Error"))
            self.assertEqual(tools.resolve("/Users/dev/ws/pkg/new.py"), (root / "pkg" / "new.py").resolve())
            self.assertEqual(tools.resolve("/nope/new.py"), Path("/nope/new.py").resolve())


class OllamaErrorTest(unittest.TestCase):
    def test_out_of_memory_gets_a_hint(self):
        import io
        import urllib.error
        body = b'{"error":"mlx runner failed: panic: Insufficient Memory (kIOGPUCommandBufferCallbackErrorOutOfMemory)"}'
        error = urllib.error.HTTPError("http://x/api/chat", 500, "Internal Server Error", {}, io.BytesIO(body))
        message = localcode.ollama_error(error)
        self.assertTrue(message.startswith("Ollama: mlx runner failed"))
        self.assertIn("LOCALCODE_NUM_CTX", message)


class ModelPickerTest(unittest.TestCase):
    INSTALLED = [{"name": "llama3:8b", "size": 5 * 10**9, "params": "8B", "tools": True},
                 {"name": "gpt-oss:20b", "size": 13 * 10**9, "params": "20B", "tools": True}]

    def test_lists_every_installed_model_without_recommendations(self):
        shown = []
        with mock.patch.object(localcode, "model_details", return_value=self.INSTALLED):
            picked = localcode.pick_model("gpt-oss:20b", chooser=lambda rows, start, title: shown.extend(rows) or 0)
        self.assertEqual(picked, "llama3:8b")
        self.assertEqual([row.split()[0] for row in shown], ["llama3:8b", "gpt-oss:20b"])
        self.assertTrue(shown[1].endswith("(current)"))
        for row in shown:
            self.assertNotRegex(row, "recommended|GPU|CPU")

    def start(self, installed):
        """The message localcode exits with for a one-shot prompt when no model was ever picked."""
        with mock.patch.object(localcode, "list_models", return_value=installed), \
                mock.patch.object(localcode, "load_state", return_value={}), \
                mock.patch.object(localcode, "OPENAI", False), \
                mock.patch.dict(os.environ), mock.patch.object(sys, "argv", ["localcode", "hi"]):
            os.environ.pop("LOCALCODE_MODEL", None)
            with self.assertRaises(SystemExit) as stopped:
                localcode.main()
        return str(stopped.exception)

    def test_no_model_picked_yet_names_the_installed_ones(self):
        message = self.start(["gpt-oss:20b", "llama3:8b"])
        self.assertIn("No model is chosen yet", message)
        self.assertIn("gpt-oss:20b, llama3:8b", message)

    def test_no_models_installed_says_how_to_get_one(self):
        self.assertIn("ollama pull", self.start([]))
