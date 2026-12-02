import tempfile
import unittest
from pathlib import Path

import localcode
from localcode import Tools, fuzzy_replace, strip_read_prefixes, syntax_error

SOURCE = """class A:
    def f(self):
        x = 1
        return x

    def g(self):
        return 2
"""


class FuzzyReplaceTest(unittest.TestCase):
    def test_indent_shift_added(self):
        new, line, how = fuzzy_replace(SOURCE, "def f(self):\n    x = 1\n    return x", "def f(self):\n    return 1")
        self.assertIn("    def f(self):\n        return 1\n\n    def g", new)
        self.assertEqual((line, how), (2, "indentation"))

    def test_indent_shift_removed(self):
        old = "            x = 1\n            return x"
        new, _, _ = fuzzy_replace(SOURCE, old, "            return 1")
        self.assertIn("    def f(self):\n        return 1\n", new)

    def test_trailing_whitespace(self):
        new, _, how = fuzzy_replace(SOURCE, "        x = 1   \n        return x", "        return 1")
        self.assertEqual(how, "trailing whitespace")
        self.assertIn("    def f(self):\n        return 1\n", new)

    def test_ambiguous_is_refused(self):
        text = "if a:\n    pass\nif b:\n    pass\n"
        self.assertIsNone(fuzzy_replace(text, "pass  ", "return"))

    def test_inconsistent_indent_is_refused(self):
        self.assertIsNone(fuzzy_replace(SOURCE, "def f(self):\nx = 1\n        return x", "y"))

    def test_different_text_is_refused(self):
        self.assertIsNone(fuzzy_replace(SOURCE, "x = 2", "y"))


class ReadPrefixTest(unittest.TestCase):
    def test_strip(self):
        self.assertEqual(strip_read_prefixes("    3|         x = 1\n    4|         return x"),
                         "        x = 1\n        return x")

    def test_not_prefixed(self):
        self.assertIsNone(strip_read_prefixes("x = 1\n    4| y"))


class EditFileTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "a.py").write_text(SOURCE)
        self.tools = Tools(self.root, auto_approve=True)
        self._print_diff = localcode.print_diff
        localcode.print_diff = lambda *a, **k: None

    def tearDown(self):
        localcode.print_diff = self._print_diff
        self.tmp.cleanup()

    def test_prefixed_old_string(self):
        result = self.tools.edit_file("a.py", "    3|         x = 1", "    3|         x = 5")
        self.assertTrue(result.startswith("Edited a.py on line 3"), result)
        self.assertIn("        x = 5\n", (self.root / "a.py").read_text())

    def test_fuzzy_edit_reports_how(self):
        result = self.tools.edit_file("a.py", "x = 1\nreturn x", "return 1")
        self.assertIn("matched after adjusting indentation", result)
        self.assertIn("    def f(self):\n        return 1\n", (self.root / "a.py").read_text())

    def test_syntax_warning(self):
        result = self.tools.edit_file("a.py", "        return 2", "        return (2")
        self.assertIn("no longer parses", result)

    def test_no_warning_when_already_broken(self):
        (self.root / "b.py").write_text("def broken(:\n    pass\n")
        result = self.tools.edit_file("b.py", "    pass", "    return 1")
        self.assertNotIn("no longer parses", result)

    def test_write_file_warning(self):
        result = self.tools.write_file("c.json", "{bad json")
        self.assertIn("no longer parses", result)


class SyntaxErrorTest(unittest.TestCase):
    def test_python(self):
        self.assertIsNone(syntax_error(Path("x.py"), "x = 1\n"))
        self.assertIn("line 1", syntax_error(Path("x.py"), "x = (\n"))

    def test_unchecked_suffix(self):
        self.assertIsNone(syntax_error(Path("x.txt"), "(((("))


if __name__ == "__main__":
    unittest.main()


class EditMissTest(unittest.TestCase):
    def test_first_miss_shows_closest_lines_then_full_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "a.py").write_text(SOURCE)
            tools = Tools(tmp, auto_approve=True)
            first = tools.edit_file("a.py", "        y = 1\n        return y", "        return 3")
            self.assertIn("The closest text is lines 1-6", first)
            self.assertIn("    3|         x = 1", first)
            second = tools.edit_file("a.py", "        y = 1\n        return y", "        return 3")
            self.assertIn("Current full file a.py", second)


class LooseFirstLineTest(unittest.TestCase):
    def test_first_line_started_mid_line(self):
        js = "class R {\n  // Returns a value.\n  dispatch(req) {\n    return 1;\n  }\n}\n"
        old = "// Returns a value.\n   dispatch(req) {\n     return 1;"
        new = "// Returns two.\n   dispatch(req) {\n     return 2;"
        result, line, how = fuzzy_replace(js, old, new)
        self.assertEqual(result, "class R {\n  // Returns two.\n  dispatch(req) {\n    return 2;\n  }\n}\n")
        self.assertEqual((line, how), (2, "indentation"))


class RemovalWarningTest(unittest.TestCase):
    def setUp(self):
        self.real, localcode.print_diff = localcode.print_diff, lambda *a, **k: None
        self.addCleanup(setattr, localcode, "print_diff", self.real)

    def test_replacing_a_used_function_warns(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "handlers.py").write_text("def cancel(x):\n    return 1\n\n\ndef get(x):\n    return 2\n")
            (root / "app.py").write_text("from handlers import cancel, get\n")
            tools = Tools(root, auto_approve=True)
            result = tools.call("edit_file", {"path": "handlers.py", "old_string": "def cancel(x):\n    return 1\n",
                                              "new_string": "def receipt(x):\n    return 3\n"})
            self.assertIn("deleted the definition of cancel (still used in app.py)", result)
            result = tools.call("edit_file", {"path": "handlers.py", "old_string": "    return 2",
                                              "new_string": "    return 22"})
            self.assertNotIn("Warning", result)


class BatchAndSeparatorTest(unittest.TestCase):
    def setUp(self):
        self.real, localcode.print_diff = localcode.print_diff, lambda *a, **k: None
        self.addCleanup(setattr, localcode, "print_diff", self.real)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.tools = Tools(self.root, auto_approve=True)

    def test_unread_files_are_all_shown_in_one_error_then_accepted(self):
        (self.root / "a.py").write_text("A = 1\n")
        (self.root / "b.py").write_text("B = 2\n")
        batch = {"files": [{"path": "a.py", "content": "A = 10\n"}, {"path": "b.py", "content": "B = 20\n"}]}
        result = self.tools.call("apply_files", batch)
        self.assertIn("Current full file a.py:\nA = 1", result)
        self.assertIn("Current full file b.py:\nB = 2", result)
        self.assertEqual((self.root / "a.py").read_text(), "A = 1\n")
        self.tools.call("apply_files", batch)
        self.assertEqual((self.root / "b.py").read_text(), "B = 20\n")

    def test_copied_separator_space_on_a_partial_line_is_dropped(self):
        (self.root / "h.py").write_text('def f(p):\n    return {"a": 1,\n            "b": p.ok(), "c": 3}\n')
        result = self.tools.call("edit_file", {"path": "h.py", "old_string": '             "b": p.ok()',
                                               "new_string": '             "b": p.ok(), "d": p.d'})
        self.assertIn("Edited", result)
        self.assertIn('            "b": p.ok(), "d": p.d, "c": 3}', (self.root / "h.py").read_text())
