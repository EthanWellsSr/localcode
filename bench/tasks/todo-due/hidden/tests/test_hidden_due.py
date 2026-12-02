import io
import json
import os
import tempfile
import unittest

from todo.cli import main


class HiddenDueTest(unittest.TestCase):
    def run_cli(self, *argv):
        out = io.StringIO()
        main(list(argv), self.path, out)
        return out.getvalue()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.tmp.name, "todo.json")

    def tearDown(self):
        self.tmp.cleanup()

    def test_due_shown(self):
        self.run_cli("add", "pay rent", "--due", "2999-01-31")
        self.run_cli("add", "nap")
        self.assertEqual(self.run_cli("list"), "[ ] 1. pay rent (due 2999-01-31)\n[ ] 2. nap\n")

    def test_overdue(self):
        self.run_cli("add", "old bill", "--due", "2000-01-01")
        self.run_cli("add", "future bill", "--due", "2999-01-01")
        self.run_cli("add", "no date")
        self.run_cli("add", "old but done", "--due", "2000-02-02")
        self.run_cli("done", "4")
        self.assertEqual(self.run_cli("list", "--overdue"), "[ ] 1. old bill (due 2000-01-01)\n")

    def test_old_file_loads(self):
        with open(self.path, "w") as f:
            json.dump([{"id": 1, "title": "legacy", "done": False}], f)
        self.assertEqual(self.run_cli("list"), "[ ] 1. legacy\n")
        self.run_cli("add", "new", "--due", "2001-01-01")
        self.assertEqual(self.run_cli("list", "--overdue"), "[ ] 2. new (due 2001-01-01)\n")
