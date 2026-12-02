import io
import os
import tempfile
import unittest

from todo.cli import main


class CliTest(unittest.TestCase):
    def run_cli(self, *argv):
        out = io.StringIO()
        main(list(argv), self.path, out)
        return out.getvalue()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.tmp.name, "todo.json")

    def tearDown(self):
        self.tmp.cleanup()

    def test_add_and_list(self):
        self.run_cli("add", "buy milk")
        self.run_cli("add", "call mom")
        self.run_cli("done", "1")
        self.assertEqual(self.run_cli("list"), "[x] 1. buy milk\n[ ] 2. call mom\n")


if __name__ == "__main__":
    unittest.main()
