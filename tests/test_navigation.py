import tempfile
import unittest
from pathlib import Path

from localcode import repo_map
from tools import Tools, match_symbol, outline_text, python_symbols, regex_symbols

PY = '''import os


class Shop:
    @property
    def name(self):
        return "x"

    def total(self, order):
        return sum(order)


def helper():
    return 1
'''

JS = '''export class Router {
  constructor() {
    this.routes = [];
  }

  dispatch(req) {
    if (req) {
      return 1;
    }
  }
}

export const handler = async (req) => {
  return "}";
};

function normalize(path) {
  return path;
}
'''


class SymbolsTest(unittest.TestCase):
    def test_python(self):
        self.assertEqual(python_symbols(PY), [("Shop", "class", 4, 10), ("Shop.name", "def", 5, 7),
                                              ("Shop.total", "def", 9, 10), ("helper", "def", 13, 14)])

    def test_python_syntax_error_is_none(self):
        self.assertIsNone(python_symbols("def broken(:\n"))

    def test_js(self):
        names = {name: (start, end) for name, _, start, end in regex_symbols(JS)}
        self.assertEqual(names["Router"], (1, 11))
        self.assertEqual(names["Router.dispatch"], (6, 10))
        self.assertEqual(names["handler"], (13, 15))  # the brace inside a string doesn't count
        self.assertEqual(names["normalize"], (17, 19))
        self.assertNotIn("Router.if", names)

    def test_match(self):
        symbols = python_symbols(PY)
        self.assertEqual(match_symbol(symbols, "Shop.total")[0][0], "Shop.total")
        self.assertEqual(match_symbol(symbols, "total()")[0][0], "Shop.total")
        self.assertEqual(match_symbol(symbols, "Other.total"), [])

    def test_outline(self):
        self.assertIn("  def total (9-10)", outline_text(python_symbols(PY)))


class ReadSymbolTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "shop.py").write_text(PY)
        (self.root / "web").mkdir()
        (self.root / "web" / "router.js").write_text(JS)
        self.tools = Tools(self.root)

    def tearDown(self):
        self.tmp.cleanup()

    def test_read_by_name_anywhere(self):
        result = self.tools.read_file(symbol="Router.dispatch")
        self.assertTrue(result.startswith("web/router.js lines 6-10 of 19"), result)
        self.assertIn("    7|     if (req) {", result)

    def test_read_in_file(self):
        result = self.tools.read_file("shop.py", symbol="helper")
        self.assertIn("   13| def helper():", result)

    def test_missing_symbol_in_small_file_returns_the_file(self):
        result = self.tools.read_file("shop.py", symbol="nothing")
        self.assertTrue(result.startswith("No definition named nothing in shop.py; here is the whole file."))
        self.assertIn("   13| def helper():", result)

    def test_missing_symbol_in_large_file_lists_outline(self):
        (self.root / "big.py").write_text(PY + "\n".join(f"x{i} = {i}" for i in range(3000)))
        result = self.tools.read_file("big.py", symbol="nothing")
        self.assertTrue(result.startswith("Error: no definition named nothing"))
        self.assertIn("class Shop (4-10)", result)

    def test_truncated_read_lists_rest(self):
        result = self.tools.read_file("shop.py", limit=5)
        self.assertIn("Other definitions in this file", result)
        self.assertIn("def helper (13-14)", result)

    def test_repo_map_ranks_request_terms(self):
        rows = repo_map(self.tools, "fix how the router dispatch works").splitlines()
        self.assertTrue(rows[0].startswith("web/router.js | Router 1"), rows)
        self.assertIn("Router.dispatch 6", rows[0])


if __name__ == "__main__":
    unittest.main()
