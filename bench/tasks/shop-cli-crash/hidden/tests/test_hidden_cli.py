import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout

from shopkit.cli import main
from shopkit.config import load_settings


class HiddenCliTest(unittest.TestCase):
    def test_strings_become_typed(self):
        s = load_settings("shop.json")
        self.assertEqual(s.tax_rate, 0.2)
        self.assertIsInstance(s.tax_rate, float)
        self.assertEqual(s.low_stock_threshold, 3)
        self.assertIsInstance(s.low_stock_threshold, int)
        self.assertEqual(s.page_size, 2)
        self.assertEqual(s.currency, "EUR")

    def test_typed_values_still_work(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "c.json")
            with open(path, "w") as f:
                json.dump({"tax_rate": 0.1, "page_size": 5}, f)
            s = load_settings(path)
        self.assertEqual((s.tax_rate, s.page_size), (0.1, 5))

    def test_stock_command(self):
        out = io.StringIO()
        with redirect_stdout(out):
            main(["--config", "shop.json", "stock", "products.json"])
        self.assertIn("MUG-1", out.getvalue())
        self.assertIn("TEE-1", out.getvalue())
        self.assertNotIn("MUG-2", out.getvalue())

    def test_list_pages(self):
        out = io.StringIO()
        with redirect_stdout(out):
            main(["--config", "shop.json", "list", "products.json", "--page", "2"])
        self.assertIn("TEE-1", out.getvalue())
        self.assertIn("page 2 of 2", out.getvalue())
