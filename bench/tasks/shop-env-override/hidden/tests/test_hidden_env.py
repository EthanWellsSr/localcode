import json
import os
import tempfile
import unittest
from unittest import mock

from shopkit.config import load_settings


class HiddenEnvTest(unittest.TestCase):
    def test_env_without_file(self):
        with mock.patch.dict(os.environ, {"SHOPKIT_TAX_RATE": "0.2", "SHOPKIT_PAGE_SIZE": "50",
                                          "SHOPKIT_STORE_NAME": "Corner Shop"}):
            s = load_settings()
        self.assertEqual(s.tax_rate, 0.2)
        self.assertIsInstance(s.tax_rate, float)
        self.assertEqual(s.page_size, 50)
        self.assertIsInstance(s.page_size, int)
        self.assertEqual(s.store_name, "Corner Shop")

    def test_env_beats_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "c.json")
            with open(path, "w") as f:
                json.dump({"currency": "EUR", "tax_rate": 0.1}, f)
            with mock.patch.dict(os.environ, {"SHOPKIT_TAX_RATE": "0.25"}):
                s = load_settings(path)
        self.assertEqual(s.currency, "EUR")
        self.assertEqual(s.tax_rate, 0.25)

    def test_no_env_keeps_defaults(self):
        env = {k: v for k, v in os.environ.items() if not k.startswith("SHOPKIT_")}
        with mock.patch.dict(os.environ, env, clear=True):
            s = load_settings()
        self.assertEqual(s.tax_rate, 0.08)
        self.assertEqual(s.page_size, 20)
