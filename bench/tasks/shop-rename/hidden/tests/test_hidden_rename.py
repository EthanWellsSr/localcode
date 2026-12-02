import pathlib
import unittest


class HiddenRenameTest(unittest.TestCase):
    def test_new_name(self):
        from shopkit.services.pricing import order_total  # noqa: F401
        from shopkit.services import pricing
        self.assertFalse(hasattr(pricing, "calc_total"))

    def test_no_old_references(self):
        root = pathlib.Path(__file__).resolve().parents[1]
        left = [str(p) for p in root.rglob("*.py") if p.name != "test_hidden_rename.py" and "calc_total" in p.read_text()]
        self.assertEqual(left, [])
