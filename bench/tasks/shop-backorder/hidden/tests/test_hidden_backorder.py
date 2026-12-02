import unittest

from shopkit.api.app import App
from shopkit.models import Customer, Product
from shopkit.services.container import build
from shopkit.services.inventory import OutOfStock
from shopkit.services.reports import backorders


def services():
    products = [Product("A", "Alpha", 10.0, stock=2, allow_backorder=True), Product("B", "Beta", 5.0, stock=1),
                Product("C", "Gamma", 1.0, stock=0, allow_backorder=True)]
    return build(products, [Customer(1, "Ada", "ada@example.com")])


class HiddenBackorderTest(unittest.TestCase):
    def test_default_flag(self):
        self.assertFalse(Product("X", "x", 1.0).allow_backorder)

    def test_backorder_goes_negative_and_cancel_restores(self):
        s = services()
        order = s.orders.create(1, [("A", 5), ("C", 1)])
        self.assertEqual(s.products.get("A").stock, -3)
        self.assertEqual(s.products.get("C").stock, -1)
        self.assertEqual(backorders(s.products), [("A", 3), ("C", 1)])
        s.orders.cancel(order.id)
        self.assertEqual(s.products.get("A").stock, 2)
        self.assertEqual(backorders(s.products), [])

    def test_no_backorder_still_raises(self):
        s = services()
        with self.assertRaises(OutOfStock):
            s.orders.create(1, [("A", 1), ("B", 2)])
        self.assertEqual(s.products.get("A").stock, 2)

    def test_api_field(self):
        s = services()
        app = App(s)
        self.assertEqual(app.handle("GET", "/products/A")[1]["backorder"], False)
        self.assertEqual(app.handle("GET", "/products/C")[1]["backorder"], True)
        self.assertEqual(app.handle("GET", "/products/C")[1]["in_stock"], False)
        self.assertEqual(app.handle("GET", "/products/B")[1]["backorder"], False)
        status, _ = app.handle("POST", "/orders", body={"customer_id": 1, "items": [{"sku": "B", "quantity": 3}]})
        self.assertEqual(status, 409)
