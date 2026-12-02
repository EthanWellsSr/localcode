import unittest

from shopkit.api.app import App
from tests.helpers import sample_services


class ApiTest(unittest.TestCase):
    def setUp(self):
        self.app = App(sample_services())

    def test_get_product(self):
        status, body = self.app.handle("GET", "/products/SKU-001")
        self.assertEqual(status, 200)
        self.assertEqual(body["price"], "$11.00")

    def test_order_flow(self):
        status, body = self.app.handle("POST", "/orders", body={"customer_id": 1, "items": [{"sku": "SKU-001", "quantity": 2}]})
        self.assertEqual(status, 201)
        status, order = self.app.handle("GET", f"/orders/{body['id']}")
        self.assertEqual(order["items"], 2)
        status, _ = self.app.handle("POST", f"/orders/{body['id']}/cancel")
        self.assertEqual(status, 200)

    def test_missing_product(self):
        status, _ = self.app.handle("GET", "/products/NOPE")
        self.assertEqual(status, 404)


if __name__ == "__main__":
    unittest.main()
