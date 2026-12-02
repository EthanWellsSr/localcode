import unittest

from shopkit.api.app import App
from tests.helpers import sample_services


class HiddenReceiptTest(unittest.TestCase):
    def setUp(self):
        self.app = App(sample_services())
        status, body = self.app.handle("POST", "/orders", body={
            "customer_id": 1, "items": [{"sku": "SKU-001", "quantity": 2}, {"sku": "SKU-003", "quantity": 1}]})
        self.order_id = body["id"]

    def test_receipt(self):
        status, body = self.app.handle("GET", f"/orders/{self.order_id}/receipt")
        self.assertEqual(status, 200)
        self.assertEqual(body["id"], self.order_id)
        self.assertEqual(body["lines"], [{"sku": "SKU-001", "quantity": 2, "amount": "$22.00"},
                                         {"sku": "SKU-003", "quantity": 1, "amount": "$13.00"}])
        # 35.00 net + 2.80 tax + 5.99 shipping
        self.assertEqual(body["total"], "$43.79")

    def test_unknown_order(self):
        status, _ = self.app.handle("GET", "/orders/999/receipt")
        self.assertEqual(status, 404)

    def test_order_route_still_works(self):
        status, body = self.app.handle("GET", f"/orders/{self.order_id}")
        self.assertEqual(status, 200)
