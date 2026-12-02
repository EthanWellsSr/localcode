import unittest

from shopkit.config import Settings
from shopkit.models import Customer, Order, OrderLine
from shopkit.services.pricing import calc_discount, calc_shipping, calc_total


class PricingTest(unittest.TestCase):
    def setUp(self):
        self.settings = Settings()

    def test_total_with_tax_and_shipping(self):
        order = Order(1, 1, [OrderLine("A", 2, 10.0)])
        self.assertEqual(calc_total(order, self.settings), 27.59)  # 20 + 1.60 tax + 5.99 shipping

    def test_free_shipping(self):
        self.assertEqual(calc_shipping(50.0, self.settings), 0.0)

    def test_coupon(self):
        order = Order(1, 1, [OrderLine("A", 1, 100.0)], coupon="welcome10")
        self.assertEqual(calc_discount(order), 10.0)

    def test_vip_minimum_discount(self):
        order = Order(1, 2, [OrderLine("A", 1, 100.0)])
        self.assertEqual(calc_discount(order, Customer(2, "G", "g@x", vip=True)), 5.0)


if __name__ == "__main__":
    unittest.main()
