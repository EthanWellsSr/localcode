"""Creating, pricing and cancelling orders."""

from ..models import Order, OrderLine
from . import inventory
from .pricing import calc_total, price_breakdown


class OrderError(Exception):
    pass


class OrderService:
    def __init__(self, products, customers, orders, settings):
        self.products, self.customers, self.orders, self.settings = products, customers, orders, settings

    def create(self, customer_id, items, coupon=""):
        """items: list of (sku, quantity). Reserves stock and returns the new order."""
        self.customers.get(customer_id)
        if not items:
            raise OrderError("an order needs at least one item")
        lines = []
        for sku, quantity in items:
            if quantity <= 0:
                raise OrderError(f"bad quantity for {sku}: {quantity}")
            lines.append(OrderLine(sku, quantity, self.products.get(sku).price))
        inventory.reserve(self.products, lines)
        order = Order(id=self.orders.next_id(), customer_id=customer_id, lines=lines, coupon=coupon)
        self.orders.add(order)
        return order

    def total(self, order_id):
        order = self.orders.get(order_id)
        return calc_total(order, self.settings, self.customers.get(order.customer_id))

    def breakdown(self, order_id):
        order = self.orders.get(order_id)
        return price_breakdown(order, self.settings, self.customers.get(order.customer_id))

    def cancel(self, order_id):
        order = self.orders.get(order_id)
        if order.status != "open":
            raise OrderError(f"order {order_id} is {order.status}")
        inventory.release(self.products, order.lines)
        order.status = "cancelled"
        return order
