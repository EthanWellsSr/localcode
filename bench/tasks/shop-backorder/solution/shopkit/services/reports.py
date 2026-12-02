"""Sales and stock reports for the back office."""

from collections import Counter

from ..util.money import format_money, round_cents
from .pricing import calc_total


def sales_by_sku(orders):
    counts = Counter()
    for order in orders:
        if order.status == "cancelled":
            continue
        for line in order.lines:
            counts[line.sku] += line.quantity
    return counts.most_common()


def revenue(orders, settings, customers):
    total = sum(calc_total(o, settings, customers.get(o.customer_id)) for o in orders if o.status != "cancelled")
    return round_cents(total)


def stock_report(catalog):
    rows = [f"{p.sku:<10} {p.name:<30} {p.stock:>5}" for p in catalog.low_stock()]
    return "\n".join(["Low stock:"] + rows) if rows else "Stock levels OK"


def revenue_line(orders, settings, customers):
    return f"Revenue: {format_money(revenue(orders, settings, customers), settings.currency)}"


def backorders(products):
    return [(p.sku, -p.stock) for p in products.all() if p.stock < 0]
