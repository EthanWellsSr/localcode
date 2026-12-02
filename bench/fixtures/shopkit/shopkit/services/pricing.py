"""Order pricing: subtotal, discounts, tax and shipping."""

from ..util.money import round_cents

COUPONS = {"WELCOME10": 0.10, "VIP20": 0.20}


def calc_subtotal(order):
    return round_cents(sum(line.amount for line in order.lines))


def calc_discount(order, customer=None):
    """Coupon discount as a positive amount. VIP customers get at least 5% off."""
    rate = COUPONS.get(order.coupon.upper(), 0.0) if order.coupon else 0.0
    if customer is not None and customer.vip:
        rate = max(rate, 0.05)
    return round_cents(calc_subtotal(order) * rate)


def calc_tax(amount, settings):
    return round_cents(amount * settings.tax_rate)


def calc_shipping(amount, settings):
    if amount <= 0 or amount >= settings.free_shipping_over:
        return 0.0
    return settings.flat_shipping


def calc_total(order, settings, customer=None):
    """Everything the customer pays: subtotal minus discount, plus tax on that, plus shipping."""
    net = calc_subtotal(order) - calc_discount(order, customer)
    return round_cents(net + calc_tax(net, settings) + calc_shipping(net, settings))


def price_breakdown(order, settings, customer=None):
    subtotal = calc_subtotal(order)
    discount = calc_discount(order, customer)
    net = subtotal - discount
    return {
        "subtotal": subtotal,
        "discount": discount,
        "tax": calc_tax(net, settings),
        "shipping": calc_shipping(net, settings),
        "total": calc_total(order, settings, customer),
    }
