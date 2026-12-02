"""Money helpers. Amounts are floats in the store currency, rounded to cents at the edges."""

from decimal import ROUND_HALF_UP, Decimal

SYMBOLS = {"USD": "$", "EUR": "€", "GBP": "£"}


def round_cents(amount):
    """Round half up to two decimal places (2.675 -> 2.68)."""
    return float(Decimal(str(amount)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def format_money(amount, currency="USD"):
    symbol = SYMBOLS.get(currency)
    value = f"{round_cents(amount):,.2f}"
    return f"{symbol}{value}" if symbol else f"{value} {currency}"
