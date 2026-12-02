"""Stock reservations for orders."""


class OutOfStock(Exception):
    def __init__(self, sku, wanted, available):
        super().__init__(f"{sku}: wanted {wanted}, only {available} left")
        self.sku, self.wanted, self.available = sku, wanted, available


def reserve(products, lines):
    """Take stock for every line, or for none of them if any line can't be filled."""
    for line in lines:
        product = products.get(line.sku)
        if not product.in_stock(line.quantity) and not (product.active and product.allow_backorder):
            raise OutOfStock(line.sku, line.quantity, product.stock)
    for line in lines:
        products.get(line.sku).stock -= line.quantity


def release(products, lines):
    for line in lines:
        products.get(line.sku).stock += line.quantity
