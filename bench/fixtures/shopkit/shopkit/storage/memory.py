"""In-memory repositories. Swappable for a database later; services only use these methods."""


class NotFound(KeyError):
    pass


class ProductRepo:
    def __init__(self, products=()):
        self._items = {p.sku: p for p in products}

    def get(self, sku):
        try:
            return self._items[sku]
        except KeyError:
            raise NotFound(sku) from None

    def add(self, product):
        self._items[product.sku] = product

    def all(self):
        return sorted(self._items.values(), key=lambda p: p.sku)


class CustomerRepo:
    def __init__(self, customers=()):
        self._items = {c.id: c for c in customers}

    def get(self, customer_id):
        try:
            return self._items[customer_id]
        except KeyError:
            raise NotFound(customer_id) from None

    def add(self, customer):
        self._items[customer.id] = customer


class OrderRepo:
    def __init__(self):
        self._items = {}
        self._next_id = 1

    def next_id(self):
        value = self._next_id
        self._next_id += 1
        return value

    def add(self, order):
        self._items[order.id] = order

    def get(self, order_id):
        try:
            return self._items[order_id]
        except KeyError:
            raise NotFound(order_id) from None

    def for_customer(self, customer_id):
        return [o for o in self._items.values() if o.customer_id == customer_id]
