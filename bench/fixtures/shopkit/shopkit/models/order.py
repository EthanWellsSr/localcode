from dataclasses import dataclass, field


@dataclass
class OrderLine:
    sku: str
    quantity: int
    unit_price: float

    @property
    def amount(self):
        return self.quantity * self.unit_price


@dataclass
class Order:
    id: int
    customer_id: int
    lines: list = field(default_factory=list)
    status: str = "open"
    coupon: str = ""

    def item_count(self):
        return sum(line.quantity for line in self.lines)
