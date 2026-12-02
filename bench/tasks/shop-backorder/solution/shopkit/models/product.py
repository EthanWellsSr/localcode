from dataclasses import dataclass, field


@dataclass
class Product:
    sku: str
    name: str
    price: float
    stock: int = 0
    tags: list = field(default_factory=list)
    active: bool = True
    allow_backorder: bool = False

    def in_stock(self, quantity=1):
        return self.active and self.stock >= quantity
