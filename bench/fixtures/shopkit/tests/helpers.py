from shopkit.models import Customer, Product
from shopkit.services.container import build


def sample_services(count=5, **settings_kwargs):
    from shopkit.config import Settings
    products = [Product(f"SKU-{i:03}", f"Widget {i}", 10.0 + i, stock=10, tags=["widget"]) for i in range(1, count + 1)]
    customers = [Customer(1, "Ada", "ada@example.com"), Customer(2, "Grace", "grace@example.com", vip=True)]
    return build(products, customers, settings=Settings(**settings_kwargs))
