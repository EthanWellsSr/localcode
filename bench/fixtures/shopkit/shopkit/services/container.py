"""Wires repositories and services together."""

from dataclasses import dataclass

from ..config import Settings, load_settings
from ..storage import CustomerRepo, OrderRepo, ProductRepo
from .catalog import Catalog
from .orders import OrderService


@dataclass
class Services:
    settings: Settings
    products: ProductRepo
    customers: CustomerRepo
    catalog: Catalog
    orders: OrderService


def build(products=(), customers=(), settings=None, config_path=None):
    settings = settings or load_settings(config_path)
    product_repo, customer_repo = ProductRepo(products), CustomerRepo(customers)
    return Services(settings, product_repo, customer_repo, Catalog(product_repo, settings),
                    OrderService(product_repo, customer_repo, OrderRepo(), settings))
