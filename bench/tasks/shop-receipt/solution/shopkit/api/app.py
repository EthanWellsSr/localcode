"""A tiny request router: handle(method, path, query, body) -> (status, payload)."""

import re

from ..storage.memory import NotFound
from . import handlers

ROUTES = [
    ("GET", r"/products", handlers.list_products),
    ("GET", r"/products/search", handlers.search_products),
    ("GET", r"/products/(?P<sku>[\w-]+)", handlers.get_product),
    ("POST", r"/orders", handlers.create_order),
    ("GET", r"/orders/(?P<order_id>\d+)", handlers.get_order),
    ("POST", r"/orders/(?P<order_id>\d+)/cancel", handlers.cancel_order),
    ("GET", r"/orders/(?P<order_id>\d+)/receipt", handlers.receipt),
]


class App:
    def __init__(self, services):
        self.services = services

    def handle(self, method, path, query=None, body=None):
        for route_method, pattern, handler in ROUTES:
            match = re.fullmatch(pattern, path)
            if match and route_method == method:
                try:
                    return handler(self.services, query or {}, body or {}, **match.groupdict())
                except NotFound as error:
                    return 404, {"error": f"not found: {error.args[0]}"}
                except ValueError as error:
                    return 400, {"error": str(error)}
        return 404, {"error": f"no route for {method} {path}"}
