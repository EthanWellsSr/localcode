# shopkit

A small storefront backend: products, customers, orders, pricing and a tiny HTTP-style API.

Run the tests with `python3 -m unittest`.

Layout:
- `shopkit/config.py` – settings and how they are loaded
- `shopkit/models/` – dataclasses for products, customers and orders
- `shopkit/services/` – business logic (catalog, pricing, orders, inventory)
- `shopkit/storage/` – in-memory repositories
- `shopkit/util/` – helpers (money, paging, text)
- `shopkit/api/` – request routing and handlers
