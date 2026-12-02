"""Browsing and searching the product catalog."""

from ..util.paging import clamp_page_size, paginate


class Catalog:
    def __init__(self, products, settings):
        self.products = products
        self.settings = settings

    def active(self):
        return [p for p in self.products.all() if p.active]

    def list_products(self, page=1, page_size=None):
        size = clamp_page_size(page_size, self.settings.page_size, self.settings.max_page_size)
        return paginate(self.active(), page, size)

    def search(self, query, page=1, page_size=None):
        words = query.lower().split()
        hits = [p for p in self.active()
                if all(w in p.name.lower() or w in (t.lower() for t in p.tags) for w in words)]
        size = clamp_page_size(page_size, self.settings.page_size, self.settings.max_page_size)
        return paginate(hits, page, size)

    def low_stock(self):
        return [p for p in self.active() if p.stock <= self.settings.low_stock_threshold]
