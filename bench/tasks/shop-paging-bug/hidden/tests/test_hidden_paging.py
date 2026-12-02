import unittest

from shopkit.api.app import App
from shopkit.util.paging import paginate
from tests.helpers import sample_services


class HiddenPagingTest(unittest.TestCase):
    def test_pages_do_not_overlap(self):
        items = list(range(25))
        self.assertEqual(paginate(items, 1, 10).items, list(range(10)))
        self.assertEqual(paginate(items, 2, 10).items, list(range(10, 20)))
        self.assertEqual(paginate(items, 3, 10).items, list(range(20, 25)))

    def test_catalog_page_two(self):
        services = sample_services(count=25)
        page = services.catalog.list_products(page=2, page_size=10)
        self.assertEqual(page.items[0].sku, "SKU-011")
        self.assertEqual(len(page.items), 10)

    def test_api_page_three(self):
        status, body = App(sample_services(count=25)).handle("GET", "/products", {"page": "3", "page_size": "10"})
        self.assertEqual(status, 200)
        self.assertEqual([i["sku"] for i in body["items"]], [f"SKU-{i:03}" for i in range(21, 26)])
