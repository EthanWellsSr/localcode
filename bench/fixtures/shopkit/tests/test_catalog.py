import unittest

from tests.helpers import sample_services


class CatalogTest(unittest.TestCase):
    def test_first_page(self):
        services = sample_services(count=25)
        page = services.catalog.list_products(page=1, page_size=10)
        self.assertEqual([p.sku for p in page.items][:2], ["SKU-001", "SKU-002"])
        self.assertEqual(page.pages, 3)

    def test_search(self):
        services = sample_services()
        page = services.catalog.search("widget 3")
        self.assertEqual([p.sku for p in page.items], ["SKU-003"])


if __name__ == "__main__":
    unittest.main()
