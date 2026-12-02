"""Command line entry point: python3 -m shopkit.cli <command>."""

import argparse
import json
import sys

from .config import load_settings
from .models import Product
from .services.container import build


def load_products(path):
    with open(path, encoding="utf-8") as stream:
        return [Product(**row) for row in json.load(stream)]


def main(argv=None):
    parser = argparse.ArgumentParser(prog="shopkit")
    parser.add_argument("--config")
    sub = parser.add_subparsers(dest="command", required=True)
    listing = sub.add_parser("list", help="list products")
    listing.add_argument("products")
    listing.add_argument("--page", type=int, default=1)
    stock = sub.add_parser("stock", help="low stock report")
    stock.add_argument("products")
    args = parser.parse_args(argv)

    settings = load_settings(args.config)
    services = build(load_products(args.products), settings=settings)
    if args.command == "list":
        page = services.catalog.list_products(args.page)
        for product in page.items:
            print(f"{product.sku}  {product.name}")
        print(f"page {page.page} of {page.pages}")
    elif args.command == "stock":
        from .services.reports import stock_report
        print(stock_report(services.catalog))
    return 0


if __name__ == "__main__":
    sys.exit(main())
