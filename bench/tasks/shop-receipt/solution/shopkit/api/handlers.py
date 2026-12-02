"""Route handlers. Each takes (services, query, body, **path params) and returns (status, payload)."""

from ..services.inventory import OutOfStock
from ..services.orders import OrderError
from ..util.money import format_money


def product_json(product, settings):
    return {"sku": product.sku, "name": product.name, "price": format_money(product.price, settings.currency),
            "in_stock": product.in_stock()}


def page_json(page, settings):
    return {"items": [product_json(p, settings) for p in page.items], "page": page.page,
            "pages": page.pages, "total": page.total}


def list_products(services, query, body):
    page = services.catalog.list_products(int(query.get("page", 1)), query.get("page_size"))
    return 200, page_json(page, services.settings)


def search_products(services, query, body):
    if not query.get("q"):
        return 400, {"error": "missing q"}
    page = services.catalog.search(query["q"], int(query.get("page", 1)), query.get("page_size"))
    return 200, page_json(page, services.settings)


def get_product(services, query, body, sku):
    return 200, product_json(services.products.get(sku), services.settings)


def create_order(services, query, body):
    try:
        order = services.orders.create(int(body["customer_id"]), [(i["sku"], int(i["quantity"])) for i in body["items"]],
                                       body.get("coupon", ""))
    except (KeyError, TypeError):
        return 400, {"error": "body needs customer_id and items"}
    except (OrderError, OutOfStock) as error:
        return 409, {"error": str(error)}
    return 201, {"id": order.id, "total": services.orders.total(order.id)}


def get_order(services, query, body, order_id):
    order = services.orders.orders.get(int(order_id))
    return 200, {"id": order.id, "status": order.status, "items": order.item_count(),
                 **services.orders.breakdown(order.id)}


def cancel_order(services, query, body, order_id):
    try:
        order = services.orders.cancel(int(order_id))
    except OrderError as error:
        return 409, {"error": str(error)}
    return 200, {"id": order.id, "status": order.status}


def receipt(services, query, body, order_id):
    order = services.orders.orders.get(int(order_id))
    currency = services.settings.currency
    return 200, {"id": order.id,
                 "lines": [{"sku": l.sku, "quantity": l.quantity, "amount": format_money(l.amount, currency)}
                           for l in order.lines],
                 "total": format_money(services.orders.total(order.id), currency)}
