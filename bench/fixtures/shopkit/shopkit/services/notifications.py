"""Customer emails. Rendering only; sending is done by the caller's mail transport."""

from string import Template

from ..util.money import format_money

TEMPLATES = {
    "order_created": Template("Hi $name,\n\nThanks for order #$order_id. Your total is $total.\n\n$store"),
    "order_cancelled": Template("Hi $name,\n\nOrder #$order_id was cancelled.\n\n$store"),
}


def render(kind, customer, order, settings, total=None):
    template = TEMPLATES[kind]
    return template.substitute(name=customer.name, order_id=order.id, store=settings.store_name,
                               total=format_money(total or 0, settings.currency))


def subject(kind, order):
    return {"order_created": f"Order #{order.id} confirmed",
            "order_cancelled": f"Order #{order.id} cancelled"}[kind]
