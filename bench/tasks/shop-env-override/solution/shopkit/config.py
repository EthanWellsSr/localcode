"""Settings for a shopkit store and how they are loaded."""

import json
import os
from dataclasses import dataclass, fields, replace
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    store_name: str = "shopkit demo"
    currency: str = "USD"
    tax_rate: float = 0.08
    free_shipping_over: float = 50.0
    flat_shipping: float = 5.99
    page_size: int = 20
    max_page_size: int = 100
    low_stock_threshold: int = 3


def load_settings(path=None):
    settings = Settings()
    if path is not None:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        known = {f.name for f in fields(Settings)}
        settings = replace(settings, **{k: v for k, v in data.items() if k in known})
    overrides = {}
    for f in fields(Settings):
        value = os.environ.get("SHOPKIT_" + f.name.upper())
        if value is not None:
            overrides[f.name] = type(getattr(Settings(), f.name))(value)
    return replace(settings, **overrides)
