"""Splitting result lists into pages."""

from dataclasses import dataclass


@dataclass
class Page:
    items: list
    page: int
    page_size: int
    total: int

    @property
    def pages(self):
        return max(1, -(-self.total // self.page_size))

    @property
    def has_next(self):
        return self.page < self.pages


def clamp_page_size(size, default, maximum):
    if not size:
        return default
    return max(1, min(int(size), maximum))


def paginate(items, page=1, page_size=20):
    """The given 1-based page of items."""
    page = max(1, int(page))
    start = (page - 1) * page_size
    if page > 1:
        start -= 1
    return Page(items=list(items[start:start + page_size]), page=page, page_size=page_size, total=len(items))
