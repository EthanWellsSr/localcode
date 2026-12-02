"""A small in-process cache for API responses.

TTLCache(max_size, ttl, clock=time.monotonic)

- set(key, value): store a value. Setting an existing key replaces the value and restarts its TTL.
- get(key, default=None): the value, or default when the key is missing or expired. Expired entries are removed.
- delete(key): remove a key; returns True if it was present (and not expired), else False.
- __len__: the number of entries that have not expired.
- When a set() would make the cache hold more than max_size entries, expired entries are dropped first, then
  the least recently used entry is evicted. Both get() of a present key and set() count as a use.
- An entry expires when clock() - time_it_was_set >= ttl.
- max_size and ttl must be positive; otherwise raise ValueError.

clock is injectable so tests can control time.
"""

import time


class TTLCache:
    def __init__(self, max_size, ttl, clock=time.monotonic):
        raise NotImplementedError

    def set(self, key, value):
        raise NotImplementedError

    def get(self, key, default=None):
        raise NotImplementedError

    def delete(self, key):
        raise NotImplementedError

    def __len__(self):
        raise NotImplementedError
