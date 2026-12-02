import time
from collections import OrderedDict


class TTLCache:
    def __init__(self, max_size, ttl, clock=time.monotonic):
        if max_size <= 0 or ttl <= 0:
            raise ValueError("max_size and ttl must be positive")
        self.max_size, self.ttl, self.clock = max_size, ttl, clock
        self._data = OrderedDict()

    def _expired(self, stamp):
        return self.clock() - stamp >= self.ttl

    def _purge(self):
        for key in [k for k, (_, s) in self._data.items() if self._expired(s)]:
            del self._data[key]

    def set(self, key, value):
        self._data.pop(key, None)
        self._data[key] = (value, self.clock())
        if len(self._data) > self.max_size:
            self._purge()
        while len(self._data) > self.max_size:
            self._data.popitem(last=False)

    def get(self, key, default=None):
        if key not in self._data:
            return default
        value, stamp = self._data[key]
        if self._expired(stamp):
            del self._data[key]
            return default
        self._data.move_to_end(key)
        return value

    def delete(self, key):
        if key not in self._data:
            return False
        _, stamp = self._data.pop(key)
        return not self._expired(stamp)

    def __len__(self):
        self._purge()
        return len(self._data)
