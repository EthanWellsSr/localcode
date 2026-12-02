import unittest

from cache import TTLCache


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


class HiddenCacheTest(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.cache = TTLCache(3, 10, clock=self.clock)

    def test_set_get(self):
        self.cache.set("a", 1)
        self.assertEqual(self.cache.get("a"), 1)
        self.assertIsNone(self.cache.get("missing"))
        self.assertEqual(self.cache.get("missing", 5), 5)

    def test_expiry_boundary(self):
        self.cache.set("a", 1)
        self.clock.now = 9.999
        self.assertEqual(self.cache.get("a"), 1)
        self.clock.now = 10
        self.assertIsNone(self.cache.get("a"))
        self.assertEqual(len(self.cache), 0)

    def test_set_restarts_ttl(self):
        self.cache.set("a", 1)
        self.clock.now = 8
        self.cache.set("a", 2)
        self.clock.now = 15
        self.assertEqual(self.cache.get("a"), 2)

    def test_lru_eviction(self):
        for k in "abc":
            self.cache.set(k, k)
        self.cache.get("a")
        self.cache.set("d", "d")
        self.assertIsNone(self.cache.get("b"))
        self.assertEqual(self.cache.get("a"), "a")
        self.assertEqual(len(self.cache), 3)

    def test_expired_dropped_before_lru(self):
        self.cache.set("a", 1)
        self.clock.now = 5
        self.cache.set("b", 2)
        self.cache.set("c", 3)
        self.clock.now = 11  # a expired
        self.cache.set("d", 4)
        self.assertEqual(self.cache.get("b"), 2)
        self.assertEqual(self.cache.get("c"), 3)
        self.assertEqual(self.cache.get("d"), 4)

    def test_delete(self):
        self.cache.set("a", 1)
        self.assertTrue(self.cache.delete("a"))
        self.assertFalse(self.cache.delete("a"))
        self.cache.set("b", 1)
        self.clock.now = 20
        self.assertFalse(self.cache.delete("b"))

    def test_len_ignores_expired(self):
        self.cache.set("a", 1)
        self.clock.now = 5
        self.cache.set("b", 1)
        self.clock.now = 12
        self.assertEqual(len(self.cache), 1)

    def test_bad_args(self):
        with self.assertRaises(ValueError):
            TTLCache(0, 10)
        with self.assertRaises(ValueError):
            TTLCache(1, 0)
