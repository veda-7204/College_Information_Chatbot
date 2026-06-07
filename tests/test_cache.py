"""
tests/test_cache.py — Unit Tests: ResponseCache
"""
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "PROJECT", "backend"))

import pytest
from cache import ResponseCache


class TestResponseCache:

    def test_set_and_get(self):
        c = ResponseCache(max_size=10, ttl_seconds=60)
        c.set("k1", {"answer": "hello"})
        result = c.get("k1")
        assert result == {"answer": "hello"}

    def test_get_missing_key_returns_none(self):
        c = ResponseCache()
        assert c.get("nonexistent") is None

    def test_ttl_expiry(self):
        c = ResponseCache(max_size=10, ttl_seconds=1)
        c.set("k1", {"answer": "expires soon"})
        assert c.get("k1") is not None
        time.sleep(1.1)
        assert c.get("k1") is None

    def test_lru_eviction(self):
        c = ResponseCache(max_size=3, ttl_seconds=60)
        c.set("k1", {"v": 1})
        c.set("k2", {"v": 2})
        c.set("k3", {"v": 3})
        # k1 is LRU — adding k4 should evict k1
        c.set("k4", {"v": 4})
        assert c.get("k1") is None
        assert c.get("k2") is not None
        assert c.get("k4") is not None

    def test_size_property(self):
        c = ResponseCache(max_size=10, ttl_seconds=60)
        assert c.size == 0
        c.set("a", {"x": 1})
        assert c.size == 1

    def test_clear(self):
        c = ResponseCache(max_size=10, ttl_seconds=60)
        c.set("a", {"x": 1})
        c.set("b", {"x": 2})
        c.clear()
        assert c.size == 0

    def test_delete(self):
        c = ResponseCache(max_size=10, ttl_seconds=60)
        c.set("a", {"x": 1})
        c.delete("a")
        assert c.get("a") is None

    def test_overwrite_existing_key(self):
        c = ResponseCache(max_size=10, ttl_seconds=60)
        c.set("k", {"v": 1})
        c.set("k", {"v": 2})
        assert c.get("k") == {"v": 2}

    def test_stats(self):
        c = ResponseCache(max_size=10, ttl_seconds=60)
        c.set("a", {"x": 1})
        stats = c.stats()
        assert stats["total_entries"] == 1
        assert stats["live_entries"] == 1
        assert stats["max_size"] == 10
