"""
cache.py — Thread-Safe In-Memory LRU Response Cache
=====================================================
Caches RAG responses by query hash.
Eviction: LRU (Least Recently Used) when max_size is reached.
Expiry  : TTL-based — entries older than ttl_seconds are stale.

No external dependencies (no Redis needed for single-instance deployment).
For multi-worker production, replace with a Redis-backed cache.
"""

import time
from collections import OrderedDict
from threading import Lock
from typing import Optional


class ResponseCache:
    """
    Thread-safe LRU cache with per-entry TTL.

    Args:
        max_size    : Maximum number of entries before LRU eviction.
        ttl_seconds : Seconds before a cached entry is considered stale.

    Usage:
        cache = ResponseCache(max_size=100, ttl_seconds=3600)
        cache.set("key", {"answer": "..."})
        result = cache.get("key")   # None if expired or missing
    """

    def __init__(self, max_size: int = 100, ttl_seconds: int = 3600) -> None:
        self.max_size    = max_size
        self.ttl_seconds = ttl_seconds
        self._store: OrderedDict = OrderedDict()  # key → (value, timestamp)
        self._lock = Lock()

    def get(self, key: str) -> Optional[dict]:
        """
        Retrieve a cached value by key.

        Returns:
            The cached dict, or None if not found or expired.
        """
        with self._lock:
            if key not in self._store:
                return None

            value, ts = self._store[key]

            # TTL check
            if time.time() - ts > self.ttl_seconds:
                del self._store[key]
                return None

            # Move to end (most recently used)
            self._store.move_to_end(key)
            return value

    def set(self, key: str, value: dict) -> None:
        """
        Store a value with the current timestamp.
        Evicts the LRU entry if max_size is exceeded.
        """
        with self._lock:
            if key in self._store:
                self._store.move_to_end(key)
            self._store[key] = (value, time.time())

            # Evict LRU entry if over capacity
            if len(self._store) > self.max_size:
                self._store.popitem(last=False)

    def delete(self, key: str) -> None:
        """Explicitly remove a key from the cache."""
        with self._lock:
            self._store.pop(key, None)

    def clear(self) -> None:
        """Wipe the entire cache."""
        with self._lock:
            self._store.clear()

    @property
    def size(self) -> int:
        """Current number of entries (including potentially expired ones)."""
        with self._lock:
            return len(self._store)

    def stats(self) -> dict:
        """Return cache statistics for the /metrics endpoint."""
        with self._lock:
            now = time.time()
            alive = sum(
                1 for _, (_, ts) in self._store.items()
                if now - ts <= self.ttl_seconds
            )
            return {
                "total_entries": len(self._store),
                "live_entries": alive,
                "max_size": self.max_size,
                "ttl_seconds": self.ttl_seconds,
            }
