"""
metrics.py — In-Process Request Metrics Tracker
================================================
Tracks per-request statistics: count, latency, errors, cache hits.
Exposed via the GET /metrics endpoint.

Thread-safe using a standard threading.Lock.
For production-scale metrics, replace with Prometheus client library.
"""

import time
from threading import Lock
from typing import Optional


class Metrics:
    """
    Lightweight in-memory metrics collector.

    Tracks:
        - Total request count
        - Error count
        - Cache hit count
        - Fallback response count
        - Per-request latencies (rolling window of last 1000)

    Usage:
        metrics = Metrics()
        metrics.record(latency=1.23, cache_hit=False, error=False)
        snapshot = metrics.snapshot()
    """

    ROLLING_WINDOW = 1000   # keep last N latency samples

    def __init__(self) -> None:
        self._start_time  = time.time()
        self._total       = 0
        self._errors      = 0
        self._cache_hits  = 0
        self._fallbacks   = 0
        self._latencies: list[float] = []
        self._lock = Lock()

    def record(
        self,
        latency: float,
        cache_hit: bool  = False,
        error: bool      = False,
        fallback: bool   = False,
    ) -> None:
        """
        Record a single request.

        Args:
            latency  : Request duration in seconds.
            cache_hit: True if the response was served from cache.
            error    : True if an unhandled exception occurred.
            fallback : True if the RAG threshold was not met.
        """
        with self._lock:
            self._total += 1

            if cache_hit:
                self._cache_hits += 1
            if error:
                self._errors += 1
            if fallback:
                self._fallbacks += 1

            self._latencies.append(latency)

            # Rolling window — prevent unbounded memory growth
            if len(self._latencies) > self.ROLLING_WINDOW:
                self._latencies = self._latencies[-self.ROLLING_WINDOW // 2:]

    def uptime(self) -> float:
        """Return server uptime in seconds."""
        return round(time.time() - self._start_time, 2)

    def snapshot(self) -> dict:
        """
        Return a snapshot of all current metrics.

        Returns:
            dict with:
                total_requests  : int
                error_rate      : float  (0.0 – 1.0)
                cache_hit_rate  : float  (0.0 – 1.0)
                fallback_rate   : float  (0.0 – 1.0)
                avg_latency_ms  : float
                p50_latency_ms  : float  (median)
                p95_latency_ms  : float  (95th percentile)
                p99_latency_ms  : float  (99th percentile)
                uptime_seconds  : float
        """
        with self._lock:
            total = max(self._total, 1)  # avoid division by zero
            lats  = sorted(self._latencies) if self._latencies else [0.0]
            n     = len(lats)

            def percentile(p: float) -> float:
                idx = min(int(n * p), n - 1)
                return round(lats[idx] * 1000, 1)

            return {
                "total_requests":  self._total,
                "error_count":     self._errors,
                "error_rate":      round(self._errors / total, 4),
                "cache_hit_rate":  round(self._cache_hits / total, 4),
                "fallback_rate":   round(self._fallbacks / total, 4),
                "avg_latency_ms":  round((sum(lats) / n) * 1000, 1),
                "p50_latency_ms":  percentile(0.50),
                "p95_latency_ms":  percentile(0.95),
                "p99_latency_ms":  percentile(0.99),
                "uptime_seconds":  self.uptime(),
            }
