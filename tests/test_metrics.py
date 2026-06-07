"""
tests/test_metrics.py — Unit Tests: Metrics Tracker
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "PROJECT", "backend"))

import pytest
from metrics import Metrics


class TestMetrics:

    def test_initial_snapshot(self):
        m = Metrics()
        snap = m.snapshot()
        assert snap["total_requests"] == 0
        assert snap["error_rate"] == 0.0
        assert snap["cache_hit_rate"] == 0.0
        assert snap["uptime_seconds"] >= 0

    def test_record_basic(self):
        m = Metrics()
        m.record(latency=1.0)
        snap = m.snapshot()
        assert snap["total_requests"] == 1
        assert snap["avg_latency_ms"] == pytest.approx(1000.0, abs=1)

    def test_error_rate(self):
        m = Metrics()
        m.record(latency=0.5)
        m.record(latency=0.5, error=True)
        snap = m.snapshot()
        assert snap["total_requests"] == 2
        assert snap["error_rate"] == pytest.approx(0.5, abs=0.01)

    def test_cache_hit_rate(self):
        m = Metrics()
        m.record(latency=0.1, cache_hit=True)
        m.record(latency=0.1, cache_hit=True)
        m.record(latency=1.5, cache_hit=False)
        snap = m.snapshot()
        assert snap["cache_hit_rate"] == pytest.approx(2 / 3, abs=0.01)

    def test_fallback_rate(self):
        m = Metrics()
        m.record(latency=0.1, fallback=True)
        m.record(latency=1.5)
        snap = m.snapshot()
        assert snap["fallback_rate"] == pytest.approx(0.5, abs=0.01)

    def test_uptime_increases(self):
        import time
        m = Metrics()
        t1 = m.uptime()
        time.sleep(0.05)
        t2 = m.uptime()
        assert t2 > t1

    def test_percentile_with_multiple_samples(self):
        m = Metrics()
        for i in range(100):
            m.record(latency=float(i) / 1000)  # 0ms to 99ms
        snap = m.snapshot()
        assert snap["p50_latency_ms"] > 0
        assert snap["p95_latency_ms"] >= snap["p50_latency_ms"]
        assert snap["p99_latency_ms"] >= snap["p95_latency_ms"]
