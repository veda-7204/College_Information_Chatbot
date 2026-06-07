"""
logger.py — Structured JSON Logging
=====================================
Every log entry is a JSON object — machine-parseable, grep-able,
and compatible with log aggregation tools (Datadog, Loki, CloudWatch).

Usage:
    from logger import get_logger
    logger = get_logger(__name__)
    logger.info("chat_success", extra={"query": "...", "latency_ms": 1200})
"""

import logging
import json
import sys
import os
from datetime import datetime, timezone


class JSONFormatter(logging.Formatter):
    """Formats LogRecord instances as single-line JSON objects."""

    # Fields to exclude from the extra dict (internal Python logging attrs)
    _SKIP_FIELDS = frozenset({
        "name", "msg", "args", "levelname", "levelno",
        "pathname", "filename", "module", "exc_info",
        "exc_text", "stack_info", "lineno", "funcName",
        "created", "msecs", "relativeCreated", "thread",
        "threadName", "processName", "process", "message",
        "taskName", "asctime",
    })

    def format(self, record: logging.LogRecord) -> str:
        log_obj: dict = {
            "ts":      datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "level":   record.levelname,
            "logger":  record.name,
            "msg":     record.getMessage(),
        }

        # Merge extra fields (e.g. query, latency_ms, error)
        for key, val in record.__dict__.items():
            if key not in self._SKIP_FIELDS and not key.startswith("_"):
                log_obj[key] = val

        # Append formatted exception if present
        if record.exc_info:
            log_obj["exception"] = self.formatException(record.exc_info)

        return json.dumps(log_obj, default=str, ensure_ascii=False)


def get_logger(name: str) -> logging.Logger:
    """
    Build and return a structured JSON logger.

    Outputs to:
        • stdout          — always
        • logs/app.log    — if the logs/ directory is writable

    Log level is controlled by the LOG_LEVEL environment variable
    (default: INFO).
    """
    logger = logging.getLogger(name)

    # Guard against adding handlers multiple times (e.g. during testing)
    if logger.handlers:
        return logger

    level_name = os.environ.get("LOG_LEVEL", "INFO").upper()
    level      = getattr(logging, level_name, logging.INFO)
    logger.setLevel(level)

    formatter = JSONFormatter()

    # ── stdout handler ────────────────────────────────────────────────────────
    stdout_handler = logging.StreamHandler(sys.stdout)
    stdout_handler.setFormatter(formatter)
    logger.addHandler(stdout_handler)

    # ── file handler (best-effort) ────────────────────────────────────────────
    try:
        log_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
        os.makedirs(log_dir, exist_ok=True)
        log_path = os.path.join(log_dir, "app.log")
        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    except Exception:
        pass  # silently skip file logging if filesystem is read-only

    logger.propagate = False
    return logger
