"""
validators.py — Input Validation & Sanitization
================================================
Validates all incoming /chat requests before they touch the RAG pipeline.
Checks: type, length, prompt injection patterns, history structure.
"""

import re
from typing import Optional

# ── Constants ─────────────────────────────────────────────────────────────────
MIN_QUERY_LEN = 2
MAX_QUERY_LEN = 500
MAX_HISTORY_ITEMS = 20

# Basic prompt injection / jailbreak patterns
_INJECTION_PATTERNS = [
    re.compile(p, re.IGNORECASE)
    for p in [
        r"ignore\s+(all\s+)?(previous\s+)?instructions",
        r"you\s+are\s+now\s+",
        r"act\s+as\s+",
        r"pretend\s+(you\s+are|to\s+be)",
        r"jailbreak",
        r"DAN\s+mode",
        r"developer\s+mode",
        r"system\s*prompt",
        r"override\s+(your\s+)?(rules|instructions)",
        r"disregard\s+(your\s+)?(previous\s+)?",
        r"forget\s+(your\s+)?(previous\s+)?instructions",
    ]
]


def validate_chat_request(data: dict) -> Optional[str]:
    """
    Validates an incoming /chat request payload.

    Args:
        data: Parsed JSON body from the request.

    Returns:
        None if valid.
        A human-readable error string if invalid.
    """
    if not isinstance(data, dict):
        return "Request body must be a JSON object."

    # ── query field ───────────────────────────────────────────────────────────
    if "query" not in data:
        return "'query' field is required."

    query = data["query"]

    if not isinstance(query, str):
        return "'query' must be a string."

    query = query.strip()

    if len(query) < MIN_QUERY_LEN:
        return f"Query is too short. Minimum {MIN_QUERY_LEN} characters required."

    if len(query) > MAX_QUERY_LEN:
        return (
            f"Query is too long. Maximum {MAX_QUERY_LEN} characters allowed "
            f"(received {len(query)})."
        )

    # Prompt injection check
    for pattern in _INJECTION_PATTERNS:
        if pattern.search(query):
            return "Invalid query. Please ask a KMIT-related question."

    # ── history field (optional) ──────────────────────────────────────────────
    history = data.get("history")

    if history is not None:
        if not isinstance(history, list):
            return "'history' must be an array."

        if len(history) > MAX_HISTORY_ITEMS:
            return f"'history' too long. Maximum {MAX_HISTORY_ITEMS} turns allowed."

        for i, turn in enumerate(history):
            if not isinstance(turn, dict):
                return f"'history[{i}]' must be an object."

            if "role" not in turn:
                return f"'history[{i}]' is missing 'role' field."

            if turn["role"] not in ("user", "assistant"):
                return f"'history[{i}].role' must be 'user' or 'assistant'."

            if "content" not in turn:
                return f"'history[{i}]' is missing 'content' field."

            if not isinstance(turn["content"], str):
                return f"'history[{i}].content' must be a string."

    return None  # all checks passed
