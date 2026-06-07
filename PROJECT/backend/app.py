"""
KMIT Chatbot RAG - Version 2 Production Backend
================================================
Author  : Veda
Version : 2.0.0
Features: Rate limiting, structured logging, /health & /metrics,
          similarity threshold, conversation history, input validation,
          in-memory LRU cache, CORS hardening, prompt injection protection
"""

import os
import time
import hashlib
from flask import Flask, request, jsonify, Response
from flask_cors import CORS
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
from dotenv import load_dotenv

from rag_utils import RAGPipeline
from validators import validate_chat_request
from cache import ResponseCache
from metrics import Metrics
from logger import get_logger

load_dotenv()

# ── App Initialization ────────────────────────────────────────────────────────
app = Flask(__name__)
logger = get_logger(__name__)

# CORS — restrict to explicit origins (never wildcard in production)
ALLOWED_ORIGINS = os.environ.get(
    "ALLOWED_ORIGINS",
    "http://localhost:5173,http://localhost:3000,https://chatbot-rag-brown.vercel.app"
).split(",")

CORS(
    app,
    origins=ALLOWED_ORIGINS,
    methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
)

# Rate limiter: 30 requests/minute per IP on /chat
# Use storage_uri="redis://..." for multi-worker production
limiter = Limiter(
    app=app,
    key_func=get_remote_address,
    default_limits=[],           # no global limit; applied per-route
    storage_uri="memory://",
    headers_enabled=True,        # adds X-RateLimit-* headers to responses
)

# ── Singletons (loaded once at startup — not per request) ────────────────────
logger.info("Initializing RAG pipeline...")
rag = RAGPipeline()

cache   = ResponseCache(max_size=100, ttl_seconds=3600)
metrics = Metrics()

logger.info(
    "Server startup complete",
    extra={"index_size": rag.index.ntotal, "allowed_origins": ALLOWED_ORIGINS},
)


# ── Helper ────────────────────────────────────────────────────────────────────
def _cache_key(query: str) -> str:
    """Deterministic cache key from normalized query text."""
    return hashlib.md5(query.lower().strip().encode()).hexdigest()


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/health", methods=["GET"])
def health():
    """
    Liveness / readiness probe.

    Returns:
        200 JSON: status, model_loaded, index_size, uptime_seconds
    """
    return jsonify({
        "status": "ok",
        "model_loaded": rag.model is not None,
        "index_size": rag.index.ntotal,
        "uptime_seconds": metrics.uptime(),
        "version": "2.0.0",
    })


@app.route("/metrics", methods=["GET"])
def get_metrics():
    """
    Observability endpoint — aggregated performance statistics.

    Returns:
        200 JSON: total_requests, error_rate, cache_hit_rate,
                  avg_latency_ms, p95_latency_ms, uptime_seconds
    """
    return jsonify(metrics.snapshot())


@app.route("/chat", methods=["POST"])
@limiter.limit("30 per minute")
def chat():
    """
    Primary chat endpoint.

    Request body (JSON):
        query   (str)  : User message — required, 2–500 characters
        history (list) : Previous turns — optional, max 20 items
                         [{"role": "user"|"assistant", "content": str}]

    Responses:
        200  {"answer": str, "sources": int, "top_score": float,
               "fallback": bool, "from_cache": bool}
        400  {"error": str}                 — validation failure
        429  {"error": str, "retry_after"}  — rate limit exceeded
        500  {"error": str}                 — internal error
    """
    start_time = time.time()

    try:
        data = request.get_json(silent=True) or {}

        # ── Step 1: Validate input ──────────────────────────────────────
        error_msg = validate_chat_request(data)
        if error_msg:
            logger.warning("validation_failed", extra={"error": error_msg})
            return jsonify({"error": error_msg}), 400

        query   = data["query"].strip()
        history = data.get("history", [])[-6:]   # keep last 6 half-turns (3 rounds)

        # ── Step 2: Cache lookup ────────────────────────────────────────
        key    = _cache_key(query)
        cached = cache.get(key)
        if cached:
            latency = time.time() - start_time
            metrics.record(latency=latency, cache_hit=True)
            logger.info("cache_hit", extra={"query": query, "latency_ms": round(latency * 1000)})
            return jsonify({**cached, "from_cache": True})

        # ── Step 3: RAG pipeline ────────────────────────────────────────
        result = rag.query(query, history=history)

        # ── Step 4: Cache successful non-fallback responses ─────────────
        if not result.get("fallback"):
            cache.set(key, result)

        latency = time.time() - start_time
        metrics.record(latency=latency, cache_hit=False, fallback=result.get("fallback", False))

        logger.info(
            "chat_success",
            extra={
                "query": query,
                "top_score": result.get("top_score"),
                "sources": result.get("sources"),
                "fallback": result.get("fallback"),
                "latency_ms": round(latency * 1000),
            },
        )
        return jsonify({**result, "from_cache": False})

    except Exception as exc:
        latency = time.time() - start_time
        metrics.record(latency=latency, error=True)
        logger.error("chat_error", extra={"error": str(exc)}, exc_info=True)
        return jsonify({"error": "Internal server error. Please try again."}), 500


# ── Error Handlers ────────────────────────────────────────────────────────────

@app.errorhandler(429)
def rate_limit_exceeded(exc):
    logger.warning("rate_limit_exceeded", extra={"remote": request.remote_addr})
    return jsonify({
        "error": "Too many requests. Please wait before trying again.",
        "retry_after": "60 seconds",
    }), 429


@app.errorhandler(404)
def not_found(_exc):
    return jsonify({"error": "Endpoint not found"}), 404


@app.errorhandler(405)
def method_not_allowed(_exc):
    return jsonify({"error": "Method not allowed"}), 405


# ── Entrypoint ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("FLASK_ENV", "production") == "development"
    app.run(host="0.0.0.0", port=port, debug=debug)
