# 🎓 KMIT Chatbot RAG — Version 2

> **Production-grade AI assistant for Keshav Memorial Institute of Technology**
> Built with Retrieval-Augmented Generation (RAG) — Gemini 1.5 Flash + FAISS + Sentence Transformers

[![CI/CD](https://github.com/veda-7204/chatbot-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/veda-7204/chatbot-rag/actions)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://python.org)
[![Flask 3.0](https://img.shields.io/badge/flask-3.0-green.svg)](https://flask.palletsprojects.com)

---

## ✨ What's New in V2

| Feature | V1 | V2 |
|---|---|---|
| Similarity threshold (anti-hallucination) | ❌ | ✅ 0.35 cosine cutoff |
| Rate limiting | ❌ | ✅ 30 req/min per IP |
| Input validation + injection protection | ❌ | ✅ |
| Conversation history (multi-turn) | ❌ | ✅ Last 3 rounds |
| Structured JSON logging | ❌ | ✅ stdout + file |
| `/health` and `/metrics` endpoints | ❌ | ✅ |
| Unit + integration tests (pytest) | ❌ | ✅ 40+ tests |
| Docker + docker-compose | ❌ | ✅ |
| GitHub Actions CI/CD | ❌ | ✅ lint → test → deploy |
| CORS hardening | ❌ | ✅ explicit origins |
| In-memory LRU cache (TTL=1hr) | ❌ | ✅ |

---

## 🏗 Architecture

```
User Query (TypeScript Widget)
        │
        ▼  POST /chat
┌─────────────────────────────────────────────────────┐
│                  Flask Backend                       │
│                                                     │
│  [1] Validate input (length, injection patterns)    │
│  [2] Rate limit check (30 req/min per IP)           │
│  [3] Cache lookup (MD5 key, TTL=1hr)                │
│  [4] Embed query  — MiniLM-L6-v2 → 384-dim vector  │
│  [5] FAISS search — IndexFlatL2, top-k=3            │
│  [6] Threshold    — cosine sim < 0.35 → fallback    │
│  [7] Supabase     — fetch live events (parallel)    │
│  [8] Gemini 1.5 Flash — generate grounded answer   │
│  [9] Cache + log + return JSON                      │
└─────────────────────────────────────────────────────┘
        │
        ▼
   {"answer": "...", "sources": 3, "top_score": 0.82}
```

---

## 📁 Project Structure

```
chatbot-rag-v2/
├── PROJECT/
│   ├── backend/
│   │   ├── app.py              ← Flask entry point (rate limit, health, metrics)
│   │   ├── rag_utils.py        ← RAG pipeline (embed → retrieve → generate)
│   │   ├── validators.py       ← Input validation & injection protection
│   │   ├── cache.py            ← Thread-safe LRU cache with TTL
│   │   ├── metrics.py          ← Latency, error rate, cache hit tracking
│   │   ├── logger.py           ← Structured JSON logging
│   │   ├── scripts/
│   │   │   └── build_index.py  ← Scrape → Embed → FAISS index builder
│   │   ├── data/
│   │   │   ├── college_data.json
│   │   │   └── index.faiss     ← Pre-built vector index
│   │   ├── requirements.txt
│   │   ├── requirements-dev.txt
│   │   ├── .env.example
│   │   └── Procfile
│   └── frontend/
│       ├── src/
│       │   ├── main.ts         ← Widget logic (chat, history, error handling)
│       │   ├── api.ts          ← Typed API client
│       │   └── style.css       ← Floating widget styles
│       ├── index.html
│       ├── vite.config.ts
│       ├── tsconfig.json
│       └── package.json
├── tests/
│   ├── test_validators.py      ← 20+ validation tests
│   ├── test_cache.py           ← Cache unit tests
│   ├── test_metrics.py         ← Metrics unit tests
│   ├── test_api.py             ← Flask endpoint integration tests
│   └── test_rag.py             ← RAG pipeline unit tests (mocked)
├── Dockerfile                  ← Multi-stage production image
├── docker-compose.yml
├── .github/workflows/ci.yml    ← Lint → Test → Deploy pipeline
├── .gitignore
├── pytest.ini
└── README.md
```

---

## 🚀 Quick Start

### Option A — Docker (Recommended)

```bash
# 1. Clone the repo
git clone https://github.com/veda-7204/chatbot-rag.git
cd chatbot-rag

# 2. Set up environment
cp PROJECT/backend/.env.example PROJECT/backend/.env
# Edit .env — add your GEMINI_API_KEY at minimum

# 3. Build the FAISS index
cd PROJECT/backend
pip install -r requirements.txt
python scripts/build_index.py
cd ../..

# 4. Run with Docker
docker-compose up --build
```

Backend available at: `http://localhost:5000`

---

### Option B — Local Development

```bash
# Backend
cd PROJECT/backend
pip install -r requirements-dev.txt
cp .env.example .env            # fill in your GEMINI_API_KEY
python scripts/build_index.py   # build FAISS index from sample data
python app.py                   # starts on port 5000

# Frontend (separate terminal)
cd PROJECT/frontend
npm install
npm run dev                     # starts on port 5173
```

---

## 📡 API Reference

### `POST /chat`

Send a message and receive an AI-generated response.

**Request:**
```json
{
  "query": "When are mid-term exams?",
  "history": [
    {"role": "user", "content": "previous question"},
    {"role": "assistant", "content": "previous answer"}
  ]
}
```

**Response 200:**
```json
{
  "answer": "Mid-term exams are typically held 6 weeks into the semester...",
  "sources": 3,
  "top_score": 0.823,
  "fallback": false,
  "from_cache": false
}
```

**Response 400 (validation error):**
```json
{ "error": "Query is too long. Maximum 500 characters allowed (received 523)." }
```

**Response 429 (rate limited):**
```json
{ "error": "Too many requests. Please wait before trying again.", "retry_after": "60 seconds" }
```

---

### `GET /health`

Liveness probe — used by deployment platforms and monitoring.

```json
{
  "status": "ok",
  "model_loaded": true,
  "index_size": 18,
  "uptime_seconds": 3600.42,
  "version": "2.0.0"
}
```

---

### `GET /metrics`

Performance statistics since server startup.

```json
{
  "total_requests": 1250,
  "error_count": 5,
  "error_rate": 0.004,
  "cache_hit_rate": 0.32,
  "fallback_rate": 0.08,
  "avg_latency_ms": 1820.5,
  "p50_latency_ms": 1650.0,
  "p95_latency_ms": 3200.0,
  "p99_latency_ms": 4100.0,
  "uptime_seconds": 86400.0
}
```

---

## 🧪 Running Tests

```bash
# From the project root
pytest tests/ -v

# With coverage report
pytest tests/ --cov=PROJECT/backend --cov-report=term-missing

# Run a specific test file
pytest tests/test_validators.py -v
pytest tests/test_api.py -v
```

---

## 🔄 Rebuild the Knowledge Index

To re-scrape the KMIT website and rebuild the FAISS index:

```bash
cd PROJECT/backend
python scripts/build_index.py --scrape    # scrape + build
python scripts/build_index.py             # build from existing college_data.json
```

---

## 🔐 Environment Variables

| Variable | Required | Default | Description |
|---|---|---|---|
| `GEMINI_API_KEY` | ✅ | — | Google Gemini API key |
| `SUPABASE_URL` | ❌ | — | Supabase project URL (live events) |
| `SUPABASE_KEY` | ❌ | — | Supabase anon key |
| `ALLOWED_ORIGINS` | ❌ | localhost:5173 | Comma-separated allowed CORS origins |
| `SIM_THRESHOLD` | ❌ | 0.35 | Similarity cutoff (0.0–1.0) |
| `TOP_K` | ❌ | 3 | FAISS top-k retrieval count |
| `GEMINI_TEMPERATURE` | ❌ | 0.2 | LLM temperature (0=deterministic) |
| `LOG_LEVEL` | ❌ | INFO | DEBUG / INFO / WARNING / ERROR |
| `PORT` | ❌ | 5000 | Server port |

---

## 🚢 Deployment

### Frontend → Vercel
1. Connect GitHub repo to Vercel
2. Set Root Directory: `PROJECT/frontend`
3. Build Command: `npm run build`
4. Output Directory: `dist`
5. Add env var: `VITE_API_URL=https://your-backend.onrender.com`

### Backend → Render
1. New Web Service → connect GitHub repo
2. Root Directory: `PROJECT/backend`
3. Build Command: `pip install -r requirements.txt && python scripts/build_index.py`
4. Start Command: `gunicorn app:app --workers 2 --bind 0.0.0.0:$PORT --timeout 120`
5. Add all environment variables from `.env.example`
6. Copy the Deploy Hook URL → add as `RENDER_DEPLOY_HOOK_URL` in GitHub Secrets

---

## 📊 Tech Stack

| Layer | Technology | Why |
|---|---|---|
| LLM | Gemini 1.5 Flash | Fast, 1M context window, free tier |
| Embeddings | all-MiniLM-L6-v2 | Best speed/accuracy for semantic search on CPU |
| Vector DB | FAISS IndexFlatL2 | In-process, zero-latency, no external dependency |
| Backend | Flask 3.0 + Gunicorn | Lightweight, team-familiar |
| Rate Limiting | Flask-Limiter | Simple, in-memory for single instance |
| Database | Supabase (PostgreSQL) | Live event data, RLS security |
| Scraping | Selenium + ChromeDriver | Handles JS-rendered KMIT pages |
| Frontend | Vite + TypeScript | Fast build, type safety |
| Deployment | Vercel + Render | Free tier, GitHub integration |
| CI/CD | GitHub Actions | Lint + test + deploy on every push |

---

## 📝 License

MIT — see [LICENSE](LICENSE)
