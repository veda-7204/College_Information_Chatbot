"""
rag_utils.py — Retrieval-Augmented Generation Pipeline
=======================================================
Responsibilities:
  • Load embedding model (MiniLM-L6-v2) once at startup
  • Load + hold FAISS index and document store in memory
  • Embed query → FAISS nearest-neighbor → similarity threshold check
  • Optionally fetch live events from Supabase
  • Build structured prompt with conversation history
  • Generate response via Gemini 1.5 Flash

Thread safety: All attributes are read-only after __init__, so
concurrent requests from multiple Flask/Gunicorn workers are safe.
"""

import os
import json
import logging
from typing import Optional

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
import google.generativeai as genai
from logger import get_logger

logger = get_logger(__name__)

# ── Configuration (overridable via environment variables) ─────────────────────
SIMILARITY_THRESHOLD: float = float(os.environ.get("SIM_THRESHOLD", "0.35"))
TOP_K: int                  = int(os.environ.get("TOP_K", "3"))
MAX_HISTORY_TURNS: int      = 3       # number of full rounds kept in context
GEMINI_TEMPERATURE: float   = float(os.environ.get("GEMINI_TEMPERATURE", "0.2"))
MAX_OUTPUT_TOKENS: int      = int(os.environ.get("MAX_OUTPUT_TOKENS", "512"))
EMBEDDING_MODEL: str        = os.environ.get("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
GEMINI_MODEL: str           = os.environ.get("GEMINI_MODEL", "gemini-1.5-flash")

# Paths (relative to the backend directory)
BASE_DIR: str   = os.path.dirname(os.path.abspath(__file__))
FAISS_PATH: str = os.environ.get("FAISS_INDEX_PATH", os.path.join(BASE_DIR, "data", "index.faiss"))
DOCS_PATH: str  = os.environ.get("DOCS_PATH",        os.path.join(BASE_DIR, "data", "college_data.json"))

FALLBACK_MESSAGE = (
    "I don't have information about that topic. "
    "For college-related queries, please visit kmit.in or contact the college office. "
    "For other questions, I'm only able to help with KMIT-specific information."
)

OUT_OF_SCOPE_MESSAGE = (
    "That question seems to be outside my knowledge base. "
    "I can help you with KMIT events, exams, attendance, portals, faculty, and schedules. "
    "What would you like to know?"
)


class RAGPipeline:
    """
    End-to-end RAG pipeline.

    Instantiate once at server startup:
        rag = RAGPipeline()

    Then call per request:
        result = rag.query("When are mid-term exams?", history=[...])
    """

    def __init__(self) -> None:
        self.model        = self._load_embedding_model()
        self.index, self.documents = self._load_faiss()
        self.llm          = self._load_gemini()
        self.supabase     = self._load_supabase()

    # ── Private Loaders ───────────────────────────────────────────────────────

    def _load_embedding_model(self) -> SentenceTransformer:
        logger.info("Loading embedding model", extra={"model": EMBEDDING_MODEL})
        model = SentenceTransformer(EMBEDDING_MODEL)
        logger.info("Embedding model loaded")
        return model

    def _load_faiss(self) -> tuple[faiss.Index, list[dict]]:
        if not os.path.exists(FAISS_PATH):
            raise FileNotFoundError(
                f"FAISS index not found at {FAISS_PATH}. "
                "Run scripts/build_index.py first."
            )
        if not os.path.exists(DOCS_PATH):
            raise FileNotFoundError(
                f"Documents JSON not found at {DOCS_PATH}."
            )

        index = faiss.read_index(FAISS_PATH)
        with open(DOCS_PATH, "r", encoding="utf-8") as f:
            documents = json.load(f)

        logger.info(
            "FAISS index loaded",
            extra={"vectors": index.ntotal, "documents": len(documents)},
        )
        return index, documents

    def _load_gemini(self) -> genai.GenerativeModel:
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise EnvironmentError("GEMINI_API_KEY environment variable is not set.")
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel(
            model_name=GEMINI_MODEL,
            generation_config=genai.GenerationConfig(
                temperature=GEMINI_TEMPERATURE,
                max_output_tokens=MAX_OUTPUT_TOKENS,
                candidate_count=1,
            ),
        )
        logger.info("Gemini model configured", extra={"model": GEMINI_MODEL})
        return model

    def _load_supabase(self):
        """Load Supabase client only if credentials are present."""
        url = os.environ.get("SUPABASE_URL")
        key = os.environ.get("SUPABASE_KEY")
        if url and key:
            try:
                from supabase import create_client
                client = create_client(url, key)
                logger.info("Supabase client initialized")
                return client
            except Exception as exc:
                logger.warning("Supabase init failed", extra={"error": str(exc)})
        else:
            logger.info("Supabase credentials not set — live events disabled")
        return None

    # ── Core Methods ──────────────────────────────────────────────────────────

    def embed(self, text: str) -> np.ndarray:
        """
        Embed a text string using the loaded SentenceTransformer.

        Returns:
            np.ndarray of shape (1, 384), dtype float32, L2-normalized.
        """
        vec = self.model.encode(
            [text],
            normalize_embeddings=True,   # unit-norm → cosine via L2
            show_progress_bar=False,
        )
        return np.array(vec, dtype=np.float32)

    def retrieve(self, query_vec: np.ndarray) -> tuple[list[dict], float]:
        """
        Retrieve top-k documents from FAISS.

        L2 distance on normalized vectors relates to cosine similarity as:
            cosine_sim = 1 - (L2_dist^2 / 2)

        Returns:
            (docs, top_similarity_score)
            docs is empty list if top_similarity_score < SIMILARITY_THRESHOLD.
        """
        distances, indices = self.index.search(query_vec, k=TOP_K)

        # Convert L2 distance to cosine similarity
        top_dist    = float(distances[0][0])
        top_score   = max(0.0, 1.0 - (top_dist ** 2) / 2.0)

        logger.info(
            "faiss_search",
            extra={"top_score": round(top_score, 3), "threshold": SIMILARITY_THRESHOLD},
        )

        if top_score < SIMILARITY_THRESHOLD:
            return [], top_score

        docs = []
        for idx in indices[0]:
            if 0 <= idx < len(self.documents):
                docs.append(self.documents[idx])

        return docs, top_score

    def _get_live_events(self) -> str:
        """
        Fetch upcoming events from Supabase.
        Silently returns empty string on any failure — never crashes the pipeline.
        """
        if not self.supabase:
            return ""
        try:
            from datetime import datetime, timezone
            today = datetime.now(timezone.utc).date().isoformat()
            result = (
                self.supabase.table("events")
                .select("title, event_date, venue, description")
                .gte("event_date", today)
                .eq("is_active", True)
                .order("event_date")
                .limit(3)
                .execute()
            )
            if result.data:
                lines = [
                    f"- {e['title']} on {e['event_date']}"
                    + (f" at {e['venue']}" if e.get("venue") else "")
                    for e in result.data
                ]
                return "Upcoming KMIT Events:\n" + "\n".join(lines)
        except Exception as exc:
            logger.warning("supabase_fetch_failed", extra={"error": str(exc)})
        return ""

    def _build_context(self, docs: list[dict], live_events: str) -> str:
        """Combine retrieved documents and live event data into a single context block."""
        parts = []
        for i, doc in enumerate(docs, 1):
            content = doc.get("content") or doc.get("text") or str(doc)
            category = doc.get("category", "")
            title    = doc.get("title", "")
            header   = f"[Source {i}" + (f" — {category}: {title}" if title else "") + "]"
            parts.append(f"{header}\n{content.strip()}")

        if live_events:
            parts.append(f"[Live Data]\n{live_events}")

        return "\n\n".join(parts)

    def _build_prompt(self, query: str, context: str, history: list[dict]) -> str:
        """
        Build the structured Gemini prompt.

        Structure:
          SYSTEM RULES
          CONTEXT (retrieved docs + live events)
          CONVERSATION HISTORY (last N turns)
          USER QUESTION
        """
        # Format conversation history
        history_text = ""
        for turn in history[-MAX_HISTORY_TURNS * 2:]:   # 2 messages per round
            role    = turn.get("role", "user").capitalize()
            content = str(turn.get("content", ""))[:300]  # truncate long turns
            history_text += f"{role}: {content}\n"

        return f"""You are a helpful, accurate, and friendly AI assistant for KMIT \
(Keshav Memorial Institute of Technology), Hyderabad.

=== RULES ===
1. Answer ONLY using the CONTEXT section below. Do not use any outside knowledge.
2. If the answer is not found in the context, respond exactly:
   "I don't have that information. Please visit kmit.in or contact the college office."
3. Do NOT make up dates, names, room numbers, or any facts.
4. Be concise — keep answers under 150 words unless more detail is genuinely needed.
5. If the user asks a follow-up question, use the conversation history for context.
6. Respond in the same language the user used.

=== CONTEXT ===
{context}

=== CONVERSATION HISTORY ===
{history_text.strip() if history_text.strip() else "No previous conversation."}

=== USER QUESTION ===
{query}

=== YOUR ANSWER ==="""

    def query(self, query: str, history: Optional[list] = None) -> dict:
        """
        Full RAG pipeline: embed → retrieve → threshold check → generate.

        Args:
            query:   Sanitized user input string.
            history: List of previous conversation turns
                     [{"role": "user"|"assistant", "content": str}]

        Returns:
            dict with keys:
                answer    (str)   : Generated or fallback response
                sources   (int)   : Number of retrieved document chunks
                top_score (float) : Best FAISS similarity score (0-1)
                fallback  (bool)  : True if threshold was not met
        """
        if history is None:
            history = []

        # 1. Embed
        query_vec = self.embed(query)

        # 2. Retrieve + threshold check
        docs, top_score = self.retrieve(query_vec)

        if not docs:
            logger.info(
                "below_threshold",
                extra={"query": query, "top_score": round(top_score, 3)},
            )
            return {
                "answer":    OUT_OF_SCOPE_MESSAGE,
                "sources":   0,
                "top_score": round(top_score, 3),
                "fallback":  True,
            }

        # 3. Fetch live data (non-blocking)
        live_events = self._get_live_events()

        # 4. Build prompt
        context = self._build_context(docs, live_events)
        prompt  = self._build_prompt(query, context, history)

        # 5. Generate
        try:
            response = self.llm.generate_content(prompt)
            answer   = response.text.strip()
        except Exception as exc:
            logger.error("gemini_generation_failed", extra={"error": str(exc)})
            raise

        return {
            "answer":    answer,
            "sources":   len(docs),
            "top_score": round(top_score, 3),
            "fallback":  False,
        }
