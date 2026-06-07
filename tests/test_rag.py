"""
tests/test_rag.py — Unit Tests: RAG Pipeline
Tests embedding, retrieval, threshold, and prompt building with mocks.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "PROJECT", "backend"))

import json
import pytest
import numpy as np
from unittest.mock import patch, MagicMock, mock_open


def make_mock_rag(top_l2_distance: float = 0.2, num_docs: int = 2):
    """Helper: create a RAGPipeline with mocked dependencies."""
    sample_docs = [
        {"id": f"d{i}", "category": "test", "title": f"Doc {i}", "content": f"Content {i}"}
        for i in range(max(num_docs, 1))
    ]

    mock_model = MagicMock()
    mock_model.encode.return_value = np.ones((1, 384), dtype=np.float32)

    mock_index = MagicMock()
    mock_index.ntotal = len(sample_docs)
    mock_index.search.return_value = (
        np.array([[top_l2_distance] * 3]),
        np.array([[0, 1, 0]])
    )

    mock_llm = MagicMock()
    mock_llm.generate_content.return_value = MagicMock(text="Mocked Gemini response.")

    with patch("rag_utils.SentenceTransformer", return_value=mock_model), \
         patch("rag_utils.faiss") as mock_faiss, \
         patch("rag_utils.genai") as mock_genai, \
         patch("rag_utils.create_client", return_value=None), \
         patch("rag_utils.os.path.exists", return_value=True), \
         patch("builtins.open", mock_open(read_data=json.dumps(sample_docs))):

        mock_faiss.read_index.return_value = mock_index
        mock_genai.configure = MagicMock()
        mock_genai.GenerativeModel.return_value = mock_llm
        mock_genai.GenerationConfig = MagicMock()

        import importlib
        import rag_utils
        importlib.reload(rag_utils)
        rag = rag_utils.RAGPipeline()
        rag.index   = mock_index
        rag.model   = mock_model
        rag.llm     = mock_llm
        rag.supabase = None
        rag.documents = sample_docs

        return rag


class TestEmbedding:

    def test_embed_returns_float32(self):
        rag = make_mock_rag()
        vec = rag.embed("test query")
        assert vec.dtype == np.float32

    def test_embed_returns_correct_shape(self):
        rag = make_mock_rag()
        rag.model.encode.return_value = np.ones((1, 384), dtype=np.float32)
        vec = rag.embed("test")
        assert vec.shape == (1, 384)


class TestRetrieval:

    def test_high_score_returns_docs(self):
        # L2 dist 0.2 → cosine sim = 1 - (0.04/2) = 0.98 → above threshold
        rag = make_mock_rag(top_l2_distance=0.2)
        docs, score = rag.retrieve(np.ones((1, 384), dtype=np.float32))
        assert len(docs) > 0
        assert score > 0.35

    def test_low_score_returns_empty(self):
        # L2 dist 1.9 → cosine sim = 1 - (3.61/2) ≈ -0.8 → below threshold
        rag = make_mock_rag(top_l2_distance=1.9)
        docs, score = rag.retrieve(np.ones((1, 384), dtype=np.float32))
        assert docs == []
        assert score < 0.35

    def test_boundary_score_below_threshold(self):
        # Exactly at threshold boundary — L2 dist 1.15 → sim ≈ 0.34
        rag = make_mock_rag(top_l2_distance=1.15)
        docs, score = rag.retrieve(np.ones((1, 384), dtype=np.float32))
        assert docs == []


class TestFullPipeline:

    def test_successful_query_returns_answer(self):
        rag = make_mock_rag(top_l2_distance=0.3)
        result = rag.query("When are mid-term exams?")
        assert "answer" in result
        assert result["answer"] == "Mocked Gemini response."
        assert result["fallback"] is False
        assert result["sources"] > 0

    def test_below_threshold_returns_fallback(self):
        rag = make_mock_rag(top_l2_distance=1.9)
        result = rag.query("What is the cricket score?")
        assert result["fallback"] is True
        assert result["sources"] == 0
        assert "don't have" in result["answer"].lower() or "outside" in result["answer"].lower()

    def test_history_is_included_in_prompt(self):
        rag = make_mock_rag(top_l2_distance=0.3)
        history = [
            {"role": "user", "content": "When is the exam?"},
            {"role": "assistant", "content": "Exams are in March."},
        ]
        rag.query("Tell me more", history=history)
        call_args = rag.llm.generate_content.call_args[0][0]
        assert "When is the exam?" in call_args or "Exams are in March." in call_args

    def test_empty_history_does_not_crash(self):
        rag = make_mock_rag(top_l2_distance=0.3)
        result = rag.query("Any question", history=[])
        assert result["answer"] is not None

    def test_gemini_error_raises_exception(self):
        rag = make_mock_rag(top_l2_distance=0.3)
        rag.llm.generate_content.side_effect = Exception("API quota exceeded")
        with pytest.raises(Exception, match="API quota exceeded"):
            rag.query("some query")


class TestPromptBuilding:

    def test_prompt_contains_query(self):
        rag = make_mock_rag(top_l2_distance=0.3)
        prompt = rag._build_prompt("my question", "some context", [])
        assert "my question" in prompt

    def test_prompt_contains_context(self):
        rag = make_mock_rag(top_l2_distance=0.3)
        prompt = rag._build_prompt("q", "very specific context text", [])
        assert "very specific context text" in prompt

    def test_prompt_enforces_rules(self):
        rag = make_mock_rag(top_l2_distance=0.3)
        prompt = rag._build_prompt("q", "ctx", [])
        assert "ONLY" in prompt
        assert "RULES" in prompt

    def test_prompt_includes_history_turns(self):
        rag = make_mock_rag(top_l2_distance=0.3)
        history = [{"role": "user", "content": "previous question"}]
        prompt = rag._build_prompt("followup", "context", history)
        assert "previous question" in prompt
