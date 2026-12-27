"""Run only when local model directories are provided (skipped in CI).

Set RAG_EMBED_MODEL and RAG_RERANK_MODEL; set RAG_TEST_OLLAMA=1 for the LLM test.
"""
import os
from pathlib import Path
import unittest

READY = all(Path(os.getenv(v, "")).joinpath("config.json").is_file()
            for v in ("RAG_EMBED_MODEL", "RAG_RERANK_MODEL"))


@unittest.skipUnless(READY, "local MiniLM / cross-encoder directories not configured")
class RealModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from pipeline import build_pipeline

        cls.rag = build_pipeline(backend="models")

    def test_paraphrase_retrieval_and_unrelated_refusal(self):
        hit = self.rag.search("My lanyard card is lost, how do I get inside?", 3)
        self.assertIn("OPS-01", [h.page_id for h in hit])
        self.addCleanup(setattr, self.rag, "llm", self.rag.llm)
        self.addCleanup(setattr, self.rag, "min_rerank_score", self.rag.min_rerank_score)
        self.rag.llm, self.rag.min_rerank_score = None, -8.0  # exercise the optional gate
        self.assertEqual(self.rag.answer("How far away is the Andromeda galaxy?").reason, "low_relevance")

    @unittest.skipUnless(os.getenv("RAG_TEST_OLLAMA"), "set RAG_TEST_OLLAMA=1 with Ollama running")
    def test_local_llm_grounded_answer(self):
        result = self.rag.answer("What should I do if the laser airflow indicator turns amber?")
        self.assertFalse(result.refused, result.reason)
        self.assertIn("OPS-03", [c["page_id"] for c in result.citations])


if __name__ == "__main__":
    unittest.main()
