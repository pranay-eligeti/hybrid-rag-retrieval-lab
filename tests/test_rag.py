import json
import math
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

from rag import (DATA, METHODS, HashedEmbedding, OllamaEmbedding, Page, Retriever,
                 cited_answer, cosine, evaluate, load_pages, tokens)


class RetrievalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pages = load_pages()
        cls.index = Retriever(cls.pages)
        cls.gold = json.loads((DATA / "gold.json").read_text(encoding="utf-8"))

    def test_frozen_fixture_integrity(self):
        self.assertEqual(len(self.pages), 18)
        self.assertEqual(len(self.gold), 30)
        self.assertEqual(len({q["question"] for q in self.gold}), 30)
        self.assertEqual(len({q["gold_page"] for q in self.gold}), 15)
        self.assertTrue(all(q["gold_page"] in self.index.pages for q in self.gold))

    def test_tokenization(self):
        self.assertEqual(tokens("Where is Cedar-Devices?"), ["cedar", "devices"])

    def test_hash_is_repeatable_unit_vector(self):
        encoder = HashedEmbedding()
        v1, v2, blank = encoder.encode(["Laser cutter", "Laser cutter", "the"])
        self.assertEqual(v1, v2)
        self.assertEqual(len(v1), 2048)
        self.assertAlmostEqual(cosine(v1, v1), 1)
        self.assertEqual(sum(abs(x) for x in blank), 0)

    def test_bm25_exact_term_and_zero_overlap(self):
        self.assertEqual(self.index.rankings("Cedar-Devices")["bm25"][0], "OPS-10")
        self.assertEqual(self.index.bm25_scores(["zzunrelatedqq"]), {})

    def test_rankings_are_deterministic_unique_and_valid(self):
        question = "What happens when airflow turns amber?"
        rankings = self.index.rankings(question)
        self.assertEqual(tuple(rankings), METHODS)
        self.assertEqual(rankings, self.index.rankings(question))
        for ranked in rankings.values():
            self.assertEqual(len(ranked), len(set(ranked)))
            self.assertTrue(set(ranked) <= self.index.pages.keys())

    def test_fusion_reranking_does_not_add_or_drop_candidates(self):
        ranks = self.index.rankings("Borrow a tool from the checkout kiosk")
        self.assertEqual(set(ranks["rrf"]), set(ranks["bm25"]) | set(ranks["dense"]))
        self.assertEqual(set(ranks["reranked"]), set(ranks["rrf"]))
        self.assertEqual(ranks["reranked"][10:], ranks["rrf"][10:])

    def test_cited_answer_is_actual_excerpt(self):
        question = "What do I do if the laser airflow indicator turns amber?"
        pages = self.index.evidence(question, k=2)
        self.assertEqual(len(pages), 2)
        self.assertEqual(pages[0].page_id, "OPS-03")
        answer = cited_answer(question, pages)
        self.assertIn(pages[0].text, answer)
        self.assertIn("[OPS-03]", answer)
        self.assertNotIn("[OPS-12]", answer)

    def test_blank_unknown_and_invalid_k(self):
        self.assertTrue(all(not r for r in self.index.rankings("the?").values()))
        self.assertEqual(self.index.evidence("zzunrelatedqq"), [])
        self.assertIn("No matching evidence", cited_answer("?", []))
        with self.assertRaises(ValueError):
            self.index.evidence("laser", 0)

    def test_metrics_math_with_known_ranks(self):
        class KnownRanking:
            pages = {"A": None, "B": None, "C": None}
            def rankings(self, question):
                rank = {"first": ["A"], "second": ["B", "A"], "miss": ["C"]}[question]
                return {method: rank for method in METHODS}
        gold = [{"question": q, "gold_page": "A"} for q in ("first", "second", "miss")]
        metric = evaluate(KnownRanking(), gold)["bm25"]
        self.assertAlmostEqual(metric["recall@1"], 1/3)
        self.assertAlmostEqual(metric["recall@3"], 2/3)
        self.assertAlmostEqual(metric["mrr"], 0.5)

    def test_all_four_metrics_bounded(self):
        results = evaluate(self.index, self.gold)
        self.assertEqual(set(results), set(METHODS))
        for metrics in results.values():
            self.assertTrue(all(0 <= value <= 1 for value in metrics.values()))
            self.assertLessEqual(metrics["recall@1"], metrics["recall@3"])
            self.assertLessEqual(metrics["recall@3"], metrics["recall@5"])

    @patch("rag.ollama_post", return_value={"embeddings": [[3, 4], [0, 2]]})
    def test_optional_embedding_contract_using_fixture(self, post):
        vector = OllamaEmbedding("example-encoder").encode(["one", "two"])
        post.assert_called_once_with("embed", {"model": "example-encoder", "input": ["one", "two"]})
        self.assertAlmostEqual(vector[0][0], 0.6)
        self.assertAlmostEqual(cosine(vector[1], vector[1]), 1)

    @patch("rag.ollama_post")
    def test_optional_generation_checks_citation_ids_using_fixture(self, post):
        page = Page("OPS-01", "Badge", "Return the pass.")
        post.return_value = {"response": "Return the pass. [OPS-01]"}
        self.assertEqual(cited_answer("What now?", [page], "example-generator"), "Return the pass. [OPS-01]")
        self.assertIn(page.text, post.call_args.args[1]["prompt"])
        for bad in ("No reference", "A false source. [OPS-99]", "Mixed [OPS-01] [OPS-99]"):
            post.return_value = {"response": bad}
            with self.assertRaises(ValueError):
                cited_answer("?", [page], "example-generator")

    def test_cli_smoke(self):
        run = subprocess.run([sys.executable, "-B", str(DATA.parent / "rag.py"), "ask", "Cedar-Devices MAC"],
                             check=True, capture_output=True, text=True)
        self.assertIn("hash-word-char", run.stdout)
        self.assertIn("[OPS-10]", run.stdout)


if __name__ == "__main__":
    unittest.main()
