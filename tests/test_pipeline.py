"""Pipeline behaviour with clearly fake encoder, reranker and LLM fixtures."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from evaluate import choose_threshold, refused, summarise
import llm
from pipeline import REFUSAL, RagPipeline, check_citations, main
from rag import Page, tokens

PAGES = [Page("OPS-01", "Badges", "Return the temporary pass before closing."),
         Page("OPS-02", "Filament", "Store nylon spools in the sealed dry cabinet."),
         Page("OPS-03", "Recycling", "Put clean cardboard in the mixed recycling station.")]


class FakeEmbedding:
    """Test fixture: bag-of-words over a tiny vocabulary, not a real model."""
    name = "fake-embedding"
    vocabulary = ["pass", "badge", "nylon", "cabinet", "cardboard", "recycling"]

    def encode(self, texts):
        return [[float(w in tokens(t)) for w in self.vocabulary] for t in texts]


class FakeReranker:
    """Test fixture: score = shared word count, minus 10 when nothing is shared."""
    name = "fake-reranker"

    def score(self, query, passages):
        shared = [len(set(tokens(query)) & set(tokens(p))) for p in passages]
        return [float(n) if n else -10.0 for n in shared]


def fake_llm(payload):
    calls = []

    def call(system, user, schema):
        calls.append(user)
        return payload

    call.calls = calls
    return call


def pipeline(payload=None, **kwargs):
    model = fake_llm(payload) if payload is not None else None
    return RagPipeline(PAGES, FakeEmbedding(), FakeReranker(), model, min_rerank_score=-8.0, **kwargs), model


GOOD = {"supported": True, "answer": "In the dry cabinet.",
        "citations": [{"page_id": "OPS-02", "quote": "Store nylon spools in the sealed dry cabinet."}]}


class PipelineTests(unittest.TestCase):
    def test_reranker_orders_candidates(self):
        rag, _ = pipeline()
        self.assertEqual(rag.search("where does nylon cabinet storage go", 2)[0].page_id, "OPS-02")
        self.assertEqual(rag.rankings("clean cardboard")["reranked"][0], "OPS-03")

    def test_valid_answer_with_verified_citation(self):
        rag, model = pipeline(GOOD)
        result = rag.answer("Where do nylon spools go?")
        self.assertFalse(result.refused)
        self.assertEqual(result.citations[0]["page_id"], "OPS-02")
        self.assertTrue(result.citations[0]["quote_verified"])
        self.assertIn("[OPS-02]", model.calls[0])

    def test_citing_a_page_that_was_not_retrieved_is_rejected(self):
        payload = {**GOOD, "citations": GOOD["citations"] + [{"page_id": "OPS-99", "quote": "Store nylon spools"}]}
        result = pipeline(payload)[0].answer("Where do nylon spools go?")
        self.assertEqual((result.refused, result.reason, result.text), (True, "invalid_citation", REFUSAL))

    def test_retrieval_limit_defines_what_may_be_cited(self):
        rag, _ = pipeline({**GOOD, "citations": [{"page_id": "OPS-03", "quote": "Put clean cardboard in"}]})
        self.assertEqual(rag.answer("Where do nylon spools go?", k=1).reason, "invalid_citation")

    def test_no_citation_fabricated_quote_and_model_refusal(self):
        cases = {"invalid_citation": {**GOOD, "citations": []},
                 "unverified_quote": {**GOOD, "citations": [{"page_id": "OPS-02", "quote": "Keep them frozen at all times"}]},
                 "model_refusal": {"supported": False, "answer": "", "citations": []}}
        for reason, payload in cases.items():
            with self.subTest(reason):
                self.assertEqual(pipeline(payload)[0].answer("Where do nylon spools go?").reason, reason)

    def test_low_relevance_refuses_without_calling_the_model(self):
        rag, model = pipeline(GOOD)
        rag.reranker.score = lambda query, passages: [-10.0] * len(passages)
        result = rag.answer("nylon cabinet")
        self.assertEqual(result.reason, "low_relevance")
        self.assertEqual(model.calls, [])
        self.assertEqual(rag.answer("zebra quantum telescope").reason, "no_evidence")

    def test_gate_is_off_unless_configured(self):
        rag = RagPipeline(PAGES, FakeEmbedding(), FakeReranker(), fake_llm(GOOD))
        rag.reranker.score = lambda query, passages: [-10.0] * len(passages)
        self.assertFalse(rag.answer("nylon cabinet").refused)

    def test_summaries_are_computed_per_policy(self):
        answered = {"top_rerank_score": -9.0, "reason": "answered", "gold_page": "A", "retrieved": ["A"],
                    "citations": [{"page_id": "A", "quote_verified": True}]}
        missing = {"top_rerank_score": 3.0, "reason": "model_refusal", "category": "near-topic"}
        summary = summarise([answered], [missing], 0.0)
        self.assertEqual(summary["llm_and_citation_check"]["answerable_wrongly_refused"], 0)
        self.assertEqual(summary["llm_and_citation_check"]["grounding_of_answered_answerable"]["gold_page_cited"], 1)
        self.assertEqual(summary["rerank_gate_only"]["answerable_wrongly_refused"], 1)
        self.assertEqual(summary["combined"]["unanswerable_refused_by_category"], {"near-topic": "1/1"})

    def test_offline_backend_extracts_or_refuses(self):
        rag = RagPipeline(PAGES)
        self.assertIn("nylon", rag.answer("nylon spools").text)
        self.assertEqual(rag.answer("zzqq unrelated").reason, "no_evidence")
        with self.assertRaises(ValueError):
            rag.search("   ")
        with self.assertRaises(ValueError):
            rag.search("nylon", 0)

    def test_quote_check_ignores_punctuation_but_not_word_order(self):
        evidence = {"A": "Turn on the extractor, then confirm the green light."}
        checked, unknown = check_citations(
            [{"page_id": "[A]", "quote": "turn on the extractor then"},
             {"page_id": "A", "quote": "extractor the on turn"},
             {"page_id": "A", "quote": "the"}, {"page_id": "B", "quote": "x"}, "junk"], evidence)
        self.assertEqual([c["quote_verified"] for c in checked], [True, False, False])
        self.assertEqual(unknown, ["B"])

    def test_quoting_only_the_title_is_not_evidence(self):
        evidence = {"A": "Laser cutter ventilation rules: Turn on the extractor first."}
        titles = {"A": "Laser cutter ventilation rules"}
        checked, _ = check_citations(
            [{"page_id": "A", "quote": "Laser cutter ventilation"},
             {"page_id": "A", "quote": "ventilation rules: Turn on the extractor"}], evidence, titles)
        self.assertEqual([c["quote_verified"] for c in checked], [False, True])

    def test_threshold_choice_and_policies(self):
        cut, accuracy = choose_threshold([(5.0, True), (3.0, True), (-9.0, False), (-11.0, False)])
        self.assertEqual((cut, accuracy), (-3.0, 1.0))
        record = {"top_rerank_score": -9.0, "reason": "answered"}
        self.assertTrue(refused(record, "rerank_gate_only", cut))
        self.assertFalse(refused(record, "llm_and_citation_check", cut))
        self.assertTrue(refused(record, "combined", cut))

    def test_cli_offline(self):
        with patch("sys.stdout.write") as out:
            self.assertEqual(main(["ask", "Cedar-Devices MAC", "--backend", "offline"]), 0)
        self.assertIn("[OPS-10]", "".join(c.args[0] for c in out.call_args_list))
        with patch("sys.stderr.write"):
            self.assertEqual(main(["ask", "x", "--docs", "missing.pdf", "--backend", "offline"]), 1)


class TelemetryTests(unittest.TestCase):
    def test_events_contain_metadata_only(self):
        class Reply:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return json.dumps({"message": {"content": '{"ok": true}'},
                                   "prompt_eval_count": 7, "eval_count": 3}).encode()

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "events.jsonl"
            with patch.dict("os.environ", {"LLM_EVENTS_PATH": str(path)}), patch("llm.build_opener") as opener:
                opener.return_value.open.return_value = Reply()
                self.assertEqual(llm.chat_json("secret system", "secret question", {}), {"ok": True})
                body = json.loads(opener.return_value.open.call_args.args[0].data)
                opener.return_value.open.side_effect = OSError("down")
                with self.assertRaises(RuntimeError):
                    llm.chat_json("secret system", "secret question", {})
            events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            self.assertNotIn("secret", path.read_text(encoding="utf-8"))
        self.assertEqual(body["options"]["num_ctx"], 4096)
        self.assertEqual([e["status"] for e in events], ["ok", "error"])
        self.assertEqual((events[0]["input_tokens"], events[0]["token_basis"]), (7, "measured"))


if __name__ == "__main__":
    unittest.main()
