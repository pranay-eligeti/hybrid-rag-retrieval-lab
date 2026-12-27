from pathlib import Path
import tempfile
import unittest

from ingest import chunk_pages, load_document, load_documents
from rag import DATA, Page, load_pages
from tests.make_pdf import write_pdf


class IngestTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.dir = Path(self.temp.name)
        self.addCleanup(self.temp.cleanup)

    def test_pdf_keeps_real_page_numbers_and_skips_blank_pages(self):
        write_pdf(self.dir / "Manual.pdf", ["First page text.", "", "Third page (final) text."])
        pages = load_document(self.dir / "Manual.pdf")
        self.assertEqual([p.page_id for p in pages], ["manual:p1", "manual:p3"])
        self.assertIn("Third page (final) text.", pages[1].text)

    def test_text_form_feed_separates_pages_and_json_keeps_ids(self):
        (self.dir / "notes.md").write_text("Alpha.\fBeta.", encoding="utf-8")
        self.assertEqual([p.page_id for p in load_document(self.dir / "notes.md")], ["notes:p1", "notes:p2"])
        self.assertEqual(load_documents(DATA / "pages.json"), load_pages())

    def test_directory_and_invalid_inputs(self):
        (self.dir / "a.txt").write_text("One.", encoding="utf-8")
        (self.dir / "b.md").write_text("Two.", encoding="utf-8")
        (self.dir / "skip.png").write_bytes(b"x")
        self.assertEqual([p.page_id for p in load_documents(self.dir)], ["a:p1", "b:p1"])
        for name, content in [("bad.pdf", b"not a pdf"), ("empty.txt", b"  "), ("latin.txt", b"\xff\xfe\xfa"),
                              ("bad.json", b"{}"), ("image.png", b"x"),
                              ("number.json", b'[{"page_id":"a","title":"t","text":5}]'),
                              ("deep.json", b"[" * 100_000)]:
            (self.dir / name).write_bytes(content)
            with self.subTest(name), self.assertRaises(ValueError):
                load_document(self.dir / name)
        with self.assertRaises(ValueError):
            load_document(self.dir / "missing.pdf")

    def test_chunks_never_cross_pages_and_respect_limit(self):
        sentence = "alpha beta gamma delta epsilon."
        pages = [Page("x:p1", "x", " ".join([sentence] * 10)), Page("x:p2", "x", "Short second page.")]
        chunks = chunk_pages(pages, max_words=20, overlap_words=5)
        self.assertGreater(len(chunks), 2)
        self.assertTrue(all(len(c.text.split()) <= 20 for c in chunks))
        self.assertTrue(all(c.chunk_id.startswith(c.page_id) for c in chunks))
        self.assertEqual(chunks[-1].text, "Short second page.")
        self.assertNotIn("second", " ".join(c.text for c in chunks if c.page_id == "x:p1"))
        # The overlap repeats the last whole sentence of the previous chunk.
        self.assertTrue(chunks[1].text.startswith(sentence))
        self.assertEqual(len({c.chunk_id for c in chunks}), len(chunks))

    def test_very_long_sentence_is_windowed(self):
        chunks = chunk_pages([Page("y:p1", "y", "word " * 95)], max_words=30, overlap_words=0)
        self.assertEqual([len(c.text.split()) for c in chunks], [30, 30, 30, 5])
        with self.assertRaises(ValueError):
            chunk_pages([], max_words=10, overlap_words=10)


if __name__ == "__main__":
    unittest.main()
