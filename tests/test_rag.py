import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rag_mini import chunk_markdown, BM25Index, build_prompt  # noqa: E402
from rag_mini.cli import main  # noqa: E402

DOC = """# Billing
## Refunds
Refunds are issued within 14 days to the original payment method.
## Invoices
Invoices are emailed on the first day of every month.
# Setup
```bash
# not a heading
npm install
```
Install the plugin and activate the license key.
"""


class RagTests(unittest.TestCase):
    def test_chunk_paths_and_code_fences(self):
        chunks = chunk_markdown(DOC, "faq.md")
        self.assertEqual([c.title for c in chunks], ["Billing > Refunds", "Billing > Invoices", "Setup"])
        self.assertIn("# not a heading", chunks[2].text)

    def test_long_sections_split_with_overlap(self):
        text = "# T\n" + " ".join(f"w{i}" for i in range(400))
        chunks = chunk_markdown(text, max_chars=200, overlap=30)
        self.assertGreater(len(chunks), 5)
        self.assertTrue(all(len(c.text) <= 200 for c in chunks))
        last_word = chunks[0].text.split()[-1]
        self.assertIn(last_word, chunks[1].text.split()[:10])

    def test_bm25_ranking_and_prompt(self):
        idx = BM25Index(chunk_markdown(DOC, "faq.md"))
        top = idx.search("how long do refunds take?", k=1)
        self.assertEqual(top[0][0].title, "Billing > Refunds")
        prompt = build_prompt("how long do refunds take?", top)
        self.assertIn("[1] Billing > Refunds (faq.md)", prompt)

    def test_cli_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            Path(d, "faq.md").write_text(DOC)
            out = str(Path(d, "idx.json"))
            self.assertEqual(main(["index", d, out]), 0)
            self.assertEqual(BM25Index.load(out).search("invoices email")[0][0].title, "Billing > Invoices")


if __name__ == "__main__":
    unittest.main()
