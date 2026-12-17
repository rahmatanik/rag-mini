# rag-mini

[![CI](https://github.com/rahmatanik/rag-mini/actions/workflows/ci.yml/badge.svg)](https://github.com/rahmatanik/rag-mini/actions/workflows/ci.yml) ![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white) ![Stdlib only](https://img.shields.io/badge/dependencies-stdlib%20only-brightgreen) ![License](https://img.shields.io/badge/license-MIT-blue)

The retrieval half of a RAG (retrieval-augmented generation) chatbot, in ~200 lines of pure Python.
Use it to ground any LLM (OpenAI, Claude, Gemini, local models) in your own docs, FAQs or knowledge base —
no vector database required for small and medium corpora.

- **Markdown-aware chunking** — splits on headings, keeps the heading path (`Billing > Refunds`), ignores `#` inside code fences, word-level overlap for long sections
- **BM25 ranking** (Okapi, tunable `k1`/`b`) with stop-word filtering
- **Prompt assembly** with numbered citations and a context budget
- JSON index you can ship with your app
- CLI included

## CLI

```bash
pip install rag-mini
rag-mini index ./docs index.json
rag-mini query index.json "How long do refunds take?" -k 3
rag-mini query index.json "How long do refunds take?" --prompt | your-llm-cli
```

## Library

```python
from rag_mini import chunk_markdown, BM25Index, build_prompt

chunks = chunk_markdown(open("faq.md").read(), source="faq.md", max_chars=1000)
index = BM25Index(chunks)
results = index.search("refund policy", k=4)
prompt = build_prompt("What is the refund policy?", results)
# send `prompt` to the model of your choice
```

## When to upgrade to embeddings

BM25 is strong on exact terms (product names, error codes, SKUs). If users ask with very different
wording than your docs, combine it with an embedding search (hybrid retrieval) — the `Chunk` objects
here can be embedded as-is.

## Development

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .
python -m unittest discover -s tests -v
```

## License

MIT © Rahmat Ullah
