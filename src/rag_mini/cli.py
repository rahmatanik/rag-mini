"""rag-mini index ./docs index.json  |  rag-mini query index.json "question" [-k 4] [--prompt]"""
from __future__ import annotations

import argparse
from pathlib import Path

from .bm25 import BM25Index
from .chunking import chunk_markdown
from .prompt import build_prompt


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="rag-mini")
    sub = p.add_subparsers(dest="cmd", required=True)
    pi = sub.add_parser("index", help="chunk a folder of .md/.txt files")
    pi.add_argument("folder")
    pi.add_argument("output")
    pi.add_argument("--max-chars", type=int, default=1200)
    pq = sub.add_parser("query", help="search an index")
    pq.add_argument("index")
    pq.add_argument("question")
    pq.add_argument("-k", type=int, default=4)
    pq.add_argument("--prompt", action="store_true", help="print an LLM-ready prompt")
    a = p.parse_args(argv)

    if a.cmd == "index":
        chunks = []
        for f in sorted(Path(a.folder).rglob("*")):
            if f.suffix.lower() in {".md", ".markdown", ".txt"}:
                chunks += chunk_markdown(f.read_text(encoding="utf-8"), str(f.relative_to(a.folder)), a.max_chars)
        BM25Index(chunks).dump(a.output)
        print(f"Indexed {len(chunks)} chunks -> {a.output}")
    else:
        idx = BM25Index.load(a.index)
        results = idx.search(a.question, a.k)
        if a.prompt:
            print(build_prompt(a.question, results))
        else:
            for chunk, score in results:
                print(f"{score:6.2f}  {chunk.title}  ({chunk.source})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
