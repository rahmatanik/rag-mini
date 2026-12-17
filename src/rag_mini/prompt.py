from __future__ import annotations

from .chunking import Chunk

TEMPLATE = """Answer the question using ONLY the context below.
Cite sources inline as [n]. If the answer is not in the context, say you don't know.

{context}

Question: {question}
Answer:"""


def build_prompt(question: str, results: list[tuple[Chunk, float]], max_chars: int = 6000) -> str:
    blocks, used = [], 0
    for n, (chunk, _score) in enumerate(results, 1):
        block = f"[{n}] {chunk.title} ({chunk.source})\n{chunk.text}"
        if used + len(block) > max_chars:
            break
        blocks.append(block)
        used += len(block)
    return TEMPLATE.format(context="\n\n".join(blocks), question=question)
