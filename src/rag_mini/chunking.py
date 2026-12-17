"""Split Markdown into retrieval-sized chunks that keep their heading path."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

HEADING = re.compile(r"^(#{1,6})\s+(.*)$")


@dataclass
class Chunk:
    id: str
    text: str
    source: str
    headings: list[str] = field(default_factory=list)

    @property
    def title(self) -> str:
        return " > ".join(self.headings) or self.source


def _split_long(text: str, max_chars: int, overlap: int) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    words = text.split()
    pieces, current = [], []
    for w in words:
        if sum(len(x) + 1 for x in current) + len(w) > max_chars and current:
            pieces.append(" ".join(current))
            # carry the tail as overlap
            tail, size = [], 0
            for x in reversed(current):
                if size + len(x) + 1 > overlap:
                    break
                tail.insert(0, x)
                size += len(x) + 1
            current = tail
        current.append(w)
    if current:
        pieces.append(" ".join(current))
    return pieces


def chunk_markdown(markdown: str, source: str = "doc", max_chars: int = 1200, overlap: int = 150) -> list[Chunk]:
    """Split by headings (code fences respected), then by size with word overlap."""
    sections: list[tuple[list[str], list[str]]] = []
    path: list[str] = []
    buf: list[str] = []
    in_code = False

    def flush():
        if any(line.strip() for line in buf):
            sections.append((list(path), list(buf)))
        buf.clear()

    for line in markdown.splitlines():
        if line.strip().startswith("```"):
            in_code = not in_code
        m = None if in_code else HEADING.match(line)
        if m:
            flush()
            level = len(m.group(1))
            path[:] = path[: level - 1] + [m.group(2).strip()]
        else:
            buf.append(line)
    flush()

    chunks: list[Chunk] = []
    for headings, lines in sections:
        body = "\n".join(lines).strip()
        for piece in _split_long(body, max_chars, overlap):
            chunks.append(Chunk(f"{source}#{len(chunks)}", piece, source, headings))
    return chunks
