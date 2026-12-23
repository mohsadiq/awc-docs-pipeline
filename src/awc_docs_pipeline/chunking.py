"""Split documents into chunks.

Ported from awc-langgraph-agent: the output must stay identical, because the agent reads it.
"""

import re
from dataclasses import dataclass

from awc_docs_pipeline.loaders import Metadata, RawDoc

MAX_CHARS = 1500
# Raise this when a change here or in loaders.py alters the chunks, so every file is reprocessed.
CHUNK_VERSION = 1
PARAGRAPH_RE = re.compile(r"\n\s*\n")


@dataclass
class Chunk:
    id: str
    text: str
    metadata: Metadata


def chunk_id(doc_id: str, index: int) -> str:
    return f"{doc_id}-{index:03d}"


def _split_sections(text: str) -> list[tuple[str, str]]:
    sections: list[tuple[str, str]] = []
    title, lines = "", []
    for line in text.splitlines():
        if line.startswith("## "):
            sections.append((title, "\n".join(lines).strip()))
            title, lines = line[3:].strip(), []
        else:
            lines.append(line)
    sections.append((title, "\n".join(lines).strip()))
    return [(t, body) for t, body in sections if body]


def _pack(text: str, max_chars: int) -> list[str]:
    pieces: list[str] = []
    current = ""
    for para in PARAGRAPH_RE.split(text):
        if current and len(current) + len(para) + 2 > max_chars:
            pieces.append(current)
            current = para
        else:
            current = f"{current}\n\n{para}" if current else para
    if current:
        pieces.append(current)
    return pieces


def chunk_documents(docs: list[RawDoc], max_chars: int = MAX_CHARS) -> list[Chunk]:
    chunks: list[Chunk] = []
    counters: dict[str, int] = {}
    for doc in docs:
        doc_id = str(doc.metadata["doc_id"])
        title = str(doc.metadata.get("title", doc_id))
        for section, body in _split_sections(doc.text):
            for piece in _pack(body, max_chars):
                n = counters.get(doc_id, 0)
                counters[doc_id] = n + 1
                header = f"{title} > {section}" if section else title
                chunks.append(
                    Chunk(
                        id=chunk_id(doc_id, n),
                        text=f"{header}\n\n{piece}",
                        metadata={**doc.metadata, "section": section, "chunk_index": n},
                    )
                )
    return chunks
