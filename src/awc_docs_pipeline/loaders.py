"""Read Markdown and PDF files.

Ported from awc-langgraph-agent: the output must stay identical, because the agent reads it.
"""

import re
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import frontmatter
import pymupdf

Metadata = dict[str, str | int | float | bool]


@dataclass
class RawDoc:
    text: str
    metadata: Metadata = field(default_factory=dict)


def _normalize(value: object) -> str | int | float | bool:
    # Chroma metadata only accepts scalars, so flatten lists and dates.
    if isinstance(value, bool | int | float | str):
        return value
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, list):
        return ", ".join(str(v) for v in value)
    return str(value)


def load_markdown(path: Path) -> RawDoc:
    post = frontmatter.load(path)
    metadata = {k: _normalize(v) for k, v in post.metadata.items()}
    metadata["source"] = path.name
    return RawDoc(text=post.content, metadata=metadata)


FOOTER_RE = re.compile(r"Adventure Works Cycles - (?P<doc_id>[A-Z]+-\d+) - Synthetic")
PAGE_NUM_RE = re.compile(r"^Page \d+$")

DOC_TYPES = {
    "MAN": "manual",
    "CAT": "catalog",
    "WHL": "partner_guide",
    "SVC": "price_list",
}


def _page_text(page: pymupdf.Page) -> str:
    tables = page.find_tables().tables
    table_boxes = [pymupdf.Rect(t.bbox) for t in tables]

    # (y position, text) so tables stay in reading order with the paragraphs
    parts: list[tuple[float, str]] = [(t.bbox[1], t.to_markdown()) for t in tables]

    for x0, y0, x1, y1, text, *_ in page.get_text("blocks"):
        text = text.strip()
        if not text or FOOTER_RE.search(text) or PAGE_NUM_RE.match(text):
            continue
        if any(pymupdf.Rect(x0, y0, x1, y1).intersects(box) for box in table_boxes):
            continue  # already included as a Markdown table
        parts.append((y0, text))

    return "\n\n".join(text for _, text in sorted(parts))


class MissingDocIdError(ValueError):
    pass


def load_pdf(path: Path) -> list[RawDoc]:
    pages: list[RawDoc] = []
    with pymupdf.open(path) as pdf:
        first_page = pdf[0].get_text()
        match = FOOTER_RE.search(first_page)
        if not match:
            raise MissingDocIdError(f"{path.name}: no doc_id footer found")
        doc_id = match["doc_id"]

        for page in pdf:
            text = _page_text(page)
            if not text:
                continue
            pages.append(
                RawDoc(
                    text=text,
                    metadata={
                        "doc_id": doc_id,
                        "title": pdf.metadata.get("title") or path.stem,
                        "doc_type": DOC_TYPES.get(doc_id.split("-")[0], "pdf"),
                        "source": path.name,
                        "page": page.number + 1,
                    },
                )
            )
    return pages


def load_file(path: Path) -> list[RawDoc]:
    if path.suffix == ".pdf":
        return load_pdf(path)
    return [load_markdown(path)]
