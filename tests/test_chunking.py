import json
from dataclasses import asdict
from pathlib import Path

from awc_docs_pipeline.chunking import chunk_documents
from awc_docs_pipeline.loaders import RawDoc, load_file

PARITY = Path(__file__).parent / "fixtures" / "agent_parity"


def _doc(text: str) -> RawDoc:
    return RawDoc(text=text, metadata={"doc_id": "POL-999", "title": "Test Policy"})


def test_splits_markdown_on_h2_and_adds_header():
    chunks = chunk_documents(
        [_doc("# Test Policy\n\nIntro.\n\n## Returns\n\n30 days.\n\n## Fees\n\n$5.")]
    )

    assert [c.metadata["section"] for c in chunks] == ["", "Returns", "Fees"]
    assert chunks[1].text == "Test Policy > Returns\n\n30 days."
    assert [c.id for c in chunks] == ["POL-999-000", "POL-999-001", "POL-999-002"]


def test_long_section_is_split_on_paragraphs():
    body = "\n\n".join(["x" * 100] * 3)

    chunks = chunk_documents([_doc(f"## Long\n\n{body}")], max_chars=250)

    assert len(chunks) == 2
    assert all(c.metadata["section"] == "Long" for c in chunks)


def test_chunks_match_the_agent():
    # chunks.json is the output of the agent's own build_chunks() on these two files.
    files = [PARITY / "docs" / "warranty-policy.md", PARITY / "pdfs" / "product-catalog-2025.pdf"]

    chunks = [asdict(c) for path in files for c in chunk_documents(load_file(path))]

    assert chunks == json.loads((PARITY / "chunks.json").read_text(encoding="utf-8"))
