from pathlib import Path

import pytest

from awc_docs_pipeline.loaders import load_file

PDFS = Path(__file__).parents[1] / "data" / "pdfs"


def test_markdown_front_matter_becomes_scalar_metadata(tmp_path):
    md = tmp_path / "policy.md"
    md.write_text(
        "---\n"
        "doc_id: POL-999\n"
        "effective_date: 2025-01-01\n"
        "applies_to: [Bikes, Clothing]\n"
        "---\n"
        "# Title\n\nBody text.\n"
    )

    [doc] = load_file(md)

    assert doc.text == "# Title\n\nBody text."
    assert doc.metadata == {
        "doc_id": "POL-999",
        "effective_date": "2025-01-01",
        "applies_to": "Bikes, Clothing",
        "source": "policy.md",
    }


def test_pdf_without_a_doc_id_is_rejected():
    with pytest.raises(ValueError, match="no doc_id footer"):
        load_file(PDFS / "broken-missing-doc-id.pdf")
