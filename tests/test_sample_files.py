"""Each broken sample must have exactly the defect it is named after."""

import re
from pathlib import Path

import frontmatter
import pymupdf
import pytest

DATA = Path(__file__).parents[1] / "data"
PDFS = DATA / "pdfs"
FOOTER_RE = re.compile(r"Adventure Works Cycles - (?P<doc_id>[A-Z]+-\d+) - Synthetic")


def pdf_text(path: Path) -> str:
    with pymupdf.open(path) as pdf:
        return "\n".join(page.get_text() for page in pdf)


def pdf_doc_id(path: Path) -> str | None:
    match = FOOTER_RE.search(pdf_text(path))
    return match["doc_id"] if match else None


def test_good_files_have_unique_doc_ids():
    good_pdfs = [p for p in PDFS.glob("*.pdf") if not p.name.startswith("broken-")]
    ids = [frontmatter.load(p)["doc_id"] for p in (DATA / "docs").glob("*.md")]
    ids += [pdf_doc_id(p) for p in good_pdfs]

    assert len(ids) == 12
    assert None not in ids
    assert len(set(ids)) == len(ids)


def test_corrupt_pdf_cannot_be_opened():
    with pytest.raises(pymupdf.FileDataError):
        pymupdf.open(PDFS / "broken-corrupt.pdf")


def test_encrypted_pdf_needs_a_password():
    with pymupdf.open(PDFS / "broken-encrypted.pdf") as pdf:
        assert pdf.needs_pass


def test_no_text_pdf_has_a_page_but_no_text():
    path = PDFS / "broken-no-text.pdf"
    with pymupdf.open(path) as pdf:
        assert pdf.page_count == 1
    assert pdf_text(path).strip() == ""


def test_missing_doc_id_pdf_has_text_but_no_footer():
    path = PDFS / "broken-missing-doc-id.pdf"
    assert "tire pressure" in pdf_text(path)
    assert pdf_doc_id(path) is None


def test_duplicate_doc_id_pdf_reuses_the_manual_id():
    duplicate = pdf_doc_id(PDFS / "broken-duplicate-doc-id.pdf")
    assert duplicate == pdf_doc_id(PDFS / "bike-owners-manual.pdf") == "MAN-001"
