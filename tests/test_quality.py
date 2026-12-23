from pathlib import Path

import pymupdf
import pytest

from awc_docs_pipeline.changes import detect_changes
from awc_docs_pipeline.manifest import FileRecord, IndexSettings, Manifest, Reason, Status
from awc_docs_pipeline.quality import check_file, process_files

SAMPLES = Path(__file__).parents[1] / "data"
SETTINGS = IndexSettings()


class Pipeline:
    """Runs detect and check, then saves the outcome the way a full run will."""

    def __init__(self, data: Path, manifest: Manifest) -> None:
        self.data = data
        self.manifest = manifest

    def write(self, name: str, doc_id: str | None, body: str = "Some text.") -> None:
        front_matter = f"---\ndoc_id: {doc_id}\n---\n" if doc_id else ""
        (self.data / "docs" / name).write_text(f"{front_matter}{body}\n")

    def delete(self, name: str) -> None:
        (self.data / "docs" / name).unlink()

    def run(self) -> dict[str, FileRecord]:
        """Return the records this run produced, by file name."""
        changes = detect_changes(self.data, self.manifest, SETTINGS)
        processed = process_files(self.data, changes, self.manifest, SETTINGS)
        for record in changes.deleted:
            self.manifest.delete_file(record.path)
        for file in processed:
            self.manifest.save_file(file.record)
        self.manifest.save_settings(SETTINGS)
        return {Path(f.record.path).name: f.record for f in processed}


@pytest.fixture
def pipeline(tmp_path):
    (tmp_path / "data" / "docs").mkdir(parents=True)
    with Manifest(tmp_path / "manifest.sqlite") as manifest:
        yield Pipeline(tmp_path / "data", manifest)


def outcome(record: FileRecord) -> tuple[Status, str | None, Reason | None]:
    return record.status, record.doc_id, record.reason


def test_sample_files_are_indexed_or_quarantined_with_the_right_reason(tmp_path):
    with Manifest(tmp_path / "manifest.sqlite") as manifest:
        records = Pipeline(SAMPLES, manifest).run()

    bad = {name: r.reason for name, r in records.items() if r.status is Status.QUARANTINED}
    assert bad == {
        "broken-corrupt.pdf": Reason.UNREADABLE,
        "broken-encrypted.pdf": Reason.ENCRYPTED,
        "broken-no-text.pdf": Reason.NO_TEXT,
        "broken-missing-doc-id.pdf": Reason.MISSING_DOC_ID,
        "broken-duplicate-doc-id.pdf": Reason.DUPLICATE_DOC_ID,
    }
    good = [r for name, r in records.items() if name not in bad]
    assert all(r.status is Status.INDEXED and r.doc_id and r.chunk_count for r in good)


@pytest.mark.parametrize(
    ("content", "reason"),
    [
        (b"---\ndoc_id: A-1\n---\ncaf\xe9", Reason.UNREADABLE),
        (b"---\ndoc_id: [A-1\n---\nText.", Reason.UNREADABLE),
        (b"", Reason.NO_TEXT),
        (b"---\ndoc_id: A-1\n---\n## Only a heading\n", Reason.NO_TEXT),
        (b"No front matter.", Reason.MISSING_DOC_ID),
        (b"---\ndoc_id:\n---\nText.", Reason.MISSING_DOC_ID),
    ],
)
def test_bad_markdown(tmp_path, content, reason):
    path = tmp_path / "bad.md"
    path.write_bytes(content)

    assert check_file(path, SETTINGS.max_chars) is reason


def test_pdf_with_an_unmapped_font_is_garbled_rather_than_missing_its_doc_id(tmp_path):
    path = tmp_path / "garbled.pdf"
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_font(fontname="F0", fontbuffer=pymupdf.Font("helv").buffer)
        page.insert_text((72, 72), "Check the tire pressure before every ride.", fontname="F0")
        footer = "Adventure Works Cycles - SVC-9002 - Synthetic document"
        page.insert_text((72, 700), footer, fontname="F0")
        for xref in range(1, pdf.xref_length()):
            if pdf.xref_get_key(xref, "ToUnicode")[0] != "null":
                pdf.xref_set_key(xref, "ToUnicode", "null")
        pdf.save(path)

    assert check_file(path, SETTINGS.max_chars) is Reason.GARBLED_TEXT


def test_file_that_cannot_be_opened_does_not_stop_the_run(pipeline, monkeypatch):
    pipeline.write("good.md", "POL-001")
    pipeline.write("locked.md", "POL-002")
    real_open = Path.open

    def fake_open(self, *args, **kwargs):
        if self.name == "locked.md":
            raise PermissionError(self)
        return real_open(self, *args, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(Path, "open", fake_open)
        m.setattr("awc_docs_pipeline.quality.load_file", lambda p: fake_open(p))
        locked = pipeline.run()["locked.md"]
    assert outcome(locked) == (Status.QUARANTINED, None, Reason.UNREADABLE)

    assert outcome(pipeline.run()["locked.md"]) == (Status.INDEXED, "POL-002", None)


def test_broken_edit_is_stale_until_fixed(pipeline):
    pipeline.write("returns.md", "POL-001", "## A\n\nOne.\n\n## B\n\nTwo.")
    pipeline.run()

    pipeline.write("returns.md", None)
    stale = pipeline.run()["returns.md"]
    assert outcome(stale) == (Status.STALE, "POL-001", Reason.MISSING_DOC_ID)
    assert stale.chunk_count == 2  # the version still in the index
    assert pipeline.run() == {}

    pipeline.write("returns.md", "POL-001", "Fixed.")
    assert outcome(pipeline.run()["returns.md"]) == (Status.INDEXED, "POL-001", None)


def test_newcomer_cannot_take_an_indexed_doc_id(pipeline):
    pipeline.write("returns.md", "POL-001")
    pipeline.run()

    pipeline.write("a-copy.md", "POL-001")  # sorts first, but returns.md is already indexed
    pipeline.write("returns.md", "POL-001", "Edited in the same run.")
    records = pipeline.run()

    assert outcome(records["returns.md"]) == (Status.INDEXED, "POL-001", None)
    assert outcome(records["a-copy.md"]) == (
        Status.QUARANTINED,
        "POL-001",
        Reason.DUPLICATE_DOC_ID,
    )


def test_renamed_file_is_not_a_duplicate(pipeline):
    pipeline.write("returns.md", "POL-001")
    pipeline.run()

    pipeline.delete("returns.md")
    pipeline.write("refunds.md", "POL-001")

    assert outcome(pipeline.run()["refunds.md"]) == (Status.INDEXED, "POL-001", None)


def test_duplicate_is_indexed_once_the_original_is_deleted(pipeline):
    pipeline.write("a.md", "POL-001")
    pipeline.write("b.md", "POL-001")
    pipeline.run()

    pipeline.write("other.md", "POL-002")
    assert "b.md" not in pipeline.run()  # still a duplicate, so not reported as processed

    pipeline.delete("a.md")
    assert outcome(pipeline.run()["b.md"]) == (Status.INDEXED, "POL-001", None)


def test_files_can_swap_doc_ids(pipeline):
    pipeline.write("a.md", "POL-001")
    pipeline.write("b.md", "POL-002")
    pipeline.run()

    pipeline.write("a.md", "POL-002")
    pipeline.write("b.md", "POL-001")
    records = pipeline.run()

    assert outcome(records["a.md"]) == (Status.INDEXED, "POL-002", None)
    assert outcome(records["b.md"]) == (Status.INDEXED, "POL-001", None)


def test_rejected_doc_id_edit_keeps_its_old_id(pipeline):
    pipeline.write("a.md", "POL-001")
    pipeline.write("b.md", "POL-002")
    pipeline.run()

    pipeline.write("b.md", "POL-001")  # taken by a.md, so b.md must keep POL-002
    pipeline.write("c.md", "POL-002")
    records = pipeline.run()

    assert outcome(records["b.md"]) == (Status.STALE, "POL-002", Reason.DUPLICATE_DOC_ID)
    assert outcome(records["c.md"]) == (
        Status.QUARANTINED,
        "POL-002",
        Reason.DUPLICATE_DOC_ID,
    )
