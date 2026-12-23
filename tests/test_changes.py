from dataclasses import replace

import pytest

from awc_docs_pipeline.changes import detect_changes, scan
from awc_docs_pipeline.manifest import FileRecord, IndexSettings, Manifest, Reason, Status

SETTINGS = IndexSettings()


@pytest.fixture
def data_dir(tmp_path):
    data = tmp_path / "data"
    (data / "docs").mkdir(parents=True)
    (data / "pdfs").mkdir()
    (data / "docs" / "returns.md").write_text("returns v1")
    (data / "docs" / "shipping.md").write_text("shipping v1")
    (data / "pdfs" / "manual.pdf").write_bytes(b"manual v1")
    return data


@pytest.fixture
def manifest(tmp_path):
    with Manifest(tmp_path / "manifest.sqlite") as m:
        yield m


def record_all(data_dir, manifest):
    for file in scan(data_dir):
        manifest.save_file(FileRecord(file.path, file.sha256, Status.INDEXED, chunk_count=1))
    manifest.save_settings(SETTINGS)


def paths(files):
    return [f.path for f in files]


def test_first_run_sees_only_supported_files_as_new(data_dir, manifest):
    (data_dir / "docs" / "notes.txt").write_text("ignored")
    (data_dir / "generate.py").write_text("ignored")

    changes = detect_changes(data_dir, manifest, SETTINGS)

    assert paths(changes.new) == ["docs/returns.md", "docs/shipping.md", "pdfs/manual.pdf"]
    assert changes.to_process == changes.new
    assert not changes.settings_changed


def test_second_run_has_nothing_to_process(data_dir, manifest):
    record_all(data_dir, manifest)

    changes = detect_changes(data_dir, manifest, SETTINGS)

    assert len(changes.unchanged) == 3
    assert changes.to_process == []
    assert changes.deleted == []


def test_edit_add_and_delete_are_sorted_separately(data_dir, manifest):
    record_all(data_dir, manifest)
    (data_dir / "docs" / "returns.md").write_text("returns v2")
    (data_dir / "docs" / "warranty.md").write_text("warranty v1")
    (data_dir / "pdfs" / "manual.pdf").unlink()

    changes = detect_changes(data_dir, manifest, SETTINGS)

    assert paths(changes.new) == ["docs/warranty.md"]
    assert paths(changes.changed) == ["docs/returns.md"]
    assert paths(changes.unchanged) == ["docs/shipping.md"]
    assert paths(changes.deleted) == ["pdfs/manual.pdf"]
    assert paths(changes.to_process) == ["docs/returns.md", "docs/warranty.md"]


def test_rename_is_a_delete_and_a_new_file(data_dir, manifest):
    record_all(data_dir, manifest)
    (data_dir / "docs" / "returns.md").rename(data_dir / "docs" / "refunds.md")

    changes = detect_changes(data_dir, manifest, SETTINGS)

    assert paths(changes.new) == ["docs/refunds.md"]
    assert paths(changes.deleted) == ["docs/returns.md"]


@pytest.mark.parametrize("change", [{"embedding_model": "other-model"}, {"max_chars": 800}])
def test_changed_settings_reprocess_every_file(data_dir, manifest, change):
    record_all(data_dir, manifest)

    changes = detect_changes(data_dir, manifest, replace(SETTINGS, **change))

    assert changes.settings_changed
    assert changes.changed == []
    assert changes.to_process == scan(data_dir)


def test_unchanged_quarantined_file_is_not_retried(data_dir, manifest):
    record_all(data_dir, manifest)
    record = manifest.files()["pdfs/manual.pdf"]
    manifest.save_file(replace(record, status=Status.QUARANTINED, reason=Reason.NO_TEXT))

    assert detect_changes(data_dir, manifest, SETTINGS).to_process == []


def test_missing_data_folder_is_an_error_not_a_mass_delete(data_dir, manifest):
    record_all(data_dir, manifest)

    with pytest.raises(NotADirectoryError):
        detect_changes(data_dir.parent / "typo", manifest, SETTINGS)
