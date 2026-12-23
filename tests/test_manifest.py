from awc_docs_pipeline.manifest import FileRecord, IndexSettings, Manifest, Reason, Status


def test_manifest_survives_reopening(tmp_path):
    path = tmp_path / "manifest.sqlite"
    good = FileRecord("docs/returns.md", "aaa", Status.INDEXED, doc_id="POL-001", chunk_count=7)
    bad = FileRecord("pdfs/scan.pdf", "bbb", Status.QUARANTINED, reason=Reason.NO_TEXT)
    settings = IndexSettings(max_chars=800)

    with Manifest(path) as m:
        m.save_file(FileRecord("docs/returns.md", "old", Status.INDEXED))
        m.save_file(good)
        m.save_file(bad)
        m.save_file(FileRecord("docs/gone.md", "ccc", Status.INDEXED))
        m.delete_file("docs/gone.md")
        m.save_settings(settings)

    with Manifest(path) as m:
        assert m.files() == {good.path: good, bad.path: bad}
        assert m.settings_match(settings)
        assert not m.settings_match(IndexSettings())
