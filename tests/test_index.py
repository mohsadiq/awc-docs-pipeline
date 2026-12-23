from dataclasses import replace

import pytest
from support import SETTINGS, FakeEmbedder, contents, snapshot

from awc_docs_pipeline.index import BATCH_SIZE, MANIFEST_NAME, DamagedIndexError, build_staged_index
from awc_docs_pipeline.manifest import Manifest, Status


def test_first_build_only_writes_to_staging(ws):
    staged = ws.build()

    assert staged.path == ws.staging
    assert staged.chunks_embedded == 4
    assert not ws.live.exists()
    assert sorted(contents(ws.staging)) == [
        "POL-001-000",
        "POL-001-001",
        "POL-001-002",
        "POL-002-000",
    ]


def test_nothing_changed_means_no_copy_and_no_embedding(ws):
    ws.build_and_publish()

    assert ws.build() is None
    assert ws.embed.calls == []
    assert not ws.staging.exists()


def _shrink(ws):
    ws.write("returns.md", "POL-001", "Window")


def _change_doc_id(ws):
    ws.write("returns.md", "POL-009", "Window", "Refunds")


def _delete(ws):
    ws.delete("returns.md")


def _rename(ws):
    ws.delete("returns.md")
    ws.write("refunds.md", "POL-001", "Window")


def _swap_doc_ids(ws):
    ws.write("returns.md", "POL-002", "Window", "Refunds", "Fees")
    ws.write("shipping.md", "POL-001", "Rates")


@pytest.mark.parametrize(
    ("edit", "embedded"),
    [(_shrink, 1), (_change_doc_id, 2), (_delete, 0), (_rename, 1), (_swap_doc_ids, 4)],
)
def test_update_gives_the_same_index_as_a_full_rebuild(ws, tmp_path, edit, embedded):
    ws.build_and_publish()
    before = snapshot(ws.live)

    edit(ws)
    staged = ws.build()

    assert staged.chunks_embedded == len(ws.embed.texts) == embedded
    assert snapshot(ws.live) == before
    rebuilt = build_staged_index(ws.data, tmp_path / "fresh", SETTINGS, FakeEmbedder())
    assert contents(ws.staging) == contents(rebuilt.path)

    ws.publish()
    assert ws.build() is None  # the manifest was updated too


def test_broken_edit_keeps_the_last_good_chunks(ws):
    ws.build_and_publish()
    before = contents(ws.live)

    ws.write("returns.md", None, "Broken")
    staged = ws.build_and_publish()

    assert staged.chunks_embedded == 0
    assert contents(ws.live) == before
    assert ws.build() is None  # recorded, so it isn't retried


def test_new_embedding_model_rebuilds_everything_including_stale_files(ws):
    ws.build_and_publish()
    ws.write("returns.md", None, "Broken")
    ws.build_and_publish()
    texts = {i: row[0] for i, row in contents(ws.live).items()}

    ws.embed = FakeEmbedder(size=12)
    staged = ws.build(settings=replace(SETTINGS, embedding_model="other-model"))

    assert staged.chunks_embedded == 4
    rows = contents(ws.staging)
    assert {i: row[0] for i, row in rows.items()} == texts
    assert {len(row[2]) for row in rows.values()} == {12}


def test_changed_questions_stage_a_copy_without_embedding(ws, tmp_path):
    questions = tmp_path / "retrieval.jsonl"
    questions.write_text("v1")
    ws.build_and_publish(questions=questions)
    assert ws.build(questions=questions) is None

    questions.write_text("v2")
    staged = ws.build_and_publish(questions=questions)

    assert staged.chunks_embedded == 0
    assert staged.processed == []
    assert ws.build(questions=questions) is None


def test_crash_leaves_the_live_index_alone_and_the_next_run_recovers(ws):
    ws.build_and_publish()
    before = snapshot(ws.live)
    ws.write("returns.md", "POL-001", "New")

    def crash(texts):
        raise ConnectionError("Ollama stopped")

    with pytest.raises(ConnectionError):
        build_staged_index(ws.data, ws.live, SETTINGS, crash)
    assert ws.staging.exists()
    assert snapshot(ws.live) == before

    (ws.staging / "leftover").touch()
    staged = ws.build()
    assert staged.chunks_embedded == 1
    assert not (ws.staging / "leftover").exists()
    assert sorted(contents(ws.staging)) == ["POL-001-000", "POL-002-000"]


def test_crash_between_batches_is_recovered_by_the_next_run(ws):
    ws.build_and_publish()
    before = snapshot(ws.live)
    sections = [f"Topic {n}" for n in range(BATCH_SIZE + 1)]
    ws.write("long.md", "POL-003", *sections)
    calls = 0

    def crash_on_second_batch(texts):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise ConnectionError("Ollama stopped")
        return ws.embed(texts)

    with pytest.raises(ConnectionError):
        build_staged_index(ws.data, ws.live, SETTINGS, crash_on_second_batch)
    assert len(contents(ws.staging)) == 4 + BATCH_SIZE  # the first batch was written
    assert snapshot(ws.live) == before

    assert ws.build_and_publish().chunks_embedded == BATCH_SIZE + 1
    assert len(contents(ws.live)) == 4 + BATCH_SIZE + 1
    assert ws.build() is None


def test_index_without_a_manifest_is_rebuilt_from_scratch(ws):
    ws.build_and_publish()
    ws.delete("shipping.md")
    (ws.live / MANIFEST_NAME).unlink()

    staged = ws.build()

    assert staged.chunks_embedded == 3
    assert not any(i.startswith("POL-002") for i in contents(ws.staging))
    with Manifest(ws.staging / MANIFEST_NAME) as manifest:
        assert [r.status for r in manifest.files().values()] == [Status.INDEXED]


def test_missing_chroma_files_are_an_error_not_an_empty_index(ws):
    ws.build_and_publish()
    (ws.live / "chroma.sqlite3").unlink()
    ws.write("new.md", "POL-003", "New")

    with pytest.raises(DamagedIndexError, match="0 chunks but its manifest lists 4"):
        ws.build()
