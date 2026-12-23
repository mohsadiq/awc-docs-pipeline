import hashlib
import shutil
from dataclasses import replace
from pathlib import Path

import chromadb
import pytest

from awc_docs_pipeline.index import (
    COLLECTION,
    MANIFEST_NAME,
    StagedIndex,
    build_staged_index,
    staging_dir,
)
from awc_docs_pipeline.manifest import IndexSettings, Manifest, Status

SETTINGS = IndexSettings()


class FakeEmbedder:
    def __init__(self, size: int = 8) -> None:
        self.size = size
        self.texts: list[str] = []

    def __call__(self, texts: list[str]) -> list[list[float]]:
        self.texts += texts
        return [[b / 255 for b in hashlib.sha256(t.encode()).digest()[: self.size]] for t in texts]


class Workspace:
    def __init__(self, root: Path) -> None:
        self.data = root / "data"
        self.live = root / "index"
        self.staging = staging_dir(self.live)
        self.embed = FakeEmbedder()
        (self.data / "docs").mkdir(parents=True)

    def write(self, name: str, doc_id: str | None, *sections: str) -> None:
        front_matter = f"---\ndoc_id: {doc_id}\n---\n" if doc_id else ""
        body = "\n\n".join(f"## {s}\n\nText about {s}." for s in sections)
        (self.data / "docs" / name).write_text(f"{front_matter}{body}\n")

    def delete(self, name: str) -> None:
        (self.data / "docs" / name).unlink()

    def build(self, settings=SETTINGS, questions=None) -> StagedIndex | None:
        self.embed.texts.clear()
        return build_staged_index(self.data, self.live, settings, self.embed, questions)

    def publish(self) -> None:
        shutil.rmtree(self.live, ignore_errors=True)
        self.staging.rename(self.live)

    def build_and_publish(self, **kwargs) -> StagedIndex:
        staged = self.build(**kwargs)
        assert staged is not None
        self.publish()
        return staged


@pytest.fixture
def ws(tmp_path):
    ws = Workspace(tmp_path / "work")
    ws.write("returns.md", "POL-001", "Window", "Refunds", "Fees")
    ws.write("shipping.md", "POL-002", "Rates")
    return ws


def contents(index: Path) -> dict[str, tuple]:
    with chromadb.PersistentClient(path=str(index)) as client:
        got = client.get_collection(COLLECTION, embedding_function=None).get(
            include=["documents", "metadatas", "embeddings"]
        )
    vectors = [tuple(round(float(x), 5) for x in v) for v in got["embeddings"]]
    rows = zip(got["documents"], got["metadatas"], vectors, strict=True)
    return dict(zip(got["ids"], rows, strict=True))


def snapshot(folder: Path) -> dict[str, bytes]:
    return {str(p.relative_to(folder)): p.read_bytes() for p in folder.rglob("*") if p.is_file()}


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
    assert ws.embed.texts == []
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


def test_index_without_a_manifest_is_rebuilt_from_scratch(ws):
    ws.build_and_publish()
    ws.delete("shipping.md")
    (ws.live / MANIFEST_NAME).unlink()

    staged = ws.build()

    assert staged.chunks_embedded == 3
    assert not any(i.startswith("POL-002") for i in contents(ws.staging))
    with Manifest(ws.staging / MANIFEST_NAME) as manifest:
        assert [r.status for r in manifest.files().values()] == [Status.INDEXED]
