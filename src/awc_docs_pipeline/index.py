"""Apply changes to a staged copy of the index. The live index is only ever read."""

import hashlib
import shutil
from dataclasses import dataclass
from pathlib import Path

import chromadb

from awc_docs_pipeline.changes import Changes, detect_changes
from awc_docs_pipeline.chunking import Chunk, chunk_id
from awc_docs_pipeline.embedding import Embed
from awc_docs_pipeline.manifest import FileRecord, IndexSettings, Manifest, Status
from awc_docs_pipeline.quality import ProcessedFile, process_files

COLLECTION = "awc_docs"
MANIFEST_NAME = "manifest.sqlite"
BATCH_SIZE = 64


class DamagedIndexError(RuntimeError):
    pass


@dataclass(frozen=True)
class StagedIndex:
    path: Path
    changes: Changes
    processed: list[ProcessedFile]
    chunks_embedded: int
    from_scratch: bool  # there was no live index to copy


def staging_dir(index_dir: Path) -> Path:
    # Next to the live index, so publishing is a rename on the same disk.
    return index_dir.with_name(f"{index_dir.name}.staging")


def index_embedding_model(index_dir: Path) -> str | None:
    """The model an index was built with. Searching it with another one gives wrong results."""
    path = index_dir / MANIFEST_NAME
    if not path.is_file():
        return None
    with Manifest(path) as manifest:
        return manifest.embedding_model()


def build_staged_index(
    data_dir: Path,
    index_dir: Path,
    settings: IndexSettings,
    embed: Embed,
    questions_file: Path | None = None,
) -> StagedIndex | None:
    """Build the next index in the staging folder, or return None if nothing changed."""
    staging = staging_dir(index_dir)
    if staging.exists():  # left over from a run that crashed or wasn't published
        shutil.rmtree(staging)

    live_manifest = index_dir / MANIFEST_NAME
    has_live_index = live_manifest.is_file()
    questions_sha256 = (
        hashlib.sha256(questions_file.read_bytes()).hexdigest() if questions_file else None
    )

    with Manifest(live_manifest if has_live_index else ":memory:") as manifest:
        changes = detect_changes(data_dir, manifest, settings)
        questions_changed = manifest.questions_sha256() != questions_sha256
        if not (changes.to_process or changes.deleted or questions_changed):
            return None
        processed = process_files(data_dir, changes, manifest, settings)

    if has_live_index:
        shutil.copytree(index_dir, staging)
    else:
        staging.mkdir(parents=True)

    with Manifest(staging / MANIFEST_NAME) as manifest:
        embedded = _update_chunks(staging, manifest, changes, processed, settings, embed)
        for record in changes.deleted:
            manifest.delete_file(record.path)
        for file in processed:
            manifest.save_file(file.record)
        manifest.save_settings(settings)
        manifest.save_questions_sha256(questions_sha256)

    return StagedIndex(staging, changes, processed, embedded, from_scratch=not has_live_index)


def _update_chunks(
    staging: Path,
    manifest: Manifest,
    changes: Changes,
    processed: list[ProcessedFile],
    settings: IndexSettings,
    embed: Embed,
) -> int:
    """Bring the staged chunks in line with the processed files. Returns how many were embedded."""
    chunks = [chunk for file in processed for chunk in file.chunks]

    with chromadb.PersistentClient(path=str(staging)) as client:
        collection = client.get_or_create_collection(COLLECTION, embedding_function=None)
        known = manifest.files()

        # Chroma creates an empty index if its files are missing, which would lose every document.
        expected = len(_chunk_ids(list(known.values())))
        if collection.count() != expected:
            raise DamagedIndexError(
                f"The index has {collection.count()} chunks but its manifest lists {expected}. "
                "Delete the index folder to rebuild it."
            )

        if not manifest.settings_match(settings):
            # Start again: vectors from two models can't be mixed, or even differ in size.
            stale = [f.record for f in processed if f.record.status is Status.STALE]
            chunks += _stored_chunks(collection, stale)
            client.delete_collection(COLLECTION)
            collection = client.create_collection(COLLECTION, embedding_function=None)
        else:
            # Delete before adding, because one file can take over another's doc_id.
            replaced = [
                known[f.record.path] for f in processed if f.chunks and f.record.path in known
            ]
            outdated = _chunk_ids(changes.deleted + replaced) - {c.id for c in chunks}
            if outdated:
                collection.delete(ids=sorted(outdated))

        for start in range(0, len(chunks), BATCH_SIZE):
            batch = chunks[start : start + BATCH_SIZE]
            texts = [c.text for c in batch]
            collection.upsert(
                ids=[c.id for c in batch],
                documents=texts,
                metadatas=[c.metadata for c in batch],
                embeddings=embed(texts),
            )
    return len(chunks)


def _chunk_ids(records: list[FileRecord]) -> set[str]:
    return {
        chunk_id(str(r.doc_id), n) for r in records if r.is_searchable for n in range(r.chunk_count)
    }


def _stored_chunks(collection: chromadb.Collection, records: list[FileRecord]) -> list[Chunk]:
    """Read back a stale file's last good chunks, which no longer exist on disk."""
    ids = sorted(_chunk_ids(records))
    if not ids:
        return []
    found = collection.get(ids=ids, include=["documents", "metadatas"])
    return [
        Chunk(id=i, text=text, metadata=dict(metadata))
        for i, text, metadata in zip(
            found["ids"], found["documents"], found["metadatas"], strict=True
        )
    ]
