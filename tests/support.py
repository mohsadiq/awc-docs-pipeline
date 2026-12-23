"""Helpers shared by the index and pipeline tests."""

import json
import re
import shutil
import zlib
from pathlib import Path

import chromadb

from awc_docs_pipeline.index import COLLECTION, StagedIndex, build_staged_index, staging_dir
from awc_docs_pipeline.manifest import IndexSettings

SETTINGS = IndexSettings()

REFUNDS = {"question": "refunds", "expected": ["POL-001"]}
RATES = {"question": "rates", "expected": ["POL-404", "POL-002"]}


def write_questions(path: Path, *rows: dict) -> None:
    path.write_text("\n".join(json.dumps(r) for r in rows))


class FakeEmbedder:
    """Counts words, so texts that share words end up close together."""

    def __init__(self, size: int = 256) -> None:
        self.size = size
        self.calls: list[list[str]] = []

    @property
    def texts(self) -> list[str]:
        return [text for call in self.calls for text in call]

    def __call__(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(texts)
        return [self._vector(text) for text in texts]

    def _vector(self, text: str) -> list[float]:
        vector = [0.0] * self.size
        for word in re.findall(r"\w+", text.lower()):
            vector[zlib.crc32(word.encode()) % self.size] += 1.0
        length = sum(x * x for x in vector) ** 0.5 or 1.0
        return [x / length for x in vector]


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
        self.embed.calls.clear()
        return build_staged_index(self.data, self.live, settings, self.embed, questions)

    def publish(self) -> None:
        shutil.rmtree(self.live, ignore_errors=True)
        self.staging.rename(self.live)

    def build_and_publish(self, **kwargs) -> StagedIndex:
        staged = self.build(**kwargs)
        assert staged is not None
        self.publish()
        return staged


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
