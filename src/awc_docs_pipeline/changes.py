"""Compare the data folder with the manifest to find what needs processing."""

import hashlib
from dataclasses import dataclass
from pathlib import Path

from awc_docs_pipeline.manifest import FileRecord, IndexSettings, Manifest

SOURCES = ("docs/*.md", "pdfs/*.pdf")


@dataclass(frozen=True)
class ScannedFile:
    path: str
    sha256: str


@dataclass(frozen=True)
class Changes:
    new: list[ScannedFile]
    changed: list[ScannedFile]
    unchanged: list[ScannedFile]
    deleted: list[FileRecord]
    settings_changed: bool

    @property
    def to_process(self) -> list[ScannedFile]:
        files = self.new + self.changed
        if self.settings_changed:
            files += self.unchanged
        return sorted(files, key=lambda f: f.path)


def scan(data_dir: Path) -> list[ScannedFile]:
    # Without this, a mistyped folder would look like every document had been deleted.
    if not data_dir.is_dir():
        raise NotADirectoryError(f"Data folder not found: {data_dir}")

    files = []
    for path in (p for pattern in SOURCES for p in data_dir.glob(pattern) if p.is_file()):
        try:
            with path.open("rb") as f:
                digest = hashlib.file_digest(f, "sha256").hexdigest()
        except OSError:
            # The quality check reports it as unreadable. Once it can be read, the hash changes.
            digest = ""
        files.append(ScannedFile(path.relative_to(data_dir).as_posix(), digest))
    return sorted(files, key=lambda f: f.path)


def detect_changes(data_dir: Path, manifest: Manifest, settings: IndexSettings) -> Changes:
    known = manifest.files()
    found = scan(data_dir)
    found_paths = {f.path for f in found}

    new, changed, unchanged = [], [], []
    for file in found:
        record = known.get(file.path)
        if record is None:
            new.append(file)
        elif record.sha256 != file.sha256:
            changed.append(file)
        else:
            unchanged.append(file)

    return Changes(
        new=new,
        changed=changed,
        unchanged=unchanged,
        deleted=[record for path, record in known.items() if path not in found_paths],
        # On a first run there is nothing to compare with, so nothing has changed.
        settings_changed=bool(known) and not manifest.settings_match(settings),
    )
