"""Check changed files and decide which are indexed, kept as stale or quarantined."""

import logging
import unicodedata
from dataclasses import dataclass, field, replace
from pathlib import Path

import pymupdf

from awc_docs_pipeline.changes import Changes
from awc_docs_pipeline.chunking import Chunk, chunk_documents
from awc_docs_pipeline.loaders import MissingDocIdError, load_file
from awc_docs_pipeline.manifest import FileRecord, IndexSettings, Manifest, Reason, Status

logger = logging.getLogger(__name__)

# The good sample files score 0%, and a PDF with an unmapped font scores over 15%.
MAX_GARBLED_SHARE = 0.05


@dataclass(frozen=True)
class ProcessedFile:
    record: FileRecord
    chunks: list[Chunk] = field(default_factory=list)  # empty unless the file is indexed


def process_files(
    data_dir: Path, changes: Changes, manifest: Manifest, settings: IndexSettings
) -> list[ProcessedFile]:
    """Check every file that needs processing. Reads the manifest but never writes to it."""
    if not changes.to_process and not changes.deleted:
        return []

    known = manifest.files()
    deleted = {record.path for record in changes.deleted}
    live_ids = {
        path: str(record.doc_id)
        for path, record in known.items()
        if record.is_searchable and path not in deleted
    }

    files = {f.path: f for f in changes.to_process}
    # A duplicate can become valid without being edited, when the other file goes away.
    retries = {
        f.path: f
        for f in changes.unchanged
        if f.path not in files and known[f.path].reason is Reason.DUPLICATE_DOC_ID
    }
    files |= retries

    checked = {path: check_file(data_dir / path, settings.max_chars) for path in sorted(files)}
    new_ids = {
        path: str(result[0].metadata["doc_id"])
        for path, result in checked.items()
        if not isinstance(result, Reason)
    }
    duplicates = _find_duplicates(live_ids | new_ids, live_ids)

    processed = []
    for path, result in checked.items():
        sha256 = files[path].sha256
        if path in duplicates:
            result = Reason.DUPLICATE_DOC_ID

        if not isinstance(result, Reason):
            record = FileRecord(
                path, sha256, Status.INDEXED, doc_id=new_ids[path], chunk_count=len(result)
            )
            processed.append(ProcessedFile(record, result))
            continue

        if path in live_ids:
            record = replace(known[path], sha256=sha256, status=Status.STALE, reason=result)
        else:
            record = FileRecord(
                path, sha256, Status.QUARANTINED, doc_id=new_ids.get(path), reason=result
            )
        if path in retries and record == known[path]:
            continue  # still a duplicate, so nothing changed
        processed.append(ProcessedFile(record))
    return processed


def check_file(path: Path, max_chars: int) -> list[Chunk] | Reason:
    """Return the file's chunks, or the reason it can't be used."""
    try:
        return _check_file(path, max_chars)
    except MissingDocIdError:
        return Reason.MISSING_DOC_ID
    except Exception as error:
        # Parsers fail on bad input in many ways, and one bad file must not stop the run.
        logger.warning("Could not read %s: %s: %s", path, type(error).__name__, error)
        return Reason.UNREADABLE


def _check_file(path: Path, max_chars: int) -> list[Chunk] | Reason:
    if path.suffix == ".pdf":
        with pymupdf.open(path) as pdf:
            if pdf.needs_pass:
                return Reason.ENCRYPTED
            text = "\n".join(page.get_text() for page in pdf)
        # Check the text before load_pdf, which needs a readable footer to find the doc_id.
        if reason := _text_problem(text):
            return reason
        docs = load_file(path)
    else:
        docs = load_file(path)
        if reason := _text_problem(docs[0].text):
            return reason
        # The loader turns a blank "doc_id:" into the text "None".
        if str(docs[0].metadata.get("doc_id", "")).strip() in {"", "None"}:
            return Reason.MISSING_DOC_ID

    return chunk_documents(docs, max_chars) or Reason.NO_TEXT


def _text_problem(text: str) -> Reason | None:
    chars = [c for c in text if not c.isspace()]
    if not chars:
        return Reason.NO_TEXT
    # Replacement, control, private-use and unassigned characters: signs of a failed extraction.
    bad = sum(c == "\ufffd" or unicodedata.category(c) in {"Cc", "Co", "Cn"} for c in chars)
    return Reason.GARBLED_TEXT if bad / len(chars) > MAX_GARBLED_SHARE else None


def _find_duplicates(claims: dict[str, str], live_ids: dict[str, str]) -> set[str]:
    """Return the paths that lose their claim to a doc_id.

    A file already indexed under a doc_id beats a newcomer; otherwise the first path wins.
    """
    claims = dict(claims)
    duplicates: set[str] = set()
    while True:
        owners: set[str] = set()
        for path in sorted(claims, key=lambda p: (live_ids.get(p) != claims[p], p)):
            if claims[path] not in owners:
                owners.add(claims[path])
                continue
            duplicates.add(path)
            # A rejected edit goes back to its old doc_id, which may displace another file.
            if path in live_ids:
                claims[path] = live_ids[path]
            else:
                del claims[path]
            break
        else:
            return duplicates
