"""Describe each run as JSON and Markdown."""

import json
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

from awc_docs_pipeline.manifest import FileRecord, Status
from awc_docs_pipeline.run import Outcome, RunResult

SUMMARIES = {
    "published": "The new index is live.",
    "unchanged": "Nothing changed, so there was nothing to do.",
    "rejected": "The new index missed too many questions. The live index was not changed.",
    "failed": "The run stopped with an error. The live index was not changed.",
}
PUBLISHED_LABELS = {"published": "yes", "unchanged": "no change"}


@dataclass(frozen=True)
class RetrievalReport:
    questions: int
    hits: int
    hit_rate: float
    min_hit_rate: float
    missed: list[dict]


@dataclass(frozen=True)
class Report:
    outcome: str  # an Outcome, or "failed"
    started_at: str
    duration_seconds: float
    error: str | None = None
    built_from_scratch: bool = False
    recovered_interrupted_publish: bool = False
    new: int = 0
    changed: int = 0
    reprocessed: int = 0  # not edited, but affected by new settings or another file
    skipped: int = 0
    deleted: int = 0
    # Every file with a problem, including ones found in earlier runs.
    quarantined: list[dict] = field(default_factory=list)
    stale: list[dict] = field(default_factory=list)
    chunks_embedded: int = 0
    questions_embedded: int = 0
    retrieval: RetrievalReport | None = None

    @property
    def published(self) -> bool:
        return self.outcome == Outcome.PUBLISHED


def report_result(
    result: RunResult, started_at: datetime, duration: float, min_hit_rate: float
) -> Report:
    staged, retrieval = result.staged, result.retrieval
    if staged:
        changes = staged.changes
        edited = {f.path for f in changes.new + changes.changed}
        reprocessed = sum(f.record.path not in edited for f in staged.processed)
        counts = {
            "new": len(changes.new),
            "changed": len(changes.changed),
            "reprocessed": reprocessed,
            "skipped": len(changes.unchanged) - reprocessed,
            "deleted": len(changes.deleted),
            "chunks_embedded": staged.chunks_embedded,
            "built_from_scratch": staged.from_scratch,
        }
    else:
        counts = {"skipped": len(result.files)}

    return Report(
        outcome=result.outcome.value,
        started_at=started_at.isoformat(timespec="seconds"),
        duration_seconds=round(duration, 2),
        recovered_interrupted_publish=result.recovered,
        quarantined=_problems(result.files, Status.QUARANTINED),
        stale=_problems(result.files, Status.STALE),
        questions_embedded=retrieval.total if retrieval else 0,
        retrieval=RetrievalReport(
            questions=retrieval.total,
            hits=retrieval.total - len(retrieval.misses),
            hit_rate=round(retrieval.hit_rate, 4),
            min_hit_rate=min_hit_rate,
            missed=[
                {"question": m.question.text, "expected": m.question.expected, "found": m.found}
                for m in retrieval.misses
            ],
        )
        if retrieval
        else None,
        **counts,
    )


def report_failure(error: str, started_at: datetime, duration: float) -> Report:
    return Report(
        outcome="failed",
        started_at=started_at.isoformat(timespec="seconds"),
        duration_seconds=round(duration, 2),
        error=error,
    )


def _problems(files: list[FileRecord], status: Status) -> list[dict]:
    return [
        {"path": f.path, "reason": str(f.reason), "doc_id": f.doc_id}
        for f in files
        if f.status is status
    ]


def to_json(report: Report) -> str:
    data = {**asdict(report), "published": report.published}
    return json.dumps(data, indent=2, ensure_ascii=False) + "\n"


def to_markdown(report: Report) -> str:
    parts = [f"# Pipeline run: {report.outcome}", SUMMARIES[report.outcome]]
    if report.error:
        parts.append(f"```text\n{report.error}\n```")
    if report.recovered_interrupted_publish:
        parts.append(
            "An earlier run was interrupted while publishing, so its old index was restored."
        )
    if report.built_from_scratch:
        parts.append("There was no usable index to update, so this one was built from scratch.")

    if report.outcome != "failed":
        parts.append(_counts_table(report))
    if report.quarantined:
        rows = [(f["path"], f["reason"]) for f in report.quarantined]
        parts += ["## Quarantined files", _table(("File", "Reason"), rows)]
    if report.stale:
        rows = [(f["path"], f["reason"], f["doc_id"]) for f in report.stale]
        parts += [
            "## Stale files",
            "The latest edit has a problem, so search still uses the last good version.",
            _table(("File", "Reason", "Document"), rows),
        ]
    if report.retrieval and report.retrieval.missed:
        rows = [
            (m["question"], " or ".join(m["expected"]), ", ".join(dict.fromkeys(m["found"])))
            for m in report.retrieval.missed
        ]
        parts += ["## Missed questions", _table(("Question", "Expected", "Found"), rows)]

    parts.append(f"Started {report.started_at}, took {report.duration_seconds} s.")
    return "\n\n".join(parts) + "\n"


def _counts_table(report: Report) -> str:
    if report.retrieval:
        r = report.retrieval
        hit_rate = f"{r.hits}/{r.questions} ({r.hit_rate:.0%}, minimum {r.min_hit_rate:.0%})"
    elif report.published:
        hit_rate = "skipped, no question file"
    else:
        hit_rate = "not run"

    columns = {
        "New": report.new,
        "Changed": report.changed,
        "Reprocessed": report.reprocessed,
        "Skipped": report.skipped,
        "Deleted": report.deleted,
        "Quarantined": len(report.quarantined),
        "Chunks embedded": report.chunks_embedded,
        "Questions embedded": report.questions_embedded,
        "Hit rate at 5": hit_rate,
        "Published": PUBLISHED_LABELS.get(report.outcome, "no"),
    }
    return _table(columns.keys(), [columns.values()])


def _table(header: Iterable[object], rows: Iterable[Iterable[object]]) -> str:
    def line(cells: Iterable[object]) -> str:
        return "| " + " | ".join(str(c).replace("|", "\\|") for c in cells) + " |"

    header = list(header)
    return "\n".join([line(header), "|" + "---|" * len(header), *map(line, rows)])


def write_report(report: Report, folder: Path, started_at: datetime) -> Path:
    """Write both formats and return the path of the Markdown one."""
    folder.mkdir(parents=True, exist_ok=True)
    # Milliseconds, because a run with nothing to do can finish within the same second.
    name = started_at.strftime("%Y%m%d-%H%M%S-%f")[:-3]
    (folder / f"{name}.json").write_text(to_json(report), encoding="utf-8")
    markdown = folder / f"{name}.md"
    markdown.write_text(to_markdown(report), encoding="utf-8")
    return markdown
