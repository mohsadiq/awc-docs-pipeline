"""One full run: build a staged index, check retrieval, then publish or reject it."""

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from awc_docs_pipeline.embedding import Embed
from awc_docs_pipeline.index import StagedIndex, build_staged_index
from awc_docs_pipeline.manifest import IndexSettings
from awc_docs_pipeline.publish import publish, recover_interrupted_swap
from awc_docs_pipeline.retrieval import RetrievalResult, check_retrieval, load_questions


class Outcome(StrEnum):
    UNCHANGED = "unchanged"
    PUBLISHED = "published"
    REJECTED = "rejected"


@dataclass(frozen=True)
class RunResult:
    outcome: Outcome
    staged: StagedIndex | None = None
    retrieval: RetrievalResult | None = None  # None if nothing changed or the check was skipped
    recovered: bool = False


def run_pipeline(
    data_dir: Path,
    index_dir: Path,
    settings: IndexSettings,
    embed: Embed,
    questions_file: Path | None,
    min_hit_rate: float,
) -> RunResult:
    recovered = recover_interrupted_swap(index_dir)
    # Load these first, so a typo in the file fails before any embedding.
    questions = load_questions(questions_file) if questions_file else None

    staged = build_staged_index(data_dir, index_dir, settings, embed, questions_file)
    if staged is None:
        return RunResult(Outcome.UNCHANGED, recovered=recovered)

    retrieval = check_retrieval(staged.path, questions, embed) if questions else None
    if retrieval and retrieval.hit_rate < min_hit_rate:
        return RunResult(Outcome.REJECTED, staged, retrieval, recovered)

    publish(staged.path, index_dir)
    return RunResult(Outcome.PUBLISHED, staged, retrieval, recovered)
