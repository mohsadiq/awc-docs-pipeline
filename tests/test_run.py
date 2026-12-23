from pathlib import Path

import pytest
from support import REFUNDS, SETTINGS, contents, snapshot, write_questions

from awc_docs_pipeline.loaders import load_file
from awc_docs_pipeline.publish import previous_dir
from awc_docs_pipeline.retrieval import load_questions
from awc_docs_pipeline.run import Outcome, RunResult, run_pipeline


def run(ws, questions: Path | None, min_hit_rate: float = 1.0) -> RunResult:
    ws.embed.calls.clear()
    return run_pipeline(ws.data, ws.live, SETTINGS, ws.embed, questions, min_hit_rate)


def test_first_run_is_published_and_second_does_nothing(ws, questions):
    first = run(ws, questions)
    assert first.outcome is Outcome.PUBLISHED
    assert first.retrieval.hit_rate == 1.0
    assert len(contents(ws.live)) == first.staged.chunks_embedded == 4
    assert not ws.staging.exists()

    assert run(ws, questions).outcome is Outcome.UNCHANGED
    assert ws.embed.calls == []


def test_failed_check_leaves_the_live_index_and_manifest_unchanged(ws, questions):
    run(ws, questions)
    before = snapshot(ws.live)

    ws.delete("shipping.md")
    result = run(ws, questions)

    assert result.outcome is Outcome.REJECTED
    assert result.retrieval.hit_rate == 0.5
    [miss] = result.retrieval.misses
    assert miss.question.text == "rates"
    assert set(miss.found) == {"POL-001"}
    assert snapshot(ws.live) == before
    assert run(ws, questions).outcome is Outcome.REJECTED  # not forgotten on the next run

    write_questions(questions, REFUNDS)
    assert run(ws, questions).outcome is Outcome.PUBLISHED
    assert "POL-002-000" not in contents(ws.live)


def test_first_run_that_fails_the_check_publishes_nothing(ws, questions):
    ws.delete("shipping.md")

    assert run(ws, questions).outcome is Outcome.REJECTED
    assert not ws.live.exists()


def test_hit_rate_equal_to_the_minimum_passes(ws, questions):
    ws.delete("shipping.md")

    assert run(ws, questions, min_hit_rate=0.5).outcome is Outcome.PUBLISHED


def test_changed_questions_are_checked_without_embedding_documents(ws, questions):
    run(ws, questions)

    write_questions(questions, REFUNDS)
    result = run(ws, questions)

    assert result.outcome is Outcome.PUBLISHED
    assert ws.embed.texts == ["refunds"]


def test_without_a_question_file_the_check_is_skipped(ws):
    result = run(ws, None)

    assert result.outcome is Outcome.PUBLISHED
    assert result.retrieval is None


def test_bad_question_file_fails_before_embedding(ws, questions):
    questions.write_text('{"question": "refunds", "expected": "POL-001"}')

    with pytest.raises(ValueError, match="line 1"):
        run(ws, questions)
    assert ws.embed.calls == []


def test_only_the_top_five_results_count(ws, questions):
    # Each document has more filler than the last, so POL-101 ranks first and POL-106 sixth.
    for rank in range(1, 7):
        filler = " ".join(f"filler{rank}x{n}" for n in range(rank))
        ws.write(f"rank{rank}.md", f"POL-10{rank}", f"cancellation {filler}")
    fifth = {"question": "cancellation", "expected": ["POL-105"]}
    sixth = {"question": "cancellation", "expected": ["POL-106"]}
    write_questions(questions, fifth, sixth)

    result = run(ws, questions)

    [miss] = result.retrieval.misses
    assert miss.question.expected == ["POL-106"]
    assert miss.found == ["POL-101", "POL-102", "POL-103", "POL-104", "POL-105"]


def test_crash_during_the_check_publishes_nothing(ws, questions):
    run(ws, questions)
    before = snapshot(ws.live)
    ws.write("shipping.md", "POL-002", "Rates", "Tracking")

    def crash_on_questions(texts):
        if "rates" in texts:
            raise ConnectionError("Ollama stopped")
        return ws.embed(texts)

    with pytest.raises(ConnectionError):
        run_pipeline(ws.data, ws.live, SETTINGS, crash_on_questions, questions, 1.0)
    assert snapshot(ws.live) == before

    result = run(ws, questions)
    assert result.outcome is Outcome.PUBLISHED
    assert result.staged.chunks_embedded == 2


def test_swap_interrupted_halfway_restores_the_old_index(ws, questions, monkeypatch):
    run(ws, questions)
    before = snapshot(ws.live)
    ws.write("shipping.md", "POL-002", "Rates", "Tracking")

    real_rename = Path.rename

    def rename(self, target):
        if self == ws.staging:
            raise KeyboardInterrupt
        return real_rename(self, target)

    with monkeypatch.context() as m:
        m.setattr(Path, "rename", rename)
        with pytest.raises(KeyboardInterrupt):
            run(ws, questions)
    assert not ws.live.exists()
    assert snapshot(previous_dir(ws.live)) == before

    result = run(ws, questions)

    assert result.recovered
    assert result.outcome is Outcome.PUBLISHED
    assert result.staged.chunks_embedded == 2  # only the edit, so the old index was reused
    assert len(contents(ws.live)) == 5


def test_failed_swap_puts_the_old_index_back(ws, questions, monkeypatch):
    run(ws, questions)
    before = snapshot(ws.live)
    ws.write("shipping.md", "POL-002", "Rates", "Tracking")

    real_rename = Path.rename

    def rename(self, target):
        if self == ws.staging:
            raise PermissionError(self)
        return real_rename(self, target)

    monkeypatch.setattr(Path, "rename", rename)
    with pytest.raises(PermissionError):
        run(ws, questions)
    assert snapshot(ws.live) == before


def test_leftover_previous_index_is_removed_after_a_finished_swap(ws, questions):
    run(ws, questions)
    previous_dir(ws.live).mkdir()

    result = run(ws, questions)

    assert result.outcome is Outcome.UNCHANGED
    assert not result.recovered
    assert not previous_dir(ws.live).exists()


def test_repo_question_file_only_expects_documents_that_exist():
    root = Path(__file__).parents[1]
    good_files = [p for p in (root / "data").glob("*/*.*") if not p.name.startswith("broken-")]
    doc_ids = {load_file(p)[0].metadata["doc_id"] for p in good_files}

    for question in load_questions(root / "evals" / "retrieval.jsonl"):
        assert set(question.expected) <= doc_ids
