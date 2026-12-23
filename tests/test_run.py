import json
from pathlib import Path

import pytest
from support import SETTINGS, contents, snapshot

from awc_docs_pipeline import cli
from awc_docs_pipeline.loaders import load_file
from awc_docs_pipeline.publish import previous_dir
from awc_docs_pipeline.retrieval import load_questions
from awc_docs_pipeline.run import Outcome, RunResult, run_pipeline

REFUNDS = {"question": "refunds", "expected": ["POL-001"]}
RATES = {"question": "rates", "expected": ["POL-404", "POL-002"]}


@pytest.fixture
def questions(tmp_path):
    path = tmp_path / "retrieval.jsonl"
    write_questions(path, REFUNDS, RATES)
    return path


def write_questions(path: Path, *rows: dict) -> None:
    path.write_text("\n".join(json.dumps(r) for r in rows))


def run(ws, questions: Path | None, min_hit_rate: float = 1.0) -> RunResult:
    ws.embed.texts.clear()
    return run_pipeline(ws.data, ws.live, SETTINGS, ws.embed, questions, min_hit_rate)


def test_first_run_is_published_and_second_does_nothing(ws, questions):
    first = run(ws, questions)
    assert first.outcome is Outcome.PUBLISHED
    assert first.retrieval.hit_rate == 1.0
    assert len(contents(ws.live)) == first.staged.chunks_embedded == 4
    assert not ws.staging.exists()

    assert run(ws, questions).outcome is Outcome.UNCHANGED
    assert ws.embed.texts == []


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
    assert ws.embed.texts == []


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


def test_exit_codes(ws, questions, monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)  # no .env here
    monkeypatch.setenv("DATA_DIR", str(ws.data))
    monkeypatch.setenv("CHROMA_DIR", str(ws.live))
    monkeypatch.setenv("QUESTIONS_FILE", str(questions))
    monkeypatch.setattr(cli, "ollama_embedder", lambda *_: ws.embed)

    assert cli.main([]) == 0
    ws.delete("shipping.md")
    assert cli.main([]) == cli.EXIT_REJECTED
    assert "missed: rates (expected POL-404 or POL-002)" in capsys.readouterr().out

    monkeypatch.setenv("QUESTIONS_FILE", "")
    assert cli.main([]) == 0
    assert "check skipped" in capsys.readouterr().out

    def unavailable(texts):
        raise ConnectionError("Ollama is not running")

    ws.write("new.md", "POL-003", "New")
    monkeypatch.setattr(cli, "ollama_embedder", lambda *_: unavailable)
    assert cli.main([]) == cli.EXIT_ERROR
    assert "Ollama is not running" in capsys.readouterr().err
