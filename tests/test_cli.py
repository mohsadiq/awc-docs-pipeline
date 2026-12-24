"""Run the command and check its exit code and reports."""

import json

import pytest

from awc_docs_pipeline import cli
from awc_docs_pipeline.index import index_embedding_model


@pytest.fixture
def run_cli(ws, questions, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)  # no .env here
    monkeypatch.setenv("DATA_DIR", str(ws.data))
    monkeypatch.setenv("CHROMA_DIR", str(ws.live))
    monkeypatch.setenv("QUESTIONS_FILE", str(questions))
    monkeypatch.setattr(cli, "ollama_embedder", lambda *_: ws.embed)

    def run() -> tuple[int, dict, str]:
        """Return the exit code and this run's JSON and Markdown reports."""
        before = set(tmp_path.glob("reports/*"))
        code = cli.main([])
        written = {p.suffix: p.read_text() for p in set(tmp_path.glob("reports/*")) - before}
        assert set(written) == {".json", ".md"}
        return code, json.loads(written[".json"]), written[".md"]

    return run


def pick(report: dict, *keys: str) -> dict:
    return {k: report[k] for k in keys}


def test_first_and_second_run(ws, run_cli):
    ws.write("bad.md", None, "No ID")

    code, report, markdown = run_cli()
    assert code == 0
    assert pick(report, "outcome", "published", "built_from_scratch", "new", "skipped") == {
        "outcome": "published",
        "published": True,
        "built_from_scratch": True,
        "new": 3,
        "skipped": 0,
    }
    assert (report["chunks_embedded"], report["questions_embedded"]) == (4, 2)
    assert "| 3 | 0 | 0 | 0 | 0 | 1 | 4 | 2 | 2/2 (100%, minimum 100%) | yes |" in markdown

    code, report, markdown = run_cli()
    assert code == 0
    assert report["outcome"] == "unchanged"
    assert "| 0 | 0 | 0 | 3 | 0 | 1 | 0 | 0 | not run | no change |" in markdown
    # Not retried, but still listed.
    assert report["quarantined"] == [
        {"path": "docs/bad.md", "reason": "missing_doc_id", "doc_id": None}
    ]
    assert "| docs/bad.md | missing_doc_id |" in markdown


def test_rejected_run_lists_the_missed_questions(ws, run_cli):
    run_cli()
    ws.delete("shipping.md")

    code, report, markdown = run_cli()

    assert code == cli.EXIT_REJECTED
    assert not report["published"]
    assert report["deleted"] == 1
    assert report["retrieval"]["hit_rate"] == 0.5
    assert [m["question"] for m in report["retrieval"]["missed"]] == ["rates"]
    assert "| rates | POL-404 or POL-002 | POL-001 |" in markdown


def test_stale_file_is_reported(ws, run_cli):
    run_cli()
    ws.write("returns.md", None, "Broken")

    code, report, markdown = run_cli()

    assert code == 0
    assert report["quarantined"] == []
    assert "| docs/returns.md | missing_doc_id | POL-001 |" in markdown


def test_new_settings_count_as_reprocessed_not_skipped(run_cli, monkeypatch):
    run_cli()
    monkeypatch.setenv("EMBEDDING_MODEL", "other-model")

    _, report, _ = run_cli()

    assert pick(report, "new", "changed", "reprocessed", "skipped") == {
        "new": 0,
        "changed": 0,
        "reprocessed": 2,
        "skipped": 0,
    }


def test_skipped_check_is_stated(run_cli, monkeypatch):
    monkeypatch.setenv("QUESTIONS_FILE", "")

    code, report, markdown = run_cli()

    assert code == 0
    assert report["retrieval"] is None
    assert "skipped, no question file" in markdown


def test_unavailable_ollama_fails_with_a_report(run_cli, monkeypatch):
    def unavailable(texts):
        raise ConnectionError("Ollama is not running")

    monkeypatch.setattr(cli, "ollama_embedder", lambda *_: unavailable)

    code, report, markdown = run_cli()

    assert code == cli.EXIT_ERROR
    assert report["outcome"] == "failed"
    assert report["error"] == "ConnectionError: Ollama is not running"
    assert "Ollama is not running" in markdown


def test_openai_is_used_when_selected(ws, run_cli, monkeypatch):
    run_cli()
    used = []

    def fake_openai(model, api_key):
        used.append((model, api_key))
        return ws.embed

    monkeypatch.setattr(cli, "openai_embedder", fake_openai)
    monkeypatch.setenv("EMBEDDING_PROVIDER", "openai")
    monkeypatch.setenv("EMBEDDING_MODEL", "text-embedding-3-small")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")

    code, report, _ = run_cli()

    assert code == 0
    assert used == [("text-embedding-3-small", "sk-test")]
    assert report["reprocessed"] == 2
    assert index_embedding_model(ws.live) == "text-embedding-3-small"


def test_openai_without_a_key_keeps_the_live_index(ws, run_cli, monkeypatch):
    run_cli()
    monkeypatch.setenv("EMBEDDING_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "")

    code, report, _ = run_cli()

    assert code == cli.EXIT_ERROR
    assert "OPENAI_API_KEY is empty" in report["error"]
    assert index_embedding_model(ws.live) == "nomic-embed-text"


@pytest.mark.parametrize("name", ["manifest.sqlite", "chroma.sqlite3"])
def test_damaged_index_fails_with_a_report(ws, run_cli, name):
    run_cli()
    (ws.live / name).write_text("garbage")
    ws.write("new.md", "POL-003", "New")

    code, report, _ = run_cli()

    assert code == cli.EXIT_ERROR
    assert "not a database" in report["error"]


def test_pipes_in_a_question_do_not_break_the_table(ws, questions, run_cli):
    questions.write_text('{"question": "a | b", "expected": ["POL-404"]}')

    _, _, markdown = run_cli()

    assert "| a \\| b | POL-404 |" in markdown
