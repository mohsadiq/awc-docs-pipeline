import pytest
from support import RATES, REFUNDS, Workspace, write_questions


@pytest.fixture
def ws(tmp_path):
    ws = Workspace(tmp_path / "work")
    ws.write("returns.md", "POL-001", "Window", "Refunds", "Fees")
    ws.write("shipping.md", "POL-002", "Rates")
    return ws


@pytest.fixture
def questions(tmp_path):
    path = tmp_path / "retrieval.jsonl"
    write_questions(path, REFUNDS, RATES)
    return path
