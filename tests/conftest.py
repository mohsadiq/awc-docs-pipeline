import pytest
from support import Workspace


@pytest.fixture
def ws(tmp_path):
    ws = Workspace(tmp_path / "work")
    ws.write("returns.md", "POL-001", "Window", "Refunds", "Fees")
    ws.write("shipping.md", "POL-002", "Rates")
    return ws
