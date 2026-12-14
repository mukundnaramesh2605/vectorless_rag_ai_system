import pytest

import indexing
import llm


@pytest.fixture(autouse=True)
def no_network(request, monkeypatch):
    """Offline tests must never reach a real model."""
    if "live" in request.keywords:
        return

    def blocked(**kwargs):
        raise AssertionError("an offline test tried to call the real model")

    monkeypatch.setattr(llm, "ChatOpenAI", blocked)
    monkeypatch.setattr(llm, "_client", None)


@pytest.fixture
def index_dir(tmp_path, monkeypatch):
    path = tmp_path / "index"
    monkeypatch.setattr(indexing, "INDEX_DIR", str(path))
    return path
