import shutil

import pytest

import indexing


@pytest.fixture
def calls(monkeypatch):
    made = []
    monkeypatch.setattr(indexing, "generate_metadata", lambda text: made.append(text) or "meta")
    return made


def test_second_run_uses_cache(index_dir, calls):
    first = indexing.build_index("ai_report.pdf")
    assert indexing.build_index("ai_report.pdf") == first
    assert len(calls) == len(first)


def test_same_content_shares_an_index_and_different_content_does_not(tmp_path):
    copy = tmp_path / "renamed.pdf"
    shutil.copy("ai_report.pdf", copy)
    assert indexing.index_path(copy) == indexing.index_path("ai_report.pdf")
    copy.write_bytes(copy.read_bytes() + b"\n%changed")
    assert indexing.index_path(copy) != indexing.index_path("ai_report.pdf")


def test_interrupted_indexing_resumes(index_dir, monkeypatch):
    made = []

    def flaky(text):
        made.append(text)
        if len(made) == 4:
            raise RuntimeError("429")
        return "meta"

    monkeypatch.setattr(indexing, "generate_metadata", flaky)

    with pytest.raises(RuntimeError):
        indexing.build_index("ai_report.pdf")

    assert len(indexing.build_index("ai_report.pdf")) == 9
    assert len(made) == 10
    assert not list(index_dir.glob("*.partial"))


@pytest.mark.parametrize("suffix", ["", ".partial"])
def test_damaged_cache_is_rebuilt(index_dir, calls, suffix):
    index_dir.mkdir()
    with open(indexing.index_path("ai_report.pdf") + suffix, "w") as f:
        f.write('[{"node_id": 0')
    assert len(indexing.build_index("ai_report.pdf")) == 9
