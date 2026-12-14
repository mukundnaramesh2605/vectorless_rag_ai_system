import pytest

from utils import MAX_SECTION_CHARS, extract_sections, load_pdf


def page(number, text, bookmarks=()):
    return {"page": number, "text": text, "bookmarks": list(bookmarks)}


def titles(sections):
    return [s["title"] for s in sections]


BODY = "Some ordinary body text that is long enough to stand alone. " * 3


def test_section_continues_across_pages():
    sections = extract_sections([
        page(1, f"1. Alpha\n{BODY}"),
        page(2, f"{BODY}\n2. Beta\n{BODY}"),
    ])
    assert titles(sections) == ["1. Alpha", "2. Beta"]
    assert (sections[0]["page"], sections[0]["end_page"]) == (1, 2)


@pytest.mark.parametrize("heading", ["1. Framing Risk", "1.1 Understanding Risk", "3.2.1 Safety"])
def test_numbered_headings(heading):
    assert heading in titles(extract_sections([page(1, f"{heading}\n{BODY}")]))


@pytest.mark.parametrize("line", ["1. buy milk", "2. This is a full sentence.", "3. A wrapped line end-"])
def test_list_items_are_not_headings(line):
    assert titles(extract_sections([page(1, f"{BODY}\n{line}\n{BODY}")])) == ["Page 1"]


def test_bookmarks_win_over_list_items_and_survive_wrong_page_numbers():
    names = ["Intro", "Method", "Results"]
    sections = extract_sections([
        page(1, f"Intro\n{BODY}\n1. Numbered List Item\n{BODY}", names),
        page(2, f"Method\n{BODY}\nResults\n{BODY}"),
    ])
    assert titles(sections) == names


def test_very_long_section_is_split():
    text = "1. Big\n" + ("word " * 20 + "\n") * 200
    sections = extract_sections([page(1, text)])
    assert len(sections) > 1
    assert all(len(s["content"]) <= MAX_SECTION_CHARS for s in sections)


def test_long_text_without_line_breaks_is_split():
    sections = extract_sections([page(1, "word " * 5000)])
    assert all(len(s["content"]) <= MAX_SECTION_CHARS for s in sections)
    assert sum(s["content"].count("word") for s in sections) == 5000


@pytest.mark.parametrize("pages", [[], [page(1, "")], [page(1, " \n \n")]])
def test_pdf_without_text_is_rejected(pages):
    with pytest.raises(ValueError, match="No text"):
        extract_sections(pages)


def test_sample_report():
    sections = extract_sections(load_pdf("ai_report.pdf"))
    assert [s["title"].split(".")[0] for s in sections] == [str(n) for n in range(1, 10)]


def test_nist_report():
    found = titles(extract_sections(load_pdf("eval/nist_ai_rmf.pdf")))
    for title in ["Risk Tolerance", "Safe", "Govern", "Fair – with Harmful Bias Managed"]:
        assert title in found
    assert any(t.startswith("Appendix D") for t in found)


@pytest.mark.xfail(reason="known limit: without bookmarks, a capitalised numbered list looks like headings")
def test_capitalised_list_without_bookmarks():
    text = f"{BODY}\n1. Apples\n2. Oranges\n{BODY}"
    assert titles(extract_sections([page(1, text)])) == ["Page 1"]
