"""Golden questions against the real model. Run with: pytest -m live

Results are saved in eval/.results.json, so an interrupted run resumes without
spending quota twice. Changing the model or the pipeline code discards them.
"""
import hashlib
import json
import re
import unicodedata
from pathlib import Path

import openai
import pytest

import llm
import rag_pipeline

pytestmark = pytest.mark.live

ROOT = Path(__file__).resolve().parent.parent
PDF = str(ROOT / "eval" / "nist_ai_rmf.pdf")
RESULTS = ROOT / "eval" / ".results.json"
CASES = [json.loads(line) for line in (ROOT / "eval" / "golden.jsonl").read_text().splitlines()]

CODE = "".join(
    (ROOT / name).read_text()
    for name in ["utils.py", "indexing.py", "retrieval.py", "rag_pipeline.py", "llm.py"]
)


def run(case):
    key = hashlib.sha256((llm.MODEL + CODE + case["question"]).encode()).hexdigest()
    saved = json.loads(RESULTS.read_text()) if RESULTS.exists() else {}

    if key not in saved:
        try:
            result = rag_pipeline.run_vectorless_rag(PDF, case["question"])
        except openai.RateLimitError as error:
            pytest.exit(f"Rate limit reached. Run again later to resume. {error}", returncode=1)

        saved[key] = {
            "id": case["id"],
            "titles": [n["title"] for n in result["nodes"]],
            "answer": result["answer"],
        }
        RESULTS.write_text(json.dumps(saved, indent=2, ensure_ascii=False))

    return saved[key]


# Models often write special hyphens and spaces that look like ordinary ones
def plain(text):
    text = unicodedata.normalize("NFKC", text)
    return re.sub(r"[\u2010-\u2015\u2212]", "-", text).lower()


def matches(title, wanted):
    title = title.removesuffix(" (continued)")
    return title == wanted or (wanted.startswith("Appendix") and title.startswith(wanted))


@pytest.mark.parametrize("case", [c for c in CASES if c["sections"]], ids=lambda c: c["id"])
def test_retrieval(case):
    titles = run(case)["titles"]
    missing = [
        group for group in case["sections"]
        if not any(matches(t, w) for t in titles for w in group.split("|"))
    ]
    assert not missing, f"expected {missing}, retrieved {titles}"


@pytest.mark.parametrize("case", CASES, ids=lambda c: c["id"])
def test_answer(case):
    answer = plain(run(case)["answer"])

    if case["refuse"]:
        assert "could not find this in the document" in answer, answer
        return

    assert "could not find this in the document" not in answer, "refused an answerable question"
    missing = [group for group in case["must_include"] if not any(word in answer for word in group)]
    assert not missing, f"missing {missing} in: {answer}"
