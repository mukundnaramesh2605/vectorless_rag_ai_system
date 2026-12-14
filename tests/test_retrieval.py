import pytest

import rag_pipeline
import retrieval
from retrieval import parse_node_ids

IDS = set(range(40))


@pytest.mark.parametrize("reply, expected", [
    ("Node ID: 3\nReason: x\nNode ID: 5", [3, 5]),
    ("**Node ID:** 3\n**Node ID**: 5", [3, 5]),
    ("node id 3, then NODE ID: 5", [3, 5]),
    ("Node ID: 10", [10]),
    ("Node ID: 9\nNode ID: 9", [9]),
    ("Node ID: 99\nNode ID: 2", [2]),
    ("Node ID: 1\nNode ID: 2\nNode ID: 3", [1, 2]),
    ("Node IDs: 3, 5", [3, 5]),
    ("Node IDs: 3 and 5", [3, 5]),
    ("NONE", []),
    ("", []),
])
def test_parse_node_ids(reply, expected):
    assert parse_node_ids(reply, IDS) == expected


@pytest.mark.xfail(reason="known limit: a node the model rejects by ID is still read")
def test_rejected_node_is_ignored():
    assert parse_node_ids("Node ID: 4 is NOT relevant.\nNode ID: 2", IDS) == [2, ]


def test_no_relevant_section_means_no_answer_call(monkeypatch):
    tree = [{"node_id": 0, "title": "t", "page": 1, "metadata": "m", "raw_content": "c"}]
    monkeypatch.setattr(rag_pipeline, "build_index", lambda path: tree)
    monkeypatch.setattr(retrieval, "ask", lambda prompt: "NONE")

    result = rag_pipeline.run_vectorless_rag("x.pdf", "q")

    # The autouse fixture fails the test if generate_answer calls the model
    assert result["answer"] == rag_pipeline.NOT_FOUND
    assert result["nodes"] == []


@pytest.mark.parametrize("query", ["{braces} {0}", "é ñ 漢字 🙂", "x" * 20000])
def test_odd_queries_reach_the_model_intact(monkeypatch, query):
    seen = []
    monkeypatch.setattr(retrieval, "ask", lambda prompt: seen.append(prompt) or "NONE")
    retrieval.retrieve_relevant_nodes(query, [])
    assert query in seen[0]
