"""Offline tests of claim_support.py (fake models): python -m pytest graphrag_bench/tests"""

import sys
from pathlib import Path

import networkx as nx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from graphrag_bench.claim_support import (
    Verifier,
    label,
    make_hypothesis,
    match_nodes,
    verify_records,
)
from graphrag_bench.graphrag import Backend

TEXT = {
    "c1": "CLL cells express CD20, CD200 and LEF1.",
    "c2": "CD20 binds to rituximab.",
    "c3": "Mantle cell lymphoma has cyclin D1.",
}


def verifier(support, contradiction, dense=("c3",)):
    G = nx.MultiDiGraph()
    for h, r, t, c in (
        ("chronic lymphocytic leukemia", "has", "cd20", "c1"),
        ("cd20", "binds to", "rituximab", "c2"),
        ("mantle cell lymphoma", "has", "cyclin d1", "c3"),
    ):
        G.add_edge(h, t, key=r, relation=r, head=h, tail=t, chunks=[c])
    cross = Backend(None, None, None, lambda q, texts: [len(t) for t in texts])
    return Verifier(
        G.to_undirected(as_view=True),
        TEXT,
        cross,
        lambda d, c: np.array([support.get(x, 0.0) for x in d]),
        lambda d, c: np.array([contradiction.get(x, 0.0) for x in d]),
        lambda claim, k: list(dense)[:k],
    )


def test_match_nodes_invents_nothing():
    nodes = {"cd20", "chronic lymphocytic leukemia"}
    assert match_nodes("CD20 in chronic lymphocytic leukemia.", nodes) == [
        "chronic lymphocytic leukemia",
        "cd20",
    ]
    assert match_nodes("CD19 and CD23 appear", nodes) == []


def test_labels():
    q, c = "Which markers does CLL have?", "CD20 is found on the surface of CLL cells."
    r = verifier({TEXT["c1"]: 0.9}, {TEXT["c2"]: 0.9}).check(q, c)
    assert (
        label(r) == "supported" and r["contradiction"] is None
    )  # support wins over contradiction
    assert set(r["graph_chunks"]) == {"c1", "c2"} and r["dense_chunks"] == ["c3"]
    assert label(verifier({}, {TEXT["c2"]: 0.9}).check(q, c)) == "contradicted"
    assert label(verifier({}, {}).check(q, c)) == "unverifiable"


def test_claim_without_graph_node_uses_dense():
    r = verifier({TEXT["c3"]: 0.8}, {}).check(
        "q?", "An unrelated statement with no node in it."
    )
    assert r["support_graph"] is None and label(r) == "supported"


def test_short_claims_get_the_question():
    assert (
        make_hypothesis("Which markers?", "CD20 and LEF1.")
        == "Which markers? CD20 and LEF1."
    )


def test_verify_records_is_resumable(tmp_path):
    recs = [
        {
            "id": "a",
            "question": "q?",
            "prediction": "CD20 is found on CLL cells. It binds to rituximab too.",
        },
        {"id": "b", "question": "q?", "prediction": ""},
    ]
    path = tmp_path / "c.jsonl"
    rows = verify_records(recs, verifier({}, {}), path)
    assert len(rows["a"]["claims"]) == 2 and rows["b"]["claims"] == []
    before = path.read_text()
    verify_records(recs, verifier({}, {}), path)
    assert path.read_text() == before
