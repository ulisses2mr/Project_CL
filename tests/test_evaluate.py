"""Synthetic checks for the shared evaluation harness (Task 0.3).

Run with either:
    uv run tests/test_evaluate.py
    uv run -m pytest tests/
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluate import (
    evaluate,
    load_results,
    save_results,
    substring_match,
    token_recall,
)

FR, CR = "Fact Retrieval", "Complex Reasoning"

# One record per outcome: correct, hallucination, abstention.
SYNTHETIC = [
    {
        "id": "c",
        "question": "Most common skin cancer?",
        "answer": "Basal cell carcinoma",
        "question_type": FR,
        "prediction": "The most common one is BASAL CELL CARCINOMA (BCC).",
    },
    {
        "id": "h",
        "question": "Primary risk factor for BCC?",
        "answer": "UV radiation",
        "question_type": FR,
        "prediction": "Smoking is the primary risk factor.",
    },
    {
        "id": "a",
        "question": "Why does X imply Y?",
        "answer": "Because of Z",
        "question_type": CR,
        "prediction": None,
    },
]


def close(a: float, b: float) -> bool:
    return abs(a - b) < 1e-9


def test_overall():
    m = evaluate(SYNTHETIC)["overall"]
    assert m["n"] == 3
    assert close(m["accuracy"], 1 / 3)
    assert close(m["hallucination_rate"], 1 / 3)
    assert close(m["abstention_rate"], 1 / 3)
    assert close(m["coverage"], 2 / 3)
    assert close(m["accuracy_answered"], 1 / 2)  # 1 correct out of 2 answered
    assert close(m["accuracy"] + m["hallucination_rate"] + m["abstention_rate"], 1.0)


def test_by_type():
    bt = evaluate(SYNTHETIC)["by_type"]
    assert set(bt) == {FR, CR}
    assert (
        bt[FR]["n"] == 2
        and close(bt[FR]["accuracy"], 0.5)
        and close(bt[FR]["hallucination_rate"], 0.5)
    )
    assert bt[FR]["abstention_rate"] == 0.0
    # An abstention must never count as a hallucination
    assert (
        bt[CR]["n"] == 1
        and bt[CR]["abstention_rate"] == 1.0
        and bt[CR]["hallucination_rate"] == 0.0
    )
    assert bt[CR]["accuracy_answered"] == 0.0  # no division by zero


def test_matching_details():
    assert substring_match(
        "basal cell carcinoma is it", "Basal cell carcinoma."
    )  # trailing '.' ignored
    assert substring_match("a  b\n c", "A B C")  # whitespace normalised
    assert not substring_match("anything", "")
    assert not substring_match(
        "", "x"
    )  # empty (non-null) prediction is a hallucination
    assert token_recall("UV light exposure", "UV radiation exposure") == 2 / 3


def test_token_recall_matcher():
    recs = [
        {
            "answer": "Basal cell carcinoma (BCC) is the most common type of skin cancer.",
            "question_type": FR,
            "prediction": "Basal cell carcinoma is the most common skin cancer.",
        }
    ]
    assert evaluate(recs, "substring")["overall"]["n_hallucination"] == 1
    assert evaluate(recs, "token_recall")["overall"]["n_correct"] == 1


def test_save_roundtrip():
    with tempfile.TemporaryDirectory() as d:
        path = save_results(SYNTHETIC, evaluate(SYNTHETIC), Path(d) / "sub" / "r.json")
        recs, metrics = load_results(path)
        assert recs == SYNTHETIC
        assert metrics["overall"]["n"] == 3
        json.loads(path.read_text())  # valid JSON


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS {name}")
    print("All evaluation-harness checks passed.")
