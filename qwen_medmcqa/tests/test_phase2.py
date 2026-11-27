"""Offline checks for the Qwen/MedMCQA Phase 2 Wikidata RAG pipeline.

Model generation, letter scoring, entity extraction and Wikidata HTTP are all
patched, so these tests are deterministic and do not need a GPU or network.

    uv run qwen_medmcqa/tests/test_phase2.py
"""

from __future__ import annotations

import json
import math
import sys
import tempfile
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qwen_medmcqa import phase2_wikidata as p2  # noqa: E402
from qwen_medmcqa.scoring import build_record  # noqa: E402
from src.wikidata_client import JsonCache  # noqa: E402


def record(i: int, *, subject: str = "Medicine", gold: int = 1) -> dict:
    return {
        "id": f"q{i}",
        "question": f"Question {i}?",
        "opa": f"Option A {i}",
        "opb": f"Option B {i}",
        "opc": f"Option C {i}",
        "opd": f"Option D {i}",
        "cop": gold,
        "choice_type": "single",
        "exp": None,
        "subject_name": subject,
        "topic_name": None,
    }


def scores(probs: list[float]) -> dict:
    return {
        "option_probs": probs,
        "option_logprobs": [math.log(p) for p in probs],
        "confidence": max(probs),
    }


B_SCORES = scores([0.1, 0.7, 0.1, 0.1])
CONTEXT = {
    "entities": ["pembrolizumab", "unknown thing"],
    "matched": [{"name": "pembrolizumab", "qid": "Q13896859", "num_triples": 2}],
    "unmatched": ["unknown thing"],
    "triples": [
        "pembrolizumab -- medical condition treated --> melanoma",
        "pembrolizumab -- P31 --> pharmaceutical drug",
    ],
}


def phase2_record(i: int, *, triples: int, gold: int = 1) -> dict:
    return build_record(
        record(i, gold=gold),
        B_SCORES,
        setup="wikidata_rag",
        model_id="fake-model",
        inference_time_s=1.0,
        extra={
            "retrieved_entities": [
                {"name": "pembrolizumab", "qid": "Q1", "num_triples": triples}
            ],
            "unmatched_entities": [],
            "num_triples": triples,
            "retrieval_failed": triples == 0,
            "retrieval_time_s": 2.0,
        },
    )


# ------------------------------------------------------------------ prompts
def test_rag_prompt_with_triples_caps_context():
    triples = [f"drug{i} -- treats --> disease{i}" for i in range(60)]
    messages = p2.build_rag_prompt(record(0), triples)
    assert [m["role"] for m in messages] == ["system", "user"]
    user = messages[1]["content"]
    assert "Knowledge triples:" in user and "Question 0?" in user
    assert (
        sum(1 for line in user.splitlines() if line.startswith("- "))
        == p2.TRIPLE_PROMPT_CAP
    )
    assert "drug39" in user and "drug40" not in user


def test_rag_prompt_without_triples_uses_fallback():
    user = p2.build_rag_prompt(record(0), [])[1]["content"]
    assert "No relevant structured knowledge was retrieved" in user
    assert "Knowledge triples:" not in user


# ------------------------------------------------------------------ entities
def test_extract_entities_uses_model_and_cleans_output():
    with mock.patch.object(
        p2, "generate_text", return_value='```json\n["EGFR", "gefitinib"]\n```'
    ) as generate:
        assert p2.extract_entities(
            "Which EGFR inhibitors treat NSCLC?", model_id="m"
        ) == [
            "EGFR",
            "gefitinib",
        ]
    messages = generate.call_args.args[0]
    assert messages[0]["role"] == "system"
    assert "JSON array" in messages[1]["content"]


# ------------------------------------------------------------------ retrieval
def test_retrieve_context_chains_search_and_fetch():
    def fake_search(name, **_kwargs):
        return {"pembrolizumab": "Q13896859"}.get(name)

    def fake_fetch(qid, *, label=None, **_kwargs):
        return [f"{label} -- medical condition treated --> melanoma"]

    with (
        mock.patch.object(
            p2, "extract_entities", return_value=["pembrolizumab", "unknown thing"]
        ),
        mock.patch.object(p2, "search_wikidata_entity", side_effect=fake_search),
        mock.patch.object(p2, "fetch_triples", side_effect=fake_fetch),
    ):
        context = p2.retrieve_context("What treats melanoma?", model_id="m", sleep_s=0)

    assert context["entities"] == ["pembrolizumab", "unknown thing"]
    assert context["matched"] == [
        {"name": "pembrolizumab", "qid": "Q13896859", "num_triples": 1}
    ]
    assert context["unmatched"] == ["unknown thing"]
    assert context["triples"] == [
        "pembrolizumab -- medical condition treated --> melanoma"
    ]


def test_retrieve_context_no_llm_uses_heuristic_entities():
    with (
        mock.patch.object(p2, "heuristic_entities", return_value=["melanoma"]),
        mock.patch.object(
            p2, "extract_entities", side_effect=AssertionError("LLM called")
        ),
        mock.patch.object(p2, "search_wikidata_entity", return_value="Q180664"),
        mock.patch.object(
            p2, "fetch_triples", return_value=["melanoma -- P31 --> disease"]
        ),
    ):
        context = p2.retrieve_context("melanoma?", model_id="m", sleep_s=0, no_llm=True)
    assert context["entities"] == ["melanoma"]
    assert context["triples"] == ["melanoma -- P31 --> disease"]


# ------------------------------------------------------------------ metrics / run
def test_summarise_reports_retrieval_diagnostics():
    records = [
        phase2_record("a", triples=4),
        phase2_record("b", triples=0, gold=0),
        phase2_record("c", triples=6),
    ]
    metrics = p2.summarise(records, model_id="fake-model")
    assert metrics["n"] == 3
    assert metrics["accuracy"] == 2 / 3
    assert metrics["retrieval_failure_rate"] == 1 / 3
    assert metrics["mean_triples"] == 10 / 3
    assert metrics["mean_triples_on_success"] == 5.0
    assert metrics["mean_retrieval_time_s"] == 2.0
    assert metrics["setup"] == "wikidata_rag" and metrics["model"] == "fake-model"
    assert "retrieval_stats" in metrics


def test_run_wikidata_rag_resumes_from_partial():
    records = [record(0), record(1)]
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "results.json"
        partial = out.with_suffix(".partial.jsonl")
        partial.write_text(
            json.dumps(phase2_record(0, triples=2)) + "\n", encoding="utf-8"
        )

        with (
            mock.patch.object(p2, "retrieve_context", return_value=CONTEXT) as retrieve,
            mock.patch.object(p2, "score_choices", return_value=B_SCORES),
        ):
            saved, metrics = p2.run_wikidata_rag(
                records,
                out,
                model_id="fake-model",
                sleep_s=0,
                caches=(JsonCache(Path(d) / "q.json"), JsonCache(Path(d) / "t.json")),
            )

        assert [r["prediction"] for r in saved] == ["B", "B"]
        assert retrieve.call_count == 1  # cached record was not retrieved again
        assert not partial.exists()
        payload = json.loads(out.read_text(encoding="utf-8"))
        assert len(payload["records"]) == 2
        assert payload["metrics"]["n"] == 2
        assert payload["metrics"]["mean_triples"] == 2.0  # 2 cached + 2 fresh
        assert metrics["retrieval_stats"]["search_calls"] >= 0


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS {name}")
    print("All Phase 2 checks passed.")
