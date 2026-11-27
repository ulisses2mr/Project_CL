"""Checks for option-letter scoring, record building and accuracy metrics.

No model download and no network: score_choices is exercised with a fake
tokenizer/model whose logits are known, so the expected probabilities can be
computed by hand.

    uv run qwen_medmcqa/tests/test_scoring.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from qwen_medmcqa import models  # noqa: E402
from qwen_medmcqa.scoring import (  # noqa: E402
    build_record,
    evaluate,
    format_metrics,
    predicted_index,
    summarise,
)


def question(qid: str = "q1", *, gold: int = 1, subject: str = "Medicine") -> dict:
    return {
        "id": qid,
        "question": "Which drug is first-line?",
        "opa": "Drug A",
        "opb": "Drug B",
        "opc": "Drug C",
        "opd": "Drug D",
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


def close(a: float, b: float) -> bool:
    return abs(a - b) < 1e-9


def test_predicted_index_picks_argmax():
    assert predicted_index([0.1, 0.5, 0.2, 0.2]) == 1
    assert predicted_index([0.7, 0.1, 0.1, 0.1]) == 0


def test_build_record_computes_gold_and_correctness():
    record = question(gold=2)
    out = build_record(
        record,
        scores([0.4, 0.3, 0.2, 0.1]),
        setup="zero_shot",
        model_id="fake/model",
        inference_time_s=1.23456,
    )
    assert out["prediction"] == "A"
    assert out["predicted_index"] == 0
    assert out["predicted_answer"] == "Drug A"
    assert out["gold_index"] == 2
    assert out["gold_answer"] == "Drug C"
    assert out["correct"] is False
    assert close(out["confidence"], 0.4)
    assert out["setup"] == "zero_shot" and out["model"] == "fake/model"
    assert out["inference_time_s"] == 1.235
    assert out["option_probs"] == [0.4, 0.3, 0.2, 0.1]


def test_build_record_merges_extra_fields():
    out = build_record(
        question(),
        scores([0.1, 0.7, 0.1, 0.1]),
        setup="few_shot",
        model_id="fake",
        inference_time_s=0.0,
        extra={"few_shot_ids": ["d1", "d2"]},
    )
    assert out["correct"] is True
    assert out["few_shot_ids"] == ["d1", "d2"]


def test_evaluate_overall_and_by_subject():
    records = [
        build_record(
            question("a", gold=1, subject="Medicine"),
            scores([0.1, 0.7, 0.1, 0.1]),
            setup="zero_shot",
            model_id="m",
            inference_time_s=1.0,
        ),
        build_record(
            question("b", gold=0, subject="Medicine"),
            scores([0.1, 0.7, 0.1, 0.1]),
            setup="zero_shot",
            model_id="m",
            inference_time_s=1.0,
        ),
        build_record(
            question("c", gold=2, subject="Surgery"),
            scores([0.1, 0.1, 0.7, 0.1]),
            setup="zero_shot",
            model_id="m",
            inference_time_s=2.0,
        ),
    ]
    metrics = evaluate(records)
    assert metrics["n"] == 3 and metrics["n_correct"] == 2
    assert close(metrics["accuracy"], 2 / 3)
    assert close(metrics["mean_confidence"], 0.7)
    assert metrics["by_subject"]["Medicine"]["n"] == 2
    assert close(metrics["by_subject"]["Medicine"]["accuracy"], 0.5)
    assert metrics["by_subject"]["Surgery"]["accuracy"] == 1.0
    assert "Medicine" in format_metrics(metrics, top_subjects=10)

    summary = summarise(records, setup="zero_shot", model_id="m")
    assert summary["setup"] == "zero_shot" and summary["model"] == "m"
    assert close(summary["mean_inference_time_s"], 4 / 3)


def test_score_choices_math_with_fake_logits():
    class FakeInputs(dict):
        def to(self, _device):
            return self

    class FakeTokenizer:
        def apply_chat_template(self, messages, tokenize, add_generation_prompt):
            return "rendered prompt"

        def __call__(self, text, return_tensors, add_special_tokens):
            return FakeInputs(input_ids=torch.zeros((1, 3), dtype=torch.long))

    class FakeModel:
        device = "cpu"

        def __call__(self, **_inputs):
            logits = torch.full((1, 3, 20), -10.0)
            for token_id, value in (
                (10, 2.0),
                (11, 2.0),
                (12, 1.0),
                (13, 1.0),
                (14, 0.0),
                (15, 0.0),
                (16, -1.0),
                (17, -1.0),
            ):
                logits[0, -1, token_id] = value
            return SimpleNamespace(logits=logits)

    letter_ids = ((10, 11), (12, 13), (14, 15), (16, 17))
    with (
        mock.patch.object(
            models, "load_model", return_value=(FakeTokenizer(), FakeModel())
        ),
        mock.patch.object(models, "_letter_token_ids", return_value=letter_ids),
    ):
        result = models.score_choices([{"role": "user", "content": "q"}], "fake")

    log2 = math.log(2.0)
    raw = [2.0 + log2, 1.0 + log2, 0.0 + log2, -1.0 + log2]
    top = max(raw)
    denominator = sum(math.exp(value - top) for value in raw)
    expected_confidence = math.exp(raw[0] - top) / denominator

    assert predicted_index(result["option_probs"]) == 0
    assert math.isclose(sum(result["option_probs"]), 1.0, abs_tol=1e-6)
    assert math.isclose(result["confidence"], expected_confidence, abs_tol=1e-6)
    assert (
        result["option_probs"][0]
        > result["option_probs"][1]
        > result["option_probs"][2]
    )
    # Both token variants ("A" and " A") contribute to the letter's probability mass.
    assert math.isclose(
        result["option_logprobs"][0], math.log(expected_confidence), abs_tol=1e-6
    )


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS {name}")
    print("All scoring checks passed.")
