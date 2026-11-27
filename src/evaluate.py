"""Shared evaluation harness (Task 0.3) — imported by every phase.

Metric definitions (per record):
  * abstention    -> prediction is None
  * correct       -> prediction is not None and contains the gold answer
  * hallucination -> prediction is not None and does NOT contain the gold answer

So correct + hallucination + abstention always sum to 1 (as rates over all
records), and an abstention is never counted as a hallucination.

Matching. The primary matcher is the one fixed in the plan: case-insensitive
substring match of the gold answer inside the prediction (after whitespace
normalisation and stripping trailing punctuation from the gold answer).
GraphRAG-Bench medical gold answers are full sentences (median ~100 chars), so
strict substring match is very conservative and will under-count correct
answers. A secondary, more lenient matcher ("token_recall": share of the gold
answer's content words that appear in the prediction >= 0.5) is provided so the
report can show how sensitive the conclusions are to the scorer. Both are
deliberate simplifications and must be acknowledged as such in the report.
"""

from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Callable, Iterable

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import ANSWER_FIELD, PREDICTION_FIELD, TYPE_FIELD

TOKEN_RECALL_THRESHOLD = 0.5

_STOPWORDS = frozenset(
    """a an the of in on at to for from by with and or but is are was were be been
    being it its this that these those as which who whom what when where how why
    can could may might will would should do does did has have had not no than
    such into over under about between through during their there they them he she
    his her our your we you i also more most other some any each both either""".split()
)


def _normalise(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def _content_tokens(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOPWORDS]


def substring_match(prediction: str, gold: str) -> bool:
    """Case-insensitive: does the prediction contain the gold answer?"""
    gold_n = _normalise(gold).rstrip(" .;:!?")
    if not gold_n:
        return False
    return gold_n in _normalise(prediction)


def token_recall(prediction: str, gold: str) -> float:
    """Fraction of the gold answer's distinct content words found in the prediction."""
    gold_toks = set(_content_tokens(gold))
    if not gold_toks:
        return 0.0
    pred_toks = set(_content_tokens(prediction))
    return len(gold_toks & pred_toks) / len(gold_toks)


def token_recall_match(prediction: str, gold: str) -> bool:
    return token_recall(prediction, gold) >= TOKEN_RECALL_THRESHOLD


MATCHERS: dict[str, Callable[[str, str], bool]] = {
    "substring": substring_match,
    "token_recall": token_recall_match,
}


def outcome(record: dict, matcher: str = "substring") -> str:
    """Classify one record as 'correct', 'hallucination' or 'abstention'."""
    pred = record.get(PREDICTION_FIELD)
    if pred is None:
        return "abstention"
    return (
        "correct"
        if MATCHERS[matcher](str(pred), str(record[ANSWER_FIELD]))
        else "hallucination"
    )


def _rates(outcomes: list[str]) -> dict:
    n = len(outcomes)
    n_correct = outcomes.count("correct")
    n_hall = outcomes.count("hallucination")
    n_abst = outcomes.count("abstention")
    n_answered = n_correct + n_hall
    return {
        "n": n,
        "n_correct": n_correct,
        "n_hallucination": n_hall,
        "n_abstention": n_abst,
        "accuracy": n_correct / n if n else 0.0,
        "hallucination_rate": n_hall / n if n else 0.0,
        "abstention_rate": n_abst / n if n else 0.0,
        "coverage": n_answered / n if n else 0.0,
        # Accuracy over answered questions only (Phase 4 accuracy–coverage curve)
        "accuracy_answered": n_correct / n_answered if n_answered else 0.0,
    }


def evaluate(records: Iterable[dict], matcher: str = "substring") -> dict:
    """Compute metrics overall and per question type.

    Returns {"matcher", "overall": {...}, "by_type": {type: {...}}}.
    """
    if matcher not in MATCHERS:
        raise ValueError(f"unknown matcher {matcher!r}; choose from {list(MATCHERS)}")
    records = list(records)
    all_outcomes: list[str] = []
    by_type: dict[str, list[str]] = defaultdict(list)
    for r in records:
        o = outcome(r, matcher)
        all_outcomes.append(o)
        by_type[str(r.get(TYPE_FIELD, "unknown"))].append(o)
    return {
        "matcher": matcher,
        "overall": _rates(all_outcomes),
        "by_type": {t: _rates(os_) for t, os_ in sorted(by_type.items())},
    }


def evaluate_all(records: Iterable[dict]) -> dict:
    """Metrics under every matcher, keyed by matcher name."""
    records = list(records)
    return {m: evaluate(records, m) for m in MATCHERS}


def save_results(records: list[dict], metrics: dict, path: str | Path) -> Path:
    """Write predictions and metrics to a single JSON file (used by every phase)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(
            {"metrics": metrics, "records": records}, f, ensure_ascii=False, indent=2
        )
    tmp.replace(path)
    return path


def load_results(path: str | Path) -> tuple[list[dict], dict]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return data["records"], data.get("metrics", {})


def format_metrics(metrics: dict) -> str:
    """Human-readable table of one evaluate() result."""
    rows = [("overall", metrics["overall"])] + list(metrics["by_type"].items())
    head = f"{'subset':<22}{'n':>5}{'acc':>8}{'hall':>8}{'abst':>8}{'acc|ans':>9}"
    lines = [f"[matcher={metrics['matcher']}]", head, "-" * len(head)]
    for name, m in rows:
        lines.append(
            f"{name:<22}{m['n']:>5}{m['accuracy']:>8.3f}{m['hallucination_rate']:>8.3f}"
            f"{m['abstention_rate']:>8.3f}{m['accuracy_answered']:>9.3f}"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="Re-evaluate a saved results file.")
    p.add_argument("path")
    args = p.parse_args()
    recs, _ = load_results(args.path)
    for m in evaluate_all(recs).values():
        print(format_metrics(m), "\n")
