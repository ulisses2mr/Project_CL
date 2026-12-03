"""Scoring and metrics for MedMCQA letter predictions.

Because every question is four-way multiple choice, the model is never asked to
free-generate an answer. We compare the next-token probabilities of the four
option letters (A/B/C/D) and take the argmax, as recommended in load_new.md.
That yields a prediction, a confidence and a full probability vector that a
later abstention/calibration phase can threshold.

Prediction records keep ``prediction`` as the letter string, so results files
are easy to read, plus indices, option probabilities and the per-question
metadata from MedMCQA.

Why this file matters: every number reported in the project (isolated LLM vs
Wikidata RAG vs GraphRAG, Instruct vs medical model) is produced here. A silent
scoring error would invalidate every comparison without raising anything, so
the checks and the uncertainty-aware metrics below are part of the experiment's
validity, not extras. Everything added on top of plain accuracy is additive:
existing keys and result files keep working.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

from qwen_medmcqa.config import GOLD_FIELD, ID_FIELD, LETTERS, SUBJECT_FIELD
from qwen_medmcqa.prompts import option_texts

# Coverage levels for the coverage-vs-accuracy curve. Coverage = fraction of
# questions the system still answers; the rest are abstained on, lowest
# confidence first. This is exactly the trade-off the abstention gate in the
# project proposal (RQ2) is evaluated on.
COVERAGE_LEVELS = (1.0, 0.9, 0.8, 0.7, 0.5, 0.25)

# Number of equal-width confidence bins for the Expected Calibration Error.
ECE_BINS = 10


# ----------------------------------------------------------------------------
# Predictions
# ----------------------------------------------------------------------------
def predicted_index(option_probs: list[float]) -> int:
    if len(option_probs) != len(LETTERS):
        raise ValueError(
            f"expected {len(LETTERS)} option probabilities, got {len(option_probs)}"
        )
    # Guard against corrupt probabilities. With NaN logits (possible in fp16 on
    # some GPUs), max() silently returns option A, so a broken run would look like
    # a valid but meaningless "always A" prediction. Failing loudly is safer.
    if any(math.isnan(p) for p in option_probs) or not math.isclose(
        sum(option_probs), 1.0, abs_tol=1e-3
    ):
        raise ValueError(f"invalid option probabilities: {option_probs}")
    return max(range(len(option_probs)), key=option_probs.__getitem__)


def build_record(
    record: dict,
    scores: dict,
    *,
    setup: str,
    model_id: str,
    inference_time_s: float,
    extra: dict | None = None,
) -> dict:
    """Merge a MedMCQA question with the model's letter probabilities."""
    option_probs = [float(p) for p in scores["option_probs"]]
    option_logprobs = [float(p) for p in scores["option_logprobs"]]
    pred = predicted_index(option_probs)
    gold = int(record[GOLD_FIELD])
    options = option_texts(record)
    out = {
        **record,
        "prediction": LETTERS[pred],
        "predicted_index": pred,
        "predicted_answer": options[pred],
        "gold_index": gold,
        "gold_answer": options[gold],
        "correct": pred == gold,
        "option_probs": option_probs,
        "option_logprobs": option_logprobs,
        "confidence": float(scores["confidence"]),
        "inference_time_s": round(float(inference_time_s), 3),
        "setup": setup,
        "model": model_id,
    }
    if extra:
        out.update(extra)
    return out


# ----------------------------------------------------------------------------
# Accuracy and its uncertainty
# ----------------------------------------------------------------------------
def _rates(records: list[dict]) -> dict:
    n = len(records)
    n_correct = sum(int(bool(r["correct"])) for r in records)
    confidences = [float(r["confidence"]) for r in records]
    return {
        "n": n,
        "n_correct": n_correct,
        "accuracy": n_correct / n if n else 0.0,
        "mean_confidence": sum(confidences) / n if n else 0.0,
    }


def wilson_interval(n_correct: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson confidence interval for an accuracy.

    Why it matters: on a test set of a few hundred questions, a 2-3 point
    accuracy gap between two setups can be pure sampling noise. Reporting the
    interval stops the report from claiming improvements that are not
    statistically distinguishable. Wilson is preferred over the naive normal
    interval because it stays inside [0, 1] and behaves for small n.
    """
    if n == 0:
        return 0.0, 0.0
    p = n_correct / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def compare_paired(records_a: list[dict], records_b: list[dict]) -> dict:
    """Exact McNemar test: is setup B's accuracy different from setup A's?

    Why it matters: both setups answer the *same* questions, so the right test
    is paired. Only questions where exactly one setup is correct carry
    information; this is far more powerful than comparing two accuracy
    intervals and is the correct way to claim "RAG beats the isolated LLM".
    Records are matched on ID_FIELD, so the splits must be the same.
    """
    a = {r[ID_FIELD]: bool(r["correct"]) for r in records_a}
    b = {r[ID_FIELD]: bool(r["correct"]) for r in records_b}
    common = a.keys() & b.keys()
    if not common:
        raise ValueError("no common question ids: are both runs on the same split?")
    a_only = sum(1 for i in common if a[i] and not b[i])  # A right, B wrong
    b_only = sum(1 for i in common if b[i] and not a[i])  # B right, A wrong
    n_disc = a_only + b_only
    if n_disc == 0:
        p_value = 1.0
    else:
        k = min(a_only, b_only)
        tail = sum(math.comb(n_disc, i) for i in range(k + 1)) / 2**n_disc
        p_value = min(1.0, 2 * tail)  # two-sided exact binomial
    n = len(common)
    return {
        "n_common": n,
        "accuracy_a": sum(a[i] for i in common) / n,
        "accuracy_b": sum(b[i] for i in common) / n,
        "a_only_correct": a_only,
        "b_only_correct": b_only,
        "p_value": p_value,
    }


# ----------------------------------------------------------------------------
# Confidence quality (feeds the abstention phase)
# ----------------------------------------------------------------------------
def auroc(scores: list[float], labels: list[bool]) -> float | None:
    """AUROC of ``scores`` for predicting ``labels`` (rank-based, ties averaged).

    Applied to (confidence, correct) it answers: if I pick one right and one
    wrong answer at random, how often is the right one more confident? 0.5 means
    the confidence carries no information; 1.0 means it separates right from
    wrong perfectly. This is the headline metric for comparing the confidence
    estimators in RQ2 (log-probability, GPC, semantic entropy, hybrid). Returns
    None when it is undefined (all answers right, or all wrong).
    """
    n = len(scores)
    n_pos = sum(labels)
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    order = sorted(range(n), key=scores.__getitem__)
    ranks = [0.0] * n
    i = 0
    while i < n:  # average the ranks of tied scores
        j = i
        while j + 1 < n and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        avg_rank = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    rank_sum_pos = sum(ranks[i] for i in range(n) if labels[i])
    return (rank_sum_pos - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def expected_calibration_error(
    confidences: list[float], correct: list[bool], bins: int = ECE_BINS
) -> float:
    """Average gap between stated confidence and actual accuracy, per bin.

    Why it matters: an abstention threshold only makes sense if "0.9 confident"
    really means "right about 90% of the time". A small model that answers
    wrongly with p=0.99 (as seen in the preview runs) has a large ECE, which
    would justify a calibration step before thresholding. Lower is better.
    """
    n = len(confidences)
    if n == 0:
        return 0.0
    totals = [0] * bins
    conf_sums = [0.0] * bins
    hits = [0] * bins
    for conf, ok in zip(confidences, correct):
        b = min(int(conf * bins), bins - 1)
        totals[b] += 1
        conf_sums[b] += conf
        hits[b] += int(ok)
    return sum(
        (totals[b] / n) * abs(hits[b] / totals[b] - conf_sums[b] / totals[b])
        for b in range(bins)
        if totals[b]
    )


def coverage_accuracy_curve(
    confidences: list[float],
    correct: list[bool],
    levels: tuple[float, ...] = COVERAGE_LEVELS,
) -> list[dict]:
    """Accuracy when only the most confident ``coverage`` fraction is answered.

    Why it matters: this is the quantity an abstention gate actually trades off.
    A useful confidence signal makes accuracy rise as coverage falls; a flat
    curve means abstaining does not help. It maps directly onto the proposal's
    accuracy-coverage evaluation (RQ2) and onto the choice of threshold tau.
    """
    n = len(confidences)
    if n == 0:
        return []
    order = sorted(range(n), key=lambda i: -confidences[i])  # most confident first
    curve = []
    for level in levels:
        k = max(1, math.ceil(level * n))
        top = order[:k]
        curve.append(
            {
                "coverage": level,
                "n": k,
                "accuracy": sum(correct[i] for i in top) / k,
            }
        )
    return curve


def calibration_metrics(records: list[dict]) -> dict:
    """AUROC, ECE and the coverage-accuracy curve for one run's confidences."""
    confidences = [float(r["confidence"]) for r in records]
    correct = [bool(r["correct"]) for r in records]
    return {
        "auroc": auroc(confidences, correct),
        "ece": expected_calibration_error(confidences, correct),
        "coverage_accuracy": coverage_accuracy_curve(confidences, correct),
    }


# ----------------------------------------------------------------------------
# Aggregation
# ----------------------------------------------------------------------------
def evaluate(records: list[dict]) -> dict:
    """Overall accuracy + per-subject breakdown (MedMCQA has 21 subjects)."""
    by_subject: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        by_subject[str(record.get(SUBJECT_FIELD, "unknown"))].append(record)
    overall = _rates(records)
    low, high = wilson_interval(overall["n_correct"], overall["n"])
    return {
        **overall,
        "accuracy_percent": round(overall["accuracy"] * 100, 2),
        # Added: uncertainty on the headline accuracy (see wilson_interval).
        "accuracy_ci95": [round(low, 4), round(high, 4)],
        # Added: quality of the confidence signal (see calibration_metrics).
        "calibration": calibration_metrics(records),
        # Per-subject numbers rest on small samples: treat them as descriptive,
        # not as evidence of a real difference between subjects.
        "by_subject": {
            subject: _rates(rs) for subject, rs in sorted(by_subject.items())
        },
    }


def summarise(records: list[dict], *, setup: str, model_id: str) -> dict:
    """evaluate() plus run-level metadata used by both phases."""
    metrics = evaluate(records)
    times = [float(r["inference_time_s"]) for r in records]
    metrics["setup"] = setup
    metrics["model"] = model_id
    metrics["mean_inference_time_s"] = sum(times) / len(times) if times else 0.0
    return metrics


# ----------------------------------------------------------------------------
# Persistence and display
# ----------------------------------------------------------------------------
def save_results(records: list[dict], metrics: dict, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Write to a temp file, then rename: a crash mid-write cannot leave a
    # truncated results file that later looks like a finished run.
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(
            {"metrics": metrics, "records": records}, ensure_ascii=False, indent=2
        ),
        encoding="utf-8",
    )
    tmp.replace(path)
    return path


def load_results(path: str | Path) -> tuple[list[dict], dict]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return data["records"], data.get("metrics", {})


def format_metrics(metrics: dict, *, top_subjects: int | None = None) -> str:
    head = f"{'subset':<24}{'n':>6}{'acc':>9}{'conf':>9}"
    lines = [
        f"[{metrics.get('model', '?')} | {metrics.get('setup', '?')}]",
        head,
        "-" * len(head),
        f"{'overall':<24}{metrics['n']:>6}{metrics['accuracy']:>9.3f}"
        f"{metrics['mean_confidence']:>9.3f}",
    ]
    subjects = sorted(
        metrics["by_subject"].items(),
        key=lambda kv: (-kv[1]["n"], kv[0]),
    )
    if top_subjects is not None:
        subjects = subjects[:top_subjects]
    for subject, m in subjects:
        lines.append(
            f"{subject[:23]:<24}{m['n']:>6}{m['accuracy']:>9.3f}{m['mean_confidence']:>9.3f}"
        )

    # The extra summary lines use .get() so result files written before these
    # metrics existed can still be formatted.
    ci = metrics.get("accuracy_ci95")
    if ci:
        lines.append(f"accuracy 95% CI: [{ci[0]:.3f}, {ci[1]:.3f}]")
    cal = metrics.get("calibration")
    if cal:
        auc = cal.get("auroc")
        lines.append(
            f"AUROC (confidence -> correct): {auc:.3f}"
            if auc is not None
            else "AUROC (confidence -> correct): n/a"
        )
        lines.append(f"ECE ({ECE_BINS} bins): {cal['ece']:.3f}")
        curve = "  ".join(
            f"{p['coverage']:.0%}:{p['accuracy']:.3f}" for p in cal["coverage_accuracy"]
        )
        lines.append(f"accuracy @ coverage  {curve}")
    return "\n".join(lines)
