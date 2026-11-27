"""Task 1.6 — summarise Phase 1 results for Checkpoint 1.

    uv run src/report_phase1.py            # writes outputs/phase1/phase1_summary.md

Reads zero_shot_results.json and few_shot_results.json, re-computes metrics
with the shared harness and writes a Markdown summary: metric tables (overall,
Fact Retrieval, Complex Reasoning) under both matchers, zero- vs few-shot
deltas, inference time, and sample hallucinations to annotate by hand.
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import ANSWER_FIELD, PHASE1_DIR, QUESTION_FIELD, RANDOM_SEED, TYPE_FIELD
from src.evaluate import evaluate_all, load_results, outcome

SETUPS = ("zero_shot", "few_shot")


def table(metrics_by_setup: dict, matcher: str) -> str:
    lines = [
        "| Setup | Subset | n | Accuracy | Hallucination | Abstention |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for setup, mm in metrics_by_setup.items():
        m = mm[matcher]
        rows = [("Overall", m["overall"])] + list(m["by_type"].items())
        for name, r in rows:
            lines.append(
                f"| {setup} | {name} | {r['n']} | {r['accuracy']:.3f} | "
                f"{r['hallucination_rate']:.3f} | {r['abstention_rate']:.3f} |"
            )
    return "\n".join(lines)


def deltas(metrics_by_setup: dict, matcher: str) -> str:
    if set(SETUPS) - set(metrics_by_setup):
        return "_Need both setups for a comparison._"
    z, f = metrics_by_setup["zero_shot"][matcher], metrics_by_setup["few_shot"][matcher]
    lines = [
        "| Subset | Δ Accuracy (few − zero) | Δ Hallucination (few − zero) |",
        "| --- | ---: | ---: |",
    ]
    subsets = [("Overall", z["overall"], f["overall"])] + [
        (t, z["by_type"][t], f["by_type"][t]) for t in z["by_type"] if t in f["by_type"]
    ]
    for name, a, b in subsets:
        lines.append(
            f"| {name} | {b['accuracy'] - a['accuracy']:+.3f} | "
            f"{b['hallucination_rate'] - a['hallucination_rate']:+.3f} |"
        )
    return "\n".join(lines)


def hallucination_examples(records: list[dict], n: int) -> str:
    # Use the lenient matcher so examples are clear-cut hallucinations, not phrasing mismatches
    halls = [r for r in records if outcome(r, "token_recall") == "hallucination"]
    rng = random.Random(RANDOM_SEED)
    sample = rng.sample(halls, min(n, len(halls)))
    out = []
    for i, r in enumerate(sample, 1):
        out.append(
            f"{i}. **[{r[TYPE_FIELD]}]** {r[QUESTION_FIELD]}\n"
            f"   - Gold: {r[ANSWER_FIELD]}\n"
            f"   - Prediction: {r['prediction']}\n"
            f"   - Mean log-prob: {r['mean_logprob']:.3f}\n"
            f"   - Pattern: _TODO (e.g. wrong drug/gene, over-generalisation, fabricated statistic)_"
        )
    return "\n".join(out) or "_No hallucinations under the lenient matcher._"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dir", type=Path, default=PHASE1_DIR)
    p.add_argument("--suffix", default="", help="e.g. _smoke or _limit20 for test runs")
    p.add_argument("--examples", type=int, default=5)
    args = p.parse_args()

    recs_by_setup, metrics_by_setup = {}, {}
    for s in SETUPS:
        path = args.dir / f"{s}_results{args.suffix}.json"
        if path.exists():
            recs, _ = load_results(path)
            recs_by_setup[s] = recs
            metrics_by_setup[s] = evaluate_all(recs)
    if not recs_by_setup:
        sys.exit(f"No Phase 1 results found in {args.dir}")

    model = next(iter(recs_by_setup.values()))[0].get("model", "?")
    parts = [
        "# Phase 1 — Isolated LLM baseline (Checkpoint 1)",
        f"Model: `{model}` · greedy decoding · test split.",
        "Accuracy + Hallucination + Abstention = 1. Phase 1 never abstains.",
        "## Primary metric — strict substring match (plan definition)",
        table(metrics_by_setup, "substring"),
        "## Secondary metric — lenient token recall ≥ 0.5",
        "Gold answers are full sentences, so strict substring match under-counts correct answers; "
        "this matcher shows how sensitive the conclusions are to the scorer.",
        table(metrics_by_setup, "token_recall"),
        "## Zero-shot vs few-shot",
        "Strict substring:",
        deltas(metrics_by_setup, "substring"),
        "Token recall:",
        deltas(metrics_by_setup, "token_recall"),
        "## Inference time",
        "\n".join(
            f"- {s}: {sum(r['inference_time_s'] for r in rs) / len(rs):.2f} s/question "
            f"(mean {sum(r['num_tokens'] for r in rs) / len(rs):.0f} generated tokens), "
            f"total {sum(r['inference_time_s'] for r in rs) / 60:.1f} min"
            for s, rs in recs_by_setup.items()
        ),
    ]
    for s, rs in recs_by_setup.items():
        parts += [
            f"## Sample hallucinations — {s}",
            hallucination_examples(rs, args.examples),
        ]
    parts += [
        "## Observed failure patterns",
        "- _TODO after reading the examples above_",
    ]

    out = args.dir / f"phase1_summary{args.suffix}.md"
    out.write_text("\n\n".join(parts) + "\n", encoding="utf-8")
    print(out.read_text(encoding="utf-8"))
    print(f"\nWritten to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
