"""Task 2.8 — summarise Phase 2 (Wikidata RAG) results for Checkpoint 1.

    uv run src/report_phase2.py             # writes outputs/phase2/phase2_summary.md
    uv run src/report_phase2.py --suffix _dry_run --dir outputs/phase2/dry_run

Reads `wikidata_rag_results.json` (plus the Phase 1 files when they exist), then
writes a Markdown summary with:

* Answer Accuracy / Hallucination / Abstention, overall and per question type;
* retrieval diagnostics — 0-triple rate per type, mean triples (all / on success),
  mean matched entities;
* the Phase 1 → Phase 2 deltas (the RQ1 comparison);
* 3–5 examples where retrieval helped and 3–5 where it did not.
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import (
    ANSWER_FIELD,
    ID_FIELD,
    PHASE1_DIR,
    PHASE2_DIR,
    QUESTION_FIELD,
    RANDOM_SEED,
    TYPE_FIELD,
)
from src.evaluate import evaluate_all, load_results, outcome

PHASE1_SETUPS = ("zero_shot", "few_shot")
MATCHERS = ("substring", "token_recall")


def metric_table(every: dict, matcher: str, title: str) -> str:
    m = every[matcher]
    lines = [
        f"### {title} ({matcher})",
        "| Subset | n | Accuracy | Hallucination | Abstention | Accuracy on answered |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, r in [("Overall", m["overall"])] + list(m["by_type"].items()):
        lines.append(
            f"| {name} | {r['n']} | {r['accuracy']:.3f} | {r['hallucination_rate']:.3f} | "
            f"{r['abstention_rate']:.3f} | {r['accuracy_answered']:.3f} |"
        )
    return "\n".join(lines)


def retrieval_table(records: list[dict]) -> str:
    buckets: dict[str, dict] = {}
    for r in records:
        b = buckets.setdefault(
            r[TYPE_FIELD], {"n": 0, "failed": 0, "triples": 0, "ok_triples": 0, "ok": 0}
        )
        b["n"] += 1
        b["triples"] += r["num_triples"]
        if r["retrieval_failed"]:
            b["failed"] += 1
        else:
            b["ok"] += 1
            b["ok_triples"] += r["num_triples"]

    total = {
        "n": sum(b["n"] for b in buckets.values()),
        "failed": sum(b["failed"] for b in buckets.values()),
        "triples": sum(b["triples"] for b in buckets.values()),
        "ok_triples": sum(b["ok_triples"] for b in buckets.values()),
        "ok": sum(b["ok"] for b in buckets.values()),
    }
    lines = [
        "| Subset | n | 0-triple rate | Mean triples | Mean triples on success |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for name, b in [("Overall", total)] + sorted(buckets.items()):
        failed = b["failed"] / b["n"] if b["n"] else 0.0
        mean_all = b["triples"] / b["n"] if b["n"] else 0.0
        mean_ok = b["ok_triples"] / b["ok"] if b["ok"] else 0.0
        lines.append(
            f"| {name} | {b['n']} | {failed:.1%} | {mean_all:.1f} | {mean_ok:.1f} |"
        )
    return "\n".join(lines)


def phase1_deltas(
    records: list[dict], phase1: dict[str, list[dict]], matcher: str
) -> str:
    """Phase 2 vs each Phase 1 setup, matched by record id."""
    base = {r[ID_FIELD]: r for r in records}
    lines = [
        f"### Phase 2 − Phase 1 ({matcher})",
        "| Phase 1 setup | Subset | Δ Accuracy | Δ Hallucination |",
        "| --- | --- | ---: | ---: |",
    ]
    rows = 0
    for setup, recs in phase1.items():
        p1 = {r[ID_FIELD]: r for r in recs if r[ID_FIELD] in base}
        if not p1:
            continue
        pair = [
            {
                "gold": base[i][ANSWER_FIELD],
                "type": base[i][TYPE_FIELD],
                "a": outcome(base[i], matcher),
                "b": outcome(r, matcher),
            }
            for i, r in p1.items()
        ]
        for subset in ["Overall"] + sorted({p["type"] for p in pair}):
            sel = (
                pair
                if subset == "Overall"
                else [p for p in pair if p["type"] == subset]
            )
            n = len(sel)
            if not n:
                continue
            d_acc = (
                sum(p["a"] == "correct" for p in sel) / n
                - sum(p["b"] == "correct" for p in sel) / n
            )
            d_hall = (
                sum(p["a"] == "hallucination" for p in sel) / n
                - sum(p["b"] == "hallucination" for p in sel) / n
            )
            lines.append(f"| {setup} | {subset} | {d_acc:+.3f} | {d_hall:+.3f} |")
            rows += 1
    return (
        "\n".join(lines)
        if rows
        else "_No Phase 1 results yet — run `src/phase1_baseline.py` first._"
    )


def _entity_summary(record: dict) -> str:
    parts = [
        f"{m['name']} ({m['qid']}, {m['num_triples']} triples)"
        for m in record.get("retrieved_entities", [])
    ]
    if record.get("unmatched_entities"):
        parts.append("unmatched: " + ", ".join(record["unmatched_entities"]))
    return "; ".join(parts) or "none"


def _example(index: int, record: dict, phase1_record: dict | None, note: str) -> str:
    lines = [
        f"{index}. **[{record[TYPE_FIELD]}]** {record[QUESTION_FIELD]}",
        f"   - Entities: {_entity_summary(record)}",
        f"   - Gold: {record[ANSWER_FIELD]}",
    ]
    if phase1_record is not None:
        lines.append(f"   - Phase 1: {phase1_record['prediction']}")
    lines += [
        f"   - Phase 2 ({record['num_triples']} triples): {record['prediction']}",
        f"   - Mean log-prob: {record['mean_logprob']:.3f} · {note}",
    ]
    return "\n".join(lines)


def examples(
    records: list[dict], phase1: list[dict] | None, matcher: str, n: int
) -> tuple[str, str]:
    """Return (helped, not-helped) Markdown sections."""
    p1 = {r[ID_FIELD]: r for r in (phase1 or [])}
    rng = random.Random(RANDOM_SEED)

    if p1:
        helped = [
            r
            for r in records
            if r[ID_FIELD] in p1
            and not r["retrieval_failed"]  # triples were actually injected
            and outcome(p1[r[ID_FIELD]], matcher) == "hallucination"
            and outcome(r, matcher) == "correct"
        ]
        failed = [
            r
            for r in records
            if r[ID_FIELD] in p1
            and outcome(r, matcher) == "hallucination"
            and (
                r["retrieval_failed"] or outcome(p1[r[ID_FIELD]], matcher) == "correct"
            )
        ]
    else:
        helped = [
            r
            for r in records
            if not r["retrieval_failed"] and outcome(r, matcher) == "correct"
        ]
        failed = [
            r
            for r in records
            if r["retrieval_failed"] and outcome(r, matcher) == "hallucination"
        ]

    def block(pool: list[dict], note_for) -> str:
        sample = rng.sample(pool, min(n, len(pool)))
        if not sample:
            return "_None found._"
        return "\n\n".join(
            _example(i, r, p1.get(r[ID_FIELD]), note_for(r))
            for i, r in enumerate(sample, 1)
        )

    has_phase1 = bool(p1)

    def note_helped(r: dict) -> str:
        if has_phase1:
            return "retrieval helped (Phase 1 hallucinated, Phase 2 correct)"
        return "retrieval did not fail and the answer matched the gold"

    def note_failed(r: dict) -> str:
        return (
            "retrieval failed (0 triples)"
            if r["retrieval_failed"]
            else "retrieval did not prevent the hallucination"
        )

    return block(helped, note_helped), block(failed, note_failed)


def main() -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--dir", type=Path, default=PHASE2_DIR)
    p.add_argument("--phase1-dir", type=Path, default=PHASE1_DIR)
    p.add_argument("--suffix", default="", help="e.g. _smoke or _limit20 for test runs")
    p.add_argument("--examples", type=int, default=5)
    p.add_argument(
        "--matcher",
        default="token_recall",
        choices=MATCHERS,
        help="matcher used to pick the example sets",
    )
    args = p.parse_args()

    path = args.dir / f"wikidata_rag_results{args.suffix}.json"
    if not path.exists():
        sys.exit(
            f"Missing {path}. Run `uv run src/phase2_wikidata.py` first (Task 2.7)."
        )
    records, _ = load_results(path)
    every = evaluate_all(records)

    phase1: dict[str, list[dict]] = {}
    for setup in PHASE1_SETUPS:
        p1_path = args.phase1_dir / f"{setup}_results{args.suffix}.json"
        if p1_path.exists():
            phase1[setup], _ = load_results(p1_path)

    model = records[0].get("model", "?") if records else "?"
    deltas = (
        "\n\n".join(phase1_deltas(records, phase1, m) for m in MATCHERS)
        if phase1
        else phase1_deltas(records, phase1, "token_recall")
    )
    helped, failed = examples(
        records, phase1.get("zero_shot"), args.matcher, args.examples
    )

    parts = [
        "# Phase 2 — Wikidata RAG (Checkpoint 1)",
        f"Model: `{model}` · greedy decoding · test split · {len(records)} questions.",
        "Accuracy + Hallucination + Abstention = 1. Phase 2 does not abstain, so an "
        "unanswerable 0-triple question is answered from parametric knowledge (Task 2.6 fallback).",
        metric_table(every, "substring", "Primary metric — strict substring match"),
        metric_table(
            every, "token_recall", "Secondary metric — lenient token recall ≥ 0.5"
        ),
        "## Retrieval diagnostics (Task 2.8)",
        retrieval_table(records),
        f"- Mean matched entities per question: "
        f"{sum(len(r['retrieved_entities']) for r in records) / len(records):.2f} "
        f"(of up to 5 extracted); mean unmatched: "
        f"{sum(len(r['unmatched_entities']) for r in records) / len(records):.2f}",
        f"- Mean retrieval time: {sum(r['retrieval_time_s'] for r in records) / len(records):.2f}s  ·  "
        f"mean generation time: {sum(r['inference_time_s'] for r in records) / len(records):.2f}s "
        "per question",
        "## RQ1 — the gap this phase measures",
        deltas,
        "## Where retrieval helped (Task 2.8)",
        helped,
        "## Where it did not (Task 2.8)",
        failed,
        "## Observed patterns",
        "- _TODO after reading the examples above: name the recurring retrieval failure modes "
        "(abbreviations, guideline-only answers, literal-valued triples) and the hallucination "
        "patterns retrieval did not fix._",
    ]

    out = args.dir / f"phase2_summary{args.suffix}.md"
    out.write_text("\n\n".join(parts) + "\n", encoding="utf-8")
    print(out.read_text(encoding="utf-8"))
    print(f"\nWritten to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
