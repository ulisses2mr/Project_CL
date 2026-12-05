"""Score result files with the calibrated veracity metrics and summarise them.

Every phase (zero-shot, few-shot, RAG, GraphRAG) saves one JSON file with a
list of records (or {"records": [...]}) holding at least ``id``,
``question_type``, ``answer`` (gold), ``evidence`` and ``prediction``. This
script adds the metric fields to each record (``*_scored.json`` next to the
input) and prints, overall and per question type:

- Accuracy        share of questions judged correct (veracity >= threshold)
- Hallucination   share answered but judged wrong (gold fact missing or contradicted)
- Unsupported content  share of answers with a claim not backed by gold + evidence
- Abstention      share with no answer / "I don't know"
- mean veracity, mean BioLORD cosine, claim support / coverage, unsupported
  claim rate, NLI contradiction rate (all with 95% CI)

With two or more files, setups are compared on the same questions: McNemar
exact test on correctness and Wilcoxon signed-rank test on veracity.

    python graphrag_bench/evaluate.py outputs/graphrag_bench/phase1/llama_3b_zero_shot.json
    python graphrag_bench/evaluate.py zs.json fs.json rag.json --markdown report.md
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from graphrag_bench.metrics import load_calibration, score_records

SUMMARY_FIELDS = (
    ("veracity", "veracity"),
    ("sim_biolord", "cosine BioLORD"),
    ("bertscore_f1", "BERTScore F1"),
    ("claim_support", "claim support"),
    ("claim_coverage", "claim coverage"),
    ("unsupported_rate", "unsupported claims"),
    ("nli_claim_min", "weakest claim (NLI)"),
)


def load_records(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return data.get("records", data) if isinstance(data, dict) else data


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def mean_ci(values: list[float]) -> str:
    v = np.array([x for x in values if x is not None], dtype=float)
    if len(v) == 0:
        return "–"
    h = 1.96 * v.std(ddof=1) / math.sqrt(len(v)) if len(v) > 1 else 0.0
    return f"{v.mean():.3f} ± {h:.3f}"


def summarise(records: list[dict]) -> dict:
    n = len(records)
    correct = sum(1 for r in records if r["correct"])
    halluc = sum(1 for r in records if r["hallucinated"])
    abst = sum(1 for r in records if r["abstained"])
    answered = [r for r in records if not r["abstained"]]
    out = {
        "n": n,
        "accuracy": (correct / n, *wilson(correct, n)),
        "hallucination_rate": (halluc / n, *wilson(halluc, n)),
        "abstention_rate": abst / n,
        "accuracy_embedding_only": sum(
            1 for r in answered if r["correct_embedding_only"]
        )
        / n,
        "contradiction_rate": sum(1 for r in answered if r["nli_contradiction"] >= 0.5)
        / n,
        "unsupported_rate_answers": sum(1 for r in answered if r["unsupported_content"])
        / n,
    }
    for field, _ in SUMMARY_FIELDS:
        out[field] = mean_ci([r[field] for r in answered])
    return out


def table(name: str, records: list[dict]) -> list[str]:
    groups = {"overall": records}
    for r in records:
        groups.setdefault(r.get("question_type", "?"), []).append(r)
    head = [
        "Subset",
        "n",
        "Accuracy [95% CI]",
        "Hallucination",
        "Unsupported content",
        "Abstention",
        "Contradiction",
        *[label for _, label in SUMMARY_FIELDS],
    ]
    lines = [
        f"### {name}",
        "",
        "| " + " | ".join(head) + " |",
        "|" + "---|" * len(head),
    ]
    for g, rs in groups.items():
        s = summarise(rs)
        a = s["accuracy"]
        lines.append(
            f"| {g} | {s['n']} | {a[0]:.1%} [{a[1]:.1%}, {a[2]:.1%}] | {s['hallucination_rate'][0]:.1%} | "
            f"{s['unsupported_rate_answers']:.1%} | "
            f"{s['abstention_rate']:.1%} | {s['contradiction_rate']:.1%} | "
            + " | ".join(s[f] for f, _ in SUMMARY_FIELDS)
            + " |"
        )
    return lines + [""]


def compare(names: list[str], scored: list[list[dict]]) -> list[str]:
    from scipy.stats import binomtest, wilcoxon

    lines = [
        "### Paired comparisons (same questions)",
        "",
        "| A → B | Δ accuracy | B right, A wrong | A right, B wrong | McNemar p | Δ veracity | Wilcoxon p |",
        "|---|---|---|---|---|---|---|",
    ]
    maps = [{r["id"]: r for r in rs} for rs in scored]
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            ids = sorted(set(maps[i]) & set(maps[j]))
            a, b = [maps[i][k] for k in ids], [maps[j][k] for k in ids]
            up = sum(1 for x, y in zip(a, b) if y["correct"] and not x["correct"])
            dn = sum(1 for x, y in zip(a, b) if x["correct"] and not y["correct"])
            p = binomtest(up, up + dn).pvalue if up + dn else 1.0
            va = np.array([x["veracity"] or 0.0 for x in a])
            vb = np.array([y["veracity"] or 0.0 for y in b])
            wp = wilcoxon(vb - va).pvalue if np.any(vb != va) else 1.0
            lines.append(
                f"| {names[i]} → {names[j]} | {(up - dn) / len(ids):+.1%} | {up} | {dn} | {p:.4f} | "
                f"{(vb - va).mean():+.3f} | {wp:.4f} |"
            )
    return lines + [""]


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--prediction-field", default="prediction")
    parser.add_argument(
        "--markdown", type=Path, default=None, help="also write the tables to this file"
    )
    parser.add_argument(
        "--recompute",
        action="store_true",
        help="recompute features even if *_scored.json exists",
    )
    args = parser.parse_args()

    calib = load_calibration()
    names, scored, lines = [], [], []
    for path in args.files:
        out = path.with_name(path.stem + "_scored.json")
        # reuse the features of an earlier scoring run (same predictions) and only re-apply the decisions
        src = out if out.exists() and not args.recompute else path
        records = score_records(
            load_records(src), prediction_field=args.prediction_field, calib=calib
        )
        out.write_text(
            json.dumps({"records": records}, ensure_ascii=False, indent=1),
            encoding="utf-8",
        )
        names.append(path.stem)
        scored.append(records)
        lines += table(path.stem, records)
    if len(scored) > 1:
        lines += compare(names, scored)
    text = "\n".join(lines)
    print(text)
    if args.markdown:
        args.markdown.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
