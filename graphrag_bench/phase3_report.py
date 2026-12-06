git reset HEAD~ """Task 3.5: what evaluate.py does not give for Phase 3.

evaluate.py already scores every setup and prints overall + per-type tables and
overall paired tests. This adds, from the ``*_scored.json`` files it writes:

- RQ1: GraphRAG vs every other setup *per question_type* (is the gain larger on
  Complex Reasoning?): accuracy, McNemar exact p, mean veracity difference with a
  paired bootstrap 95% CI;
- GPC diagnostics: how often retrieval is empty, mean GPC for correct vs wrong
  answers, AUROC of GPC for "correct", accuracy per GPC band (a first look at
  RQ3 before Phase 4);
- success / failure examples against Phase 2 RAG, with the retrieved triples.

    python graphrag_bench/evaluate.py outputs/graphrag_bench/phase1/llama_3b_zero_shot.json \\
        outputs/graphrag_bench/phase1/llama_3b_few_shot.json outputs/graphrag_bench/phase2/llama_3b_rag.json \\
        outputs/graphrag_bench/phase3/llama_3b_graphrag.json
    python graphrag_bench/phase3_report.py --model llama_3b
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

OUT = ROOT / "outputs" / "graphrag_bench"
FILES = {
    "zero_shot": "phase1/{m}_zero_shot_scored.json",
    "few_shot": "phase1/{m}_few_shot_scored.json",
    "rag": "phase2/{m}_rag_scored.json",
    "graphrag": "phase3/{m}_graphrag_scored.json",
}
SEED = 42


def load(path: Path) -> dict[str, dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return {r["id"]: r for r in (data["records"] if isinstance(data, dict) else data)}


def ok(r: dict) -> bool:
    return bool(r.get("correct"))  # abstentions count as not correct, as in evaluate.py


def ver(r: dict) -> float:
    return float(r.get("veracity") or 0.0)


def paired(a: list[dict], b: list[dict]) -> dict:
    """b relative to a on the same questions."""
    from scipy.stats import binomtest

    up = sum(1 for x, y in zip(a, b) if ok(y) and not ok(x))
    dn = sum(1 for x, y in zip(a, b) if ok(x) and not ok(y))
    d = np.array([ver(y) - ver(x) for x, y in zip(a, b)])
    rng = np.random.default_rng(SEED)
    boots = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
    return {
        "n": len(a),
        "acc_a": np.mean([ok(x) for x in a]),
        "acc_b": np.mean([ok(y) for y in b]),
        "up": up,
        "down": dn,
        "p": binomtest(up, up + dn).pvalue if up + dn else 1.0,
        "dver": float(d.mean()),
        "lo": float(np.percentile(boots, 2.5)),
        "hi": float(np.percentile(boots, 97.5)),
    }


def per_type_table(base_name: str, base: dict, graph: dict) -> list[str]:
    ids = sorted(set(base) & set(graph))
    lines = [
        f"### GraphRAG vs {base_name}",
        "",
        f"| Type | n | Acc {base_name} | Acc GraphRAG | Δ acc | GraphRAG right, {base_name} wrong | "
        f"{base_name} right, GraphRAG wrong | McNemar p | Δ veracity [95% CI] |",
        "|" + "---|" * 9,
    ]
    groups = {"overall": ids}
    for i in ids:
        groups.setdefault(graph[i]["question_type"], []).append(i)
    for name, g in groups.items():
        s = paired([base[i] for i in g], [graph[i] for i in g])
        lines.append(
            f"| {name} | {s['n']} | {s['acc_a']:.1%} | {s['acc_b']:.1%} | {s['acc_b'] - s['acc_a']:+.1%} | "
            f"{s['up']} | {s['down']} | {s['p']:.4f} | {s['dver']:+.3f} [{s['lo']:+.3f}, {s['hi']:+.3f}] |"
        )
    return lines + [""]


def gpc_section(graph: dict) -> list[str]:
    from qwen_medmcqa.scoring import auroc

    rs = list(graph.values())
    empty = sum(1 for r in rs if not r["context"]["triples"])
    link = np.mean([r["n_linked"] / max(1, r["n_question_entities"]) for r in rs])
    lines = [
        "## GPC diagnostics",
        "",
        f"{len(rs)} questions; empty graph context for {empty} ({empty / len(rs):.1%}); mean share of question "
        f"entities linked to a node {link:.2f}; mean GPC {np.mean([r['gpc'] for r in rs]):.3f}.",
        "",
        "| Subset | n | mean GPC (correct) | mean GPC (wrong) | AUROC(GPC → correct) |",
        "|---|---|---|---|---|",
    ]
    groups = {"overall": rs}
    for r in rs:
        groups.setdefault(r["question_type"], []).append(r)
    for name, g in groups.items():
        y = [ok(r) for r in g]
        c = [r["gpc"] for r in g if ok(r)]
        w = [r["gpc"] for r in g if not ok(r)]
        a = auroc([r["gpc"] for r in g], y)
        lines.append(
            f"| {name} | {len(g)} | {np.mean(c) if c else float('nan'):.3f} | "
            f"{np.mean(w) if w else float('nan'):.3f} | {'n/a' if a is None else f'{a:.3f}'} |"
        )
    bands = [
        ("GPC = 0", lambda x: x == 0),
        ("0 < GPC < 0.5", lambda x: 0 < x < 0.5),
        ("0.5 <= GPC < 1", lambda x: 0.5 <= x < 1),
        ("GPC = 1", lambda x: x >= 1),
    ]
    lines += ["", "| GPC band | n | accuracy |", "|---|---|---|"]
    for name, f in bands:
        g = [r for r in rs if f(r["gpc"])]
        lines.append(
            f"| {name} | {len(g)} | {np.mean([ok(r) for r in g]):.1%} |"
            if g
            else f"| {name} | 0 | – |"
        )
    return lines + [""]


def clip(text: str, n: int = 260) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= n else text[: n - 1] + "…"


def examples(rag: dict, graph: dict, k_ok: int = 3, k_bad: int = 2) -> list[str]:
    ids = sorted(set(rag) & set(graph), key=lambda i: ver(graph[i]) - ver(rag[i]))
    wins = [i for i in reversed(ids) if ok(graph[i]) and not ok(rag[i])][:k_ok]
    fails = [i for i in ids if ok(rag[i]) and not ok(graph[i])][:k_bad]
    lines = ["## Examples (GraphRAG vs RAG)", ""]
    for title, sel in (
        ("Successes: GraphRAG correct, RAG wrong", wins),
        ("Failures: RAG correct, GraphRAG wrong", fails),
    ):
        lines += [f"### {title}", ""]
        for i in sel:
            g, r = graph[i], rag[i]
            trip = "; ".join(
                f"{t['head']} -[{t['relation']}]-> {t['tail']}"
                for t in g["context"]["triples"][:6]
            )
            lines += [
                f"**[{g['question_type']}]** {clip(g['question'])}",
                "",
                f"- gold: {clip(g['gold_answer'])}",
                f"- RAG ({ver(r):.2f}): {clip(r['prediction'])}",
                f"- GraphRAG ({ver(g):.2f}, GPC {g['gpc']:.2f}): {clip(g['prediction'])}",
                f"- graph facts: {clip(trip, 400) or '(none)'}",
                "",
            ]
        if not sel:
            lines += ["(none)", ""]
    return lines


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", default="llama_3b")
    parser.add_argument(
        "--graphrag-tag",
        default="graphrag",
        help="e.g. graphrag_src3 for the --source-chunks 3 run",
    )
    args = parser.parse_args()
    FILES["graphrag"] = f"phase3/{{m}}_{args.graphrag_tag}_scored.json"

    runs = {}
    for name, pattern in FILES.items():
        path = OUT / pattern.format(m=args.model)
        if path.exists():
            runs[name] = load(path)
        else:
            print(f"missing {path} (run evaluate.py on it first)")
    if "graphrag" not in runs:
        raise SystemExit(
            "no scored GraphRAG file: run phase3_graphrag.py run, then evaluate.py"
        )

    lines = [
        f"# Phase 3 results ({args.model}): GraphRAG vs the other setups",
        "",
        "RQ1: does the graph help more on Complex Reasoning? Compare the per-type rows below.",
        "",
    ]
    for name in ("rag", "few_shot", "zero_shot"):
        if name in runs:
            lines += per_type_table(name, runs[name], runs["graphrag"])
    lines += gpc_section(runs["graphrag"])
    if "rag" in runs:
        lines += examples(runs["rag"], runs["graphrag"])
    text = "\n".join(lines)
    path = OUT / "phase3" / f"summary_{args.model}_{args.graphrag_tag}.md"
    path.write_text(text, encoding="utf-8")
    print(text, f"\n-> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
