"""Phase 3: choose the GraphRAG variant on the calibration split (never on test).

Variants (greedy Llama 3B answers on the calibration split, scored by ``evaluate.py``):

- ``graphrag``         graph facts only (the Phase 3 design)
- ``graphrag_src3``    graph facts + the 3 source passages most cited by the facts
- ``graphrag_hybrid``  the Phase 2 RAG passages + the graph facts

The variant with the highest accuracy (Creative Generation excluded, as in all
tables) becomes the primary GraphRAG run: it gets the 10 samples per question
and enters Phase 4. The choice is written to ``phase3/primary_variant.json``;
RAG on the same calibration questions is printed as the reference.

    python graphrag_bench/phase3_select.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from graphrag_bench.phases import PHASE4_DIR, SKIP_TYPES, load_json  # noqa: E402
from graphrag_bench.uncertainty import PHASE3_DIR  # noqa: E402

VARIANTS = ("graphrag", "graphrag_src3", "graphrag_hybrid")
CHOICE_PATH = PHASE3_DIR / "primary_variant.json"


def accuracy(path: Path) -> tuple[float, int] | None:
    if not path.exists():
        return None
    rows = [r for r in load_json(path) if r["question_type"] not in SKIP_TYPES]
    return sum(1 for r in rows if r.get("correct")) / len(rows), len(rows)


def main() -> int:
    rag = accuracy(PHASE4_DIR / "llama_3b_rag_calibration_scored.json")
    print(f"RAG (calibration): {rag[0]:.1%} (n={rag[1]})" if rag else "RAG calibration not scored")
    res = {}
    for v in VARIANTS:
        a = accuracy(PHASE3_DIR / f"llama_3b_{v}_calibration_scored.json")
        if a:
            res[v] = a[0]
            print(f"{v} (calibration): {a[0]:.1%} (n={a[1]})")
    if not res:
        print("no scored calibration variant")
        return 1
    best = max(res, key=res.get)
    CHOICE_PATH.write_text(
        json.dumps({"variant": best, "calibration_accuracy": res, "rag_calibration_accuracy": rag[0] if rag else None},
                   indent=1),
        encoding="utf-8",
    )
    print(f"primary variant: {best}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
