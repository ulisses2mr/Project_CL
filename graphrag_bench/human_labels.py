"""Human labels for real model answers: sample, then validate and recalibrate.

The synthetic validation set (``calibrate.py``) only shows that the metrics
separate controlled variants; real answers differ (they add true detail, omit
parts, hedge). This script validates the metrics against human judgements of
real Phase 1/2 answers and recalibrates both decisions on them.

1. ``sample``  stratified sample of real answers (model x setup x question
   type; Creative Generation excluded) -> ``human_labels.csv`` with empty
   label columns. Metric scores are NOT written to the file, so labelling is
   blind.
2. Label each row (spreadsheet or editor):
   - ``label_correct``: ``correct`` (states the gold answer's key fact(s), no
     contradiction; extra detail is fine), ``partial`` (some of the gold facts,
     misses an essential part), ``wrong`` (gold fact missing, changed or
     contradicted).
   - ``label_unsupported``: ``yes`` if the answer makes a claim that the gold
     answer + evidence do not back (true or not), else ``no``.
3. ``report``  agreement of the metric decisions with the labels (accuracy,
   Cohen's kappa, AUROC) with grouped 5-fold cross-validation, then refits both
   decisions on all labels (``--apply`` writes the calibration used by
   ``evaluate.py``).

    python graphrag_bench/human_labels.py sample --models llama_3b --per-cell 20
    python graphrag_bench/human_labels.py report
    python graphrag_bench/human_labels.py report --apply
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from graphrag_bench.calibrate import (
    CORRECTNESS_FEATURES,
    LOWER_IS_BETTER,
    SUPPORT_FEATURE,
    SignConstrainedLogit,
    auroc,
    youden,
)
from graphrag_bench.metrics import (
    CALIBRATION_PATH,
    FEATURES,
    compute_features,
    load_calibration,
    veracity,
)

OUT = ROOT / "outputs" / "graphrag_bench"
LABELS_PATH = OUT / "metrics" / "human_labels.csv"
REPORT_PATH = OUT / "metrics" / "human_validation.md"
PHASE_FILE = {
    "zero_shot": "phase1/{m}_zero_shot.json",
    "few_shot": "phase1/{m}_few_shot.json",
    "rag": "phase2/{m}_rag.json",
}
TYPES = ("Fact Retrieval", "Complex Reasoning", "Contextual Summarize")
COLUMNS = [
    "key",
    "model",
    "setup",
    "question_type",
    "question",
    "gold_answer",
    "evidence",
    "prediction",
    "label_correct",
    "label_unsupported",
    "note",
]
SEED = 42


def load_records(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return data.get("records", data) if isinstance(data, dict) else data


def read_labels() -> list[dict]:
    if not LABELS_PATH.exists():
        return []
    with open(LABELS_PATH, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


# ----------------------------------------------------------------------------
# 1. Sample
# ----------------------------------------------------------------------------
def sample(models: list[str], per_cell: int) -> None:
    rows = read_labels()
    have = {r["key"] for r in rows}
    used_q = {r["key"].split("|")[0] for r in rows}
    rng = random.Random(SEED)
    new = []
    for m in models:
        for setup, pattern in PHASE_FILE.items():
            path = OUT / pattern.format(m=m)
            if not path.exists():
                print(f"skip {path} (not generated yet)")
                continue
            recs = [
                r
                for r in load_records(path)
                if r["question_type"] in TYPES and r.get("prediction")
            ]
            rng.shuffle(recs)
            # one answer per question across the whole sample, spread over the types
            quota = {
                t: round(per_cell * share) for t, share in zip(TYPES, (0.5, 0.3, 0.2))
            }
            for r in recs:
                if quota[r["question_type"]] <= 0 or r["id"] in used_q:
                    continue
                key = f"{r['id']}|{m}|{setup}"
                if key in have:
                    continue
                quota[r["question_type"]] -= 1
                used_q.add(r["id"])
                ev = r["evidence"]
                new.append(
                    {
                        "key": key,
                        "model": m,
                        "setup": setup,
                        "question_type": r["question_type"],
                        "question": r["question"],
                        "gold_answer": r["gold_answer"],
                        "evidence": ev
                        if isinstance(ev, str)
                        else json.dumps(ev, ensure_ascii=False),
                        "prediction": r["prediction"],
                        "label_correct": "",
                        "label_unsupported": "",
                        "note": "",
                    }
                )
    rng.shuffle(new)  # random order, so setups are not labelled in blocks
    rows = rows + new
    LABELS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(LABELS_PATH, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    print(f"{len(new)} new rows -> {LABELS_PATH} ({len(rows)} total)")


# ----------------------------------------------------------------------------
# 2. Validate + recalibrate
# ----------------------------------------------------------------------------
def kappa(a: np.ndarray, b: np.ndarray) -> float:
    po = np.mean(a == b)
    pe = np.mean(a) * np.mean(b) + np.mean(~a) * np.mean(~b)
    return float((po - pe) / (1 - pe)) if pe < 1 else 1.0


def agreement(y: np.ndarray, pred: np.ndarray, score: np.ndarray | None = None) -> dict:
    out = {
        "n": len(y),
        "positives": int(y.sum()),
        "accuracy": float(np.mean(y == pred)),
        "kappa": kappa(y, pred),
        "balanced_accuracy": float((np.mean(pred[y]) + np.mean(~pred[~y])) / 2)
        if 0 < y.sum() < len(y)
        else float("nan"),
        "rate_human": float(y.mean()),
        "rate_metric": float(pred.mean()),
    }
    if score is not None and 0 < y.sum() < len(y):
        out["auroc"] = auroc(y, score)
    return out


def grouped_folds(groups: list[str], k: int = 5) -> list[np.ndarray]:
    uniq = sorted(set(groups))
    random.Random(SEED).shuffle(uniq)
    fold_of = {g: i % k for i, g in enumerate(uniq)}
    return [np.array([fold_of[g] == i for g in groups]) for i in range(k)]


def fit_correctness(X: np.ndarray, y: np.ndarray) -> dict:
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler().fit(X)
    clf = SignConstrainedLogit(C=0.5, features=CORRECTNESS_FEATURES).fit(
        scaler.transform(X), y.astype(float)
    )
    p = clf.predict_proba(scaler.transform(X))[:, 1]
    return {
        "features": list(CORRECTNESS_FEATURES),
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
        "coef": clf.coef_[0].tolist(),
        "intercept": float(clf.intercept_[0]),
        "threshold": youden(y, p),
    }


def report(apply: bool, partial_as: str) -> None:
    labels = [r for r in read_labels() if r["label_correct"].strip()]
    if not labels:
        raise SystemExit(f"no labelled rows in {LABELS_PATH}")
    calib = load_calibration()
    recs = [{"answer": r["gold_answer"], "evidence": r["evidence"]} for r in labels]
    feats = compute_features(
        [r["prediction"] for r in labels],
        recs,
        claim_threshold=calib["claim_threshold"],
    )
    keep = [i for i, f in enumerate(feats) if not f["abstained"]]
    labels, feats = [labels[i] for i in keep], [feats[i] for i in keep]

    lab = [r["label_correct"].strip().lower() for r in labels]
    y_cor = np.array(
        [x == "correct" or (x == "partial" and partial_as == "correct") for x in lab]
    )
    y_sup = np.array(
        [r["label_unsupported"].strip().lower() != "yes" for r in labels]
    )  # True = supported
    X = np.array([[f[c] for c in CORRECTNESS_FEATURES] for f in feats])
    s_sup = np.array([f[SUPPORT_FEATURE] for f in feats])
    groups = [r["key"].split("|")[0] for r in labels]

    # metric as calibrated on the synthetic set
    v_syn = np.array([veracity(f, calib) for f in feats])
    syn_cor = agreement(y_cor, v_syn >= calib["correctness"]["threshold"], v_syn)
    syn_sup = agreement(y_sup, s_sup >= calib["support"]["threshold"], s_sup)
    emb = np.array([f["sim_biolord"] for f in feats])
    syn_emb = agreement(y_cor, emb >= calib["embedding_threshold"], emb)

    # recalibrated on human labels: grouped 5-fold CV (questions never in train and test)
    pred_cv, score_cv, sup_cv = (
        np.zeros(len(y_cor), bool),
        np.zeros(len(y_cor)),
        np.zeros(len(y_cor), bool),
    )
    emb_cv = np.zeros(len(y_cor), bool)
    for test in grouped_folds(groups):
        train = ~test
        head = fit_correctness(X[train], y_cor[train])
        p = np.array(
            [
                veracity({**feats[i], "abstained": False}, {"correctness": head})
                for i in np.where(test)[0]
            ]
        )
        score_cv[test], pred_cv[test] = p, p >= head["threshold"]
        sup_cv[test] = (
            s_sup[test] >= youden(y_sup[train], s_sup[train])
            if 0 < y_sup[train].sum() < train.sum()
            else s_sup[test] >= calib["support"]["threshold"]
        )
        emb_cv[test] = emb[test] >= youden(y_cor[train], emb[train])
    cv_cor = agreement(y_cor, pred_cv, score_cv)
    cv_sup = agreement(y_sup, sup_cv, s_sup)
    cv_emb = agreement(y_cor, emb_cv, emb)

    single = {}
    for f in FEATURES:
        sc = np.array([x[f] for x in feats]) * (-1 if f in LOWER_IS_BETTER else 1)
        single[f] = auroc(y_cor, sc) if 0 < y_cor.sum() < len(y_cor) else float("nan")

    by = {}
    for key in ("setup", "model", "question_type"):
        for val in sorted({r[key] for r in labels}):
            m = np.array([r[key] == val for r in labels])
            by[f"{key}={val}"] = (
                int(m.sum()),
                float(y_cor[m].mean()),
                float(pred_cv[m].mean()),
                float(np.mean(y_cor[m] == pred_cv[m])),
            )

    def row(name, a):
        return (
            f"| {name} | {a['n']} | {a['accuracy']:.1%} | {a['kappa']:.2f} | {a['balanced_accuracy']:.1%} | "
            f"{a.get('auroc', float('nan')):.3f} | {a['rate_human']:.1%} | {a['rate_metric']:.1%} |"
        )

    head_row = [
        "| Decision | n | Agreement | Cohen's κ | Balanced acc. | AUROC | Human rate | Metric rate |",
        "|---|---|---|---|---|---|---|---|",
    ]
    lines = [
        "# Veracity metrics: validation against human labels",
        "",
        f"{len(labels)} real answers ({', '.join(sorted({r['model'] for r in labels}))}; setups "
        f"{', '.join(sorted({r['setup'] for r in labels}))}), labelled blind to the metric scores. "
        f"'partial' counted as {'correct' if partial_as == 'correct' else 'not correct'}. "
        f"Labels: {sum(x == 'correct' for x in lab)} correct, {sum(x == 'partial' for x in lab)} partial, "
        f"{sum(x == 'wrong' for x in lab)} wrong; {int((~y_sup).sum())} with unsupported content.",
        "",
        "## Calibrated on human labels (grouped 5-fold cross-validation)",
        "",
        *head_row,
        row("Correct (combined)", cv_cor),
        row("Correct (embedding only, BioLORD)", cv_emb),
        row("Unsupported content (supported = positive)", cv_sup),
        "",
        "## Calibrated on the synthetic set only (no human labels used)",
        "",
        *head_row,
        row("Correct (combined)", syn_cor),
        row("Correct (embedding only, BioLORD)", syn_emb),
        row("Unsupported content (supported = positive)", syn_sup),
        "",
        "## Single features vs human 'correct' (AUROC)",
        "",
        "| Feature | AUROC |",
        "|---|---|",
        *[
            f"| {f}{' (lower = better)' if f in LOWER_IS_BETTER else ''} | {a:.3f} |"
            for f, a in sorted(single.items(), key=lambda x: -x[1])
        ],
        "",
        "## By subset (cross-validated metric)",
        "",
        "| Subset | n | Human correct | Metric correct | Agreement |",
        "|---|---|---|---|---|",
        *[
            f"| {k} | {n} | {h:.1%} | {mm:.1%} | {a:.1%} |"
            for k, (n, h, mm, a) in by.items()
        ],
        "",
    ]
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))

    if apply:
        calib["correctness"] = {**fit_correctness(X, y_cor), "source": "human labels"}
        if 0 < y_sup.sum() < len(y_sup):
            calib["support"] = {
                **calib["support"],
                "threshold": youden(y_sup, s_sup),
                "source": "human labels",
            }
        calib["embedding_threshold"] = youden(y_cor, emb)
        calib["source"] = (
            f"human labels ({len(labels)} real answers); synthetic set kept for the feature study"
        )
        calib["human_validation"] = {
            "cv_correctness": cv_cor,
            "cv_support": cv_sup,
            "cv_embedding": cv_emb,
            "partial_as": partial_as,
        }
        CALIBRATION_PATH.write_text(json.dumps(calib, indent=1), encoding="utf-8")
        print(f"calibration refitted on human labels -> {CALIBRATION_PATH}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--models", nargs="+", default=["llama_3b"])
    s.add_argument("--per-cell", type=int, default=20, help="answers per model x setup")
    r = sub.add_parser("report")
    r.add_argument(
        "--apply", action="store_true", help="write the human-label calibration"
    )
    r.add_argument("--partial-as", choices=("wrong", "correct"), default="wrong")
    args = parser.parse_args()
    if args.cmd == "sample":
        sample(args.models, args.per_cell)
    else:
        report(args.apply, args.partial_as)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
