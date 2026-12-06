"""Validate and calibrate the veracity metrics on a labelled set built from dev.

There are no model answers with human labels yet, so the validation set is
built from GraphRAG-Bench dev questions (Fact Retrieval, Complex Reasoning,
Contextual Summarize). For each question Llama 3.2 3B writes five controlled
variants of the gold answer (greedy), plus one topic-related wrong answer
taken from another question:

| variant       | label   | what it tests                                              |
|---------------|---------|------------------------------------------------------------|
| paraphrase    | correct | same facts, different words                                |
| expanded      | correct | paraphrase + the evidence sentence that adds most detail    |
| added_fact    | wrong   | the gold facts + one invented claim (typical hallucination) |
| wrong         | wrong   | plausible answer with the key fact changed                 |
| contradiction | wrong   | states the opposite of the gold answer                     |
| other_answer  | wrong   | gold answer of the most similar other dev question         |

Extra content counts as correct only when the reference (gold + evidence)
supports it: an unsupported addition is a hallucination even when the rest of
the answer is right. ``expanded`` is therefore built without the LLM (Llama 3B
added unsupported facts even when told to use only the evidence): the
paraphrase followed by the evidence sentence least similar to the gold answer,
so its extra detail is supported by construction.

Questions are split 2/3 train - 1/3 test (no question in both). On train:
the logistic regression combining all features, its decision threshold
(Youden's J), the BioLORD-only threshold and the claim threshold. On test:
AUROC of every single feature and of the combination (bootstrap 95% CI over
questions), balanced accuracy, and accuracy per variant and question type.

    python graphrag_bench/calibrate.py               # build set, features, fit, report
    python graphrag_bench/calibrate.py --n 300

Outputs (``outputs/graphrag_bench/metrics/``): ``validation_set.jsonl``,
``validation_features.jsonl``, ``metrics_calibration.json``,
``metrics_validation.md``.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from graphrag_bench.metrics import (
    BERTSCORE_MODEL,
    CALIBRATION_PATH,
    EMBEDDERS,
    FEATURES,
    NLI_MODEL,
    compute_features,
    embed,
    evidence_items,
    free_device_memory,
)

try:
    from tqdm import tqdm
except ImportError:  # tqdm is optional

    def tqdm(iterable, **_):
        return iterable


SEED = 42
DEV_PATH = ROOT / "data" / "splits" / "dev.json"
METRICS_DIR = CALIBRATION_PATH.parent
SET_PATH = METRICS_DIR / "validation_set.jsonl"
FEATURES_PATH = METRICS_DIR / "validation_features.jsonl"
REPORT_PATH = METRICS_DIR / "metrics_validation.md"
TYPES = {"Fact Retrieval": 0.5, "Complex Reasoning": 0.3, "Contextual Summarize": 0.2}
LOWER_IS_BETTER = {"unsupported_rate", "nli_contradiction"}
# correctness = the gold fact is stated and not contradicted (recall-type features only)
CORRECTNESS_FEATURES = (
    "sim_biolord",
    "sim_bge",
    "bertscore_r",
    "claim_coverage",
    "nli_entails_gold",
    "nli_contradiction",
)
CORRECTNESS_LABELS = {
    "paraphrase": 1,
    "expanded": 1,
    "added_fact": 1,
    "wrong": 0,
    "contradiction": 0,
    "other_answer": 0,
}
# support = every claim is backed by the reference
SUPPORT_FEATURE = "nli_claim_min"
SUPPORT_LABELS = {"paraphrase": 1, "expanded": 1, "added_fact": 0}

SYSTEM = (
    "You are a medical writing assistant building test answers. Follow the instruction exactly. Output "
    "only the new answer text: no labels, no quotes, no question, no explanation."
)
_LABEL_RE = re.compile(
    r"^.*(?:wrong answer|contradicting answer|new answer|answer)\s*:\s*", re.IGNORECASE | re.DOTALL
)
INSTRUCTIONS = {
    "paraphrase": (
        1,
        "Rewrite the reference answer in different words. Keep exactly the same medical facts; "
        "do not add or remove any fact.",
    ),
    "added_fact": (
        0,
        "Restate the reference answer with all of its facts, then add ONE specific, plausible-sounding "
        "medical claim that is NOT in the reference answer or the evidence (an invented drug, number, "
        "percentage, mechanism or outcome), written as if it were true.",
    ),
    "wrong": (
        0,
        "Write a plausible but factually WRONG answer to the question, in the same style and length as "
        "the reference. Change the key medical fact (for example a different drug, test, value, "
        "organ or condition) so that the answer is incorrect.",
    ),
    "contradiction": (
        0,
        "Write an answer that directly contradicts the reference answer (states the opposite), "
        "in the same style and length.",
    ),
}


def load_json(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return data.get("records", data) if isinstance(data, dict) else data


def load_jsonl(path: Path) -> list[dict]:
    return (
        [
            json.loads(x)
            for x in path.read_text(encoding="utf-8").splitlines()
            if x.strip()
        ]
        if path.exists()
        else []
    )


# ----------------------------------------------------------------------------
# 1. Validation set
# ----------------------------------------------------------------------------
def sample_questions(n: int) -> list[dict]:
    dev = load_json(DEV_PATH)
    rng = random.Random(SEED)
    out = []
    for qtype, share in TYPES.items():
        pool = [r for r in dev if r["question_type"] == qtype]
        out += rng.sample(pool, min(len(pool), round(n * share)))
    return out


def clean_variant(text: str) -> str:
    """Drop echoed labels ("Plausible but factually WRONG answer: ...") and quotes."""
    text = text.strip()
    if _LABEL_RE.match(text):
        text = _LABEL_RE.sub("", text, count=1)
    return " ".join(text.strip().strip('"').split())


def valid_variant(text: str, question: dict) -> bool:
    """Reject generations that echo the prompt or copy the reference verbatim."""
    low = text.lower()
    return (
        bool(text)
        and "question:" not in low
        and "reference answer" not in low
        and "evidence:" not in low
        and text.strip(" .").lower() != question["answer"].strip(" .").lower()
    )


EVIDENCE_VARIANTS = {"added_fact"}
LABELS = {
    **{v: lab for v, (lab, _) in INSTRUCTIONS.items()},
    "expanded": 1,
    "other_answer": 0,
}


def user_prompt(q: dict, variant: str) -> str:
    text = f"Question: {q['question']}\nReference answer: {q['answer']}"
    if variant in EVIDENCE_VARIANTS:
        text += "\nEvidence:\n" + "\n".join(f"- {e}" for e in evidence_items(q))
    return text


def build_set(questions: list[dict], *, batch: int = 4) -> list[dict]:
    from qwen_medmcqa.config import resolve_model
    from qwen_medmcqa.retrieval import generate_batch

    done = {(r["id"], r["variant"]) for r in load_jsonl(SET_PATH)}
    jobs = [(q, v) for q in questions for v in INSTRUCTIONS if (q["id"], v) not in done]
    model_id = resolve_model("llama_3b")
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    with open(SET_PATH, "a", encoding="utf-8") as fout:
        for start in tqdm(
            range(0, len(jobs), batch), desc="validation variants (llama_3b)"
        ):
            chunk = jobs[start : start + batch]
            msgs = [
                [
                    {
                        "role": "system",
                        "content": f"{SYSTEM}\n\nInstruction: {INSTRUCTIONS[v][1]}",
                    },
                    {"role": "user", "content": user_prompt(q, v)},
                ]
                for q, v in chunk
            ]
            texts = generate_batch(msgs, model_id, max_new_tokens=120)
            for (q, v), t in zip(chunk, texts):
                text = clean_variant(t)
                fout.write(
                    json.dumps(
                        {
                            "id": q["id"],
                            "variant": v,
                            "label": INSTRUCTIONS[v][0],
                            "prediction": text,
                            "raw": t,
                            "valid": valid_variant(text, q),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
            fout.flush()
    if jobs:  # free Llama (~6 GB) before the four scoring models are loaded
        import torch

        from qwen_medmcqa.models import load_model

        load_model.cache_clear()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

    # supported expansion: paraphrase + the evidence sentence adding most detail
    rows = load_jsonl(SET_PATH)
    have = {(r["id"], r["variant"]) for r in rows}
    para = {
        r["id"]: r
        for r in rows
        if r["variant"] == "paraphrase" and r.get("valid", True)
    }
    todo = [
        q
        for q in questions
        if (q["id"], "expanded") not in have and q["id"] in para and evidence_items(q)
    ]
    if todo:
        with open(SET_PATH, "a", encoding="utf-8") as fout:
            for q in todo:
                ev = evidence_items(q)
                sims = embed("biolord", ev) @ embed("biolord", [q["answer"]])[0]
                extra = ev[int(np.argmin(sims))]
                text = para[q["id"]]["prediction"].rstrip()
                text = f"{text}{'' if text.endswith(('.', '!', '?')) else '.'} {extra}"
                fout.write(
                    json.dumps(
                        {
                            "id": q["id"],
                            "variant": "expanded",
                            "label": 1,
                            "prediction": text,
                            "evidence_added": extra,
                            "evidence_sim": round(float(sims.min()), 4),
                            "valid": True,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

    # topic-related wrong answer: gold of the most similar other question
    have = {(r["id"], r["variant"]) for r in load_jsonl(SET_PATH)}
    todo = [q for q in questions if (q["id"], "other_answer") not in have]
    if todo:
        dev = load_json(DEV_PATH)
        qe = embed("biolord", [q["question"] for q in todo])
        de = embed("biolord", [d["question"] for d in dev])
        ae = embed("biolord", [d["answer"] for d in dev])
        by_id = {d["id"]: j for j, d in enumerate(dev)}
        with open(SET_PATH, "a", encoding="utf-8") as fout:
            for k, q in enumerate(todo):
                gold = ae[by_id[q["id"]]]
                for j in np.argsort(-(de @ qe[k])):
                    # skip the question itself and questions with (near-)identical answers
                    if dev[j]["id"] != q["id"] and float(ae[j] @ gold) < 0.9:
                        fout.write(
                            json.dumps(
                                {
                                    "id": q["id"],
                                    "variant": "other_answer",
                                    "label": 0,
                                    "prediction": dev[j]["answer"],
                                    "other_id": dev[j]["id"],
                                    "valid": True,
                                },
                                ensure_ascii=False,
                            )
                            + "\n"
                        )
                        break
    return load_jsonl(SET_PATH)


# ----------------------------------------------------------------------------
# 2. Features
# ----------------------------------------------------------------------------
def featurise(items: list[dict], questions: dict[str, dict]) -> list[dict]:
    # a cached row is reused only if it has every current feature
    done = {
        (r["id"], r["variant"]): r
        for r in load_jsonl(FEATURES_PATH)
        if all(f in r for f in FEATURES)
    }
    todo = [it for it in items if (it["id"], it["variant"]) not in done]
    chunk = 50  # small chunks keep MPS memory bounded; progress is saved after each
    for start in tqdm(range(0, len(todo), chunk), desc="features", unit="chunk"):
        part = todo[start : start + chunk]
        feats = compute_features(
            [it["prediction"] for it in part],
            [questions[it["id"]] for it in part],
            claim_threshold=0.0,
        )
        with open(FEATURES_PATH, "a", encoding="utf-8") as fout:
            for it, f in zip(part, feats):
                row = {**it, "question_type": questions[it["id"]]["question_type"], **f}
                done[(it["id"], it["variant"])] = row
                fout.write(json.dumps(row, ensure_ascii=False) + "\n")
        free_device_memory()
    return [done[(it["id"], it["variant"])] for it in items]


# ----------------------------------------------------------------------------
# 3. Fit + evaluate
# ----------------------------------------------------------------------------
def auroc(y: np.ndarray, s: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(y, s))


def youden(y: np.ndarray, s: np.ndarray) -> float:
    from sklearn.metrics import roc_curve

    fpr, tpr, thr = roc_curve(y, s)
    return float(thr[int(np.argmax(tpr - fpr))])


def bootstrap_auc(y, s, groups, n: int = 1000) -> tuple[float, float]:
    rng = np.random.default_rng(SEED)
    uniq = np.unique(groups)
    rows = {g: np.flatnonzero(groups == g) for g in uniq}
    vals = []
    for _ in range(n):
        idx = np.concatenate([rows[g] for g in rng.choice(uniq, len(uniq))])
        if len(set(y[idx])) == 2:
            vals.append(auroc(y[idx], s[idx]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def unsupported_rate(scores: list[float], threshold: float) -> float:
    return float(np.mean([s < threshold for s in scores])) if scores else 0.0


def fit_claim_threshold(train: list[dict], y: np.ndarray) -> float:
    """Sentence-level threshold: the one whose unsupported-claim rate best separates
    correct from wrong answers on train (AUROC, lower rate = more correct)."""
    grid = np.round(np.arange(0.50, 0.951, 0.01), 2)
    aucs = [
        auroc(
            y,
            -np.array([unsupported_rate(r["claim_support_scores"], t) for r in train]),
        )
        for t in grid
    ]
    return float(grid[int(np.argmax(aucs))])


class SignConstrainedLogit:
    """L2 logistic regression whose weights must have the expected sign.

    Every feature is oriented so that higher = more likely correct (the ones in
    LOWER_IS_BETTER are flipped) and its weight is bounded to >= 0. This stops
    the fit from exploiting artefacts of the synthetic variants (e.g. "expanded"
    answers are labelled correct but add unsupported text, which would teach a
    negative weight on claim support and reward hallucinated additions).
    """

    def __init__(self, C: float = 1.0, features=FEATURES):
        self.C = C
        self.sign = np.array([-1.0 if f in LOWER_IS_BETTER else 1.0 for f in features])

    def fit(self, X: np.ndarray, y: np.ndarray) -> SignConstrainedLogit:
        from scipy.optimize import minimize

        Xo = X * self.sign

        def loss(w):
            z = Xo @ w[1:] + w[0]
            p = 1.0 / (1.0 + np.exp(-z))
            nll = np.sum(np.logaddexp(0, z) - y * z)
            grad = np.concatenate([[np.sum(p - y)], Xo.T @ (p - y) + w[1:] / self.C])
            return nll + 0.5 * np.sum(w[1:] ** 2) / self.C, grad

        bounds = [(None, None)] + [(0.0, None)] * X.shape[1]
        res = minimize(
            loss, np.zeros(X.shape[1] + 1), jac=True, method="L-BFGS-B", bounds=bounds
        )
        self.intercept_ = np.array([res.x[0]])
        self.coef_ = np.array(
            [res.x[1:] * self.sign]
        )  # back to the raw feature orientation
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        p = 1.0 / (1.0 + np.exp(-(X @ self.coef_[0] + self.intercept_[0])))
        return np.column_stack([1 - p, p])


def bal_acc(y: np.ndarray, pred: np.ndarray) -> float:
    return float((np.mean(pred[y == 1]) + np.mean(~pred[y == 0])) / 2)


def fit_head(features, train, test, y_tr, y_te, groups) -> dict:
    """Sign-constrained logistic regression on ``features``; Youden threshold on train."""
    from sklearn.preprocessing import StandardScaler

    X = lambda rs: np.array([[r[f] for f in features] for r in rs])
    scaler = StandardScaler().fit(X(train))
    clf = SignConstrainedLogit(C=1.0, features=features).fit(
        scaler.transform(X(train)), y_tr
    )
    thr = youden(y_tr, clf.predict_proba(scaler.transform(X(train)))[:, 1])
    p_te = clf.predict_proba(scaler.transform(X(test)))[:, 1]
    return {
        "features": list(features),
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
        "coef": clf.coef_[0].tolist(),
        "intercept": float(clf.intercept_[0]),
        "threshold": thr,
        "test": {
            "auroc": (auroc(y_te, p_te), *bootstrap_auc(y_te, p_te, groups)),
            "balanced_accuracy": bal_acc(y_te, p_te >= thr),
            "n": len(test),
        },
        "_pred": p_te >= thr,
    }


def fit_and_report(rows: list[dict]) -> dict:
    """Two separate decisions, each validated on held-out questions.

    correctness  Does the answer state the gold fact without contradicting it?
                 Labels: paraphrase / expanded / added_fact = 1 (the gold fact
                 is there), wrong / contradiction / other_answer = 0. Uses only
                 recall-type features, so true extra detail is not punished.
    support      Is every claim backed by the reference (gold + evidence)?
                 Labels: paraphrase / expanded = supported, added_fact =
                 unsupported. Decision on the weakest claim (nli_claim_min).
                 An unsupported claim is not necessarily false (the reference
                 cannot confirm true extra detail): it is reported as
                 "unsupported content", a hallucination risk, not as an error.
    """
    rows = [r for r in rows if not r["abstained"]]
    ids = sorted({r["id"] for r in rows})
    random.Random(SEED).shuffle(ids)
    test_ids = set(ids[: len(ids) // 3])
    train = [r for r in rows if r["id"] not in test_ids]
    test = [r for r in rows if r["id"] in test_ids]

    # claim threshold for the embedding-based unsupported_rate (descriptive only)
    y_tr_all = np.array([r["label"] for r in train])
    claim_thr = fit_claim_threshold(train, y_tr_all)
    for r in rows:
        r["unsupported_rate"] = unsupported_rate(r["claim_support_scores"], claim_thr)

    # --- correctness head
    yc = lambda rs: np.array([CORRECTNESS_LABELS[r["variant"]] for r in rs])
    correctness = fit_head(
        CORRECTNESS_FEATURES,
        train,
        test,
        yc(train),
        yc(test),
        np.array([r["id"] for r in test]),
    )
    emb_thr = youden(yc(train), np.array([r["sim_biolord"] for r in train]))
    emb_pred = np.array([r["sim_biolord"] for r in test]) >= emb_thr
    feature_auc = {}
    y_te, g_te = yc(test), np.array([r["id"] for r in test])
    for f in FEATURES:
        sc = np.array([r[f] for r in test]) * (-1 if f in LOWER_IS_BETTER else 1)
        feature_auc[f] = (auroc(y_te, sc), *bootstrap_auc(y_te, sc, g_te))
    by_variant, by_type = defaultdict(list), defaultdict(list)
    for r, p, e, y in zip(test, correctness.pop("_pred"), emb_pred, y_te):
        by_variant[r["variant"]].append((p == bool(y), e == bool(y)))
        by_type[r["question_type"]].append((p == bool(y), e == bool(y)))

    # --- support head (only variants that contain the gold fact)
    s_tr = [r for r in train if r["variant"] in SUPPORT_LABELS]
    s_te = [r for r in test if r["variant"] in SUPPORT_LABELS]
    ys = lambda rs: np.array([SUPPORT_LABELS[r["variant"]] for r in rs])
    support_thr = youden(ys(s_tr), np.array([r[SUPPORT_FEATURE] for r in s_tr]))
    s_score = np.array([r[SUPPORT_FEATURE] for r in s_te])
    support = {
        "feature": SUPPORT_FEATURE,
        "threshold": support_thr,
        "test": {
            "auroc": (
                auroc(ys(s_te), s_score),
                *bootstrap_auc(ys(s_te), s_score, np.array([r["id"] for r in s_te])),
            ),
            "balanced_accuracy": bal_acc(ys(s_te), s_score >= support_thr),
            "n": len(s_te),
        },
        "by_variant": {
            v: float(
                np.mean(
                    [
                        (r[SUPPORT_FEATURE] >= support_thr) == bool(SUPPORT_LABELS[v])
                        for r in s_te
                        if r["variant"] == v
                    ]
                )
            )
            for v in SUPPORT_LABELS
        },
    }

    calib = {
        "source": "synthetic validation set (dev)",
        "correctness": correctness,
        "support": support,
        "embedding_threshold": emb_thr,
        "claim_threshold": claim_thr,
        "models": {
            "embedders": EMBEDDERS,
            "nli": NLI_MODEL,
            "bertscore": BERTSCORE_MODEL,
        },
        "validation": {
            "train_questions": len(ids) - len(test_ids),
            "test_questions": len(test_ids),
            "train_items": len(train),
            "test_items": len(test),
            "auroc_features": feature_auc,
            "balanced_accuracy_embedding_only": bal_acc(y_te, emb_pred),
            "accuracy_by_variant": {
                k: [
                    float(np.mean([a for a, _ in v])),
                    float(np.mean([b for _, b in v])),
                    len(v),
                ]
                for k, v in by_variant.items()
            },
            "accuracy_by_question_type": {
                k: [
                    float(np.mean([a for a, _ in v])),
                    float(np.mean([b for _, b in v])),
                    len(v),
                ]
                for k, v in by_type.items()
            },
        },
    }
    CALIBRATION_PATH.write_text(json.dumps(calib, indent=1), encoding="utf-8")
    write_report(calib)
    return calib


def write_report(c: dict) -> None:
    v, cor, sup = c["validation"], c["correctness"], c["support"]
    a = cor["test"]["auroc"]
    lines = [
        "# Veracity metrics: validation (synthetic set)",
        "",
        f"Labelled set from GraphRAG-Bench dev: {v['train_questions']} train / {v['test_questions']} test questions "
        f"({v['train_items']} / {v['test_items']} answers). Everything is fitted on train and reported on test.",
        "",
        "Two separate decisions:",
        "",
        "- **Correct**: the answer states the gold fact and does not contradict it (extra detail is allowed).",
        "- **Unsupported content**: some claim of the answer is not backed by the reference (gold + evidence). "
        "This is a hallucination *risk*, not an error: true extra detail is also unsupported by the reference.",
        "",
        "## Correctness",
        "",
        f"Combined score (sign-constrained logistic regression): AUROC **{a[0]:.3f}** ({a[1]:.3f}–{a[2]:.3f}), "
        f"balanced accuracy **{cor['test']['balanced_accuracy']:.1%}** at threshold {cor['threshold']:.3f}. "
        f"Embedding only (cosine BioLORD >= {c['embedding_threshold']:.3f}): balanced accuracy "
        f"{v['balanced_accuracy_embedding_only']:.1%}.",
        "",
        "| Feature | AUROC (single) | 95% CI | Weight in combination |",
        "|---|---|---|---|",
    ]
    w = dict(zip(cor["features"], cor["coef"]))
    for f, (au, lo, hi) in sorted(v["auroc_features"].items(), key=lambda x: -x[1][0]):
        lines.append(
            f"| {f}{' (lower = better)' if f in LOWER_IS_BETTER else ''} | {au:.3f} | {lo:.3f}–{hi:.3f} | "
            f"{'%+.2f' % w[f] if f in w else 'not used'} |"
        )
    lines += [
        "",
        "| Variant | Label | Combined | Embedding only | n |",
        "|---|---|---|---|---|",
    ]
    for name in (
        "paraphrase",
        "expanded",
        "added_fact",
        "wrong",
        "contradiction",
        "other_answer",
    ):
        if name in v["accuracy_by_variant"]:
            acc, emb, n = v["accuracy_by_variant"][name]
            lines.append(
                f"| {name} | {'correct' if CORRECTNESS_LABELS[name] else 'wrong'} | {acc:.1%} | {emb:.1%} | {n} |"
            )
    lines += ["", "| Type | Combined | Embedding only | n |", "|---|---|---|---|"]
    for name, (acc, emb, n) in v["accuracy_by_question_type"].items():
        lines.append(f"| {name} | {acc:.1%} | {emb:.1%} | {n} |")
    s = sup["test"]["auroc"]
    lines += [
        "",
        "## Unsupported content",
        "",
        f"Weakest-claim NLI support ({sup['feature']}) < {sup['threshold']:.3f} -> unsupported. "
        f"AUROC **{s[0]:.3f}** ({s[1]:.3f}–{s[2]:.3f}), balanced accuracy **{sup['test']['balanced_accuracy']:.1%}** "
        f"(paraphrase / expanded = supported vs added_fact = unsupported, n = {sup['test']['n']}).",
        "",
        "| Variant | Classified correctly |",
        "|---|---|",
    ]
    lines += [f"| {k} | {val:.1%} |" for k, val in sup["by_variant"].items()]
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--n", type=int, default=240, help="dev questions in the validation set"
    )
    args = parser.parse_args()
    questions = sample_questions(args.n)
    items = build_set(questions)
    keep = {q["id"] for q in questions}
    items = [it for it in items if it["id"] in keep and it.get("valid", True)]
    rows = featurise(items, {q["id"]: q for q in questions})
    calib = fit_and_report(rows)
    print(REPORT_PATH.read_text(encoding="utf-8"))
    print(
        f"calibration -> {CALIBRATION_PATH}  (correctness AUROC {calib['correctness']['test']['auroc'][0]:.3f}, "
        f"support AUROC {calib['support']['test']['auroc'][0]:.3f})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
