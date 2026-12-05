"""Veracity metrics for free-text medical answers (GraphRAG-Bench).

A prediction is compared with the gold answer and the gold evidence sentences
at three levels, all based on embedding similarity, plus an NLI check:

Answer level
- ``sim_biolord``  cosine(pred, gold), BioLORD-2023 (biomedical sentence model)
- ``sim_bge``      cosine(pred, gold), BGE-large-en-v1.5 (general sentence model)
- ``bertscore_p/r/f1``  token-level BERTScore (roberta-large, baseline-rescaled)

Claim level (sentences, BioLORD)
- ``claim_support``   mean over predicted sentences of the best match among the
                      reference sentences (gold answer + evidence): are the
                      things the model says backed by the reference? (precision)
- ``claim_coverage``  mean over the key facts (evidence items, else gold
                      sentences) of the best match among predicted sentences:
                      does the answer contain the required facts? (recall)
- ``unsupported_rate``  share of predicted sentences whose best match is below
                      the claim threshold (unsupported = likely hallucinated)

NLI (DeBERTa-v3-large, MNLI/SNLI)
- ``nli_entails_gold``    P(pred => gold): the answer states the gold fact
- ``nli_supported``       P(gold + evidence => pred): the answer is backed
- ``nli_contradiction``   max P(contradiction) in either direction
- ``nli_claim_min``       per predicted claim (sentence / ";" clause), P(gold +
                          evidence => claim); the weakest claim. One invented
                          statement makes it low even when the rest is right.
- ``nli_claim_mean``      mean of the same per-claim entailment

Embeddings measure topical/semantic closeness but cannot tell "X is used"
from "X is not used" (cosine ~0.8); the NLI features cover that blind spot.
Two calibrated decisions (``calibrate.py``):
- ``correct``: the answer states the gold fact without contradicting it, from a
  logistic regression on the recall-type features (``veracity`` = its
  probability). Extra detail is allowed.
- ``unsupported_content``: the weakest claim is not entailed by gold +
  evidence. Reported separately as a hallucination risk: the reference cannot
  tell true extra detail from invented detail.
"""

from __future__ import annotations

import ast
import json
import math
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs" / "graphrag_bench"
CALIBRATION_PATH = OUT_DIR / "metrics" / "metrics_calibration.json"

EMBEDDERS = {"biolord": "FremyCompany/BioLORD-2023", "bge": "BAAI/bge-large-en-v1.5"}
NLI_MODEL = "cross-encoder/nli-deberta-v3-large"
BERTSCORE_MODEL = "roberta-large"
DEFAULT_CLAIM_THRESHOLD = 0.6  # replaced by the calibrated value when available

FEATURES = (
    "sim_biolord",
    "sim_bge",
    "bertscore_p",
    "bertscore_r",
    "bertscore_f1",
    "claim_support",
    "claim_coverage",
    "unsupported_rate",
    "nli_entails_gold",
    "nli_supported",
    "nli_contradiction",
    "nli_claim_min",
    "nli_claim_mean",
)

_ABSTAIN_RE = re.compile(
    r"\b(i (do not|don't|cannot|can't) (know|answer|determine|say)|not enough information|"
    r"insufficient information|unable to (answer|determine)|no (relevant )?information)\b",
    re.IGNORECASE,
)
_SENT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\"'])")
# independent clauses (";") are separate claims; subordinate clauses ("which ...")
# are not split, because without their subject the NLI model cannot judge them
_CLAUSE_RE = re.compile(r";\s+")


# ----------------------------------------------------------------------------
# Text helpers
# ----------------------------------------------------------------------------
def split_sentences(text: str) -> list[str]:
    text = " ".join(str(text or "").split())
    parts = [p.strip() for p in _SENT_RE.split(text) if len(p.strip()) > 3]
    return parts or ([text] if text else [])


def split_claims(text: str) -> list[str]:
    """Sentences, further split at semicolons (independent clauses)."""
    out = []
    for sent in split_sentences(text):
        parts = [p.strip(" ,;") for p in _CLAUSE_RE.split(sent)]
        out += [p for p in parts if len(p.split()) >= 3] or [sent]
    return out


def evidence_items(record: dict) -> list[str]:
    ev = record.get("evidence")
    if isinstance(ev, str):
        try:
            ev = ast.literal_eval(ev)
        except (ValueError, SyntaxError):
            ev = [ev]
    return [str(e).strip() for e in (ev or []) if str(e).strip()]


def is_abstention(prediction) -> bool:
    return (
        prediction is None
        or not str(prediction).strip()
        or bool(_ABSTAIN_RE.search(str(prediction)))
    )


# ----------------------------------------------------------------------------
# Models (lazy, cached)
# ----------------------------------------------------------------------------
_MODELS: dict = {}


def _device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def _embedder(name: str):
    if name not in _MODELS:
        from sentence_transformers import SentenceTransformer

        _MODELS[name] = SentenceTransformer(EMBEDDERS[name], device=_device())
    return _MODELS[name]


def _nli():
    if "nli" not in _MODELS:
        from sentence_transformers import CrossEncoder

        model = CrossEncoder(NLI_MODEL, device=_device())
        labels = {v.lower(): int(k) for k, v in model.model.config.id2label.items()}
        _MODELS["nli"] = (model, labels)
    return _MODELS["nli"]


def _bertscorer():
    if "bertscore" not in _MODELS:
        from bert_score import BERTScorer

        _MODELS["bertscore"] = BERTScorer(
            model_type=BERTSCORE_MODEL,
            lang="en",
            rescale_with_baseline=True,
            device=_device(),
        )
    return _MODELS["bertscore"]


def free_device_memory() -> None:
    import gc

    import torch

    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    elif torch.cuda.is_available():
        torch.cuda.empty_cache()


def embed(name: str, texts: list[str], batch_size: int = 32) -> np.ndarray:
    if not texts:
        return np.zeros((0, 1), dtype=np.float32)
    return np.asarray(
        _embedder(name).encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        ),
        dtype=np.float32,
    )


def nli_probs(
    premises: list[str], hypotheses: list[str], batch_size: int = 8
) -> dict[str, np.ndarray]:
    model, labels = _nli()
    probs = model.predict(
        list(zip(premises, hypotheses)),
        apply_softmax=True,
        batch_size=batch_size,
        show_progress_bar=False,
    )
    probs = np.asarray(probs).reshape(len(premises), -1)
    return {name: probs[:, idx] for name, idx in labels.items()}


# ----------------------------------------------------------------------------
# Feature computation
# ----------------------------------------------------------------------------
def compute_features(
    predictions: list[str], records: list[dict], *, claim_threshold: float | None = None
) -> list[dict]:
    """All veracity features for each (prediction, gold record) pair.

    Abstentions get ``abstained=True`` and no features (they are neither
    correct nor hallucinated).
    """
    claim_threshold = (
        claim_threshold
        if claim_threshold is not None
        else _calibrated_claim_threshold()
    )
    out = [{"abstained": is_abstention(p)} for p in predictions]
    idx = [i for i, o in enumerate(out) if not o["abstained"]]
    if not idx:
        return out
    preds = [" ".join(str(predictions[i]).split()) for i in idx]
    golds = [" ".join(str(records[i]["answer"]).split()) for i in idx]
    evid = [evidence_items(records[i]) for i in idx]

    # Answer-level cosine similarities
    for name in EMBEDDERS:
        p, g = embed(name, preds), embed(name, golds)
        for k, i in enumerate(idx):
            out[i][f"sim_{name}"] = float(p[k] @ g[k])

    # BERTScore
    P, R, F = _bertscorer().score(preds, golds, batch_size=8)
    for k, i in enumerate(idx):
        out[i].update(
            bertscore_p=float(P[k]), bertscore_r=float(R[k]), bertscore_f1=float(F[k])
        )

    # Claim-level support / coverage with BioLORD
    pred_sents = [split_sentences(p) for p in preds]
    ref_sents = [split_sentences(g) + e for g, e in zip(golds, evid)]
    key_facts = [e or split_sentences(g) for g, e in zip(golds, evid)]
    flat = sorted(
        {
            s
            for group in (pred_sents, ref_sents, key_facts)
            for sents in group
            for s in sents
        }
    )
    pos = {s: j for j, s in enumerate(flat)}
    emb = embed("biolord", flat)
    for k, i in enumerate(idx):
        ps = emb[[pos[s] for s in pred_sents[k]]]
        rs = emb[[pos[s] for s in ref_sents[k]]]
        ks = emb[[pos[s] for s in key_facts[k]]]
        best_support = (ps @ rs.T).max(axis=1)
        best_cover = (ks @ ps.T).max(axis=1)
        out[i].update(
            claim_support=float(best_support.mean()),
            claim_coverage=float(best_cover.mean()),
            unsupported_rate=float((best_support < claim_threshold).mean()),
            num_claims=len(pred_sents[k]),
            claim_support_scores=[round(float(s), 4) for s in best_support],
        )

    # NLI, both directions
    refs = [" ".join([g] + e) for g, e in zip(golds, evid)]
    fwd = nli_probs(preds, golds)  # pred => gold
    bwd = nli_probs(refs, preds)  # gold + evidence => pred
    for k, i in enumerate(idx):
        out[i].update(
            nli_entails_gold=float(fwd["entailment"][k]),
            nli_supported=float(bwd["entailment"][k]),
            nli_contradiction=float(
                max(fwd["contradiction"][k], bwd["contradiction"][k])
            ),
        )

    # Claim-level NLI: is each claim of the answer entailed by the reference?
    claims = [split_claims(p) for p in preds]
    pairs = [(refs[k], c) for k, cs in enumerate(claims) for c in cs]
    ent = nli_probs([a for a, _ in pairs], [b for _, b in pairs])["entailment"]
    pos = 0
    for k, i in enumerate(idx):
        e = ent[pos : pos + len(claims[k])]
        pos += len(claims[k])
        out[i].update(
            nli_claim_min=float(e.min()),
            nli_claim_mean=float(e.mean()),
            nli_claim_scores=[round(float(x), 4) for x in e],
        )
    return out


# ----------------------------------------------------------------------------
# Calibrated veracity
# ----------------------------------------------------------------------------
def load_calibration(path: Path = CALIBRATION_PATH) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _calibrated_claim_threshold() -> float:
    calib = load_calibration()
    return float(calib["claim_threshold"]) if calib else DEFAULT_CLAIM_THRESHOLD


def _logit(features: dict, head: dict) -> float:
    z = head["intercept"]
    for name, mean, scale, coef in zip(
        head["features"], head["mean"], head["scale"], head["coef"]
    ):
        z += coef * (features[name] - mean) / scale
    return 1.0 / (1.0 + math.exp(-z))


def veracity(features: dict, calib: dict) -> float | None:
    """Calibrated probability that the answer states the gold fact (correctness)."""
    if features.get("abstained"):
        return None
    return _logit(features, calib["correctness"])


def score_records(
    records: list[dict],
    *,
    prediction_field: str = "prediction",
    calib: dict | None = None,
) -> list[dict]:
    """Add the features and the two decisions to each record.

    - ``veracity`` / ``correct``: the answer states the gold fact and does not
      contradict it (extra detail allowed). ``hallucinated`` = answered and
      not correct.
    - ``unsupported_content``: some claim is not backed by gold + evidence
      (weakest-claim NLI below the calibrated threshold); a hallucination risk,
      reported separately because true extra detail is unsupported too.
    """
    calib = calib or load_calibration()
    if calib is None:
        raise FileNotFoundError(
            f"run graphrag_bench/calibrate.py first ({CALIBRATION_PATH})"
        )
    if all(
        "abstained" in r and (r["abstained"] or all(f in r for f in FEATURES))
        for r in records
    ):  # reuse features
        feats = [
            {
                "abstained": r["abstained"],
                **({} if r["abstained"] else {f: r[f] for f in FEATURES}),
            }
            for r in records
        ]
    else:
        feats = compute_features(
            [r.get(prediction_field) for r in records],
            records,
            claim_threshold=calib["claim_threshold"],
        )
    sup = calib["support"]
    out = []
    for record, f in zip(records, feats):
        v = veracity(f, calib)
        answered = v is not None
        correct = v >= calib["correctness"]["threshold"] if answered else None
        out.append(
            {
                **record,
                **f,
                "veracity": v,
                "correct": correct,
                "hallucinated": (not correct) if answered else None,
                "unsupported_content": f[sup["feature"]] < sup["threshold"]
                if answered
                else None,
                "correct_embedding_only": f["sim_biolord"]
                >= calib["embedding_threshold"]
                if answered
                else None,
            }
        )
    return out
