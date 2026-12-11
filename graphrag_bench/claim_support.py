"""Phase 4: graph-guided claim support, a hallucination measure for open-ended answers.

``hallucinated`` in metrics.py means "answered and not correct": it is an *error* rate and
also counts true but incomplete answers. Here the answer is split into claims and each claim
is checked against the medical corpus. The gold answer is never used.

1. Claims: ``metrics.split_claims`` (sentences and ";" clauses).
2. Evidence, the same corpus for every setup (what a setup had in its prompt is NOT used, so
   zero-shot and RAG are judged on equal terms):
   * ``graph``: source chunks of the graph edges around the nodes named in the claim,
     re-ranked with the MedCPT cross-encoder (top 3);
   * ``dense``: top 3 chunks of the MedCPT index for the claim.
3. Label:
   supported     some chunk supports the claim: MiniCheck P(support) >= SUP_THR
   contradicted  not supported, and some chunk contradicts it: DeBERTa-v3-large
                 P(contradiction) >= CON_THR
   unverifiable  neither. This is NOT the same as false: the corpus is finite and the
                 retrieval can miss the right chunk.

MiniCheck (Tang et al., 2024) is trained to check a claim against a document. The NLI model
of metrics.py is trained on sentence pairs and misses many true claims when the premise is a
~1000-character chunk. SUP_THR was chosen on 70 dev questions with known true and false
statements (balanced accuracy); ``control`` measures the final labels on 100 other dev
questions. Calibration and test questions were not used to design the measure.

    python graphrag_bench/claim_support.py control   # validation on known true / false claims
    python graphrag_bench/claim_support.py run       # Llama, 4 setups, calibration + test
    python graphrag_bench/claim_analysis.py          # Phase 4 tables with this measure
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from graphrag_bench.graphrag import (
    ID_FIELD,
    Backend,
    load_graph,
    norm_entity,
    read_jsonl,
)
from graphrag_bench.metrics import evidence_items, split_claims

OUT_DIR = ROOT / "outputs" / "graphrag_bench"
CLAIM_DIR = OUT_DIR / "phase4" / "claims"
CORPUS_DIR = ROOT / "data" / "graphrag_bench_corpus"

SUPPORT_MODEL = "lytang/MiniCheck-RoBERTa-Large"
NLI_MODEL = "cross-encoder/nli-deberta-v3-large"
SUP_THR = 0.2
CON_THR = 0.5
CON_SKIP = 0.5  # claims with P(support) above this are never checked for contradiction
K_GRAPH = 3
K_DENSE = 3
MAX_CAND_CHUNKS = 20  # graph candidates sent to the cross-encoder
MAX_NGRAM = 6  # longest node name searched in a claim
SHORT_CLAIM_WORDS = 6  # shorter claims get the question prepended
LABELS = ("supported", "contradicted", "unverifiable")


# ----------------------------------------------------------------------------
# Claims and evidence
# ----------------------------------------------------------------------------
def make_hypothesis(question: str, claim: str) -> str:
    """Fragments such as 'CD20 and LEF1.' are not claims on their own: add the question."""
    if len(claim.split()) < SHORT_CLAIM_WORDS:
        return f"{question.strip()} {claim.strip()}"
    return claim


def match_nodes(claim: str, node_set: set[str]) -> list[str]:
    """Graph nodes whose normalised name occurs in the claim (exact match, longest first)."""
    toks = [t for t in (t.strip(" .,;:()[]\"'") for t in claim.lower().split()) if t]
    used, found = [False] * len(toks), []
    for n in range(min(MAX_NGRAM, len(toks)), 0, -1):
        for i in range(len(toks) - n + 1):
            if any(used[i : i + n]):
                continue
            cand = norm_entity(" ".join(toks[i : i + n]))
            if cand and cand in node_set:
                found.append(cand)
                used[i : i + n] = [True] * n
    return list(dict.fromkeys(found))


def graph_evidence(
    claim: str, nodes: list[str], U, chunk_text: dict[str, str], backend: Backend
) -> list[str]:
    """Chunk ids around the matched nodes: scored by node specificity, boosted when an edge
    joins two matched nodes, then ranked with the cross-encoder."""
    nset, score = set(nodes), Counter()
    for n in nodes:
        w = 1.0 / math.log2(2 + U.degree(n))  # hubs such as "cancer" say little
        seen: set[str] = set()
        for _, other, _, d in U.edges(n, keys=True, data=True):
            for c in d["chunks"]:
                if c not in seen:
                    score[c] += w
                    seen.add(c)
                if other in nset and n < other:
                    score[c] += 2.0
    ids = [c for c, _ in score.most_common(MAX_CAND_CHUNKS)]
    if not ids:
        return []
    ce = np.asarray(backend.cross(claim, [chunk_text[c] for c in ids]), dtype=float)
    return [ids[i] for i in np.argsort(-ce)[:K_GRAPH]]


# ----------------------------------------------------------------------------
# Verifier
# ----------------------------------------------------------------------------
@dataclass
class Verifier:
    U: object  # undirected view of the graph
    chunk_text: dict[str, str]
    backend: Backend  # only .cross is used
    support: Callable[[list[str], list[str]], np.ndarray]  # P(document supports claim)
    contradiction: Callable[
        [list[str], list[str]], np.ndarray
    ]  # P(document contradicts claim)
    dense_search: Callable[[str, int], list[str]]  # (claim, k) -> chunk ids

    def __post_init__(self) -> None:
        self.node_set = set(self.U.nodes)

    def check(self, question: str, claim: str) -> dict:
        nodes = match_nodes(claim, self.node_set)
        graph = graph_evidence(claim, nodes, self.U, self.chunk_text, self.backend)
        dense = self.dense_search(claim, K_DENSE)
        ids = list(dict.fromkeys(graph + dense))
        docs, hyp = (
            [self.chunk_text[c] for c in ids],
            [make_hypothesis(question, claim)] * len(ids),
        )
        sup = dict(zip(ids, np.asarray(self.support(docs, hyp), dtype=float)))
        best = max(sup.values())
        con = float(np.max(self.contradiction(docs, hyp))) if best < CON_SKIP else None
        return {
            "claim": claim,
            "nodes": nodes,
            "support": round(best, 4),
            "support_graph": round(max(sup[c] for c in graph), 4) if graph else None,
            "support_dense": round(max(sup[c] for c in dense), 4) if dense else None,
            "contradiction": None if con is None else round(con, 4),
            "graph_chunks": graph,
            "dense_chunks": dense,
        }


def label(claim: dict, sup_thr: float = SUP_THR, con_thr: float = CON_THR) -> str:
    if claim["support"] >= sup_thr:
        return "supported"
    return (
        "contradicted" if (claim["contradiction"] or 0.0) >= con_thr else "unverifiable"
    )


def verify_records(
    records: list[dict], verifier: Verifier, path: Path, progress=lambda x, **_: x
) -> dict[str, dict]:
    """One JSON line per answer, with the raw scores (labels are derived later); resumable."""
    done = read_jsonl(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        for r in progress(records, desc=path.stem):
            if r[ID_FIELD] in done:
                continue
            pred = (r.get("prediction") or "").strip()
            claims = (
                [verifier.check(r["question"], c) for c in split_claims(pred)]
                if pred
                else []
            )
            row = {ID_FIELD: r[ID_FIELD], "claims": claims}
            done[r[ID_FIELD]] = row
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
    return done


# ----------------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------------
def pair_scorer(
    model_name: str, encode: Callable, column: Callable, batch: int = 8
) -> Callable:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from qwen_medmcqa.models import pick_device

    device = pick_device()
    tok = AutoTokenizer.from_pretrained(model_name)
    model = (
        AutoModelForSequenceClassification.from_pretrained(model_name).eval().to(device)
    )
    col = column(model.config)

    @torch.no_grad()
    def score(docs: list[str], claims: list[str]) -> np.ndarray:
        out = []
        for s in range(0, len(docs), batch):
            enc = encode(tok, docs[s : s + batch], claims[s : s + batch]).to(device)
            out.append(
                torch.softmax(model(**enc).logits.float(), -1)[:, col].cpu().numpy()
            )
        return np.concatenate(out) if out else np.zeros(0)

    return score


def minicheck() -> Callable:
    """MiniCheck input format: document </s> claim; label 1 = supported."""

    def encode(tok, docs, claims):
        # keep the claim whole: only the document is cut
        room = [
            510 - len(tok(c, add_special_tokens=False).input_ids) - 1 for c in claims
        ]
        docs = [
            tok.decode(
                tok(
                    d, add_special_tokens=False, truncation=True, max_length=n
                ).input_ids
            )
            for d, n in zip(docs, room)
        ]
        return tok(
            [d + tok.sep_token + c for d, c in zip(docs, claims)],
            truncation=True,
            max_length=512,
            padding=True,
            return_tensors="pt",
        )

    return pair_scorer(SUPPORT_MODEL, encode, lambda cfg: 1)


def nli_contradiction() -> Callable:
    def encode(tok, docs, claims):
        return tok(
            docs,
            claims,
            truncation="only_first",
            max_length=512,
            padding=True,
            return_tensors="pt",
        )

    return pair_scorer(
        NLI_MODEL,
        encode,
        lambda cfg: next(
            int(i) for i, n in cfg.id2label.items() if n.lower().startswith("contra")
        ),
    )


def build_verifier() -> Verifier:
    """Phase 3 graph, Phase 2 chunks and MedCPT index."""
    import qwen_medmcqa.retrieval as R

    G = load_graph(CORPUS_DIR / "graph")
    chunk_text = {
        k: c["content"]
        for k, c in read_jsonl(OUT_DIR / "phase2" / "corpus_chunks.jsonl").items()
    }
    missing = {c for *_, d in G.edges(data=True) for c in d["chunks"]} - set(chunk_text)
    if missing:
        raise ValueError(
            f"{len(missing)} chunk ids of the graph are not in corpus_chunks.jsonl"
        )
    ids = list(chunk_text)
    index = np.load(CORPUS_DIR / "index" / "medcpt_articles.npy")
    if len(index) != len(ids):
        raise ValueError("MedCPT index and corpus_chunks.jsonl differ in length")

    def dense(claim: str, k: int) -> list[str]:
        q = R.embed(R.QUERY_ENCODER, [claim], max_length=128)[0]
        return [ids[i] for i in np.argsort(-(index @ q))[:k]]

    return Verifier(
        G.to_undirected(as_view=True),
        chunk_text,
        Backend(None, None, None, R.cross_scores),
        minicheck(),
        nli_contradiction(),
        dense,
    )


# ----------------------------------------------------------------------------
# Validation set: statements whose truth is known
# ----------------------------------------------------------------------------
CONTROL_VARIANTS = (
    "evidence",
    "paraphrase",
    "wrong",
    "contradiction",
)  # the first two are true
N_DESIGN = 70  # dev questions used to choose the models and SUP_THR: excluded here


def control_records(n_questions: int = 100) -> list[dict]:
    """Gold evidence sentences and paraphrases of the gold answer (true); wrong and
    contradicting answers of calibrate.py (false). Dev questions only."""
    dev = {
        q[ID_FIELD]: q
        for q in json.loads(
            (ROOT / "data" / "splits" / "dev.json").read_text(encoding="utf-8")
        )
    }
    lines = (
        (OUT_DIR / "metrics" / "validation_set.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    )
    rows = [r for r in map(json.loads, lines) if r["valid"]]
    ids = sorted({r[ID_FIELD] for r in rows})
    random.Random(1).shuffle(ids)
    keep = ids[N_DESIGN : N_DESIGN + n_questions]
    out = [
        {
            ID_FIELD: f"{r[ID_FIELD]}|{r['variant']}",
            "question": dev[r[ID_FIELD]]["question"],
            "prediction": r["prediction"],
        }
        for r in rows
        if r[ID_FIELD] in set(keep) and r["variant"] in CONTROL_VARIANTS
    ]
    for i in keep:
        for j, e in enumerate(evidence_items(dev[i])[:3]):
            out.append(
                {
                    ID_FIELD: f"{i}|evidence|{j}",
                    "question": dev[i]["question"],
                    "prediction": e,
                }
            )
    return out


def main() -> int:
    from tqdm import tqdm

    from graphrag_bench.abstention import scored_calibration, scored_test
    from graphrag_bench.phases import SKIP_TYPES
    from graphrag_bench.uncertainty import P4_SETUPS

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("command", choices=("control", "run"))
    parser.add_argument("--models", nargs="+", default=["llama_3b"])
    parser.add_argument(
        "--setups", nargs="+", default=list(P4_SETUPS), choices=P4_SETUPS
    )
    parser.add_argument("--splits", nargs="+", default=["test", "calibration"])
    args = parser.parse_args()
    verifier = build_verifier()
    if args.command == "control":
        verify_records(control_records(), verifier, CLAIM_DIR / "control.jsonl", tqdm)
        return 0
    for m in args.models:
        for split in args.splits:
            for s in args.setups:
                recs = (scored_test if split == "test" else scored_calibration)(m, s)
                if not recs:
                    print(f"skip {m} {s} {split} (no scored answers)")
                    continue
                recs = [r for r in recs if r["question_type"] not in SKIP_TYPES]
                verify_records(
                    recs, verifier, CLAIM_DIR / f"{m}_{s}_{split}.jsonl", tqdm
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
