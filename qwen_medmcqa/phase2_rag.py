"""Phase 2: RAG with MedCPT over medical textbooks + StatPearls.

Corpus (one index, 342,262 passages):
- the 18 MedRAG textbooks (125,847 passages: Harrison, Robbins, Gray, ...);
- StatPearls (9,654 NCBI articles, split per section into passages of
  <= ~1000 characters; non-clinical sections such as review questions and
  references are dropped).

Per question:
1. rationale: Llama 3.2 3B writes 2-3 sentences on the medical facts the
   question needs (greedy, generated once). Question stem + rationale is the
   retrieval query, so retrieval looks for the reasoning, not only the
   question words;
2. dense retrieval: MedCPT query encoder vs the article-encoder index, top 32;
3. filtering: the MedCPT cross-encoder reranks the 32; the best 3 with a
   positive relevance logit are kept (none -> no passages);
4. answer: the passages + 3 kNN dev examples (most similar dev questions,
   near-duplicates of the test question removed) + the question, scored with
   the options in the same random order as Phase 1 (``models.option_order``).

Steps 1-3 run once and are shared: all models see exactly the same passages.

    python qwen_medmcqa/phase2_rag.py --sample 2000              # all models
    python qwen_medmcqa/phase2_rag.py --sample 2000 --model llama_3b
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import torch

try:
    from tqdm import tqdm
except ImportError:  # tqdm is optional

    def tqdm(iterable, **_):
        return iterable


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qwen_medmcqa.config import (
    CORPUS_DIR,
    DEFAULT_MODELS,
    DEV_PATH,
    ID_FIELD,
    PHASE2_DIR,
    QUESTION_FIELD,
    TEST_PATH,
    model_slug,
    resolve_model,
)
from qwen_medmcqa.models import pick_device, score_in_random_order
from qwen_medmcqa.prepare_data import fixed_sample, load_split
from qwen_medmcqa.prompts import format_question_block
from qwen_medmcqa.retrieval import (
    ARTICLE_ENCODER,
    INDEX_DIR,
    QUERY_ENCODER,
    build_knn_prompt,
    context_block,
    cross_scores,
    embed,
    generate_batch,
    load_jsonl,
    release_encoders,
    shared_knn,
)
from qwen_medmcqa.scoring import build_record, format_metrics, save_results, summarise

TEXTBOOK_DIR = CORPUS_DIR / "textbooks" / "chunk"
STATPEARLS_DIR = CORPUS_DIR / "statpearls"
STATPEARLS_CHUNKS = CORPUS_DIR / "statpearls_chunks.jsonl"
SKIP_SECTIONS = {
    "continuing education activity",
    "review questions",
    "references",
    "enhancing healthcare team outcomes",
    "nursing, allied health, and interprofessional team interventions",
    "nursing, allied health, and interprofessional team monitoring",
    "deterrence and patient education",
    "pearls and other issues",
}
CHUNK_CHARS = 1000
ARTICLE_MAX_LEN = 256
QUERY_MAX_LEN = 256
DENSE_K = 32
KEEP = 3
SETUP = "rag"
KNN_STORE = PHASE2_DIR / "knn_examples.jsonl"
RATIONALE_STORE = PHASE2_DIR / "rationales_llama_3b.jsonl"
RETRIEVAL_STORE = PHASE2_DIR / "retrieval_medcpt_corpus.jsonl"


# ----------------------------------------------------------------------------
# Corpus
# ----------------------------------------------------------------------------
def _text(el) -> str:
    return " ".join("".join(el.itertext()).split())


def build_statpearls_chunks() -> list[dict]:
    if STATPEARLS_CHUNKS.exists():
        return [
            json.loads(line)
            for line in STATPEARLS_CHUNKS.read_text(encoding="utf-8").splitlines()
        ]
    chunks = []
    for path in tqdm(sorted(STATPEARLS_DIR.rglob("*.nxml")), desc="split StatPearls"):
        try:
            root = ET.parse(path).getroot()
        except ET.ParseError:
            continue
        title_el = root.find(".//book-part-meta/title-group/title")
        title = _text(title_el) if title_el is not None else path.stem
        for sec in root.iter("sec"):
            sec_title_el = sec.find("title")
            sec_title = _text(sec_title_el) if sec_title_el is not None else ""
            if sec_title.lower() in SKIP_SECTIONS:
                continue
            buf = ""
            for p in sec.findall("p"):
                text = _text(p)
                if buf and len(buf) + len(text) > CHUNK_CHARS:
                    chunks.append(
                        {
                            "id": f"{path.stem}_{len(chunks)}",
                            "title": f"{title} -- {sec_title}",
                            "content": buf,
                        }
                    )
                    buf = ""
                buf = f"{buf} {text}".strip()
            if buf:
                chunks.append(
                    {
                        "id": f"{path.stem}_{len(chunks)}",
                        "title": f"{title} -- {sec_title}",
                        "content": buf,
                    }
                )
    STATPEARLS_CHUNKS.write_text(
        "".join(json.dumps(c, ensure_ascii=False) + "\n" for c in chunks),
        encoding="utf-8",
    )
    return chunks


def load_corpus() -> dict[str, list[dict]]:
    textbooks = []
    for path in sorted(TEXTBOOK_DIR.glob("*.jsonl")):
        textbooks += [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    return {"textbooks": textbooks, "statpearls": build_statpearls_chunks()}


def build_index(
    corpus: dict[str, list[dict]], *, shard: int = 20000, batch_size: int = 64
) -> None:
    """Article-encoder embeddings in shards of 20k passages (resumable)."""
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    for source, passages in corpus.items():
        for s, start in enumerate(range(0, len(passages), shard)):
            path = INDEX_DIR / f"{source}_{s:03d}.npy"
            if path.exists():
                continue
            part = passages[start : start + shard]
            order = sorted(range(len(part)), key=lambda i: len(part[i]["content"]))
            out = None
            for b in tqdm(range(0, len(order), batch_size), desc=f"index {source} {s}"):
                idx = order[b : b + batch_size]
                emb = embed(
                    ARTICLE_ENCODER,
                    (
                        [part[i]["title"] for i in idx],
                        [part[i]["content"] for i in idx],
                    ),
                    max_length=ARTICLE_MAX_LEN,
                )
                if out is None:
                    out = np.zeros((len(part), emb.shape[1]), dtype=np.float16)
                out[idx] = emb.astype(np.float16)
            np.save(path, out)


class DenseIndex:
    def __init__(self, corpus: dict[str, list[dict]]):
        self.passages, mats = [], []
        for source, passages in corpus.items():
            self.passages += passages
            shards = sorted(INDEX_DIR.glob(f"{source}_*.npy"))
            mats += [np.load(p) for p in shards]
        self.device = pick_device()
        self.matrix = torch.from_numpy(np.concatenate(mats)).to(self.device)
        assert len(self.matrix) == len(self.passages), (
            "index and corpus are out of sync"
        )

    def search(self, queries: list[str], k: int = DENSE_K) -> list[list[int]]:
        q = embed(QUERY_ENCODER, (queries,), max_length=QUERY_MAX_LEN)
        scores = (
            torch.from_numpy(q).to(self.device, dtype=self.matrix.dtype) @ self.matrix.T
        )
        return torch.topk(scores.float(), k, dim=1).indices.cpu().tolist()

    def text(self, i: int) -> str:
        p = self.passages[i]
        return f"{p['title']}: {p['content']}"


def rerank(index: DenseIndex, query: str, cand: list[int], keep: int) -> list[dict]:
    scores = cross_scores(query, [index.passages[i]["content"] for i in cand])
    ranked = sorted(zip(cand, scores), key=lambda x: -x[1])
    return [
        {
            "idx": i,
            "id": index.passages[i]["id"],
            "title": index.passages[i]["title"],
            "ce": round(s, 3),
        }
        for i, s in ranked[:keep]
        if s > 0
    ]


# ----------------------------------------------------------------------------
# Rationale -> retrieval -> answer
# ----------------------------------------------------------------------------
def rationale_messages(record: dict) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": "You are a medical expert."},
        {
            "role": "user",
            "content": f"{format_question_block(record)}\n\nBefore answering, explain in 2-3 "
            "sentences the key medical facts needed to answer this question.",
        },
    ]


def rationales(test: list[dict], *, batch: int = 8) -> dict[str, str]:
    store = load_jsonl(RATIONALE_STORE)
    RATIONALE_STORE.parent.mkdir(parents=True, exist_ok=True)
    todo = [r for r in test if r[ID_FIELD] not in store]
    model_id = resolve_model("llama_3b")
    with open(RATIONALE_STORE, "a", encoding="utf-8") as fout:
        for start in tqdm(range(0, len(todo), batch), desc="rationales (llama_3b)"):
            chunk = todo[start : start + batch]
            texts = generate_batch(
                [rationale_messages(r) for r in chunk], model_id, max_new_tokens=128
            )
            for r, t in zip(chunk, texts):
                store[r[ID_FIELD]] = {ID_FIELD: r[ID_FIELD], "rationale": t}
                fout.write(json.dumps(store[r[ID_FIELD]], ensure_ascii=False) + "\n")
            fout.flush()
    from qwen_medmcqa.models import load_model

    load_model.cache_clear()  # free Llama before the encoders and the scoring models
    return {k: v["rationale"] for k, v in store.items()}


def retrieve(
    test: list[dict], index: DenseIndex, rats: dict[str, str]
) -> dict[str, dict]:
    store = load_jsonl(RETRIEVAL_STORE)
    todo = [r for r in test if r[ID_FIELD] not in store]
    with open(RETRIEVAL_STORE, "a", encoding="utf-8") as fout:
        for start in tqdm(range(0, len(todo), 32), desc="retrieve + rerank"):
            chunk = todo[start : start + 32]
            queries = [f"{r[QUESTION_FIELD]} {rats[r[ID_FIELD]]}" for r in chunk]
            for r, q, cand in zip(chunk, queries, index.search(queries)):
                row = {
                    ID_FIELD: r[ID_FIELD],
                    "query": q,
                    "passages": rerank(index, q, cand, KEEP),
                }
                store[r[ID_FIELD]] = row
                fout.write(json.dumps(row, ensure_ascii=False) + "\n")
            fout.flush()
    release_encoders()
    return store


def score(test, out_path: Path, *, model_id: str, examples, retrieval, index) -> None:
    partial = out_path.with_suffix(".partial.jsonl")
    done = load_jsonl(partial)
    with open(partial, "a", encoding="utf-8") as fout:
        for record in tqdm(
            [r for r in test if r[ID_FIELD] not in done],
            desc=f"{model_slug(model_id)} {SETUP}",
        ):
            kept = retrieval[record[ID_FIELD]]["passages"]
            ctx = context_block([index.text(p["idx"]) for p in kept])
            shots = examples[record[ID_FIELD]]
            t0 = time.perf_counter()
            scores = score_in_random_order(
                record,
                lambda shown: build_knn_prompt(shown, shots, context=ctx),
                model_id,
            )
            out = build_record(
                record,
                scores_only(scores),
                setup=SETUP,
                model_id=model_id,
                inference_time_s=time.perf_counter() - t0,
                extra={
                    "option_order": scores["option_order"],
                    "shown_prediction": scores["shown_prediction"],
                    "few_shot_ids": [e[ID_FIELD] for e in shots],
                    "passages": [
                        {k: p[k] for k in ("id", "title", "ce")} for p in kept
                    ],
                    "num_passages": len(kept),
                },
            )
            done[record[ID_FIELD]] = out
            fout.write(json.dumps(out, ensure_ascii=False) + "\n")
            fout.flush()
    ordered = [done[r[ID_FIELD]] for r in test]
    metrics = summarise(ordered, setup=SETUP, model_id=model_id)
    metrics["questions_with_passages"] = sum(1 for r in ordered if r["num_passages"])
    save_results(ordered, metrics, out_path)
    partial.unlink(missing_ok=True)
    print(f"\n[{model_slug(model_id)}/{SETUP}] saved {len(ordered)} -> {out_path}")
    print(format_metrics(metrics, top_subjects=5), "\n")


def scores_only(scores: dict) -> dict:
    return {k: scores[k] for k in ("option_probs", "option_logprobs", "confidence")}


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", choices=(*DEFAULT_MODELS, "all"), default="all")
    parser.add_argument("--sample", type=int, default=2000)
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="only the first N questions of the sample",
    )
    parser.add_argument("--index-only", action="store_true")
    args = parser.parse_args()

    corpus = load_corpus()
    print({k: len(v) for k, v in corpus.items()})
    build_index(corpus)
    if args.index_only:
        return 0
    test = fixed_sample(load_split(TEST_PATH), args.sample)
    if args.limit:
        test = test[: args.limit]
    suffix = f"_sample{args.sample}" + (f"_limit{args.limit}" if args.limit else "")
    examples = shared_knn(test, load_split(DEV_PATH), KNN_STORE, progress=tqdm)
    index = DenseIndex(corpus)
    retrieval = retrieve(test, index, rationales(test))

    for name in DEFAULT_MODELS if args.model == "all" else [args.model]:
        model_id = resolve_model(name)
        score(
            test,
            PHASE2_DIR / f"{model_slug(model_id)}_{SETUP}{suffix}.json",
            model_id=model_id,
            examples=examples,
            retrieval=retrieval,
            index=index,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
