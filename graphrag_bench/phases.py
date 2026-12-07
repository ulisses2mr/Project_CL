"""Phase 1 (zero-shot, few-shot) and Phase 2 (RAG) on GraphRAG-Bench medical.

Open-ended answers to the 411 test questions. For every question and setup:
the greedy answer with per-token log-probs, and (``--samples N``) N answers
sampled at temperature 0.7 for Phase 4.

Setups (same instruction everywhere: answer in 1-2 sentences)
- zero_shot  question only
- few_shot   + 3 dev examples of the same question_type (fixed per question)
- rag        few_shot + top-3 passages of the GraphRAG-Bench medical corpus,
             MedCPT pipeline of the MedMCQA Phase 2: query = question +
             Llama 3B rationale -> dense top-32 -> MedCPT cross-encoder ->
             keep the top 3 with a positive score. Retrieval is computed
             once and shared by all models.

The corpus is the one shipped with GraphRAG-Bench (one 1.05M-character
document), split into ~1000-character chunks on sentence boundaries with one
sentence of overlap; Phase 3 (GraphRAG) uses the same corpus.

Records follow the shared contract (``Plano_Deadline2.md``) and keep
``answer`` / ``evidence`` so ``evaluate.py`` can score them directly.
Everything is resumable (``*.partial.jsonl``).

    python graphrag_bench/phases.py --setups zero_shot few_shot rag            # greedy only
    python graphrag_bench/phases.py --setups zero_shot few_shot rag --samples 10
    python graphrag_bench/phases.py --model baseline_instruct --setups zero_shot
    python graphrag_bench/phases.py --split calibration --samples 10   # Phase 4 thresholds
"""

# ruff: noqa: E402
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from graphrag_bench.generation import greedy_batch, sample_answers
from qwen_medmcqa.config import RANDOM_SEED, model_slug, resolve_model

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover

    def tqdm(iterable, **_):
        return iterable


SPLITS = ROOT / "data" / "splits"
CORPUS_PATH = ROOT / "data" / "graphrag_bench_corpus" / "medical.json"
INDEX_DIR = ROOT / "data" / "graphrag_bench_corpus" / "index"
OUT_DIR = ROOT / "outputs" / "graphrag_bench"
PHASE_DIR = {"zero_shot": OUT_DIR / "phase1", "few_shot": OUT_DIR / "phase1", "rag": OUT_DIR / "phase2"}
PHASE4_DIR = OUT_DIR / "phase4"  # greedy + sampled answers used for abstention
CHUNKS_PATH = OUT_DIR / "phase2" / "corpus_chunks.jsonl"
RATIONALE_STORE = OUT_DIR / "phase2" / "rationales_llama_3b.jsonl"
RETRIEVAL_STORE = OUT_DIR / "phase2" / "retrieval_medcpt.jsonl"

SETUPS = ("zero_shot", "few_shot", "rag")
FEW_SHOT_K = 3
CHUNK_CHARS = 1000
DENSE_K = 32
KEEP = 3
MAX_NEW_TOKENS = 128
SAMPLE_TEMPERATURE = 0.7
# Creative Generation is excluded from the evaluation (gold answers are free
# texts the metric was not validated on): no samples, and not in calibration.
SKIP_TYPES = {"Creative Generation"}
RESTART_EXIT_CODE = 3  # --restart-every: the process exits with this code so a supervisor relaunches it
_sampled_in_process = 0
RESTART_MPS_BYTES = 9e9  # with --restart-every, also restart once MPS holds this much memory


def _mps_driver_bytes() -> float:
    import torch

    return torch.mps.driver_allocated_memory() if torch.backends.mps.is_available() else 0.0

SYSTEM = ("You are a medical expert. Answer the question accurately and concisely, in 1-2 sentences. "
          "State the answer directly, without restating the question.")
SYSTEM_RAG = SYSTEM + " Use the provided passages when they are relevant."
_SENT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(])")


def load_json(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return data.get("records", data) if isinstance(data, dict) else data


def load_jsonl(path: Path, key: str = "id") -> dict[str, dict]:
    if not path.exists():
        return {}
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    return {r[key]: r for r in rows}


def stable_seed(*parts) -> int:
    return int(hashlib.sha256(":".join(map(str, parts)).encode()).hexdigest()[:8], 16)


# ----------------------------------------------------------------------------
# Prompts
# ----------------------------------------------------------------------------
def few_shot_examples(test: list[dict], dev: list[dict]) -> dict[str, list[dict]]:
    """3 dev examples of the same question_type, fixed per question (seeded)."""
    by_type: dict[str, list[dict]] = {}
    for d in dev:
        by_type.setdefault(d["question_type"], []).append(d)
    return {q["id"]: random.Random(stable_seed(RANDOM_SEED, "fewshot", q["id"]))
            .sample(by_type[q["question_type"]], FEW_SHOT_K) for q in test}


def build_messages(q: dict, setup: str, examples: list[dict] | None, passages: list[str] | None) -> list[dict]:
    msgs = [{"role": "system", "content": SYSTEM_RAG if setup == "rag" else SYSTEM}]
    if setup in ("few_shot", "rag"):
        for ex in examples:
            msgs += [{"role": "user", "content": f"Question: {ex['question']}"},
                     {"role": "assistant", "content": ex["answer"]}]
    user = f"Question: {q['question']}"
    if setup == "rag":
        ctx = "\n\n".join(f"[{i + 1}] {p}" for i, p in enumerate(passages)) or "(no relevant passage found)"
        user = f"Passages:\n{ctx}\n\n{user}"
    msgs.append({"role": "user", "content": user})
    return msgs


# ----------------------------------------------------------------------------
# Corpus, index, retrieval (Phase 2)
# ----------------------------------------------------------------------------
def corpus_chunks() -> list[dict]:
    if CHUNKS_PATH.exists():
        return list(load_jsonl(CHUNKS_PATH).values())
    text = " ".join(json.loads(CORPUS_PATH.read_text(encoding="utf-8"))[0]["context"].split())
    sents = [s for s in _SENT_RE.split(text) if s.strip()]
    chunks, cur = [], []
    for s in sents:
        if cur and len(" ".join(cur)) + len(s) > CHUNK_CHARS:
            chunks.append(" ".join(cur))
            cur = cur[-1:]  # one sentence of overlap
        cur.append(s)
    if cur:
        chunks.append(" ".join(cur))
    rows = [{"id": f"medical-{i:05d}", "title": "", "content": c} for i, c in enumerate(chunks)]
    CHUNKS_PATH.parent.mkdir(parents=True, exist_ok=True)
    CHUNKS_PATH.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return rows


def article_index(chunks: list[dict]) -> np.ndarray:
    from qwen_medmcqa.retrieval import ARTICLE_ENCODER, embed

    path = INDEX_DIR / "medcpt_articles.npy"
    if path.exists():
        mat = np.load(path)
        if len(mat) == len(chunks):
            return mat
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    out = []
    for b in tqdm(range(0, len(chunks), 32), desc="index corpus (MedCPT)"):
        part = chunks[b:b + 32]
        out.append(embed(ARTICLE_ENCODER, ([c["title"] for c in part], [c["content"] for c in part]),
                         max_length=512).astype(np.float32))
    mat = np.concatenate(out)
    np.save(path, mat)
    return mat


def stores(split: str) -> tuple[Path, Path]:
    """Rationale and retrieval stores: Phase 2 files for test, phase4/ for the calibration split."""
    if split.startswith("test"):
        return RATIONALE_STORE, RETRIEVAL_STORE
    return PHASE4_DIR / f"rationales_llama_3b_{split}.jsonl", PHASE4_DIR / f"retrieval_medcpt_{split}.jsonl"


def rationales(test: list[dict], *, batch: int = 4, store_path: Path = RATIONALE_STORE) -> dict[str, str]:
    from qwen_medmcqa.retrieval import generate_batch

    store = load_jsonl(store_path)
    todo = [q for q in test if q["id"] not in store]
    model_id = resolve_model("llama_3b")
    store_path.parent.mkdir(parents=True, exist_ok=True)
    with open(store_path, "a", encoding="utf-8") as fout:
        for b in tqdm(range(0, len(todo), batch), desc="rationales (llama_3b)"):
            part = todo[b:b + batch]
            msgs = [[{"role": "system", "content": "You are a medical expert."},
                     {"role": "user", "content": f"Question: {q['question']}\n\nBefore answering, explain in 2-3 "
                                                 "sentences the key medical facts needed to answer this question."}]
                    for q in part]
            for q, t in zip(part, generate_batch(msgs, model_id, max_new_tokens=128)):
                store[q["id"]] = {"id": q["id"], "rationale": t}
                fout.write(json.dumps(store[q["id"]], ensure_ascii=False) + "\n")
            fout.flush()
    return {k: v["rationale"] for k, v in store.items()}


def retrieve(test: list[dict], split: str = "test") -> dict[str, dict]:
    rationale_path, retrieval_path = stores(split)
    store = load_jsonl(retrieval_path)
    todo = [q for q in test if q["id"] not in store]
    if not todo:
        return store
    from qwen_medmcqa.retrieval import QUERY_ENCODER, cross_scores, embed, release_encoders

    rats = rationales(test, store_path=rationale_path)
    from qwen_medmcqa.models import load_model

    load_model.cache_clear()  # free Llama before the encoders
    chunks = corpus_chunks()
    mat = article_index(chunks)
    retrieval_path.parent.mkdir(parents=True, exist_ok=True)
    with open(retrieval_path, "a", encoding="utf-8") as fout:
        for b in tqdm(range(0, len(todo), 16), desc="retrieve + rerank"):
            part = todo[b:b + 16]
            queries = [f"{q['question']} {rats[q['id']]}" for q in part]
            qe = embed(QUERY_ENCODER, (queries,), max_length=256)
            top = np.argsort(-(qe @ mat.T), axis=1)[:, :DENSE_K]
            for q, query, cand in zip(part, queries, top.tolist()):
                ce = cross_scores(query, [chunks[i]["content"] for i in cand])
                ranked = sorted(zip(cand, ce), key=lambda x: -x[1])
                passages = [{"id": chunks[i]["id"], "ce": round(s, 3), "text": chunks[i]["content"]}
                            for i, s in ranked[:KEEP] if s > 0]
                store[q["id"]] = {"id": q["id"], "query": query, "passages": passages}
                fout.write(json.dumps(store[q["id"]], ensure_ascii=False) + "\n")
            fout.flush()
    release_encoders()
    return store


# ----------------------------------------------------------------------------
# Generation
# ----------------------------------------------------------------------------
def output_path(setup: str, model_name: str, split: str = "test", *, phase4: bool = False) -> Path:
    """Phase 1/2 greedy runs -> phase1/, phase2/. Runs with samples (Phase 4) -> phase4/."""
    suffix = "" if split == "test" else f"_{split}"
    return (PHASE4_DIR if phase4 else PHASE_DIR[setup]) / f"{model_name}_{setup}{suffix}.json"


def run_setup(test, setup: str, model_name: str, *, examples, retrieval, n_samples: int, batch: int,
              split: str = "test", restart_every: int = 0) -> Path:
    model_id = resolve_model(model_name)
    out_path = output_path(setup, model_name, split, phase4=n_samples > 0)
    partial = out_path.with_suffix(".partial.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = load_jsonl(partial)
    if not done:
        # resume from a finished run; Phase 4 starts from the Phase 1/2 greedy answers
        # (same prompts, deterministic), so only the samples are new
        for src in (out_path, output_path(setup, model_name, split)):
            if src.exists():
                done = {r["id"]: r for r in load_json(src)}
                break

    def messages(q):
        ctx = [p["text"] for p in retrieval[q["id"]]["passages"]] if setup == "rag" else None
        return build_messages(q, setup, examples.get(q["id"]), ctx)

    def record(q, g):
        return {
            "id": q["id"], "question": q["question"], "question_type": q["question_type"],
            "gold_answer": q["answer"], "answer": q["answer"], "evidence": q["evidence"],
            "prediction": g["text"], "mean_logprob": g["mean_logprob"], "token_logprobs": g["token_logprobs"],
            "num_tokens": g["num_tokens"], "truncated": g["truncated"],
            "samples": [], "sample_mean_logprobs": [],
            "setup": setup, "model": model_slug(model_id),
            "few_shot_ids": [e["id"] for e in examples.get(q["id"], [])] if setup != "zero_shot" else [],
            "context": retrieval[q["id"]]["passages"] if setup == "rag" else None,
        }

    def flush():
        partial.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in done.values()), encoding="utf-8")

    # 1) greedy answers
    todo = [q for q in test if q["id"] not in done]
    for b in tqdm(range(0, len(todo), batch), desc=f"{model_name} {setup} greedy"):
        part = todo[b:b + batch]
        for q, g in zip(part, greedy_batch([messages(q) for q in part], model_id, max_new_tokens=MAX_NEW_TOKENS)):
            done[q["id"]] = record(q, g)
        flush()

    # 2) sampled answers (Phase 4)
    if n_samples:
        todo = [q for q in test if q["question_type"] not in SKIP_TYPES and len(done[q["id"]]["samples"]) < n_samples]
        for k, q in enumerate(tqdm(todo, desc=f"{model_name} {setup} samples x{n_samples}")):
            s = sample_answers(messages(q), model_id, n=n_samples, max_new_tokens=MAX_NEW_TOKENS,
                               seed=stable_seed(RANDOM_SEED, "sample", setup, q["id"]))
            done[q["id"]].update(samples=[x["text"] for x in s], sample_mean_logprobs=[x["mean_logprob"] for x in s])
            if k % 10 == 9 or k == len(todo) - 1:
                flush()
            global _sampled_in_process
            _sampled_in_process += 1
            if restart_every and (_sampled_in_process >= restart_every or _mps_driver_bytes() > RESTART_MPS_BYTES):
                # MPS keeps a compiled graph for every new tensor shape (the KV cache grows one token
                # per step and prompt lengths differ), so a long sampling run grows past 25 GB; a fresh
                # process (resumed from the partial file) resets it
                flush()
                print(f"restart after {_sampled_in_process} sampled questions", flush=True)
                sys.exit(RESTART_EXIT_CODE)

    records = [done[q["id"]] for q in test]
    meta = {"setup": setup, "model": model_slug(model_id), "n": len(records), "max_new_tokens": MAX_NEW_TOKENS,
            "few_shot_k": FEW_SHOT_K if setup != "zero_shot" else 0, "samples": n_samples,
            "sample_temperature": SAMPLE_TEMPERATURE, "split": split,
            "sample_skip_types": sorted(SKIP_TYPES) if n_samples else [], "system_prompt": SYSTEM_RAG if setup == "rag" else SYSTEM}
    out_path.write_text(json.dumps({"meta": meta, "records": records}, ensure_ascii=False, indent=1), encoding="utf-8")
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="llama_3b")
    parser.add_argument("--setups", nargs="+", default=list(SETUPS), choices=SETUPS)
    parser.add_argument("--samples", type=int, default=0, help="sampled answers per question (Phase 4 uses 10)")
    parser.add_argument("--split", default="test", choices=("test", "calibration"),
                        help="calibration: the 205-question split used to pick abstention thresholds (Phase 4); "
                             "Creative Generation is left out")
    parser.add_argument("--limit", type=int, default=None, help="first N questions (smoke test)")
    parser.add_argument("--restart-every", type=int, default=0,
                        help=f"exit with code {RESTART_EXIT_CODE} after N sampled questions (relaunch to resume)")
    parser.add_argument("--batch", type=int, default=4)
    args = parser.parse_args()

    test = load_json(SPLITS / f"{args.split}.json")
    if args.split != "test":
        test = [q for q in test if q["question_type"] not in SKIP_TYPES]
    test = test[: args.limit]
    dev = load_json(SPLITS / "dev.json")
    examples = few_shot_examples(test, dev)
    retrieval = retrieve(test, args.split) if "rag" in args.setups else {}
    # a smoke test never overwrites the full outputs
    split_tag = args.split if args.limit is None else f"{args.split}_smoke{args.limit}"
    for setup in args.setups:
        path = run_setup(test, setup, args.model, examples=examples, retrieval=retrieval,
                         n_samples=args.samples, batch=args.batch, split=split_tag,
                         restart_every=args.restart_every)
        print(f"{setup}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
