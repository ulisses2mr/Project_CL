"""Phase 3: GraphRAG on GraphRAG-Bench medical (same questions, corpus chunks,
prompt and generation code as phases.py, so only the retrieval structure differs).

    # 3.1 extract triples from the Phase 2 chunks (resumable), build + save the graph
    python graphrag_bench/phase3_graphrag.py build
    python graphrag_bench/phase3_graphrag.py build --limit-chunks 40     # timing test first

    # 3.2 retrieval smoke test on 20 dev questions, with a runtime estimate
    python graphrag_bench/phase3_graphrag.py check --n 20

    # 3.3 / 3.4 greedy answer + log-probs + 10 samples + gpc, per model
    python graphrag_bench/phase3_graphrag.py run --split test --model llama_3b
    python graphrag_bench/phase3_graphrag.py run --split calibration --model llama_3b   # tau for Phase 4

Model-independent steps (triples, graph, question entities, retrieval) run once and
are cached; every model sees the same graph context. Everything is resumable.
Scoring: python graphrag_bench/evaluate.py <phase1/2/3 files>, then phase3_report.py.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover

    def tqdm(iterable, **_):
        return iterable


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from graphrag_bench import graphrag as gr
from graphrag_bench.generation import greedy_batch, sample_answers
from graphrag_bench import phases as P
from graphrag_bench.phases import (
    FEW_SHOT_K,
    MAX_NEW_TOKENS,
    OUT_DIR,
    SAMPLE_TEMPERATURE,
    SPLITS,
    SYSTEM,
    build_messages,
    corpus_chunks,
    few_shot_examples,
    load_json,
    load_jsonl,
    stable_seed,
)
from qwen_medmcqa.config import DEFAULT_MODELS, RANDOM_SEED, model_slug, resolve_model

GRAPH_DIR = ROOT / "data" / "graphrag_bench_corpus" / "graph"
PHASE3_DIR = OUT_DIR / "phase3"
EXTRACTOR = "llama_3b"  # Qwen 0.5B does not produce usable triples
SETUP = "graphrag"
GREEDY_BATCHES_PER_PROCESS = 80  # greedy: relaunch every 80 batches (see run_graphrag)
SYSTEM_GRAPH = (
    SYSTEM + " Use the provided knowledge-graph facts when they are relevant."
)
# hybrid variant (--rag-passages): the Phase 2 RAG prompt + the graph facts, so that
# hybrid - RAG measures only what the graph adds
SYSTEM_HYBRID = (
    SYSTEM
    + " Use the provided passages and knowledge-graph facts when they are relevant."
)


# ----------------------------------------------------------------------------
# Prompt: identical to the Phase 2 RAG prompt, graph facts instead of passages
# ----------------------------------------------------------------------------
def build_graph_messages(
    q: dict, examples: list[dict], ctx_text: str, passages: list[str] | None = None
) -> list[dict]:
    msgs = build_messages(
        q, "few_shot", examples, None
    )  # system + 3 shots + "Question: ..."
    msgs[0]["content"] = SYSTEM_GRAPH
    facts = f"Knowledge-graph facts:\n{ctx_text or '(no relevant fact found)'}\n\n"
    if passages is not None:  # hybrid: same passages block as the RAG prompt, then the facts
        msgs[0]["content"] = SYSTEM_HYBRID
        ctx = (
            "\n\n".join(f"[{i + 1}] {p}" for i, p in enumerate(passages))
            or "(no relevant passage found)"
        )
        facts = f"Passages:\n{ctx}\n\n" + facts
    msgs[-1]["content"] = facts + msgs[-1]["content"]
    return msgs


# ----------------------------------------------------------------------------
# MedCPT encoders -> graphrag.Backend
# ----------------------------------------------------------------------------
def make_backend() -> gr.Backend:
    from qwen_medmcqa import retrieval as R

    def batched(call, items: list[str], bs: int = 128) -> np.ndarray:
        parts = [call(items[s : s + bs]) for s in range(0, len(items), bs)]
        return np.concatenate(parts) if parts else np.zeros((0, 768), dtype=np.float32)

    def name_embed(texts):
        v = batched(lambda b: R.embed(R.QUERY_ENCODER, (b,), max_length=32), texts)
        return v / np.clip(np.linalg.norm(v, axis=1, keepdims=True), 1e-9, None)

    def query_embed(texts):
        return batched(lambda b: R.embed(R.QUERY_ENCODER, (b,), max_length=256), texts)

    def triple_embed(heads, texts):
        parts = [
            R.embed(
                R.ARTICLE_ENCODER,
                (heads[s : s + 128], texts[s : s + 128]),
                max_length=64,
            )
            for s in range(0, len(texts), 128)
        ]
        return np.concatenate(parts) if parts else np.zeros((0, 768), dtype=np.float32)

    return gr.Backend(name_embed, query_embed, triple_embed, R.cross_scores)


def load_retriever(params: gr.RetrievalParams) -> gr.GraphRetriever:
    names = json.loads((GRAPH_DIR / "node_names.json").read_text(encoding="utf-8"))
    emb = np.load(GRAPH_DIR / "node_emb.npy").astype(np.float32)
    return gr.GraphRetriever(
        gr.load_graph(GRAPH_DIR), names, emb, make_backend(), params
    )


def free_llm() -> None:
    from qwen_medmcqa.models import load_model

    load_model.cache_clear()


# ----------------------------------------------------------------------------
# 3.1 build
# ----------------------------------------------------------------------------
def cmd_build(args) -> int:
    from qwen_medmcqa.retrieval import generate_batch, release_encoders

    GRAPH_DIR.mkdir(parents=True, exist_ok=True)
    chunks = corpus_chunks()  # the very chunks of Phase 2 (same ids, same text)
    if args.limit_chunks:
        chunks = chunks[: args.limit_chunks]
    # the tag covers the chunks and the extraction prompt: a new prompt never reuses old triples
    tag = hashlib.sha256(
        (
            "".join(c["content"] for c in chunks)
            + gr.EXTRACT_SYSTEM
            + gr.EXTRACT_USER
            + "dangling-filter"
        ).encode()
    ).hexdigest()[:8]
    print(f"{len(chunks)} chunks (Phase 2 corpus), triples store tag {tag}")

    model_id = resolve_model(EXTRACTOR)
    from qwen_medmcqa.models import load_model

    from graphrag_bench.generation import _fast_decoding

    t0 = time.perf_counter()
    # same greedy outputs (checked: 8/8 identical), ~2.2x faster on MPS
    with _fast_decoding(load_model(model_id)[1]):
        extracted = gr.extract_all(
            chunks,
            lambda msgs: generate_batch(
                msgs, model_id, max_new_tokens=args.max_new_tokens
            ),
            GRAPH_DIR / f"triples_{EXTRACTOR}_{tag}.jsonl",
            batch=args.batch,
            progress=tqdm,
        )
    print(
        f"extraction pass took {time.perf_counter() - t0:.0f}s (resumed chunks are free)"
    )
    free_llm()

    G = gr.build_graph(chunks, extracted)
    stats = gr.graph_stats(
        G, len(chunks), sum(1 for c in chunks if extracted[c["id"]]["triples"])
    )
    gr.save_graph(G, stats, GRAPH_DIR)
    gr.write_edge_check(
        G, {c["id"]: c["content"] for c in chunks}, GRAPH_DIR / "edge_check.md"
    )
    names = list(G.nodes)
    np.save(
        GRAPH_DIR / "node_emb.npy", make_backend().name_embed(names).astype(np.float16)
    )
    (GRAPH_DIR / "node_names.json").write_text(
        json.dumps(names, ensure_ascii=False), encoding="utf-8"
    )
    release_encoders()
    print(json.dumps({k: v for k, v in stats.items() if k != "top_hubs"}, indent=1))
    print(
        f"top hubs: {stats['top_hubs'][:5]}\nverify 10 edges by hand: {GRAPH_DIR / 'edge_check.md'}"
    )
    return 0


# ----------------------------------------------------------------------------
# Shared, model-independent steps
# ----------------------------------------------------------------------------
def select(split: str, limit: int | None) -> list[dict]:
    return load_json(SPLITS / f"{split}.json")[:limit]


def get_entities(
    records: list[dict], store_path: Path, *, batch: int = 8
) -> dict[str, list[str]]:
    from qwen_medmcqa.retrieval import generate_batch

    store = load_jsonl(store_path)
    todo = [r for r in records if r["id"] not in store]
    store_path.parent.mkdir(parents=True, exist_ok=True)
    with open(store_path, "a", encoding="utf-8") as fout:
        for s in tqdm(
            range(0, len(todo), batch), desc=f"question entities ({EXTRACTOR})"
        ):
            part = todo[s : s + batch]
            outs = generate_batch(
                [gr.entity_messages(r["question"]) for r in part],
                resolve_model(EXTRACTOR),
                max_new_tokens=96,
            )
            for r, raw in zip(part, outs):
                store[r["id"]] = {
                    "id": r["id"],
                    "entities": gr.parse_entities(raw),
                    "raw": raw,
                }
                fout.write(json.dumps(store[r["id"]], ensure_ascii=False) + "\n")
            fout.flush()
    if todo:
        free_llm()  # free Llama before the encoders
    return {r["id"]: store[r["id"]]["entities"] for r in records}


def get_retrieval(records, entities, retriever, store_path: Path) -> dict[str, dict]:
    from qwen_medmcqa.retrieval import release_encoders

    store = load_jsonl(store_path)
    todo = [r for r in records if r["id"] not in store]
    with open(store_path, "a", encoding="utf-8") as fout:
        for r in tqdm(todo, desc="graph retrieval"):
            store[r["id"]] = {
                "id": r["id"],
                **retriever.retrieve(r["question"], entities[r["id"]]),
            }
            fout.write(json.dumps(store[r["id"]], ensure_ascii=False) + "\n")
            fout.flush()
    release_encoders()
    return store


# ----------------------------------------------------------------------------
# 3.2 check
# ----------------------------------------------------------------------------
def cmd_check(args) -> int:
    params = gr.RetrievalParams(
        link_thr=args.link_thr, hops=args.hops, top_k=args.top_k
    )
    records = select(args.split, args.n)
    t0 = time.perf_counter()
    entities = get_entities(
        records, PHASE3_DIR / f"entities_{EXTRACTOR}_{args.split}.jsonl"
    )
    t_ent = (time.perf_counter() - t0) / len(records)
    retriever = load_retriever(params)
    results = []
    for r in records:
        res = retriever.retrieve(r["question"], entities[r["id"]])
        results.append(res)
        print(f"\n[{r['question_type']}] {r['question'][:140]}")
        print("  entities:", [(l["entity"], l["node"], l["sim"]) for l in res["links"]])
        print(
            f"  triples={len(res['triples'])} gpc={res['gpc']:.2f} t={res['retrieval_seconds']:.2f}s"
        )
        for t in res["triples"][:5]:
            print(
                f"    {t['head']} -[{t['relation']}]-> {t['tail']}  (ce={t['ce']}, path={t['on_path']})"
            )
    sims = [l["sim"] for res in results for l in res["links"]]
    print("\n--- summary (use it to tune --link-thr) ---")
    print(
        f"questions={len(results)}  mean entities={np.mean([x['n_question_entities'] for x in results]):.1f}"
    )
    print(
        f"linked rate={np.mean([x['n_linked'] / max(1, x['n_question_entities']) for x in results]):.2f}  "
        f"mean gpc={np.mean([x['gpc'] for x in results]):.2f}  empty context={sum(not x['triples'] for x in results)}"
    )
    if sims:
        print(
            "top-1 link cosine quantiles 10/50/90:",
            np.round(np.quantile(sims, [0.1, 0.5, 0.9]), 3).tolist(),
        )
    rt = np.mean([x["retrieval_seconds"] for x in results])
    print(
        f"runtime/question: entities {t_ent:.2f}s (llama_3b, once) + retrieval {rt:.2f}s"
    )
    print(
        f"estimate for test (411) + calibration (205): {(t_ent + rt) * 616 / 60:.1f} min before answer generation"
    )
    return 0


# ----------------------------------------------------------------------------
# 3.3 / 3.4 run (mirrors phases.run_setup: greedy, then samples, resumable)
# ----------------------------------------------------------------------------
def run_graphrag(
    test,
    model_name: str,
    *,
    examples,
    retrieval,
    chunk_text,
    n_source_chunks: int,
    n_samples: int,
    batch: int,
    out_path: Path,
    params: gr.RetrievalParams,
    restart_every: int = 0,
    rag_passages: dict[str, list[str]] | None = None,
) -> Path:
    model_id = resolve_model(model_name)
    partial = out_path.with_suffix(".partial.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = load_jsonl(partial)
    if not done and out_path.exists():  # greedy run finished earlier: add samples to it
        prev = load_json(out_path)
        done = {r["id"]: r for r in (prev["records"] if isinstance(prev, dict) else prev)}

    def messages(q):
        r = retrieval[q["id"]]
        return build_graph_messages(
            q,
            examples[q["id"]],
            gr.format_context(r["triples"], chunk_text, n_source_chunks),
            rag_passages[q["id"]] if rag_passages is not None else None,
        )

    def record(q, g):
        r = retrieval[q["id"]]
        return {
            "id": q["id"],
            "question": q["question"],
            "question_type": q["question_type"],
            "gold_answer": q["answer"],
            "answer": q["answer"],
            "evidence": q["evidence"],  # kept for evaluate.py
            "prediction": g["text"],
            "mean_logprob": g["mean_logprob"],
            "token_logprobs": g["token_logprobs"],
            "num_tokens": g["num_tokens"],
            "truncated": g["truncated"],
            "samples": [],
            "sample_mean_logprobs": [],
            "setup": SETUP,
            "model": model_slug(model_id),
            "few_shot_ids": [e["id"] for e in examples[q["id"]]],
            "context": {
                "seeds": r["seeds"],
                "links": r["links"],
                "triples": r["triples"],
            },
            "gpc": r["gpc"],
            "n_question_entities": r["n_question_entities"],
            "n_linked": r["n_linked"],
        }

    def flush():
        partial.write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in done.values()),
            encoding="utf-8",
        )

    todo = [q for q in test if q["id"] not in done]
    for b in tqdm(range(0, len(todo), batch), desc=f"{model_name} {SETUP} greedy"):
        part = todo[b : b + batch]
        for q, g in zip(
            part,
            greedy_batch(
                [messages(q) for q in part], model_id, max_new_tokens=MAX_NEW_TOKENS
            ),
        ):
            done[q["id"]] = record(q, g)
        flush()
        # MPS memory grows from batch to batch in this process until macOS swaps
        # (a batch went from ~30 s to ~40 min): exit and let the supervisor relaunch
        # (everything done is kept; entities and retrieval are cached).
        if b // batch + 1 < -(-len(todo) // batch) and (
            b // batch + 1 >= GREEDY_BATCHES_PER_PROCESS
            or P._mps_driver_bytes() > P.RESTART_MPS_BYTES
        ):
            print(f"restart after {b // batch + 1} greedy batches", flush=True)
            sys.exit(P.RESTART_EXIT_CODE)

    if n_samples:
        # no samples for Creative Generation (excluded from Phase 4, as in phases.py)
        todo = [
            q
            for q in test
            if q["question_type"] not in P.SKIP_TYPES
            and len(done[q["id"]]["samples"]) < n_samples
        ]
        for k, q in enumerate(
            tqdm(todo, desc=f"{model_name} {SETUP} samples x{n_samples}")
        ):
            s = sample_answers(
                messages(q),
                model_id,
                n=n_samples,
                max_new_tokens=MAX_NEW_TOKENS,
                seed=stable_seed(RANDOM_SEED, "sample", SETUP, q["id"]),
            )
            done[q["id"]].update(
                samples=[x["text"] for x in s],
                sample_mean_logprobs=[x["mean_logprob"] for x in s],
            )
            if k % 10 == 9 or k == len(todo) - 1:
                flush()
            # long sampling runs grow the MPS caches: exit and let a supervisor relaunch (resumes)
            if restart_every and (
                k + 1 >= restart_every or P._mps_driver_bytes() > P.RESTART_MPS_BYTES
            ):
                flush()
                print(f"restart after {k + 1} sampled questions", flush=True)
                sys.exit(P.RESTART_EXIT_CODE)

    records = [done[q["id"]] for q in test]
    stats_path = GRAPH_DIR / "stats.json"
    meta = {
        "setup": SETUP,
        "model": model_slug(model_id),
        "n": len(records),
        "max_new_tokens": MAX_NEW_TOKENS,
        "few_shot_k": FEW_SHOT_K,
        "samples": n_samples,
        "sample_temperature": SAMPLE_TEMPERATURE,
        "sample_skip_types": sorted(P.SKIP_TYPES) if n_samples else [],
        "system_prompt": SYSTEM_HYBRID if rag_passages is not None else SYSTEM_GRAPH,
        "rag_passages": rag_passages is not None,
        "retrieval": asdict(params),
        "source_chunks": n_source_chunks,
        "graph": json.loads(stats_path.read_text(encoding="utf-8"))
        if stats_path.exists()
        else None,
        "mean_gpc": sum(r["gpc"] for r in records) / len(records),
        "empty_context": sum(1 for r in records if not r["context"]["triples"]),
    }
    out_path.write_text(
        json.dumps({"meta": meta, "records": records}, ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    partial.unlink(missing_ok=True)
    return out_path


def cmd_run(args) -> int:
    params = gr.RetrievalParams(
        link_thr=args.link_thr, hops=args.hops, top_k=args.top_k
    )
    test = select(args.split, args.limit)
    if args.split == "calibration":  # calibration only serves the variant choice and Phase 4, both without CG
        test = [q for q in test if q["question_type"] not in P.SKIP_TYPES]
    examples = few_shot_examples(
        test, load_json(SPLITS / "dev.json")
    )  # same shots as Phase 1/2
    entities = get_entities(
        test, PHASE3_DIR / f"entities_{EXTRACTOR}_{args.split}.jsonl"
    )
    retrieval = get_retrieval(
        test,
        entities,
        load_retriever(params),
        PHASE3_DIR / f"retrieval_graph_{args.split}_{params.tag()}.jsonl",
    )
    chunk_text = (
        {c["id"]: c["content"] for c in corpus_chunks()} if args.source_chunks else None
    )
    src = (
        f"_src{args.source_chunks}" if args.source_chunks else ""
    )  # variant with source passages
    rag_passages = None
    if args.rag_passages:  # hybrid: the Phase 2 MedCPT passages of the same question
        rag = P.retrieve(test, args.split)
        rag_passages = {q["id"]: [x["text"] for x in rag[q["id"]]["passages"]] for q in test}
        src += "_hybrid"
    suffix = ("" if args.split == "test" else f"_{args.split}") + (
        f"_limit{args.limit}" if args.limit else ""
    )
    for name in DEFAULT_MODELS if args.model == "all" else [args.model]:
        path = run_graphrag(
            test,
            name,
            examples=examples,
            retrieval=retrieval,
            chunk_text=chunk_text,
            n_source_chunks=args.source_chunks,
            n_samples=args.samples,
            batch=args.batch,
            out_path=PHASE3_DIR / f"{name}_{SETUP}{src}{suffix}.json",
            params=params,
            restart_every=args.restart_every,
            rag_passages=rag_passages,
        )
        print(f"{SETUP}/{name}: {path}")
        free_llm()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    def retrieval_args(p):
        p.add_argument("--link-thr", type=float, default=gr.RetrievalParams.link_thr)
        p.add_argument("--hops", type=int, default=gr.RetrievalParams.hops)
        p.add_argument("--top-k", type=int, default=gr.RetrievalParams.top_k)

    b = sub.add_parser("build")
    b.add_argument(
        "--limit-chunks",
        type=int,
        default=None,
        help="only the first N chunks (timing test)",
    )
    b.add_argument("--batch", type=int, default=8)
    b.add_argument("--max-new-tokens", type=int, default=512)
    b.set_defaults(fn=cmd_build)

    c = sub.add_parser("check")
    c.add_argument("--split", default="dev")
    c.add_argument("--n", type=int, default=20)
    retrieval_args(c)
    c.set_defaults(fn=cmd_check)

    r = sub.add_parser("run")
    r.add_argument("--split", choices=("test", "calibration"), default="test")
    r.add_argument("--model", choices=(*DEFAULT_MODELS, "all"), default="llama_3b")
    r.add_argument(
        "--samples",
        type=int,
        default=10,
        help="sampled answers per question (Task 3.3: 10)",
    )
    r.add_argument(
        "--limit", type=int, default=None, help="first N questions (smoke test)"
    )
    r.add_argument("--batch", type=int, default=1)  # batches of 4 stall MPS on some prompts (memory > 20 GB)
    r.add_argument(
        "--restart-every",
        type=int,
        default=0,
        help=f"exit with code {P.RESTART_EXIT_CODE} after N sampled questions (relaunch to resume)",
    )
    r.add_argument(
        "--source-chunks",
        type=int,
        default=0,
        help="append the N most cited source passages to the graph facts (default: facts only)",
    )
    r.add_argument(
        "--rag-passages",
        action="store_true",
        help="hybrid: the Phase 2 RAG passages + the graph facts (file tag _hybrid)",
    )
    retrieval_args(r)
    r.set_defaults(fn=cmd_run)

    args = parser.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
