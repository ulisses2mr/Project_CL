"""Phase 3 on MedMCQA: GraphRAG over the Phase 2 passages (same 2000 questions).

The method is the GraphRAG-Bench one (``graphrag_bench/graphrag.py``):

1. ``build``: the passages Phase 2 retrieved for the sample (textbooks +
   StatPearls, ~3 per question) are the corpus of the graph. Llama 3.2 3B
   extracts triples from each (same prompt and filter as GraphRAG-Bench),
   merged into one graph; node names embedded with MedCPT.
2. ``run``: per question, Llama lists the entities of the question and its
   options, they are linked to graph nodes, the graph is expanded (2 hops +
   paths between question entities), facts reranked by the MedCPT
   cross-encoder (top 20); GPC as in GraphRAG-Bench. The answer prompt is the
   Phase 2 one (same 3 kNN examples, same random option order, letter with the
   highest probability) with the graph context in place of the passages.
3. ``report``: accuracy vs zero-shot / few-shot / RAG on the same questions
   (McNemar), and GPC diagnostics.

Variants (``--variant``), as in GraphRAG-Bench:
- ``graphrag``         graph facts only
- ``graphrag_src3``    facts + the 3 passages most cited by the facts
- ``graphrag_hybrid``  the Phase 2 RAG passages + the facts
Default: the variant chosen on the GraphRAG-Bench calibration split
(``outputs/graphrag_bench/phase3/primary_variant.json``), so no choice is made
on MedMCQA test answers. No Phase 4 on MedMCQA.

    python qwen_medmcqa/phase3_graphrag.py build  --sample 2000
    python qwen_medmcqa/phase3_graphrag.py run    --sample 2000 --model all
    python qwen_medmcqa/phase3_graphrag.py report --sample 2000
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from graphrag_bench import graphrag as gr  # noqa: E402
from qwen_medmcqa.config import (  # noqa: E402
    DEFAULT_MODELS,
    DEV_PATH,
    ID_FIELD,
    OUTPUT_DIR,
    PHASE1_DIR,
    PHASE2_DIR,
    TEST_PATH,
    model_slug,
    resolve_model,
)
from qwen_medmcqa.prepare_data import fixed_sample, load_split  # noqa: E402
from qwen_medmcqa.prompts import format_question_block  # noqa: E402
from qwen_medmcqa.retrieval import load_jsonl  # noqa: E402

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover

    def tqdm(iterable, **_):
        return iterable


PHASE3_DIR = OUTPUT_DIR / "phase3"
GRAPH_DIR = ROOT / "data" / "medmcqa_graph"
EXTRACTOR = "llama_3b"
VARIANTS = ("graphrag", "graphrag_src3", "graphrag_hybrid")
PRIMARY_CHOICE = ROOT / "outputs" / "graphrag_bench" / "phase3" / "primary_variant.json"
RETRIEVAL_STORE = PHASE2_DIR / "retrieval_medcpt_corpus.jsonl"
KNN_STORE = PHASE2_DIR / "knn_examples.jsonl"
GRAPH_TOP_PASSAGES = 1  # graph from the best-ranked Phase 2 passage of each question (see graph_chunks)


def facts_block(ctx_text: str) -> str:
    """Graph facts, worded like the Phase 2 passages block (``retrieval.context_block``)."""
    if not ctx_text:
        return ""
    return (
        "Facts from a knowledge graph built from medical references (they may be incomplete or "
        "irrelevant; use them only if they help, otherwise rely on your own medical knowledge):\n\n"
        f"{ctx_text}\n\n"
    )


def sample(n: int, limit: int | None) -> list[dict]:
    test = fixed_sample(load_split(TEST_PATH), n)
    return test[:limit] if limit else test


def suffix(args) -> str:
    return f"_sample{args.sample}" + (f"_limit{args.limit}" if args.limit else "")


class Passages:
    """Text of the corpus passages by their Phase 2 index (``idx``), without the dense index."""

    def __init__(self):
        from qwen_medmcqa.phase2_rag import load_corpus

        corpus = load_corpus()
        self.passages = corpus["textbooks"] + corpus["statpearls"]  # DenseIndex order

    def content(self, i: int) -> str:
        return self.passages[i]["content"]

    def text(self, i: int) -> str:  # as shown in the Phase 2 prompt
        p = self.passages[i]
        return f"{p['title']}: {p['content']}"


# ----------------------------------------------------------------------------
# build
# ----------------------------------------------------------------------------
def graph_chunks(test: list[dict], passages: Passages, top: int = GRAPH_TOP_PASSAGES) -> list[dict]:
    """The Phase 2 passages the graph is built from: the ``top`` best-ranked per question.

    top=1 gives 1907 distinct passages (~7 h of Llama extraction on the Mac);
    all 3 give 5533 (~21 h). The hybrid variant still shows the 3 RAG passages."""
    retrieval = load_jsonl(RETRIEVAL_STORE)
    idx = sorted({p["idx"] for r in test for p in retrieval[r[ID_FIELD]]["passages"][:top]})
    return [{gr.ID_FIELD: f"p{i}", "idx": i, "content": passages.content(i)} for i in idx]


def cmd_build(args) -> int:
    from graphrag_bench.generation import _fast_decoding
    from graphrag_bench.phase3_graphrag import make_backend
    from qwen_medmcqa.models import load_model
    from qwen_medmcqa.retrieval import generate_batch, release_encoders

    test = sample(args.sample, args.limit)
    chunks = graph_chunks(test, Passages())
    tag = hashlib.sha256(
        ("".join(c["content"] for c in chunks) + gr.EXTRACT_SYSTEM + gr.EXTRACT_USER + "dangling-filter").encode()
    ).hexdigest()[:8]
    print(f"{len(test)} questions -> {len(chunks)} distinct Phase 2 passages, triples store tag {tag}")
    GRAPH_DIR.mkdir(parents=True, exist_ok=True)
    model_id = resolve_model(EXTRACTOR)
    t0 = time.perf_counter()
    # passages sorted by length inside the extraction batches (less padding); results keyed by id
    order = sorted(chunks, key=lambda c: len(c["content"]))
    with _fast_decoding(load_model(model_id)[1]):
        extracted = gr.extract_all(
            order,
            lambda msgs: generate_batch(msgs, model_id, max_new_tokens=args.max_new_tokens),
            GRAPH_DIR / f"triples_{EXTRACTOR}_{tag}.jsonl",
            batch=args.batch,
            progress=tqdm,
        )
    print(f"extraction pass took {time.perf_counter() - t0:.0f}s (resumed passages are free)")
    load_model.cache_clear()
    G = gr.build_graph(chunks, extracted)
    stats = gr.graph_stats(G, len(chunks), sum(1 for c in chunks if extracted[c[gr.ID_FIELD]]["triples"]))
    gr.save_graph(G, stats, GRAPH_DIR)
    gr.write_edge_check(G, {c[gr.ID_FIELD]: c["content"] for c in chunks}, GRAPH_DIR / "edge_check.md")
    names = list(G.nodes)
    np.save(GRAPH_DIR / "node_emb.npy", make_backend().name_embed(names).astype(np.float16))
    (GRAPH_DIR / "node_names.json").write_text(json.dumps(names, ensure_ascii=False), encoding="utf-8")
    release_encoders()
    print(json.dumps({k: v for k, v in stats.items() if k != "top_hubs"}, indent=1))
    return 0


# ----------------------------------------------------------------------------
# run
# ----------------------------------------------------------------------------
def question_text(r: dict) -> str:
    return format_question_block(r)  # stem + options (original order: entities do not depend on it)


def get_entities(test: list[dict], store_path: Path, *, batch: int = 8) -> dict[str, list[str]]:
    from qwen_medmcqa.models import load_model
    from qwen_medmcqa.retrieval import generate_batch

    store = load_jsonl(store_path)
    todo = [r for r in test if r[ID_FIELD] not in store]
    store_path.parent.mkdir(parents=True, exist_ok=True)
    with open(store_path, "a", encoding="utf-8") as fout:
        for s in tqdm(range(0, len(todo), batch), desc=f"question entities ({EXTRACTOR})"):
            part = todo[s : s + batch]
            outs = generate_batch([gr.entity_messages(question_text(r)) for r in part],
                                  resolve_model(EXTRACTOR), max_new_tokens=96)
            for r, raw in zip(part, outs):
                store[r[ID_FIELD]] = {ID_FIELD: r[ID_FIELD], "entities": gr.parse_entities(raw), "raw": raw}
                fout.write(json.dumps(store[r[ID_FIELD]], ensure_ascii=False) + "\n")
            fout.flush()
    if todo:
        load_model.cache_clear()
    return {r[ID_FIELD]: store[r[ID_FIELD]]["entities"] for r in test}


def get_retrieval(test, entities, params: gr.RetrievalParams, store_path: Path) -> dict[str, dict]:
    from graphrag_bench.phase3_graphrag import make_backend
    from qwen_medmcqa.retrieval import release_encoders

    store = load_jsonl(store_path)
    todo = [r for r in test if r[ID_FIELD] not in store]
    if todo:
        names = json.loads((GRAPH_DIR / "node_names.json").read_text(encoding="utf-8"))
        emb = np.load(GRAPH_DIR / "node_emb.npy").astype(np.float32)
        retriever = gr.GraphRetriever(gr.load_graph(GRAPH_DIR), names, emb, make_backend(), params)
        with open(store_path, "a", encoding="utf-8") as fout:
            for r in tqdm(todo, desc="graph retrieval"):
                store[r[ID_FIELD]] = {ID_FIELD: r[ID_FIELD], **retriever.retrieve(question_text(r), entities[r[ID_FIELD]])}
                fout.write(json.dumps(store[r[ID_FIELD]], ensure_ascii=False) + "\n")
                fout.flush()
        release_encoders()
    return store


def primary_variant() -> str:
    if PRIMARY_CHOICE.exists():
        return json.loads(PRIMARY_CHOICE.read_text(encoding="utf-8"))["variant"]
    return "graphrag"


def context_for(variant: str, r: dict, res: dict, rag: dict, passages: Passages) -> str:
    from qwen_medmcqa.retrieval import context_block

    facts = "\n".join(f"{t['head']} -[{t['relation']}]-> {t['tail']}" for t in res["triples"])
    if variant == "graphrag":
        return facts_block(facts)
    if variant == "graphrag_src3":
        counts = Counter(c for t in res["triples"] for c in t["chunks"])
        src = [passages.text(int(c[1:])) for c, _ in counts.most_common(3)]
        return facts_block(facts) + context_block(src)
    kept = rag[r[ID_FIELD]]["passages"]  # hybrid: the Phase 2 passages, then the facts
    return context_block([passages.text(p["idx"]) for p in kept]) + facts_block(facts)


def score(test, out_path: Path, *, model_id: str, variant: str, examples, retrieval, rag, passages) -> None:
    from qwen_medmcqa.models import score_in_random_order
    from qwen_medmcqa.phase2_rag import scores_only
    from qwen_medmcqa.retrieval import build_knn_prompt
    from qwen_medmcqa.scoring import build_record, format_metrics, save_results, summarise

    partial = out_path.with_suffix(".partial.jsonl")
    done = load_jsonl(partial)
    with open(partial, "a", encoding="utf-8") as fout:
        for record in tqdm([r for r in test if r[ID_FIELD] not in done], desc=f"{model_slug(model_id)} {variant}"):
            res = retrieval[record[ID_FIELD]]
            ctx = context_for(variant, record, res, rag, passages)
            shots = examples[record[ID_FIELD]]
            t0 = time.perf_counter()
            scores = score_in_random_order(record, lambda shown: build_knn_prompt(shown, shots, context=ctx), model_id)
            out = build_record(
                record, scores_only(scores), setup=variant, model_id=model_id,
                inference_time_s=time.perf_counter() - t0,
                extra={
                    "option_order": scores["option_order"],
                    "shown_prediction": scores["shown_prediction"],
                    "few_shot_ids": [e[ID_FIELD] for e in shots],
                    "gpc": res["gpc"],
                    "n_question_entities": res["n_question_entities"],
                    "n_linked": res["n_linked"],
                    "num_triples": len(res["triples"]),
                    "triples": [[t["head"], t["relation"], t["tail"]] for t in res["triples"]],
                },
            )
            done[record[ID_FIELD]] = out
            fout.write(json.dumps(out, ensure_ascii=False) + "\n")
            fout.flush()
    ordered = [done[r[ID_FIELD]] for r in test]
    metrics = summarise(ordered, setup=variant, model_id=model_id)
    metrics["mean_gpc"] = float(np.mean([r["gpc"] for r in ordered]))
    metrics["empty_context"] = sum(1 for r in ordered if not r["num_triples"])
    save_results(ordered, metrics, out_path)
    partial.unlink(missing_ok=True)
    print(f"\n[{model_slug(model_id)}/{variant}] saved {len(ordered)} -> {out_path}")
    print(format_metrics(metrics, top_subjects=5), "\n")


def cmd_run(args) -> int:
    from qwen_medmcqa.retrieval import shared_knn

    params = gr.RetrievalParams(link_thr=args.link_thr, hops=args.hops, top_k=args.top_k)
    test = sample(args.sample, args.limit)
    variant = args.variant or primary_variant()
    print(f"variant: {variant}")
    examples = shared_knn(test, load_split(DEV_PATH), KNN_STORE, progress=tqdm)  # same shots as Phase 2
    entities = get_entities(test, PHASE3_DIR / f"entities_{EXTRACTOR}_sample{args.sample}.jsonl")
    retrieval = get_retrieval(test, entities, params,
                              PHASE3_DIR / f"retrieval_graph_sample{args.sample}_{params.tag()}.jsonl")
    rag, passages = load_jsonl(RETRIEVAL_STORE), Passages()
    for name in DEFAULT_MODELS if args.model == "all" else [args.model]:
        model_id = resolve_model(name)
        score(test, PHASE3_DIR / f"{model_slug(model_id)}_{variant}{suffix(args)}.json", model_id=model_id,
              variant=variant, examples=examples, retrieval=retrieval, rag=rag, passages=passages)
        from qwen_medmcqa.models import load_model

        load_model.cache_clear()
    return 0


# ----------------------------------------------------------------------------
# report
# ----------------------------------------------------------------------------
MODEL_NAMES = {"baseline_instruct": "Qwen 0.5B Instruct", "med_post_trained": "Qwen 0.5B médico",
               "llama_3b": "Llama 3.2 3B"}
VARIANT_NAMES = {"graphrag": "GraphRAG (só factos)", "graphrag_src3": "GraphRAG + excertos de origem",
                 "graphrag_hybrid": "GraphRAG híbrido (excertos do RAG + factos)"}


def _load(path: Path) -> dict[str, dict] | None:
    if not path.exists():
        return None
    return {r[ID_FIELD]: r for r in json.loads(path.read_text(encoding="utf-8"))["records"]}


def mcnemar(a: dict, b: dict) -> tuple[float, int, int, float]:
    from scipy.stats import binomtest

    ids = [i for i in a if i in b]
    up = sum(1 for i in ids if b[i]["correct"] and not a[i]["correct"])
    dn = sum(1 for i in ids if a[i]["correct"] and not b[i]["correct"])
    p = binomtest(up, up + dn, 0.5).pvalue if up + dn else 1.0
    return (up - dn) / len(ids), up, dn, p


def cmd_report(args) -> int:
    from sklearn.metrics import roc_auc_score

    sfx = f"_sample{args.sample}"
    L = [f"# MedMCQA: Fase 3 (GraphRAG) vs Fases 1–2 — {args.sample} perguntas", ""]
    L += ["| Modelo | Variante | Accuracy | vs zero-shot | vs few-shot | vs RAG | GPC médio | sem factos |",
          "|---|---|---|---|---|---|---|---|"]
    gpc_rows = []
    for m in DEFAULT_MODELS:
        slug = model_slug(resolve_model(m))
        base = {"zero-shot": _load(PHASE1_DIR / f"{slug}_zero_shot{sfx}.json"),
                "few-shot": _load(PHASE1_DIR / f"{slug}_few_shot{sfx}.json"),
                "RAG": _load(PHASE2_DIR / f"{slug}_rag{sfx}.json")}
        for v in VARIANTS:
            g = _load(PHASE3_DIR / f"{slug}_{v}{sfx}.json")
            if g is None:
                continue
            acc = np.mean([r["correct"] for r in g.values()])
            cells = []
            for k in ("zero-shot", "few-shot", "RAG"):
                if base[k] is None:
                    cells.append("—")
                    continue
                d, up, dn, p = mcnemar(base[k], g)
                cells.append(f"{100 * d:+.1f} pp, p = {p:.3g}")
            empty = sum(1 for r in g.values() if not r["num_triples"])
            L.append(f"| {MODEL_NAMES.get(m, m)} | {VARIANT_NAMES[v]} | {100 * acc:.1f}% "
                     f"({sum(r['correct'] for r in g.values())}/{len(g)}) | " + " | ".join(cells)
                     + f" | {np.mean([r['gpc'] for r in g.values()]):.2f} | {empty} |")
            y = np.array([r["correct"] for r in g.values()], dtype=int)
            gp = np.array([r["gpc"] for r in g.values()])
            cf = np.array([r["confidence"] for r in g.values()])
            if len(set(y)) == 2:
                gpc_rows.append(f"| {MODEL_NAMES.get(m, m)} | {VARIANT_NAMES[v]} | {gp[y == 1].mean():.2f} | "
                                f"{gp[y == 0].mean():.2f} | {roc_auc_score(y, gp):.3f} | {roc_auc_score(y, cf):.3f} |")
    L += ["", "McNemar exato, emparelhado nas mesmas perguntas (diferença de accuracy, GraphRAG − base).", "",
          "## GPC (Graph Path Completeness)", "",
          "| Modelo | Variante | GPC (certas) | GPC (erradas) | AUROC do GPC para \"certa\" | AUROC da confiança (prob. da letra) |",
          "|---|---|---|---|---|---|", *gpc_rows]
    stats = GRAPH_DIR / "stats.json"
    if stats.exists():
        s = json.loads(stats.read_text(encoding="utf-8"))
        L += ["", "## Grafo", "", f"{s['chunks']} excertos (os da Fase 2), {s['chunks_with_triples']} com triplos, "
              f"{s['nodes']} nós, {s['edges']} arestas, maior componente {s['largest_component']} nós."]
    out = PHASE3_DIR / f"results_phase3{sfx}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print(out)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--sample", type=int, default=2000)
        p.add_argument("--limit", type=int, default=None, help="first N questions of the sample (smoke test)")

    b = sub.add_parser("build")
    common(b)
    b.add_argument("--batch", type=int, default=8)
    b.add_argument("--max-new-tokens", type=int, default=512)
    b.set_defaults(fn=cmd_build)

    r = sub.add_parser("run")
    common(r)
    r.add_argument("--model", choices=(*DEFAULT_MODELS, "all"), default="all")
    r.add_argument("--variant", choices=VARIANTS, default=None,
                   help="default: the variant chosen on the GraphRAG-Bench calibration split")
    r.add_argument("--link-thr", type=float, default=gr.RetrievalParams.link_thr)
    r.add_argument("--hops", type=int, default=gr.RetrievalParams.hops)
    r.add_argument("--top-k", type=int, default=gr.RetrievalParams.top_k)
    r.set_defaults(fn=cmd_run)

    rp = sub.add_parser("report")
    common(rp)
    rp.set_defaults(fn=cmd_report)

    args = parser.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
