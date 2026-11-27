"""Phase 2 for the Qwen2.5 + MedMCQA setup: Wikidata RAG.

    uv run qwen_medmcqa/phase2_wikidata.py --preview 3
    uv run qwen_medmcqa/phase2_wikidata.py --limit 5
    uv run qwen_medmcqa/phase2_wikidata.py                       # both models, full test split

Each MedMCQA question is answered the same way as Phase 1 (letter probabilities
over A/B/C/D), but the prompt is augmented with Wikidata triples retrieved for
entities in the question plus its options. Retrieval, caching and rate-limit
handling are reused from the original project's model-agnostic
``src/wikidata_client.py``; only the model half and the multiple-choice prompt
are new.

Outputs go to ``outputs/qwen_medmcqa/phase2/`` and never touch the original
Llama/Wikidata outputs.
"""

# ruff: noqa: E402  (project imports must come after the sys.path tweak below)
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

try:
    from tqdm import tqdm
except ImportError:  # tqdm is optional

    def tqdm(iterable, **_):
        return iterable


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qwen_medmcqa.config import (
    CACHE_DIR,
    DEFAULT_MODELS,
    ENTITY_LIMIT,
    ID_FIELD,
    LETTERS,
    MAX_ENTITY_TOKENS,
    PHASE2_DIR,
    QUESTION_FIELD,
    SUBJECT_FIELD,
    TEST_PATH,
    WIKIDATA_SLEEP_S,
    model_slug,
    resolve_model,
)
from qwen_medmcqa.models import generate_text, score_choices
from qwen_medmcqa.prepare_data import load_split
from qwen_medmcqa.prompts import (
    build_entity_prompt,
    build_rag_prompt,
    format_question_block,
    option_texts,
)
from qwen_medmcqa.scoring import (
    build_record,
    format_metrics,
    save_results,
    summarise as base_summarise,
)
from src.entity_extraction import parse_entity_list
from src.wikidata_client import (
    STATS,
    JsonCache,
    default_caches,
    fetch_triples,
    reset_stats,
    search_wikidata_entity,
)

SETUP = "wikidata_rag"


# ----------------------------------------------------------------------------
# Retrieval
# ----------------------------------------------------------------------------
def extract_entities(
    question: str, *, model_id: str, max_new_tokens: int = MAX_ENTITY_TOKENS
) -> list[str]:
    """LLM -> JSON array -> clean entity list (never raises on bad JSON)."""
    raw = generate_text(
        build_entity_prompt(question), model_id, max_new_tokens=max_new_tokens
    )
    entities = parse_entity_list(raw)
    if not entities:
        print(f"WARNING: no entities parsed from {raw!r}", file=sys.stderr)
    return entities


def retrieve_context(
    question: str,
    *,
    model_id: str,
    sleep_s: float = WIKIDATA_SLEEP_S,
    qid_cache: JsonCache | None = None,
    triple_cache: JsonCache | None = None,
) -> dict:
    """Extract entities, look up QIDs and fetch 1-hop/2-hop triples for one question."""

    entities = extract_entities(question, model_id=model_id)

    matched: list[dict] = []
    unmatched: list[str] = []
    triples: list[str] = []
    for name in entities[:ENTITY_LIMIT]:
        qid = search_wikidata_entity(name, sleep_s=sleep_s, cache=qid_cache)
        if not qid:
            unmatched.append(name)
            continue
        found = fetch_triples(qid, label=name, sleep_s=sleep_s, cache=triple_cache)
        matched.append({"name": name, "qid": qid, "num_triples": len(found)})
        triples.extend(found)

    return {
        "entities": entities,
        "matched": matched,
        "unmatched": unmatched,
        "triples": list(dict.fromkeys(triples)),  # de-duplicate, keep order
    }


def retrieve_for_record(
    record: dict,
    *,
    model_id: str,
    sleep_s: float,
    qid_cache: JsonCache | None,
    triple_cache: JsonCache | None,
) -> dict:
    """Retrieve context for a MedMCQA record.

    Terse MedMCQA stems often carry no entity on their own; the options do,
    so entities are extracted from the full question block.
    """
    return retrieve_context(
        format_question_block(record),
        model_id=model_id,
        sleep_s=sleep_s,
        qid_cache=qid_cache,
        triple_cache=triple_cache,
    )


# ----------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------
def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def summarise(records: list[dict], *, model_id: str) -> dict:
    """Letter accuracy + retrieval diagnostics for the Phase 1 -> Phase 2 comparison."""
    metrics = base_summarise(records, setup=SETUP, model_id=model_id)
    with_triples = [r for r in records if not r["retrieval_failed"]]
    metrics.update(
        retrieval_failure_rate=_mean(
            [float(bool(r["retrieval_failed"])) for r in records]
        ),
        mean_triples=_mean([r["num_triples"] for r in records]),
        mean_triples_on_success=_mean([r["num_triples"] for r in with_triples]),
        mean_entities_matched=_mean([len(r["retrieved_entities"]) for r in records]),
        mean_retrieval_time_s=_mean([float(r["retrieval_time_s"]) for r in records]),
        retrieval_stats=dict(STATS),
    )
    return metrics


# ----------------------------------------------------------------------------
# Run
# ----------------------------------------------------------------------------
def _load_partial(path: Path) -> dict[str, dict]:
    """Records already written by an interrupted run, keyed by question id."""
    if not path.exists():
        return {}
    lines = path.read_text(encoding="utf-8").splitlines()
    records = (json.loads(line) for line in lines if line.strip())
    return {record[ID_FIELD]: record for record in records}


def run_wikidata_rag(
    records: list[dict],
    out_path: str | Path,
    *,
    model_id: str,
    sleep_s: float = WIKIDATA_SLEEP_S,
    caches: tuple[JsonCache, JsonCache] | None = None,
    no_llm: bool = False,
) -> tuple[list[dict], dict]:
    """Retrieve, score and save every record; resumable via ``.partial.jsonl``."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    qid_cache, triple_cache = caches if caches is not None else default_caches()
    slug = model_slug(model_id)

    partial = out_path.with_suffix(".partial.jsonl")
    done = _load_partial(partial)
    if done:
        print(f"[{slug}/{SETUP}] resuming: {len(done)} records already done")

    todo = [r for r in records if r[ID_FIELD] not in done]
    if todo:
        score_choices(build_rag_prompt(todo[0], []), model_id)  # untimed warm-up

    with open(partial, "a", encoding="utf-8") as fout:
        for record in tqdm(todo, desc=f"{slug} {SETUP}"):
            t0 = time.perf_counter()
            context = retrieve_for_record(
                record,
                model_id=model_id,
                sleep_s=sleep_s,
                qid_cache=qid_cache,
                triple_cache=triple_cache,
            )
            retrieval_time = time.perf_counter() - t0

            t1 = time.perf_counter()
            scores = score_choices(
                build_rag_prompt(record, context["triples"]), model_id
            )
            out = build_record(
                record,
                scores,
                setup=SETUP,
                model_id=model_id,
                inference_time_s=time.perf_counter() - t1,
                extra={
                    "retrieved_entities": context["matched"],
                    "unmatched_entities": context["unmatched"],
                    "num_triples": len(context["triples"]),
                    "retrieval_failed": not context["triples"],
                    "retrieval_time_s": round(retrieval_time, 3),
                },
            )
            done[record[ID_FIELD]] = out
            fout.write(json.dumps(out, ensure_ascii=False) + "\n")
            fout.flush()

    ordered = [done[r[ID_FIELD]] for r in records]
    metrics = summarise(ordered, model_id=model_id)
    save_results(ordered, metrics, out_path)
    partial.unlink(missing_ok=True)

    print(f"\n[{slug}/{SETUP}] saved {len(ordered)} records -> {out_path}")
    print(
        f"0-triple rate {metrics['retrieval_failure_rate']:.1%} | "
        f"mean triples {metrics['mean_triples']:.1f} | "
        f"retrieval {metrics['mean_retrieval_time_s']:.2f}s | "
        f"generation {metrics['mean_inference_time_s']:.2f}s per question"
    )
    print(format_metrics(metrics, top_subjects=8), "\n")
    return ordered, metrics


# ----------------------------------------------------------------------------
# Preview
# ----------------------------------------------------------------------------
def preview(
    n: int,
    test: list[dict],
    *,
    model_id: str,
    sleep_s: float,
    cache_dir: Path,
    no_llm: bool,
) -> None:
    """Print retrieval results, the prompt type and the model's answer for N questions."""
    qid_cache, triple_cache = default_caches(cache_dir)
    for record in test[:n]:
        print("=" * 100)
        print(f"[{record[SUBJECT_FIELD]}] {record[QUESTION_FIELD]}")
        context = retrieve_for_record(
            record,
            model_id=model_id,
            sleep_s=sleep_s,
            qid_cache=qid_cache,
            triple_cache=triple_cache,
        )
        print(f"  entities  : {context['entities']}")
        print(
            f"  matched   : {[(m['name'], m['qid'], m['num_triples']) for m in context['matched']]}"
        )
        print(f"  unmatched : {context['unmatched']}")
        print(f"  triples   : {len(context['triples'])}")
        for triple in context["triples"][:5]:
            print(f"    - {triple}")
        print(
            f"  prompt    : {'grounded' if context['triples'] else 'fallback (0 triples)'}"
        )
        if no_llm:
            continue

        messages = build_rag_prompt(record, context["triples"])
        scores = score_choices(messages, model_id)
        result = build_record(
            record, scores, setup=SETUP, model_id=model_id, inference_time_s=0.0
        )
        gold_letter = LETTERS[result["gold_index"]]
        for letter, text in zip(LETTERS, option_texts(record)):
            mark = "*" if letter == gold_letter else " "
            print(f" {mark} {letter}. {text}")
        probs = ", ".join(f"{p:.3f}" for p in result["option_probs"])
        verdict = "OK" if result["correct"] else "WRONG"
        print(
            f"  pred={result['prediction']} (p={result['confidence']:.3f}) "
            f"gold={gold_letter} [{verdict}] probs=[{probs}]"
        )


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------
def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", choices=(*DEFAULT_MODELS, "all"), default="all")
    parser.add_argument(
        "--limit", type=int, default=None, help="only the first N test questions"
    )
    parser.add_argument(
        "--preview",
        type=int,
        metavar="N",
        help="print retrieval + prompt for N questions",
    )
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="heuristic entity extraction instead of the LLM",
    )
    parser.add_argument("--sleep", type=float, default=WIKIDATA_SLEEP_S)
    parser.add_argument("--out-dir", type=Path, default=PHASE2_DIR)
    parser.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    args = parser.parse_args()

    test = load_split(TEST_PATH)
    model_names = DEFAULT_MODELS if args.model == "all" else [args.model]
    model_ids = [resolve_model(name) for name in model_names]

    if args.preview:
        preview(
            args.preview,
            test,
            model_id=model_ids[0],
            sleep_s=args.sleep,
            cache_dir=args.cache_dir,
            no_llm=args.no_llm,
        )
        return 0

    if args.limit:
        test = test[: args.limit]
    suffix = f"_limit{args.limit}" if args.limit else ""

    reset_stats()
    for model_id in model_ids:
        run_wikidata_rag(
            test,
            args.out_dir / f"{model_slug(model_id)}_{SETUP}{suffix}.json",
            model_id=model_id,
            sleep_s=args.sleep,
            caches=default_caches(args.cache_dir),
            no_llm=args.no_llm,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
