"""Phase 2 — Wikidata RAG (Tasks 2.2–2.7).

    uv run src/phase2_wikidata.py --preview 5      # Tasks 2.2/2.6: entities, triples, prompts
    uv run src/phase2_wikidata.py --dry-run 20     # Task 2.5: 20 dev questions + runtime estimate
    uv run src/phase2_wikidata.py --limit 5        # quick test on the first 5 test questions
    uv run src/phase2_wikidata.py                  # Task 2.7: full test set

Architecture (Task 2.1, docs/phase2_wikidata_pipeline.md):

    1. extract_entities(question)        LLM → up to 5 medical entity names
    2. search_wikidata_entity(name)      wbsearchentities → QID (300 ms sleep per call)
    3. fetch_triples(qid)                1-hop (<=30) + 2-hop (<=20) SPARQL → triple strings
    4. build_rag_prompt(question, triples)  bulleted context (cap 40) or a no-context fallback

Retrieval is cached on disk (`outputs/phase2/cache/`), so re-runs and interrupted
runs never repeat Wikidata requests. Generation is resumable through a
`.partial.jsonl` next to the output, exactly like Phase 1.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import (
    BASIC_MODEL_ID,
    DEV_PATH,
    ID_FIELD,
    MAX_NEW_TOKENS,
    MODEL_ID,
    PHASE2_DIR,
    QUESTION_FIELD,
    TEST_PATH,
    TYPE_FIELD,
)
from src.entity_extraction import (
    ENTITY_LIMIT,
    ENTITY_MAX_NEW_TOKENS,
    ENTITY_STOPWORDS,
    extract_entities,
    heuristic_entities,
)
from src.evaluate import evaluate_all, format_metrics, save_results
from src.model_utils import Messages, generate_with_logprobs
from src.phase1_baseline import SYSTEM_PROMPT, build_prompt_zero_shot
from src.wikidata_client import (
    CACHE_DIR,
    MEDICAL_PROPS,
    MEDICAL_REVERSE,
    SLEEP_S,
    STATS,
    JsonCache,
    default_caches,
    fetch_medical_triples,
    fetch_triples,
    reset_stats,
    search_wikidata_entity,
)

NO_LLM = False  # set by --no-llm: heuristic entities, no model, no generation
TRIPLE_PROMPT_CAP = 15  # Task 2.6: max triples shown in the prompt

_MEDICAL_CACHE: JsonCache | None = None


def _medical_cache() -> JsonCache:
    global _MEDICAL_CACHE
    if _MEDICAL_CACHE is None:
        _MEDICAL_CACHE = JsonCache(CACHE_DIR / "medical_triples.json")
    return _MEDICAL_CACHE


# ── Task 2.5: full retrieval pipeline ────────────────────────────────────────
def retrieve_context(
    question: str,
    *,
    model_id: str = MODEL_ID,
    sleep_s: float = SLEEP_S,
    qid_cache: JsonCache | None = None,
    triple_cache: JsonCache | None = None,
    max_new_tokens: int = ENTITY_MAX_NEW_TOKENS,
) -> dict:
    """Tasks 2.2–2.4 chained for one question.

    Returns {"entities", "matched" ([{"name","qid","num_triples"}]), "unmatched", "triples"}.
    """
    # entities = extract_entities(question, model_id=model_id, max_new_tokens=max_new_tokens)
    entities = (
        heuristic_entities(question)
        if NO_LLM
        else extract_entities(
            question, model_id=model_id, max_new_tokens=max_new_tokens
        )
    )
    matched: list[dict] = []
    unmatched: list[str] = []
    triples: list[str] = []
    for name in entities[:ENTITY_LIMIT]:
        qid = search_wikidata_entity(name, sleep_s=sleep_s, cache=qid_cache)
        if not qid:
            unmatched.append(name)
            continue
        found = fetch_triples(qid, label=name, sleep_s=sleep_s, cache=triple_cache)
        found = (
            fetch_medical_triples(
                qid, label=name, sleep_s=sleep_s, cache=_medical_cache()
            )
            + found
        )
        matched.append({"name": name, "qid": qid, "num_triples": len(found)})
        triples.extend(found)
    return {
        "entities": entities,
        "matched": matched,
        "unmatched": unmatched,
        "triples": list(dict.fromkeys(triples)),
    }


# ── Task 2.6: triple ranking + augmented generation prompt ───────────────────
import re as _re

_WORD_RE = _re.compile(r"[a-z0-9]+")


def _content_words(text: str) -> set[str]:
    words = (
        w
        for w in _WORD_RE.findall(text.casefold())
        if w not in ENTITY_STOPWORDS and len(w) > 1
    )
    return {
        w[:-1] if len(w) > 4 and w.endswith("s") else w for w in words
    }  # crude plural fold


# Question words that signal which clinical relation is being asked about.
INTENT_WORDS = {
    "drug or therapy used for treatment": {
        "treat",
        "treated",
        "treating",
        "treatment",
        "therapy",
        "therapies",
        "drug",
        "drugs",
        "medication",
        "chemotherapy",
        "targeted",
        "agent",
        "agents",
        "inhibitor",
        "inhibitors",
        "regimen",
        "manage",
        "management",
        "first-line",
    },
    "medical condition treated": {
        "treat",
        "treated",
        "indicated",
        "indication",
        "used",
        "approved",
    },
    "risk factor": {
        "risk",
        "factor",
        "factors",
        "predispose",
        "predisposition",
        "cause",
        "causes",
    },
    "is a risk factor for": {"risk", "factor", "factors", "lead", "increase"},
    "symptoms and signs": {
        "symptom",
        "symptoms",
        "sign",
        "signs",
        "present",
        "presentation",
        "manifest",
    },
    "possible medical findings": {
        "finding",
        "findings",
        "symptom",
        "symptoms",
        "sign",
        "signs",
    },
    "genetic association": {
        "gene",
        "genes",
        "genetic",
        "mutation",
        "mutations",
        "hereditary",
        "inherited",
        "syndrome",
        "germline",
        "variant",
        "variants",
    },
    "has cause": {"cause", "causes", "caused", "etiology", "why"},
    "causes": {"cause", "causes", "lead", "leads"},
    "side effect": {"side", "adverse", "toxicity", "toxicities", "effect", "effects"},
    "medical examinations": {
        "diagnose",
        "diagnosed",
        "diagnosis",
        "test",
        "tests",
        "screening",
        "imaging",
        "biopsy",
        "exam",
        "examination",
        "detect",
        "workup",
    },
    "may prevent": {"prevent", "prevention", "reduce", "prophylaxis"},
    "significant drug interaction": {
        "interaction",
        "interactions",
        "interact",
        "combined",
    },
}
MIN_TRIPLE_SCORE = 2  # tuned on dev only


def rank_triples(
    question: str,
    triples: list[str],
    cap: int = TRIPLE_PROMPT_CAP,
    min_score: int | None = None,
) -> list[str]:
    """Keep the triples relevant to the question, best first.

    score = shared content words between question and relation/object (subject
    excluded: it always matches) + 2 when the relation is a clinical one the
    question asks about (e.g. "treatment" question x "drug or therapy used for
    treatment" triple). Generic facts score low and are dropped: unfiltered
    triples turned many correct answers into wrong ones.
    """
    min_score = MIN_TRIPLE_SCORE if min_score is None else min_score
    q = _content_words(question)
    q_raw = set(_WORD_RE.findall(question.casefold()))
    scored = []
    for i, t in enumerate(triples):
        parts = t.split(" -- ")
        tail = t.split(" -- ", 1)[1] if len(parts) > 1 else t
        score = len(q & _content_words(tail))
        relation = (
            parts[1].split(" --> ")[0] if len(parts) > 1 else ""
        )  # "S -- rel --> O"
        if q_raw & INTENT_WORDS.get(relation, set()):
            score += 2
        if score >= min_score:
            scored.append((-score, i, t))
    return [t for _, _, t in sorted(scored)[:cap]]


def build_rag_prompt(question: str, triples: list[str]) -> Messages:
    """Task 2.6: the Phase 1 zero-shot prompt plus (optional) relevant triples.

    With no relevant triples the prompt is *identical* to Phase 1 zero-shot, so
    retrieval can only change answers when it actually found something.
    """
    triples = [str(t).strip() for t in triples if str(t).strip()]
    if not triples:
        return build_prompt_zero_shot(question)
    shown = "\n".join(f"- {t}" for t in triples[:TRIPLE_PROMPT_CAP])
    user = (
        "Background facts from Wikidata (they may be incomplete or irrelevant; use "
        "them only if they help, otherwise rely on your own medical knowledge):\n"
        f"{shown}\n\nQuestion: {question}"
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


# ── Task 2.7: run over a split ───────────────────────────────────────────────
def load_split(path: str | Path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        sys.exit(f"Missing {path}. Run `uv run src/prepare_data.py` first (Task 0.2).")
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return data["records"] if isinstance(data, dict) else data


def summarise(records: list[dict], model_id: str) -> dict:
    """Phase 2 metrics: harness metrics + retrieval diagnostics."""
    metrics = evaluate_all(records)
    n = len(records)
    times = [r["inference_time_s"] for r in records]
    ret_times = [r["retrieval_time_s"] for r in records]
    failed = [r for r in records if r["retrieval_failed"]]
    succeeded = [r for r in records if not r["retrieval_failed"]]
    metrics["model"] = model_id
    metrics["setup"] = "wikidata_rag"
    metrics["mean_inference_time_s"] = sum(times) / n if n else 0.0
    metrics["mean_retrieval_time_s"] = sum(ret_times) / n if n else 0.0
    metrics["retrieval_failure_rate"] = len(failed) / n if n else 0.0
    metrics["mean_triples"] = sum(r["num_triples"] for r in records) / n if n else 0.0
    metrics["mean_triples_on_success"] = (
        sum(r["num_triples"] for r in succeeded) / len(succeeded) if succeeded else 0.0
    )
    metrics["mean_entities_matched"] = (
        sum(len(r["retrieved_entities"]) for r in records) / n if n else 0.0
    )
    metrics["retrieval_stats"] = dict(STATS)
    return metrics


def run_wikidata_rag(
    records: list[dict],
    out_path: str | Path,
    *,
    model_id: str = MODEL_ID,
    max_new_tokens: int = MAX_NEW_TOKENS,
    sleep_s: float = SLEEP_S,
    caches: tuple[JsonCache, JsonCache] | None = None,
) -> tuple[list[dict], dict]:
    """Retrieve, generate and score every record; resumable via `.partial.jsonl`."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    qid_cache, triple_cache = caches if caches is not None else default_caches()
    partial = out_path.with_suffix(".partial.jsonl")
    done: dict[str, dict] = {}
    if partial.exists():
        for line in partial.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                done[rec[ID_FIELD]] = rec
        print(f"[wikidata_rag] resuming: {len(done)} records already done")

    try:
        from tqdm import tqdm
    except ImportError:  # pragma: no cover
        tqdm = lambda x, **_: x  # noqa: E731

    todo = [r for r in records if r[ID_FIELD] not in done]
    if todo:
        # Untimed warm-up: model load / first-call kernel costs would skew latency.
        generate_with_logprobs(
            build_rag_prompt(todo[0][QUESTION_FIELD], []),
            model_id=model_id,
            max_new_tokens=4,
        )

    with open(partial, "a", encoding="utf-8") as fout:
        for record in tqdm(records, desc="Wikidata RAG"):
            if record[ID_FIELD] in done:
                continue
            t0 = time.perf_counter()
            context = retrieve_context(
                record[QUESTION_FIELD],
                model_id=model_id,
                sleep_s=sleep_s,
                qid_cache=qid_cache,
                triple_cache=triple_cache,
            )
            retrieval_time = time.perf_counter() - t0

            relevant = rank_triples(record[QUESTION_FIELD], context["triples"])
            t1 = time.perf_counter()
            res = generate_with_logprobs(
                build_rag_prompt(record[QUESTION_FIELD], relevant),
                model_id=model_id,
                max_new_tokens=max_new_tokens,
            )
            out = {
                **record,
                "prediction": res["prediction"],
                "mean_logprob": res["mean_logprob"],
                "token_logprobs": res["token_logprobs"],
                "num_tokens": res["num_tokens"],
                "retrieved_entities": context["matched"],
                "unmatched_entities": context["unmatched"],
                "num_triples": len(relevant),
                "num_triples_retrieved": len(context["triples"]),
                "retrieval_failed": not relevant,
                "retrieval_time_s": round(retrieval_time, 3),
                "inference_time_s": round(time.perf_counter() - t1, 3),
                "setup": "wikidata_rag",
                "model": model_id,
            }
            done[record[ID_FIELD]] = out
            fout.write(json.dumps(out, ensure_ascii=False) + "\n")
            fout.flush()

    ordered = [done[r[ID_FIELD]] for r in records]
    metrics = summarise(ordered, model_id)
    save_results(ordered, metrics, out_path)
    partial.unlink(missing_ok=True)

    assert len(ordered) == len(records), "record count mismatch"
    print(f"\n[wikidata_rag] saved {len(ordered)} records -> {out_path}")
    print(
        f"[wikidata_rag] 0-triple rate {metrics['retrieval_failure_rate']:.1%} | "
        f"mean triples {metrics['mean_triples']:.1f} | "
        f"retrieval {metrics['mean_retrieval_time_s']:.2f}s | "
        f"generation {metrics['mean_inference_time_s']:.2f}s per question"
    )
    for matcher in ("substring", "token_recall"):
        print(format_metrics(metrics[matcher]), "\n")
    return ordered, metrics


# ── Task 2.5: dry run and runtime estimate ───────────────────────────────────
def dry_run(
    n: int,
    *,
    model_id: str = MODEL_ID,
    max_new_tokens: int = MAX_NEW_TOKENS,
    sleep_s: float = SLEEP_S,
    out_dir: Path = PHASE2_DIR / "dry_run",
    cache_dir: Path = CACHE_DIR,
) -> tuple[list[dict], dict]:
    """Run n dev questions, report rate limits/failures, estimate the test-set runtime."""
    dev = load_split(DEV_PATH)[:n]
    n_test = len(load_split(TEST_PATH))
    reset_stats()
    records, metrics = run_wikidata_rag(
        dev,
        Path(out_dir) / "dry_run_results.json",
        model_id=model_id,
        max_new_tokens=max_new_tokens,
        sleep_s=sleep_s,
        caches=default_caches(cache_dir),
    )
    per_q = metrics["mean_retrieval_time_s"] + metrics["mean_inference_time_s"]
    estimate_min = per_q * n_test / 60
    by_type: dict[str, dict] = {}
    for r in records:
        bucket = by_type.setdefault(r[TYPE_FIELD], {"n": 0, "failed": 0, "triples": 0})
        bucket["n"] += 1
        bucket["failed"] += int(r["retrieval_failed"])
        bucket["triples"] += r["num_triples"]

    lines = [
        f"# Phase 2 dry run — {len(records)} dev questions",
        f"Model: `{model_id}` · sleep {sleep_s}s per API call.",
        "",
        "## Retrieval",
        f"- 0-triple rate: {metrics['retrieval_failure_rate']:.1%}",
        f"- Mean triples (all): {metrics['mean_triples']:.1f}; "
        f"on success: {metrics['mean_triples_on_success']:.1f}",
        f"- Mean entities matched: {metrics['mean_entities_matched']:.1f} "
        f"of up to {ENTITY_LIMIT} extracted",
        f"- HTTP 429 responses: {STATS['http_429']} · timeouts: {STATS['timeouts']} · "
        f"search calls: {STATS['search_calls']} · SPARQL calls: {STATS['sparql_calls']}",
        "",
        "| Type | n | 0 triples | Mean triples |",
        "| --- | ---: | ---: | ---: |",
    ]
    for qtype, b in sorted(by_type.items()):
        lines.append(
            f"| {qtype} | {b['n']} | {b['failed'] / b['n']:.1%} | {b['triples'] / b['n']:.1f} |"
        )
    lines += [
        "",
        "## Timing",
        f"- Retrieval: {metrics['mean_retrieval_time_s']:.2f}s/question",
        f"- Generation: {metrics['mean_inference_time_s']:.2f}s/question",
        f"- Estimated full test run ({n_test} questions): "
        f"{estimate_min:.0f} min ({estimate_min / 60:.1f} h), retrieval + generation",
    ]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "dry_run_summary.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print("\n".join(lines))
    print(f"\nWritten to {out_dir / 'dry_run_summary.md'}")
    return records, metrics


# ── prompt preview (Tasks 2.2 / 2.4 / 2.6) ───────────────────────────────────
def preview(
    n: int,
    *,
    model_id: str,
    max_new_tokens: int,
    split: str = "test",
    cache_dir: Path = CACHE_DIR,
) -> None:
    records = load_split(TEST_PATH if split == "test" else DEV_PATH)[:n]
    qid_cache, triple_cache = default_caches(cache_dir)
    for record in records:
        print("=" * 100)
        print(f"[{record[TYPE_FIELD]}] {record[QUESTION_FIELD]}")
        context = retrieve_context(
            record[QUESTION_FIELD],
            model_id=model_id,
            qid_cache=qid_cache,
            triple_cache=triple_cache,
        )
        print(f"  entities  : {context['entities']}")
        print(
            f"  matched   : {[(m['name'], m['qid'], m['num_triples']) for m in context['matched']]}"
        )
        print(f"  unmatched : {context['unmatched']}")
        print(f"  triples   : {len(context['triples'])}")
        relevant = rank_triples(record[QUESTION_FIELD], context["triples"])
        print(f"  relevant  : {len(relevant)}")
        for triple in relevant[:5]:
            print(f"    - {triple}")
        prompt = build_rag_prompt(record[QUESTION_FIELD], relevant)
        print(
            f"  prompt    : {'zero-shot (no relevant triples)' if not relevant else 'grounded'}"
        )
        print(f"  --- user message ---\n{prompt[-1]['content']}\n")
        if NO_LLM:
            continue
        res = generate_with_logprobs(
            prompt, model_id=model_id, max_new_tokens=max_new_tokens
        )
        print(f"  PRED: {res['prediction']!r} (mean lp {res['mean_logprob']:.3f})")


def main() -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--dry-run",
        type=int,
        metavar="N",
        help="Task 2.5: N dev questions + runtime estimate",
    )
    p.add_argument(
        "--preview",
        type=int,
        metavar="N",
        help="print entities/triples/prompt for N questions",
    )
    p.add_argument(
        "--split", choices=("test", "dev"), default="test", help="split for --preview"
    )
    p.add_argument(
        "--limit", type=int, default=None, help="only the first N test questions"
    )
    p.add_argument("--smoke", action="store_true", help=f"use {BASIC_MODEL_ID}")
    p.add_argument("--model", default=MODEL_ID)
    p.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS)
    p.add_argument(
        "--sleep", type=float, default=SLEEP_S, help="seconds between Wikidata calls"
    )
    p.add_argument("--out-dir", type=Path, default=PHASE2_DIR)
    p.add_argument(
        "--cache-dir",
        type=Path,
        default=CACHE_DIR,
        help="QID/triple cache (point at Drive on Colab to survive disconnects)",
    )
    p.add_argument(
        "--no-llm", action="store_true", help="test retrieval only, heuristic entities"
    )
    args = p.parse_args()
    global NO_LLM
    NO_LLM = args.no_llm

    model_id = BASIC_MODEL_ID if args.smoke else args.model

    if args.preview:
        preview(
            args.preview,
            model_id=model_id,
            max_new_tokens=args.max_new_tokens,
            split=args.split,
            cache_dir=args.cache_dir,
        )
        return 0
    if args.dry_run:
        dry_run(
            args.dry_run,
            model_id=model_id,
            max_new_tokens=args.max_new_tokens,
            sleep_s=args.sleep,
            out_dir=args.out_dir / "dry_run",
            cache_dir=args.cache_dir,
        )
        return 0

    test = load_split(TEST_PATH)
    if args.limit:
        test = test[: args.limit]
    # Never overwrite the official full-run file with a partial/smoke run
    suffix = ("_smoke" if args.smoke else "") + (
        f"_limit{args.limit}" if args.limit else ""
    )
    run_wikidata_rag(
        test,
        args.out_dir / f"wikidata_rag_results{suffix}.json",
        model_id=model_id,
        max_new_tokens=args.max_new_tokens,
        sleep_s=args.sleep,
        caches=default_caches(args.cache_dir),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
