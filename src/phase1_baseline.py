"""Phase 1 — isolated LLM baseline (Tasks 1.1–1.5).

    uv run src/phase1_baseline.py --preview 5               # Tasks 1.2/1.3: inspect prompts + outputs
    uv run src/phase1_baseline.py --setup zero_shot --limit 5   # quick test
    uv run src/phase1_baseline.py                           # full zero-shot + few-shot run
    uv run src/phase1_baseline.py --smoke                   # same, with Llama 3.2 1B

Runs are resumable: finished records are appended to a `.partial.jsonl` file
next to the output, so a crash/Colab disconnect only loses the current
question. Re-run the same command to continue.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import (
    ANSWER_FIELD,
    BASIC_MODEL_ID,
    DEV_PATH,
    FEW_SHOT_K,
    ID_FIELD,
    MAX_NEW_TOKENS,
    MODEL_ID,
    PHASE1_DIR,
    QUESTION_FIELD,
    RANDOM_SEED,
    TEST_PATH,
    TYPE_FIELD,
)
from src.evaluate import evaluate_all, format_metrics, save_results
from src.model_utils import Messages, generate_with_logprobs

SYSTEM_PROMPT = (
    "You are a medical oncology expert. Answer the user's question accurately and "
    "concisely, in one or two sentences. State the answer directly, without "
    "disclaimers, follow-up questions or advice to consult a doctor."
)

SETUPS = ("zero_shot", "few_shot")


# --------------------------------------------------------------------------- data
def load_split(path: Path) -> list[dict]:
    if not Path(path).exists():
        sys.exit(f"Missing {path}. Run `uv run src/prepare_data.py` first (Task 0.2).")
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return data["records"] if isinstance(data, dict) else data


# ------------------------------------------------------------------------ prompts
def build_prompt_zero_shot(question: str) -> Messages:
    """Task 1.2. Returns chat messages; the template is applied once, in model_utils."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]


def build_prompt_few_shot(question: str, examples: list[dict]) -> Messages:
    """Task 1.3. Each example becomes a prior user/assistant turn before the target question."""
    msgs: Messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for ex in examples:
        msgs.append({"role": "user", "content": ex[QUESTION_FIELD]})
        msgs.append({"role": "assistant", "content": ex[ANSWER_FIELD]})
    msgs.append({"role": "user", "content": question})
    return msgs


def index_dev_by_type(dev: list[dict]) -> dict[str, list[dict]]:
    by_type: dict[str, list[dict]] = defaultdict(list)
    for r in dev:
        by_type[r[TYPE_FIELD]].append(r)
    return by_type


def sample_few_shot_examples(
    target: dict,
    dev_by_type: dict[str, list[dict]],
    k: int = FEW_SHOT_K,
    seed: int = RANDOM_SEED,
) -> list[dict]:
    """Sample k dev examples with the same question type as `target`.

    Deterministic: the RNG is seeded with RANDOM_SEED and the target's id, so
    each question always gets the same shots across runs (and across machines —
    string seeds don't depend on PYTHONHASHSEED). Only ever called with dev data.
    """
    pool = [
        r
        for r in dev_by_type.get(target[TYPE_FIELD], [])
        if r[QUESTION_FIELD] != target[QUESTION_FIELD]
    ]
    if len(pool) < k:
        raise ValueError(
            f"only {len(pool)} dev examples of type {target[TYPE_FIELD]!r}, need {k}"
        )
    rng = random.Random(f"{seed}:{target[ID_FIELD]}")
    return rng.sample(pool, k)


def build_prompt(
    setup: str, record: dict, dev_by_type: dict | None
) -> tuple[Messages, list[dict]]:
    if setup == "zero_shot":
        return build_prompt_zero_shot(record[QUESTION_FIELD]), []
    shots = sample_few_shot_examples(record, dev_by_type)
    return build_prompt_few_shot(record[QUESTION_FIELD], shots), shots


# ------------------------------------------------------------------------ running
def run_setup(
    setup: str,
    test: list[dict],
    dev_by_type: dict | None,
    out_path: Path,
    model_id: str,
    max_new_tokens: int,
) -> list[dict]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    partial = out_path.with_suffix(".partial.jsonl")
    done: dict[str, dict] = {}
    if partial.exists():
        for line in partial.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                done[rec[ID_FIELD]] = rec
        print(f"[{setup}] resuming: {len(done)} records already done")

    try:
        from tqdm import tqdm
    except ImportError:  # pragma: no cover
        tqdm = lambda x, **_: x  # noqa: E731

    todo = [r for r in test if r[ID_FIELD] not in done]
    if todo:
        # Untimed warm-up: the first CUDA/MPS call pays one-off kernel/compile costs
        # (~140 s on a Colab T4) that would otherwise skew inference_time_s.
        generate_with_logprobs(
            build_prompt(setup, todo[0], dev_by_type)[0],
            model_id=model_id,
            max_new_tokens=4,
        )

    with open(partial, "a", encoding="utf-8") as fout:
        for rec in tqdm(test, desc=setup):
            if rec[ID_FIELD] in done:
                continue
            msgs, shots = build_prompt(setup, rec, dev_by_type)
            t0 = time.perf_counter()
            res = generate_with_logprobs(
                msgs, model_id=model_id, max_new_tokens=max_new_tokens
            )
            out = {
                **rec,
                "prediction": res["prediction"],
                "mean_logprob": res["mean_logprob"],
                "token_logprobs": res["token_logprobs"],
                "num_tokens": res["num_tokens"],
                "inference_time_s": round(time.perf_counter() - t0, 3),
                "setup": setup,
                "model": model_id,
            }
            if shots:
                out["few_shot_ids"] = [s[ID_FIELD] for s in shots]
            done[rec[ID_FIELD]] = out
            fout.write(json.dumps(out, ensure_ascii=False) + "\n")
            fout.flush()

    records = [done[r[ID_FIELD]] for r in test]
    metrics = evaluate_all(records)
    times = [r["inference_time_s"] for r in records]
    metrics["mean_inference_time_s"] = sum(times) / len(times) if times else 0.0
    save_results(records, metrics, out_path)
    partial.unlink(missing_ok=True)

    assert len(records) == len(test), "record count mismatch"
    print(f"\n[{setup}] saved {len(records)} records -> {out_path}")
    print(
        f"[{setup}] mean inference time: {metrics['mean_inference_time_s']:.2f}s/question"
    )
    for key in ("substring", "token_recall"):
        print(format_metrics(metrics[key]), "\n")
    return records


def preview(
    n: int, test: list[dict], dev_by_type: dict, model_id: str, max_new_tokens: int
) -> None:
    """Tasks 1.2 / 1.3: print prompts and outputs for n test questions (nothing is saved)."""
    from src.model_utils import apply_chat_template, load_model

    tokenizer, _ = load_model(model_id)
    # Spread the sample across question types
    picked = []
    by_type = index_dev_by_type(test)
    for t in sorted(by_type):
        picked.extend(by_type[t][: max(1, n // len(by_type))])
    for rec in picked[:n]:
        print("=" * 100)
        print(f"[{rec[TYPE_FIELD]}] {rec[QUESTION_FIELD]}")
        print(f"GOLD: {rec[ANSWER_FIELD]}")
        for setup in SETUPS:
            msgs, shots = build_prompt(setup, rec, dev_by_type)
            if setup == "few_shot":
                print(f"  shots types: {[s[TYPE_FIELD] for s in shots]}")
                print("  --- rendered few-shot prompt ---")
                print(apply_chat_template(tokenizer, msgs))
            res = generate_with_logprobs(
                msgs, model_id=model_id, max_new_tokens=max_new_tokens
            )
            print(
                f"  {setup:<9}: {res['prediction']!r}  (mean lp {res['mean_logprob']:.3f})"
            )


def main() -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--setup", choices=(*SETUPS, "both"), default="both")
    p.add_argument(
        "--limit", type=int, default=None, help="only the first N test questions"
    )
    p.add_argument("--smoke", action="store_true", help=f"use {BASIC_MODEL_ID}")
    p.add_argument("--model", default=MODEL_ID)
    p.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS)
    p.add_argument(
        "--preview",
        type=int,
        metavar="N",
        help="print prompts + outputs for N questions and exit",
    )
    p.add_argument("--out-dir", type=Path, default=PHASE1_DIR)
    args = p.parse_args()

    model_id = BASIC_MODEL_ID if args.smoke else args.model
    test = load_split(TEST_PATH)
    dev_by_type = index_dev_by_type(load_split(DEV_PATH))

    if args.preview:
        preview(args.preview, test, dev_by_type, model_id, args.max_new_tokens)
        return 0

    if args.limit:
        test = test[: args.limit]
    # Never overwrite the official full-run files with a partial/smoke run
    suffix = ("_smoke" if args.smoke else "") + (
        f"_limit{args.limit}" if args.limit else ""
    )
    setups = SETUPS if args.setup == "both" else (args.setup,)
    for setup in setups:
        out_path = args.out_dir / f"{setup}_results{suffix}.json"
        run_setup(setup, test, dev_by_type, out_path, model_id, args.max_new_tokens)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
