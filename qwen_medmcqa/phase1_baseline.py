"""Phase 1 on MedMCQA: isolated LLM, zero-shot and few-shot.

The model never generates free text: the next-token probabilities of A/B/C/D
are compared (see ``models.score_choices``), so every record carries a
prediction, a confidence and the full option distribution.

Random option order: each question is shown with its 4 options in a seeded
random order (the same for every model and setup) and the probabilities are
mapped back to the original A-D. A small model that does not know the answer
tends to pick the first letter; with the shuffle that becomes a random option
instead of always the original A.

Few-shot: 3 dev examples of the same ``subject_name``, chosen deterministically
per question id (seeded by RANDOM_SEED + id), falling back to the whole dev
split when the subject has fewer than 3 dev questions.

    python qwen_medmcqa/phase1_baseline.py                       # all models, both setups
    python qwen_medmcqa/phase1_baseline.py --model llama_3b --setup zero_shot
    python qwen_medmcqa/phase1_baseline.py --limit 5             # smoke run (_limit5 files)

Outputs: ``outputs/qwen_medmcqa/phase1/{model}_{zero_shot,few_shot}.json``.
Interrupted runs resume from ``.partial.jsonl``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from collections import defaultdict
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
    DEFAULT_MODELS,
    DEV_PATH,
    FEW_SHOT_K,
    ID_FIELD,
    PHASE1_DIR,
    RANDOM_SEED,
    SUBJECT_FIELD,
    TEST_PATH,
    model_slug,
    resolve_model,
)
from qwen_medmcqa.models import score_in_random_order
from qwen_medmcqa.prepare_data import fixed_sample, load_split
from qwen_medmcqa.prompts import build_few_shot_prompt, build_zero_shot_prompt
from qwen_medmcqa.scoring import (
    build_record,
    format_metrics,
    save_results,
    summarise,
)

SETUPS = ("zero_shot", "few_shot")


# ----------------------------------------------------------------------------
# Few-shot example selection
# ----------------------------------------------------------------------------
def _seed_for(question_id: str) -> int:
    digest = hashlib.sha256(f"{RANDOM_SEED}:{question_id}".encode()).hexdigest()
    return int(digest[:12], 16)


def select_examples(
    record: dict,
    dev_by_subject: dict[str, list[dict]],
    dev: list[dict],
    k: int = FEW_SHOT_K,
) -> list[dict]:
    """k dev examples of the same subject, deterministic per question id."""
    pool = dev_by_subject.get(str(record.get(SUBJECT_FIELD)), [])
    if len(pool) < k:
        pool = dev
    rng = random.Random(_seed_for(str(record[ID_FIELD])))
    return rng.sample(pool, k)


def build_prompt(setup: str, shown: dict, examples: list[dict]) -> list[dict[str, str]]:
    """``shown`` is the question with its options already in the random order."""
    if setup == "zero_shot":
        return build_zero_shot_prompt(shown)
    return build_few_shot_prompt(shown, examples)


# ----------------------------------------------------------------------------
# Run
# ----------------------------------------------------------------------------
def _load_partial(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    lines = path.read_text(encoding="utf-8").splitlines()
    records = (json.loads(line) for line in lines if line.strip())
    return {record[ID_FIELD]: record for record in records}


def run_setup(
    records: list[dict],
    out_path: Path,
    *,
    setup: str,
    model_id: str,
    dev: list[dict],
) -> tuple[list[dict], dict]:
    """Score every record for one model/setup and save; resumable."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    slug = model_slug(model_id)
    dev_by_subject: dict[str, list[dict]] = defaultdict(list)
    for d in dev:
        dev_by_subject[str(d.get(SUBJECT_FIELD))].append(d)

    partial = out_path.with_suffix(".partial.jsonl")
    done = _load_partial(partial)
    if done:
        print(f"[{slug}/{setup}] resuming: {len(done)} records already done")

    todo = [r for r in records if r[ID_FIELD] not in done]
    with open(partial, "a", encoding="utf-8") as fout:
        for record in tqdm(todo, desc=f"{slug} {setup}"):
            examples = (
                select_examples(record, dev_by_subject, dev)
                if setup == "few_shot"
                else []
            )
            t0 = time.perf_counter()
            scores = score_in_random_order(
                record, lambda shown: build_prompt(setup, shown, examples), model_id
            )
            extra = {
                "option_order": scores.pop("option_order"),
                "shown_prediction": scores.pop("shown_prediction"),
            }
            if setup == "few_shot":
                extra["few_shot_ids"] = [m[ID_FIELD] for m in examples]
            out = build_record(
                record,
                scores,
                setup=setup,
                model_id=model_id,
                inference_time_s=time.perf_counter() - t0,
                extra=extra,
            )
            done[record[ID_FIELD]] = out
            fout.write(json.dumps(out, ensure_ascii=False) + "\n")
            fout.flush()

    ordered = [done[r[ID_FIELD]] for r in records]
    metrics = summarise(ordered, setup=setup, model_id=model_id)
    save_results(ordered, metrics, out_path)
    partial.unlink(missing_ok=True)
    print(f"\n[{slug}/{setup}] saved {len(ordered)} records -> {out_path}")
    print(format_metrics(metrics, top_subjects=8), "\n")
    return ordered, metrics


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------
def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", choices=(*DEFAULT_MODELS, "all"), default="all")
    parser.add_argument("--setup", choices=(*SETUPS, "all"), default="all")
    parser.add_argument(
        "--limit", type=int, default=None, help="only the first N test questions"
    )
    parser.add_argument(
        "--sample",
        type=int,
        default=None,
        help="fixed seeded sample of N test questions",
    )
    parser.add_argument("--out-dir", type=Path, default=PHASE1_DIR)
    args = parser.parse_args()

    test = load_split(TEST_PATH)
    dev = load_split(DEV_PATH)
    test = fixed_sample(test, args.sample)
    if args.limit:
        test = test[: args.limit]
    suffix = (f"_sample{args.sample}" if args.sample else "") + (
        f"_limit{args.limit}" if args.limit else ""
    )

    model_names = DEFAULT_MODELS if args.model == "all" else [args.model]
    setups = SETUPS if args.setup == "all" else [args.setup]
    for name in model_names:
        model_id = resolve_model(name)
        for setup in setups:
            run_setup(
                test,
                args.out_dir / f"{model_slug(model_id)}_{setup}{suffix}.json",
                setup=setup,
                model_id=model_id,
                dev=dev,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
