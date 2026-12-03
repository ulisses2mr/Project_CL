"""Download MedMCQA and build fixed dev / calibration / test splits.

    # Default: 'validation', smaller dataset
    uv run qwen_medmcqa/prepare_data.py

    # Combine 'train' and 'validation' into a proportional mix across all splits
    uv run qwen_medmcqa/prepare_data.py --both-splits --force

    # Reproduce the legacy, unfiltered splits (keeps missing-context questions)
    uv run qwen_medmcqa/prepare_data.py --force --no-filter

Dataset Splits
--------------
Upstream Hugging Face splits (``medmcqa``):
- ``train`` (182,822 labelled questions): Mock & online test series.
- ``validation`` (4,183 labelled questions): NEET PG exam MCQs (default benchmark source).
- ``test`` (6,150 unlabelled questions): AIIMS PG exam MCQs with hidden labels (``cop = -1``); unused.

Generated local splits (written to ``SPLITS_DIR``):
- ``dev.json``: Few-shot / prompt development pool.
- ``calibration.json``: Threshold tuning and confidence calibration set.
- ``test.json``: Held-out evaluation benchmark.

When ``--both-splits`` is passed, each upstream split is cleaned, deduplicated,
and sliced independently before merging, preserving the exact ``train``/``validation``
ratio inside ``dev``, ``calibration``, and ``test``.

Cleaning & Reproducibility
--------------------------
1. Missing-context filter (disable with ``--no-filter``): Removes questions that
   reference external visuals absent from this text-only dataset (e.g., "This
   specific sign is seen in:"). Dropped records are saved to
   ``removed_unanswerable.json`` for inspection.
2. Deduplication: Drops repeated question strings within and across sources so
   no question ever leaks between ``dev``, ``calibration``, and ``test``.
3. Immutability: Splits are shuffled once using ``RANDOM_SEED`` and treated as
   fixed; the script refuses to overwrite existing split files unless ``--force``
   is passed.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qwen_medmcqa.config import (  # noqa: E402  (config sets HF_HOME first)
    CALIB_FRAC,
    DATASET_ID,
    DATA_DIR,
    GOLD_FIELD,  # Answer
    OPTION_FIELDS,
    QUESTION_FIELD,
    RANDOM_SEED,
    SPLITS_DIR,
    SUBJECT_FIELD,
    TEST_FRAC,
)

SOURCE_SPLIT = "validation"
SPLIT_NAMES = ("dev", "calibration", "test")
REQUIRED_FIELDS = (QUESTION_FIELD, GOLD_FIELD, *OPTION_FIELDS)
REMOVED_FILENAME = "removed_unanswerable.json"
PREVIEW_REMOVED = 10  # how many removed stems to print for a quick sanity check

# Stems that refer to content the text-only dataset does not contain (usually an
# image). Deliberately conservative: "seen in" and "X-ray" alone are common in
# perfectly answerable questions, so they are NOT matched on their own. Extend
# the list after reading removed_unanswerable.json.
MISSING_CONTEXT_PATTERNS = (
    # demonstrative pointing at something that is not in the text
    r"\bthis (?:specific |particular |characteristic |typical )?"
    r"(?:sign|finding|appearance|lesion|instrument|device|specimen|structure|"
    r"investigation|diagram|image|picture|radiograph|x-?ray)\b",
    # explicit reference to a figure
    r"\b(?:shown|depicted|illustrated|marked|pictured) (?:in|by) the "
    r"(?:image|picture|figure|diagram|photograph|illustration)\b",
    r"\b(?:image|picture|figure|photograph|diagram|illustration) "
    r"(?:shown|given|depicted|above|below)\b",
    r"\b(?:shown|marked|depicted|illustrated) (?:here|above|below)\b",
)
MISSING_CONTEXT_RE = re.compile("|".join(MISSING_CONTEXT_PATTERNS), re.IGNORECASE)


def _normalise_question(text: str) -> str:
    return " ".join(str(text).split()).casefold()


# ----------------------------------------------------------------------------
# Download
# ----------------------------------------------------------------------------
def download_split(
    source_split: str = SOURCE_SPLIT,
    force: bool = False,
) -> list[dict]:
    """Load a labelled MedMCQA split and keep a raw JSON copy."""
    raw_path = DATA_DIR / "raw" / f"{source_split}.json"

    if raw_path.exists() and not force:
        print(f"Raw dataset already present at {raw_path} - reusing it.")
        return json.loads(raw_path.read_text(encoding="utf-8"))

    from datasets import load_dataset  # imported late so HF_HOME is set first

    print(f"Downloading {DATASET_ID} [{source_split}] ...")
    ds = load_dataset(DATASET_ID, split=source_split)
    records = [dict(row) for row in ds]
    print(f"Loaded {len(records)} labelled questions. Fields: {ds.column_names}")

    missing = [f for f in REQUIRED_FIELDS if f not in ds.column_names]
    if missing:  # checked before writing so a bad download is never cached
        raise SystemExit(f"Missing expected MedMCQA field(s): {missing}")

    raw_path.parent.mkdir(parents=True, exist_ok=True)
    raw_path.write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")
    print(f"Raw copy written to {raw_path}")
    return records


# ----------------------------------------------------------------------------
# Cleaning
# ----------------------------------------------------------------------------
def validate_records(records: list[dict]) -> None:
    """Every record needs the required fields and a gold index in 0..3."""
    for record in records:
        missing = [f for f in REQUIRED_FIELDS if f not in record]
        if missing:
            raise SystemExit(f"record {record.get('id')!r} missing {missing}")
        gold = record[GOLD_FIELD]
        if not isinstance(gold, int) or not 0 <= gold <= 3:
            raise SystemExit(
                f"invalid {GOLD_FIELD}={gold!r} in record {record.get('id')!r}"
            )


def is_answerable(record: dict) -> bool:
    """False when the stem refers to content (e.g. an image) that the text lacks."""
    return MISSING_CONTEXT_RE.search(str(record[QUESTION_FIELD])) is None


def filter_unanswerable(records: list[dict]) -> tuple[list[dict], list[dict]]:
    """Split records into (kept, removed); the original order is preserved."""
    kept: list[dict] = []
    removed: list[dict] = []
    for record in records:
        (kept if is_answerable(record) else removed).append(record)
    return kept, removed


def dedupe(records: list[dict]) -> tuple[list[dict], int]:
    """Drop repeated question strings, keeping the first occurrence."""
    seen: set[str] = set()
    unique: list[dict] = []
    for record in records:
        key = _normalise_question(record[QUESTION_FIELD])
        if key in seen:
            continue
        seen.add(key)
        unique.append(record)
    return unique, len(records) - len(unique)


# ----------------------------------------------------------------------------
# Splitting
# ----------------------------------------------------------------------------
def make_splits(
    sources: dict[str, list[dict]],
    *,
    force: bool = False,
    drop_unanswerable: bool = True,
    splits_dir: Path = SPLITS_DIR,
    seed: int = RANDOM_SEED,
) -> dict[str, list[dict]]:
    """Clean, proportionally mix sources into dev/calibration/test, validate, then write."""
    existing = [name for name in SPLIT_NAMES if (splits_dir / f"{name}.json").exists()]
    if existing and not force:
        raise SystemExit(
            f"Split file(s) already exist in {splits_dir}: {existing}. These splits are "
            "fixed and must not be regenerated (see qwen_medmcqa/README.md). Pass --force "
            "only if you are intentionally resetting the experiment."
        )

    rng = random.Random(seed)
    seen_questions: set[str] = set()
    all_removed: list[dict] = []
    splits: dict[str, list[dict]] = {"dev": [], "calibration": [], "test": []}

    for source_name, records in sources.items():
        validate_records(records)
        total = len(records)

        removed: list[dict] = []
        if drop_unanswerable:
            records, removed = filter_unanswerable(records)
            for r in removed:
                r["source_split"] = source_name
            all_removed.extend(removed)
            print(
                f"[{source_name}] Removed {len(removed)} of {total} questions with missing context "
                f"({len(removed) / total:.1%})."
            )
            """
            for record in removed[:PREVIEW_REMOVED]:
                print(
                    f"    - [{record.get(SUBJECT_FIELD, '?')}] {record[QUESTION_FIELD][:90]}"
                )
            """
        else:
            print(f"[{source_name}] Missing-context filter disabled (--no-filter).")

        # Deduplicate within this source AND against previously processed sources
        unique: list[dict] = []
        for record in records:
            key = _normalise_question(record[QUESTION_FIELD])
            if key in seen_questions:
                continue
            seen_questions.add(key)
            record["source_split"] = source_name
            unique.append(record)

        dropped = len(records) - len(unique)
        if dropped:
            print(
                f"[{source_name}] Dropped {dropped} repeated question(s) to avoid leakage."
            )

        # Shuffle and slice each source individually so proportions are preserved
        data = list(unique)
        rng.shuffle(data)

        n = len(data)
        n_test = int(n * TEST_FRAC)
        n_calib = int(n * CALIB_FRAC)
        n_dev = n - n_test - n_calib

        splits["dev"].extend(data[:n_dev])
        splits["calibration"].extend(data[n_dev : n_dev + n_calib])
        splits["test"].extend(data[n_dev + n_calib :])
        print(
            f"[{source_name}] Contributed {n_dev} dev / {n_calib} calibration / {n_test} test"
        )

    total_unique = sum(len(s) for s in splits.values())
    if total_unique < 10:
        raise SystemExit(f"Need at least 10 unique questions, got {total_unique}.")

    # Shuffle each combined split so train and validation items are interleaved
    for split in splits.values():
        rng.shuffle(split)

    # Validate BEFORE writing so a failed check leaves no split files behind.
    origin: dict[str, str] = {}
    for name, split in splits.items():
        for record in split:
            key = _normalise_question(record[QUESTION_FIELD])
            if key in origin and origin[key] != name:
                raise SystemExit(
                    f"Question appears in both {origin[key]} and {name}: "
                    f"{record[QUESTION_FIELD][:80]!r}"
                )
            origin[key] = name

    splits_dir.mkdir(parents=True, exist_ok=True)
    for name, split in splits.items():
        path = splits_dir / f"{name}.json"
        path.write_text(
            json.dumps(split, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"{name:<12} {len(split):>6} questions -> {path}")

    removed_path = splits_dir / REMOVED_FILENAME
    if drop_unanswerable:
        removed_path.write_text(
            json.dumps(all_removed, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"Saved {len(all_removed)} removed questions to {removed_path}")
    else:
        removed_path.unlink(missing_ok=True)

    test_subjects = Counter(
        str(r.get(SUBJECT_FIELD, "unknown")) for r in splits["test"]
    )
    print(
        f"Test-set subjects ({len(test_subjects)}): {dict(sorted(test_subjects.items()))}"
    )
    return splits


def load_split(path: Path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        sys.exit(f"Missing {path}. Run `uv run qwen_medmcqa/prepare_data.py` first.")
    data = json.loads(path.read_text(encoding="utf-8"))
    return data["records"] if isinstance(data, dict) else data


def fixed_sample(records: list[dict], n: int | None, seed: int = RANDOM_SEED) -> list[dict]:
    """The same n records for every phase and model (seeded), in split order."""
    if not n or n >= len(records):
        return records
    keep = set(random.Random(seed).sample(range(len(records)), n))
    return [r for i, r in enumerate(records) if i in keep]


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--both-splits",
        action="store_true",
        help="download both 'train' and 'validation' and build a proportional mix",
    )
    parser.add_argument(
        "--force", action="store_true", help="re-download and overwrite existing splits"
    )
    parser.add_argument(
        "--no-filter",
        action="store_true",
        help="keep questions that refer to missing context (reproduces the old splits)",
    )
    args = parser.parse_args()

    target_splits = ("train", "validation") if args.both_splits else (SOURCE_SPLIT,)
    sources = {
        split_name: download_split(source_split=split_name, force=args.force)
        for split_name in target_splits
    }

    make_splits(sources, force=args.force, drop_unanswerable=not args.no_filter)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
