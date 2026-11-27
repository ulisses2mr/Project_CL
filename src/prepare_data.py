"""Dataset acquisition and fixed splitting (Phase 0, Step 2).

Run ONCE:

    python src/prepare_data.py

The resulting data/splits/{dev,calibration,test}.json are committed and must
never be regenerated — both group members run every experiment on these exact
splits. The script refuses to overwrite existing splits unless --force is given.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import CALIB_FRAC, DATA_DIR, RANDOM_SEED, TEST_FRAC


# official hub repo is GraphRAG-Bench/GraphRAG-Bench, which ships a single split called "train" for each config (medical: 2,062 rows, 14.7 MB).
DATASET_ID = "GraphRAG-Bench/GraphRAG-Bench"
DATASET_CONFIG = "medical"
DATASET_SPLIT = "train"
QUESTIONS_FILE = f"Datasets/Questions/{DATASET_CONFIG}_questions.json"
USER_AGENT = "graphrag-hallucination-project/1.0"

RAW_PATH = DATA_DIR + "raw/graphrag_bench_medical.json"
SPLIT_NAMES = ("dev", "calibration", "test")


def split_path(name: str) -> str:
    return DATA_DIR + f"splits/{name}.json"


def _questions_url() -> str:
    return f"https://huggingface.co/datasets/{DATASET_ID}/resolve/main/{QUESTIONS_FILE}"


def _parse_records(text: str) -> list[dict]:
    """Accept a JSON array, a JSONL file, or a dict wrapping the record list."""
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return [json.loads(line) for line in text.splitlines() if line.strip()]

    if isinstance(data, list):
        records = data
    elif isinstance(data, dict):
        lists = [
            v
            for v in data.values()
            if isinstance(v, list) and v and isinstance(v[0], dict)
        ]
        if not lists:
            raise SystemExit(f"Unexpected JSON structure; top-level keys: {list(data)}")
        records = lists[0]
    else:
        raise SystemExit(f"Unexpected JSON type: {type(data).__name__}")

    return [r for r in records if isinstance(r, dict)]


def download_raw(force: bool = False) -> list[dict]:
    """Download the medical question set and write a raw JSONL copy (never edited).

    The file is fetched directly instead of via `datasets.load_dataset`: the repo
    declares a `Json` feature, which `datasets==2.21.0` cannot parse
    ("Feature type 'Json' not found"). Fetching the JSON keeps the pinned
    environment intact and keeps the Hub cache out of the picture.
    """
    os.makedirs(DATA_DIR + "raw", exist_ok=True)

    if os.path.exists(RAW_PATH) and not force:
        print(f"Raw dataset already present at {RAW_PATH} — reusing it.")
        with open(RAW_PATH) as f:
            return [json.loads(line) for line in f if line.strip()]

    url = _questions_url()
    print(f"Downloading {url}")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            payload = resp.read()
    except Exception as exc:  # repo moved, renamed, or network down
        raise SystemExit(
            f"Could not download {url}\nError: {exc}\n"
            f"Check https://huggingface.co/datasets/{DATASET_ID} for the current "
            "file layout and update DATASET_ID/DATASET_CONFIG/QUESTIONS_FILE."
        ) from exc

    records = _parse_records(payload.decode("utf-8"))
    print(f"Downloaded {len(payload) / 1e6:.2f} MB")
    print(f"Total questions: {len(records)}")  # expect ~2062
    print("Fields:", sorted(records[0]) if records else [])

    with open(RAW_PATH, "w") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return records


def verify_schema(all_data: list[dict]) -> None:
    """Fail loudly if the field names evaluate.py relies on are missing."""
    if not all_data:
        raise SystemExit(f"{RAW_PATH} is empty.")
    first = all_data[0]
    print("First record:")
    print(json.dumps(first, indent=2, ensure_ascii=False)[:2000])

    required = ("question", "answer")
    missing = [k for k in required if k not in first]
    if missing:
        raise SystemExit(
            f"Missing required field(s) {missing}. Available fields: {list(first)}.\n"
            "Update the gold_key/question_key defaults in src/evaluate.py (or map "
            "the fields here) before splitting."
        )
    if "question_type" not in first:
        print(
            "WARNING: no 'question_type' field — per-type breakdowns will be 'unknown'."
        )


def make_splits(all_data: list[dict], force: bool = False) -> dict[str, list[dict]]:
    existing = [n for n in SPLIT_NAMES if os.path.exists(split_path(n))]
    if existing and not force:
        raise SystemExit(
            f"Split file(s) already exist: {existing}. These splits are fixed and "
            "must not be regenerated (README.md). Pass --force only if you are "
            "intentionally resetting the project."
        )

    # The benchmark repeats a few question strings verbatim. Keeping them makes the
    # splits leak (e.g. a dev few-shot example identical to a test question), so drop
    # repeats, keeping the first occurrence in dataset order.
    unique: dict[str, dict] = {}
    dropped: list[str] = []
    for item in all_data:
        key = " ".join(str(item.get("question", "")).split()).casefold()
        if key in unique:
            dropped.append(str(item.get("id", "?")))
            continue
        unique[key] = item
    if dropped:
        print(
            f"Dropped {len(dropped)} repeated question(s) to avoid cross-split leakage: "
            f"{', '.join(dropped)}"
        )

    data = list(unique.values())
    random.Random(RANDOM_SEED).shuffle(data)

    n = len(data)
    n_test = int(n * TEST_FRAC)
    n_calib = int(n * CALIB_FRAC)
    n_dev = n - n_test - n_calib

    splits = {
        "dev": data[:n_dev],
        "calibration": data[n_dev : n_dev + n_calib],
        "test": data[n_dev + n_calib :],
    }

    # Sanity checks run BEFORE writing, so a failed check leaves no split files.
    # The benchmark repeats question strings, so only a question shared between
    # two DIFFERENT splits is real leakage; repeats inside one split are expected.
    origin: dict[str, str] = {}
    intra_split_dupes = 0
    cross_split_dupes: list[tuple[str, str, str]] = []
    for name, split in splits.items():
        for item in split:
            q = item.get("question", "")
            if q not in origin:
                origin[q] = name
            elif origin[q] == name:
                intra_split_dupes += 1
            else:
                cross_split_dupes.append((q, origin[q], name))

    if cross_split_dupes:
        shown = "\n".join(
            f"  {a} / {b}: {q[:90]!r}" for q, a, b in cross_split_dupes[:5]
        )
        raise SystemExit(
            f"{len(cross_split_dupes)} question(s) appear in more than one split:\n{shown}"
        )
    print(
        f"Intra-split repeated questions: {intra_split_dupes} (present in the benchmark)"
    )
    print("No question appears in more than one split.")

    os.makedirs(DATA_DIR + "splits", exist_ok=True)
    for name, split in splits.items():
        path = split_path(name)
        with open(path, "w") as f:
            json.dump(split, f, indent=2, ensure_ascii=False)
        print(f"{name}: {len(split)} questions saved to {path}")

    for name, split in splits.items():
        types: dict[str, int] = {}
        for item in split:
            t = item.get("question_type", "unknown")
            types[t] = types.get(t, 0) + 1
        print(f"{name} type distribution: {types}")

    return splits


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--force",
        action="store_true",
        help="re-download the raw file and/or overwrite existing splits (one-time reset only)",
    )
    args = parser.parse_args()

    all_data = download_raw(force=args.force)
    verify_schema(all_data)
    make_splits(all_data, force=args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
