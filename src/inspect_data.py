"""Task 0.2 — inspect the GraphRAG-Bench medical data.

    uv run src/inspect_data.py                     # type counts for every split
    uv run src/inspect_data.py --split test --index 0   # one record, all fields
    uv run src/inspect_data.py --split dev --sample 5   # first 5 records, compact
    uv run src/inspect_data.py --split test --index 0 --raw   # raw JSON only

Field names (config.py): `question`, `answer`, `question_type`, plus the `id`,
`source`, `evidence` and `evidence_relations` fields used by Phase 3.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import ANSWER_FIELD, ID_FIELD, QUESTION_FIELD, SPLITS_DIR, TYPE_FIELD

SPLIT_NAMES = ("dev", "calibration", "test")


def load_split(name: str) -> list[dict]:
    path = SPLITS_DIR / f"{name}.json"
    if not path.exists():
        sys.exit(f"Missing {path}. Run `uv run src/prepare_data.py` first.")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def show_record(record: dict, index: int, split: str, raw: bool = False) -> None:
    if raw:
        print(json.dumps(record, indent=2, ensure_ascii=False))
        return
    print(f"[{split}][{index}] id={record.get(ID_FIELD)} type={record.get(TYPE_FIELD)}")
    print(f"  source      : {record.get('source')}")
    print(f"  question    : {record.get(QUESTION_FIELD)}")
    print(f"  gold answer : {record.get(ANSWER_FIELD)}")
    evidence = record.get("evidence") or []
    relations = record.get("evidence_relations") or []
    print(f"  evidence    : {len(evidence)} item(s), {len(relations)} relation(s)")
    print(f"  fields      : {sorted(record)}")


def counts(split: str) -> None:
    records = load_split(split)
    by_type = Counter(r.get(TYPE_FIELD, "unknown") for r in records)
    print(f"{split}: {len(records)} records")
    for qtype, n in by_type.most_common():
        print(f"  {qtype:<22}{n:>5}")


def main() -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--split",
        choices=SPLIT_NAMES,
        default=None,
        help="split to inspect (default: counts for all)",
    )
    p.add_argument(
        "--index", type=int, default=None, help="print the record at this index"
    )
    p.add_argument(
        "--sample", type=int, default=None, help="print the first N records compactly"
    )
    p.add_argument(
        "--raw", action="store_true", help="with --index, print the raw JSON record"
    )
    args = p.parse_args()

    if args.split is None:
        if args.index is not None or args.sample is not None:
            sys.exit("--index/--sample need --split")
        for name in SPLIT_NAMES:
            counts(name)
        return 0

    records = load_split(args.split)
    if args.index is not None:
        if not -len(records) <= args.index < len(records):
            sys.exit(
                f"--index {args.index} out of range for {args.split} ({len(records)} records)"
            )
        show_record(records[args.index], args.index, args.split, args.raw)
        return 0
    if args.sample is not None:
        for i, record in enumerate(records[: args.sample]):
            show_record(record, i, args.split)
        return 0
    counts(args.split)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
