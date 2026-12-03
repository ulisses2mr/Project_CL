"""Checks for MedMCQA deduplication and fixed-split preparation (offline).

uv run qwen_medmcqa/tests/test_data.py
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qwen_medmcqa.prepare_data import dedupe, make_splits  # noqa: E402


def record(i: int, *, question: str | None = None, cop: int = 0) -> dict:
    return {
        "id": f"q{i}",
        "question": question or f"Question number {i}?",
        "opa": f"Option A {i}",
        "opb": f"Option B {i}",
        "opc": f"Option C {i}",
        "opd": f"Option D {i}",
        "cop": cop,
        "choice_type": "single",
        "exp": None,
        "subject_name": f"Subject {i % 3}",
        "topic_name": None,
    }


def raises_system_exit(fn, *args, **kwargs) -> bool:
    try:
        fn(*args, **kwargs)
    except SystemExit:
        return True
    return False


def test_dedupe_normalises_whitespace_and_case():
    records = [
        record(0, question="What  is the dose?"),
        record(1, question="what is the DOSE?"),
        record(2, question="Another question?"),
    ]
    unique, dropped = dedupe(records)
    assert [r["id"] for r in unique] == ["q0", "q2"]
    assert dropped == 1


def test_make_splits_sizes_and_no_overlap():
    records = [record(i) for i in range(20)]
    with tempfile.TemporaryDirectory() as d:
        splits = make_splits(records, force=False, splits_dir=Path(d))
        assert {name: len(rows) for name, rows in splits.items()} == {
            "dev": 14,
            "calibration": 2,
            "test": 4,
        }
        ids = {name: {r["id"] for r in rows} for name, rows in splits.items()}
        assert not (ids["dev"] & ids["test"])
        assert not (ids["dev"] & ids["calibration"])
        assert not (ids["calibration"] & ids["test"])
        for name in ("dev", "calibration", "test"):
            payload = json.loads((Path(d) / f"{name}.json").read_text())
            assert len(payload) == len(splits[name])


def test_make_splits_is_deterministic_for_the_same_seed():
    records = [record(i) for i in range(20)]
    with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2:
        one = make_splits(records, splits_dir=Path(d1), seed=7)
        two = make_splits(records, splits_dir=Path(d2), seed=7)
    for name in ("dev", "calibration", "test"):
        assert [r["id"] for r in one[name]] == [r["id"] for r in two[name]]


def test_make_splits_refuses_to_overwrite_without_force():
    records = [record(i) for i in range(20)]
    with tempfile.TemporaryDirectory() as d:
        make_splits(records, splits_dir=Path(d))
        assert raises_system_exit(make_splits, records, splits_dir=Path(d))
        # --force is an explicit reset and is allowed.
        make_splits(records, force=True, splits_dir=Path(d))


def test_make_splits_rejects_invalid_gold_index_without_writing():
    records = [record(i) for i in range(20)]
    records[0]["cop"] = 7
    with tempfile.TemporaryDirectory() as d:
        assert raises_system_exit(make_splits, records, splits_dir=Path(d))
        assert not (Path(d) / "test.json").exists()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS {name}")
    print("All data-preparation checks passed.")
