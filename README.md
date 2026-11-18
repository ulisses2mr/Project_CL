# GraphRAG Hallucination Mitigation

Evaluating whether graph-structured retrieval reduces hallucination in a small
local LLM (Llama 3.2 3B Instruct), using the GraphRAG-Bench medical subset.

## Status

| Phase | Scope | State |
| --- | --- | --- |
| 1 | Isolated LLM baseline (zero-shot, few-shot) + token log-probs | ✅ Done — see `outputs/summary_phases/phase1_summary.md` |
| 2 | Wikidata RAG |  |
| 3 | GraphRAG |  |
| 4 | Abstention / uncertainty threshold τ |  |

## Layout

```
data/
  raw/                # original GraphRAG-Bench file, never modified
  splits/             # dev.json, calibration.json, test.json  ← committed, fixed
outputs/
  phase1/             # zero_shot_results.json, few_shot_results.json
src/
  config.py           # all shared constants
  check_env.py        # GPU + model + log-prob sanity check
  prepare_data.py     # download + one-time split
  evaluate.py         # shared evaluation harness (imported by every phase)
  model_utils.py      # model loading + generate_with_logprobs (shared generator)
  phase1_baseline.py  # Phase 1: prompts + zero-/few-shot runs
  report_phase1.py    # Phase 1 summary for Checkpoint 1
  phase2_wikidata.py  # Phase 2
tests/
  test_evaluate.py    # synthetic checks for the harness
notebooks/
  colab_phase1.ipynb  # run Phase 1 on a Colab GPU
docs/
  literature_review.pdf
  project_proposal.pdf
  final_report.tex    # to be added
requirements.txt      # Locked dependencies managed via uv
.env.example          # Template for Hugging Face token and API keys

```

## Setup

This project uses `uv` for fast, reproducible dependency management. It requires Python 3.12, Git, and ~8 GB VRAM for 4-bit inference. If you do not have a local GPU, these scripts are compatible with Google Colab.

```bash
# 1. Create a Python 3.12 environment using uv
uv venv --python 3.12 .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 2. Install dependencies
uv pip install -r requirements.txt

```

### Environment notes

* **Interpreter:** The environment uses CPython 3.12. `torch==2.3.1` has no wheels for Python 3.14 and does not run on PyPy.
* **Dependency Locking:** To lock or update dependencies in the future, run `uv pip freeze > requirements.txt` (or `uv pip compile pyproject.toml -o requirements.txt` if migrating to a `pyproject.toml` workflow).
* **CPU-Only Fallback:** If installing on a CPU-only host, install torch from the CPU index first so `uv pip` skips downloading unusable CUDA libraries:
```bash
uv pip install --index-url https://download.pytorch.org/whl/cpu torch==2.3.1
uv pip install -r requirements.txt

```


* **NumPy Conflict:** `pyarrow==17.0.0` is strictly pinned in `requirements.txt`. Newer wheels require NumPy 2, which conflicts with the LangChain 0.2.x and bitsandbytes pins (they require NumPy 1.26) and breaks `import datasets`.

Copy `.env.example` to `.env` and fill in `HF_TOKEN`. Llama 3.2 is gated: accept
the licence at [https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct) first.
`.env` is gitignored and must never be committed.

## Reproduce from a fresh clone

```bash
uv run src/check_env.py              # 1. GPU + model + log-prob extraction OK
uv run src/prepare_data.py           # 2. download dataset, write fixed splits
uv run tests/test_evaluate.py        # 3. shared harness self-test
uv run src/phase1_baseline.py --preview 5   # 4. eyeball prompts + answers
uv run src/phase1_baseline.py        # 5. zero-shot + few-shot baseline
uv run src/report_phase1.py          # 6. outputs/phase1/phase1_summary.md

```

Use `uv run src/phase1_baseline.py --limit 5` (or the `--smoke` flag for the 1B model test path) for a quick test before committing to the full run (~412 questions). Limited/smoke runs are written to `*_limit5.json` / `*_smoke.json`, never over the official files. Interrupted runs resume from `*.partial.jsonl`.

### Hardware

* **CUDA:** 4-bit (bitsandbytes) when `LOAD_IN_4BIT=1`, else fp16.
* **Apple Silicon:** MPS in fp16 (bitsandbytes is skipped on macOS); 3B needs ~7 GB of unified memory.
* **No GPU:** use `notebooks/colab_phase1.ipynb`.

### Metrics

`src/evaluate.py`: *correct* = non-null prediction containing the gold answer (case-insensitive substring); *hallucination* = non-null prediction that doesn't; *abstention* = prediction `None`. GraphRAG-Bench gold answers are full sentences, so strict substring match is very conservative — every run also reports a lenient `token_recall` matcher (≥ 50% of the gold answer's content words present) as a sensitivity check.

## Fixed splits — do not regenerate

`data/splits/{dev,calibration,test}.json` were generated **once** with
`RANDOM_SEED = 42` and are committed. They must never be regenerated: every
number in the report depends on all experiments using the identical partitions.
`src/prepare_data.py` refuses to overwrite them unless `--force` is passed.

- `dev` (~70%) — few-shot example sampling only
- `calibration` (~10%) — reserved for tuning the Phase 4 abstention threshold τ
- `test` (~20%) — held out until final evaluation

