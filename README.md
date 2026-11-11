# GraphRAG Hallucination Mitigation

Evaluating whether graph-structured retrieval reduces hallucination in a small
local LLM (Llama 3.2 3B Instruct), using the GraphRAG-Bench medical subset.

## Status

| Phase | Scope | State |
| --- | --- | --- |
| 1 | Isolated LLM baseline (zero-shot, few-shot) + token log-probs |
| 2 | Wikidata RAG |
| 3 | GraphRAG |
| 4 | Abstention / uncertainty threshold τ |

## Layout

```
data/
  raw/          # original GraphRAG-Bench file, never modified
  splits/       # dev.json, calibration.json, test.json  ← committed, fixed
outputs/
  phase1/       # zero_shot_results.json, few_shot_results.json
src/
  config.py           # all shared constants
  check_env.py        # GPU + model + log-prob sanity check
  prepare_data.py     # download + one-time split
  evaluate.py         # shared evaluation harness (imported by every phase)
  phase1_baseline.py  # Phase 1
tests/
  test_evaluate.py    # synthetic checks for the harness
docs/
  literature_review.pdf
  project_proposal.pdf
  final_report.tx     # to be added
```

## Setup

Requires Python 3.11 (3.10 works), Git, and ~8 GB VRAM for 4-bit inference
(CPU works but is very slow).

```bash
python3.11 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Environment notes

- The interpreter must be **CPython** 3.11 or 3.12: torch 2.3.1 has no wheels for
  CPython 3.14 and does not run on PyPy. If no suitable interpreter is on PATH,
  `uv venv --python 3.12 .venv` fetches one.
- On a CPU-only host, install torch from the CPU index first so pip skips ~2.3 GB
  of unusable CUDA libraries:
  `uv pip install --python .venv/bin/python --index-url https://download.pytorch.org/whl/cpu torch==2.3.1`
  then install the rest of `requirements.txt`.
- `pyarrow==17.0.0` is pinned in `requirements.txt`: newer wheels require NumPy 2
  while the LangChain 0.2.x / bitsandbytes pins keep NumPy 1.26, which breaks
  `import datasets`.

Copy `.env.example` to `.env` and fill in `HF_TOKEN`. Llama 3.2 is gated: accept
the licence at <https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct> first.
`.env` is gitignored and must never be committed.

## Reproduce from a fresh clone

```bash
python src/check_env.py              # 1. GPU + model + log-prob extraction OK
python src/prepare_data.py           # 2. download dataset, write fixed splits
python tests/test_evaluate.py        # 3. shared harness self-test
python src/phase1_baseline.py        # 4. zero-shot + few-shot baseline
```

Use `python src/phase1_baseline.py --limit 5` for a quick smoke test before
committing to the full run (~412 questions).

## Fixed splits — do not regenerate

`data/splits/{dev,calibration,test}.json` were generated **once** with
`RANDOM_SEED = 42` and are committed. They must never be regenerated: every
number in the report depends on all experiments using the identical partitions.
`src/prepare_data.py` refuses to overwrite them unless `--force` is passed.

- `dev` (~70%) — few-shot example sampling only
- `calibration` (~10%) — reserved for tuning the Phase 4 abstention threshold τ
- `test` (~20%) — held out until final evaluation

