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
  inspect_data.py     # Task 0.2: question / gold answer / type by index
  phase1_baseline.py  # Phase 1: prompts + zero-/few-shot runs
  report_phase1.py    # Phase 1 summary for Checkpoint 1
  phase2_wikidata.py  # Phase 2: entity extraction → QID search → SPARQL → RAG prompt
  report_phase2.py    # Phase 2 diagnostics for Checkpoint 1 (Task 2.8)
tests/
  test_evaluate.py    # synthetic checks for the harness
  test_phase2.py      # offline checks: parsing, prompts, retries, resumption
notebooks/
  colab_phase1.ipynb  # run Phase 1 + Phase 2 on a Colab GPU
docs/
  literature_review.pdf
  project_proposal.pdf
  phase2_wikidata_pipeline.md   # Task 2.1 architecture + coverage rationale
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
uv run tests/test_phase2.py          # 4. Phase 2 self-test (offline, no model needed)
uv run src/phase1_baseline.py        # 5. zero-shot + few-shot baseline
uv run src/report_phase1.py          # 7. outputs/phase1/phase1_summary.md
uv run src/phase2_wikidata.py --preview 5   # 8. entities, triples, RAG prompt
uv run src/phase2_wikidata.py --dry-run 20  # 9. 20 dev questions + runtime estimate
uv run src/phase2_wikidata.py        # 10. full Wikidata RAG run (needs a GPU)
uv run src/report_phase2.py          # 11. outputs/phase2/phase2_summary.md

```

`uv run src/inspect_data.py --split test --index 0` prints any record's question,
gold answer and question type (Task 0.2); with no arguments it prints per-split type
counts.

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

## Evaluation

`src/evaluate.py` is the single source of truth for scoring; no phase
re-implements it. A record is **correct** if the gold answer appears as a
case-insensitive substring of the prediction, a **hallucination** if the model
answered but did not match, and **abstained** if `prediction is None`. Rates are
reported over all questions plus a per-type (`Fact Retrieval` /
`Complex Reasoning`) breakdown.


## Phase 2 — Wikidata RAG

For each question: `extract_entities` (LLM, ≤ 5 entities, JSON array parsed defensively) →
`search_wikidata_entity` (`wbsearchentities`, 300 ms sleep after every call) →
`fetch_triples` (1-hop ≤ 30, 2-hop ≤ 20 SPARQL triples, timeouts swallowed) →
`build_rag_prompt` (bullets capped at 40, or a no-context fallback instructing the model to
answer from parametric knowledge). Architecture and the expected Wikidata coverage gap are in
`docs/phase2_wikidata_pipeline.md`.

- **Cache.** QID and triple lookups are cached in `outputs/phase2/cache/`, so reruns and
  interrupted runs never repeat a Wikidata request. Delete the folder to force fresh lookups.
- **Resumable.** Finished records are appended to `*.partial.jsonl` next to the output; re-run
  the same command to continue. A partial or smoke run never overwrites
  `wikidata_rag_results.json` (`_limit5` / `_smoke` suffixes instead).
- **Rate limits.** The public SPARQL endpoint throttles clients with HTTP 429 (1 request/minute
  during WDQS outages). `Retry-After` is honoured (capped at 120 s) and a throttled or timed-out
  query yields `[]` instead of crashing; the 0-triple fallback prompt still answers. Degraded
  results are never cached, so the next run retries them. On 23 Nov 2026 `query.wikidata.org`
  was under such an outage rule, so the 20-question dry run and the full run could not be
  completed here — see `docs/phase2_wikidata_pipeline.md` for what was verified.
- **Outputs.** `outputs/phase2/wikidata_rag_results.json` holds `{"metrics": ..., "records": [...]}`;
  each record adds `retrieved_entities`, `unmatched_entities`, `num_triples`,
  `retrieval_failed`, `retrieval_time_s`, `inference_time_s` and the full `token_logprobs`.
- **Diagnostics (Task 2.8).** `uv run src/report_phase2.py` writes `outputs/phase2/phase2_summary.md`:
  accuracy/hallucination overall and per type, 0-triple rate per type, mean triples (all and on
  success), Phase 1 → Phase 2 deltas, and examples where retrieval helped or did not.

## Phase 1 outputs

`outputs/phase1/zero_shot_results.json` and `few_shot_results.json` each hold
`{"metrics": ..., "records": [...]}`. Every record keeps its full
`token_logprobs` list — Phase 4's log-probability estimator reads these files
directly, so inference never needs to be re-run.

Record for Checkpoint 1: Answer Accuracy and Hallucination Rate (overall, Fact
Retrieval, Complex Reasoning) for both setups, plus mean latency per question.

## Phase 2 output

`outputs/phase2/wikidata_rag_results.json` — one record per test question. Record
for Checkpoint 1: Answer Accuracy and Hallucination Rate (overall, per type) against
Phase 1, the retrieval-failure (0-triple) rate per type, average triples retrieved,
and whether the gain is concentrated in Fact Retrieval.

## Notes

- Chat templates are not applied: prompts are plain completion strings, matching
  the plan's log-prob extraction path.
- `output_scores=True` stores scores for every generated token. On OOM, lower
  `MAX_NEW_TOKENS` in `src/config.py` to 128 and keep batch size 1.
- If log-probs come out as `-inf`, try `load_in_8bit=True` (see plan §4.5).