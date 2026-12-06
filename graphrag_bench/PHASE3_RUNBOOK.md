# Phase 3 runbook: commands to test and finish

Run everything from the repository root. Every long step is resumable: if it stops, run the
same command again. Check the "Done when" line before moving to the next step.

## 0. Prerequisites

```bash
# environment as for Phases 1-2
uv sync
uv add networkx               # only new dependency of Phase 3 (or: pip install networkx)
export PYTORCH_ENABLE_MPS_FALLBACK=1   # Mac only: generate uses an op MPS lacks (same as Phases 1-2)
# HF_TOKEN in .env (the Llama weights are gated)

ls data/splits/dev.json data/splits/calibration.json data/splits/test.json
ls data/graphrag_bench_corpus/medical.json
ls outputs/graphrag_bench/phase2/corpus_chunks.jsonl     # created by phases.py / Phase 2
```

The Phase 2 RAG run used **3 few-shot examples plus the passages** (checked: `few_shot_k = 3` in
`phase2/llama_3b_rag.json`; João's write-up wrongly says "sem exemplos"). Phase 3 copies this value
automatically so that GraphRAG vs RAG differs only by the retrieval structure. To re-check it, for
example after João re-runs Phase 2:

```bash
python -c "import json; d=json.load(open('outputs/graphrag_bench/phase2/llama_3b_rag.json')); print(d['meta']['few_shot_k'], d['meta']['system_prompt'][-60:])"
```

Use `--few-shot-k 0` or `--few-shot-k 3` on `run` only to override it.

**Done when:** all files exist. If `corpus_chunks.jsonl` does not exist yet, the first `build`
creates it. Do not delete or regenerate it afterwards: Phase 2 and Phase 3 must use the same
chunk ids.

## 1. Build the graph (Task 3.1)

Time the extraction on a few chunks first:

```bash
python graphrag_bench/phase3_graphrag.py build --limit-chunks 40
```

It prints the seconds taken. Multiply by (total chunks / 40) to estimate the full run. As a rough cross-check, the full extraction (1,251 chunks, ~200-token outputs) should take about 5-8 times as long as the Llama rationale step of Phase 2 (411 rationales of up to 128 tokens). On a Mac (MPS) expect roughly 1.5-4 hours in total. The
test uses its own triples cache, so the full run re-extracts those 40 chunks (negligible).

Then the full build:

```bash
python graphrag_bench/phase3_graphrag.py build
```

Inspect the result:

```bash
cat data/graphrag_bench_corpus/graph/stats.json
cat data/graphrag_bench_corpus/graph/edge_check.md
```

- Open `edge_check.md` and mark the 10 edges as right or wrong against the source text shown.
  Write the count in the README (for example "8/10 correct").
- In `stats.json`, `chunks_with_triples` should be close to `chunks`. If many chunks have no
  triples, the model's JSON output is not being parsed: try `--max-new-tokens 768` and
  `--batch 4`.

**Done when:** `graph.pkl` and `stats.json` exist, node and edge counts are recorded, and the 10
edges are checked.

## 2. Test retrieval on 20 dev questions (Task 3.2)

```bash
python graphrag_bench/phase3_graphrag.py check --n 20
```

Read the printed summary:

- `linked rate`: share of question entities linked to a node. If it is very low, lower
  `--link-thr`; if unrelated nodes get linked, raise it.
- `top-1 link cosine quantiles`: use them to choose `--link-thr`.
- `empty context`: questions with no retrieved fact. This should be a small minority.
- `runtime/question` and the estimate line: write the estimate in the README.

Retry with another threshold if needed:

```bash
python graphrag_bench/phase3_graphrag.py check --n 20 --link-thr 0.9
```

Use the same `--link-thr`, `--hops` and `--top-k` in every `run` command below.

**Done when:** retrieval runs on 20 dev questions, the runtime estimate is written down, and
`--link-thr` is chosen.

## 3. Smoke test the full pipeline (5 questions)

```bash
python graphrag_bench/phase3_graphrag.py run --split test --model llama_3b --limit 5 --samples 2
```

This writes `outputs/graphrag_bench/phase3/llama_3b_graphrag_limit5.json`. Check it:

```bash
python - <<'EOF'
import json, math
d = json.load(open("outputs/graphrag_bench/phase3/llama_3b_graphrag_limit5.json"))
r = d["records"]
assert len(r) == 5
assert all(0 <= x["gpc"] <= 1 for x in r)
assert all(len(x["samples"]) == 2 for x in r)
assert all(math.isfinite(x["mean_logprob"]) and x["mean_logprob"] <= 0 for x in r)
for x in r[:2]:
    print(x["question"][:100], "\n ->", x["prediction"][:200], "| gpc", x["gpc"], "\n")
print("OK", d["meta"]["mean_gpc"])
EOF
```

Read the two printed answers: they should be short and on topic. If `truncated` is true for most
records, the answers are being cut at 128 tokens.

**Done when:** the assertions pass and the answers look sensible.

## 4. Full runs (Tasks 3.3 and 3.4)

The 10 samples per question are the slow part. Run greedy only first, to get the comparison numbers
(step 6) quickly, then run again with the samples for Phase 4 (the greedy answers are recomputed,
which is cheap, and the same file is overwritten):

```bash
python graphrag_bench/phase3_graphrag.py run --split test --model llama_3b --samples 0   # greedy only
python graphrag_bench/phase3_graphrag.py run --split test --model llama_3b               # + 10 samples
```

Test split = 411 questions with 10 samples each in the final file.

Calibration split (205 questions; Phase 4 chooses its abstention threshold on it):

```bash
python graphrag_bench/phase3_graphrag.py run --split calibration --model llama_3b
```

Add `--link-thr`, `--hops`, `--top-k` here if you changed them in step 2. If a run stops, repeat
the same command and it resumes from `*.partial.jsonl`.

Validate the test file:

```bash
python - <<'EOF'
import json, math
t = json.load(open("data/splits/test.json"))
r = json.load(open("outputs/graphrag_bench/phase3/llama_3b_graphrag.json"))["records"]
assert len(r) == len(t), (len(r), len(t))
assert [x["id"] for x in r] == [x["id"] for x in t]
assert all(0 <= x["gpc"] <= 1 for x in r)
assert all(len(x["samples"]) == 10 for x in r)
assert all(math.isfinite(x["mean_logprob"]) and x["mean_logprob"] <= 0 for x in r)
print("OK", len(r), "records | mean gpc", round(sum(x["gpc"] for x in r) / len(r), 3),
      "| empty context", sum(not x["context"]["triples"] for x in r))
EOF
```

**Done when:** `llama_3b_graphrag.json` has 411 records and passes the check, and
`llama_3b_graphrag_calibration.json` has 205.

## 5. Optional runs

Variant with source passages next to the facts (same text budget as RAG, a fair control):

```bash
python graphrag_bench/phase3_graphrag.py run --split test --model llama_3b --source-chunks 3
```

Other models, if time allows (extraction and question entities always use Llama 3B):

```bash
python graphrag_bench/phase3_graphrag.py run --split test --model baseline_instruct
python graphrag_bench/phase3_graphrag.py run --split test --model med_post_trained
```

## 6. Score and compare (Task 3.5)

Phase 1 and Phase 2 results for the same model must already exist.

```bash
python graphrag_bench/evaluate.py \
  outputs/graphrag_bench/phase1/llama_3b_zero_shot.json \
  outputs/graphrag_bench/phase1/llama_3b_few_shot.json \
  outputs/graphrag_bench/phase2/llama_3b_rag.json \
  outputs/graphrag_bench/phase3/llama_3b_graphrag.json \
  --markdown outputs/graphrag_bench/phase3/evaluate_llama_3b.md

python graphrag_bench/phase3_report.py --model llama_3b
```

The report leaves out *Creative Generation* by default (the metric is not validated for it; the
Phase 1/2 tables use the same 381 questions). `evaluate.py` still prints all types, so compare the
per-type rows with the Phase 1/2 results. Use `--exclude-types` with no value to keep all four.

For the `--source-chunks 3` variant:

```bash
python graphrag_bench/evaluate.py outputs/graphrag_bench/phase3/llama_3b_graphrag_src3.json
python graphrag_bench/phase3_report.py --model llama_3b --graphrag-tag graphrag_src3
```

`evaluate.py` needs the calibration file produced by `calibrate.py` (and `human_labels.py
report --apply` if human labels exist). If it complains that the calibration is missing, run
`python graphrag_bench/calibrate.py` first.

The report is written to `outputs/graphrag_bench/phase3/summary_llama_3b_graphrag.md`. Read it for:

- **RQ1**: the `Complex Reasoning` row of "GraphRAG vs rag" against the `Fact Retrieval` row
  (difference in accuracy, McNemar p, difference in veracity with its 95% CI).
- **GPC**: mean GPC for correct vs wrong answers and the AUROC of GPC for "correct". This is a
  first look at RQ3; the formal analysis is Phase 4.3.
- **Examples**: pick 3-5 successes and failures from the "Examples" section for the write-up.

**Done when:** the results table and 3-5 success / failure examples are in the write-up.

## Final checklist

| Task | Done when | Check |
|---|---|---|
| 3.1 | Graph saved, node / edge counts, 10 edges checked | `stats.json`, `edge_check.md` |
| 3.2 | Retrieval on 20 dev questions + runtime estimate | `check --n 20` output |
| 3.3 | `phase3/llama_3b_graphrag.json` with 411 records in the shared format | validation script, step 4 |
| 3.4 | Every record has `gpc` in [0, 1] | validation script, step 4 |
| 3.5 | Table + 3-5 success / failure examples | `summary_llama_3b_graphrag.md` |
| For Phase 4 | Calibration-split run exists | `llama_3b_graphrag_calibration.json` (205 records) |

## Troubleshooting

| Symptom | Likely cause and fix |
|---|---|
| Few chunks have triples | Extraction JSON not parsed: raise `--max-new-tokens`, lower `--batch`, read a few `raw` outputs in the triples file. |
| Very low linked rate | `--link-thr` too high, or the question-entity prompt returns junk: inspect `entities_llama_3b_dev.jsonl`. |
| Many empty contexts | Same two causes; also check that `graph.pkl` comes from the full build, not from `--limit-chunks`. |
| Out of memory on MPS or GPU | Lower `--batch` (default 4 for `run`, 8 for `build`). |
| Gated model error | `HF_TOKEN` missing in `.env`. |
| Changed `--link-thr`, `--hops` or `--top-k` | New retrieval cache is created automatically; entities are reused. |
| Rebuilt the graph | The retrieval cache is tied to the graph's node and edge counts, so old retrievals are not reused. |
| Run interrupted | Repeat the identical command; it resumes from `*.partial.jsonl`. |

## MedMCQA version (second dataset)

Phase 2 (`phase2_rag.py`) must already have run on the questions you use. Extraction cost grows with
the number of questions (about 3 passages each), so start with a part of the sample:

```bash
python qwen_medmcqa/phase3_graphrag.py build  --sample 2000 --limit 500    # prints the passage count first
python qwen_medmcqa/phase3_graphrag.py run    --sample 2000 --limit 500 --model llama_3b
python qwen_medmcqa/phase3_graphrag.py report --sample 2000 --limit 500 --model llama_3b
```

`report` compares GraphRAG with zero-shot, few-shot and RAG on the common questions (McNemar) and
prints GPC diagnostics (AUROC of GPC and of the option-probability confidence for "correct").
The graph, entities and retrieval are cached; `--link-thr`, `--hops`, `--top-k` work as in the
GraphRAG-Bench version. Calibration-split runs for Phase 4 are not set up for MedMCQA yet.