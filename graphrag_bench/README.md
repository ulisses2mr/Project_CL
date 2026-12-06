# Phase 3: GraphRAG (GraphRAG-Bench medical + MedMCQA)

This folder holds the code for **Phase 3** of the project: answering medical questions with a
**knowledge graph** built from the same corpus that Phase 2 (RAG) retrieves passages from. The main
version runs on GraphRAG-Bench medical (open-ended); a second entry point runs the same graph code on
MedMCQA (multiple choice, see the last section). How to run it, step by step, is in
[`PHASE3_RUNBOOK.md`](PHASE3_RUNBOOK.md).

## Objectives

1. **Build a knowledge graph** from the GraphRAG-Bench medical corpus: nodes are medical
   entities, edges are typed relations, and every edge keeps the ids of the chunks that
   state it.
2. **Retrieve a subgraph per question**: link the question's entities to graph nodes,
   expand 1-2 hops, add the paths that connect the question's entities, rank, and cap.
3. **Answer with graph context**: same questions, models, prompt and generation code as
   Phase 2 RAG (the number of in-prompt examples is copied from the Phase 2 result file), with graph
   facts in place of passages, so GraphRAG minus RAG measures the retrieval structure only. Each record
   holds the greedy answer, its token log-probs, and 10 sampled answers (for Phase 4).
4. **Compute Graph Path Completeness (GPC)** for every answer, an uncertainty signal that
   needs no extra sampling (used in Phase 4.3).
5. **Compare** GraphRAG with zero-shot, few-shot and RAG, overall and per `question_type`.

Research questions this phase feeds:

- **RQ1** (augmentation layers): does the graph help more than plain RAG, and more on
  *Complex Reasoning* than on *Fact Retrieval*? Answered by `phase3_report.py`.
- **RQ2 / RQ3** (hybrid estimators, lightweight GPC): this phase produces the `gpc` field;
  the analysis itself is Phase 4.3.

| Task | What | Where |
|---|---|---|
| 3.1 | Build the knowledge graph | `phase3_graphrag.py build` |
| 3.2 | Graph retrieval on 20 dev questions + runtime estimate | `phase3_graphrag.py check` |
| 3.3 | Run GraphRAG (answers, log-probs, 10 samples) | `phase3_graphrag.py run` |
| 3.4 | GPC per record | computed inside `run` (`graphrag.gpc`) |
| 3.5 | Results table + success / failure examples | `evaluate.py` then `phase3_report.py` |

## Pipeline

```
Phase 2 chunks (corpus_chunks.jsonl, 1,251 chunks of ~1000 chars)
   -> LLM triple extraction (Llama 3.2 3B, one JSON list per chunk)       [build]
   -> normalise + merge -> directed multigraph (edge = head, relation, tail, chunk ids)
   -> node-name embeddings (MedCPT query encoder)

question -> key entities (Llama 3B, cached)                               [run / check]
         -> link to nodes (exact match, else cosine >= link_thr)
         -> expand `hops` hops (hubs not expanded) + shortest paths between linked entities
         -> MedCPT dense prefilter -> MedCPT cross-encoder -> top-k triples
         -> prompt: same as Phase 2 RAG, "Knowledge-graph facts:" instead of "Passages:"
         -> greedy answer + log-probs + 10 samples + GPC
```

Everything that does not depend on the answering model (triples, graph, question entities,
retrieval) is computed once and cached, so all models see exactly the same graph context.
All steps are resumable: re-run the same command after a crash.

## Files

### Phase 3 code (this folder)

| File | Role |
|---|---|
| `graphrag.py` | Library: triple extraction and parsing, graph build / save / load, entity linking, `GraphRetriever`, `gpc`, context formatting. No torch import (encoders are injected through `Backend`). |
| `phase3_graphrag.py` | CLI with three commands: `build`, `check`, `run`. Wires MedCPT into `graphrag.Backend`, reuses the Phase 1/2 prompt and generation code. Its helpers (`build_from_chunks`, `get_entities`, `get_retrieval`, `load_retriever`) are shared with the MedMCQA version. |
| `phase3_report.py` | Task 3.5: per-question-type paired comparison of GraphRAG vs the other setups, GPC diagnostics, success / failure examples. |
| `../qwen_medmcqa/phase3_graphrag.py` | MedMCQA version: `build`, `run`, `report` (letter-probability scoring, same kNN examples and option order as Phase 2). |

### Code from the other phases that Phase 3 reuses (do not duplicate)

| File | Used for |
|---|---|
| `phases.py` | `corpus_chunks()` (the chunks), `few_shot_examples`, `build_messages`, `SYSTEM`, `load_json`, `load_jsonl`, `stable_seed`, constants. |
| `generation.py` | `greedy_batch` and `sample_answers` (greedy + log-probs, sampled answers). |
| `evaluate.py`, `metrics.py` | Scoring (`correct`, `veracity`, `hallucinated`, `unsupported_content`, paired tests). `calibrate.py` and `human_labels.py` produce the calibration they use. |
| `qwen_medmcqa/retrieval.py`, `models.py`, `config.py` | MedCPT encoders (`embed`, `cross_scores`), `generate_batch`, model loading, model names. |

### Data written by `build`  (`data/graphrag_bench_corpus/graph/`)

| File | Content |
|---|---|
| `triples_llama_3b_<tag>.jsonl` | Extracted triples, one line per chunk (resumable cache). `<tag>` is a hash of the chunk texts. |
| `graph.pkl` | The knowledge graph (networkx `MultiDiGraph`). |
| `stats.json` | Node / edge counts, components, mean degree, top hubs. |
| `node_names.json`, `node_emb.npy` | Node names and their embeddings (entity linking). |
| `edge_check.md` | 10 random edges with their source text, to verify by hand. |

### Outputs written by `check` / `run`  (`outputs/graphrag_bench/phase3/`)

| File | Content |
|---|---|
| `entities_llama_3b_<split>.jsonl` | Key entities of each question (cache). |
| `retrieval_graph_<split>_<params>_<graph>.jsonl` | Retrieved triples and GPC per question (cache, tied to the retrieval parameters and the graph). |
| `<model>_graphrag.json` | Test results: `{"meta": ..., "records": [...]}`. |
| `<model>_graphrag_calibration.json` | Same for the calibration split (Phase 4 chooses its threshold on it). |
| `<model>_graphrag_src3*.json` | Variant that also appends the 3 most cited source passages (`--source-chunks 3`). |
| `*.partial.jsonl` | In-progress runs; deleted when a run finishes. |
| `summary_<model>_<tag>.md` | Output of `phase3_report.py`. |

## Record format

One record per question, the shared contract plus the fields `evaluate.py` needs:

`id, question, question_type, gold_answer, answer, evidence, prediction, mean_logprob,
token_logprobs, num_tokens, truncated, samples (10), sample_mean_logprobs, setup, model,
few_shot_ids, context {seeds, links, triples}, gpc, n_question_entities, n_linked`

`answer` and `evidence` are the gold annotations. They are stored only so `evaluate.py` can
score the record; they are never used in a prompt or in retrieval.

## Graph Path Completeness (GPC)

`gpc` is the size of the largest group of question entities that are connected to each
other inside the retrieved subgraph, divided by the number of question entities, so it is in
[0, 1]. Entities that could not be linked to a node, or that have no retrieved edge, count as
not covered. A low GPC means the graph did not reach across the question's entities. This is
the definition implemented in `graphrag.gpc`; it has to be agreed with the person doing
Phase 4.3 before that phase relies on it.

## Main settings

| Setting | Default | Where |
|---|---|---|
| Extraction / entity model | `llama_3b` | `EXTRACTOR` in `phase3_graphrag.py` |
| `--link-thr` (cosine to accept a node) | 0.85, **not calibrated** | `check` prints the cosine quantiles to tune it |
| `--hops` | 2 | |
| `--top-k` triples in the prompt | 20 | |
| `--samples` | 10 (`0` = greedy only, much faster) | |
| `--few-shot-k` | copied from `phase2/<model>_rag.json` | override with 0 or 3 |
| `--split` | `test` (or `calibration`) | |
| `--limit` | all | first N questions (smoke tests, MedMCQA subset) |
| `--source-chunks` | 0 (facts only) | variant with source passages |
| Other retrieval parameters | `max_path_len=3`, `hub_cap=30`, `max_cand=80` | `RetrievalParams` in `graphrag.py` |

## Differences from the original proposal

| Proposal | This implementation |
|---|---|
| RAG layer = Wikidata RAG (SPARQL triples) | Phase 2 is dense text RAG (MedCPT over the corpus) |
| Graph with LangChain `LLMGraphTransformer`, oncology schema, Neo4j | Own Llama 3B triple extraction, free schema, networkx file (keeps Phases 1-3 identical in prompt and generation code and runs locally) |
| GPC = fraction of *relations required by the question* supported by a retrieved triple | GPC over *question entities* connected in the retrieved subgraph (a proxy; a relation-level version is not implemented) |
| Semantic entropy with 5 samples | 10 samples per question |
| Fact Retrieval and Complex Reasoning only | All types run; the report excludes Creative Generation by default, and Contextual Summarize can be excluded with `--exclude-types` |
| Answer Accuracy | Veracity metric (embeddings + NLI) validated against human labels |

Mention these in the report.

## Known limitations and open decisions

- **Not yet run on real models.** The logic was tested with fake encoders and a fake
  generator; the first real run needs the smoke tests in the runbook.
- **`--link-thr` is a guess.** Cosine on MedCPT CLS vectors is anisotropic, so tune it on
  dev with `check` before the full run.
- **Context budget differs from RAG.** RAG shows 3 passages (about 3,000 characters), GraphRAG
  shows up to 20 short triples. If GraphRAG loses, compare the `--source-chunks 3` variant before
  blaming the graph.
- **Entity merging is exact-name only** (after lower-casing and article removal), so aliases
  ("p16-positive" / "p16 positive") stay separate nodes.
- **Calibration split.** Phase 4 needs the same setup on the calibration split. `run
  --split calibration` is supported here; `phases.py` (Phase 1/2) has to support it too.
- **Question types.** The metric is not validated for *Creative Generation* (it scores about 0%),
  so the Phase 1/2 tables use the other 381 questions. Phase 3 still runs all 411 so the record
  count matches `test.json`; `phase3_report.py` excludes that type by default (`--exclude-types`).
- **Small groups.** Test has 222 Fact Retrieval, 106 Complex Reasoning and 53 Contextual Summarize
  questions, and RAG vs zero-shot was already not significant overall (p = 0.18-0.35). Expect GraphRAG
  vs RAG differences to be small: report them with their intervals, not as verdicts.
- **Metric reliability.** `evaluate.py` agrees well with human labels on Llama 3B (kappa 0.63) and
  poorly on the Qwen models (kappa 0.21, accuracy overestimated). Llama 3B is the main model;
  read Qwen numbers as upper bounds. `unsupported_content` is not reliable and is not used.

## Second dataset: MedMCQA (multiple choice)

The graph library (`graphrag.py`) and the shared helpers in `phase3_graphrag.py` do not depend on a
dataset. `qwen_medmcqa/phase3_graphrag.py` runs the same GraphRAG on MedMCQA, mirroring
`phase2_rag.py`: same questions, kNN examples, models, random option order and letter-probability
scoring, with graph facts in place of passages.

| | GraphRAG-Bench medical | MedMCQA |
|---|---|---|
| Corpus the graph is built from | The whole corpus (1,251 chunks) | **Only the passages Phase 2 retrieved** for the run's questions (at most 3 each), because the 342,262-passage corpus is too large for LLM triple extraction |
| Graph folder | `data/graphrag_bench_corpus/graph/` | `data/medcorpus/graph/` |
| Question text used for entities | question | stem + options |
| Answer | free text, log-probs, 10 samples | option probabilities (`confidence`) |
| Results | `outputs/graphrag_bench/phase3/` | `outputs/qwen_medmcqa/phase3/` |

Consequence for MedMCQA: GraphRAG sees the same evidence as RAG, structured as a graph and linked
across questions, so its coverage is limited by what dense retrieval found. State this when
reporting. Semantic entropy needs free text, so on MedMCQA the uncertainty signals are the option
probability and GPC.