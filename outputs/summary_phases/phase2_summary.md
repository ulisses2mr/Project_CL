# Phase 2 — Wikidata RAG vs Phase 1 baseline (summary)

**Setup:** Llama 3.2 3B Instruct · greedy decoding · same 411 questions from `test.json` · Mac (MPS, fp16)

| Version | Changes |
|---|---|
| v1 | Original pipeline: up to 40 unranked triples |
| v2 | Entity grounding, relevance-ranked triples (top 15), Phase 1 prompt fallback |
| **v3 (final, only version kept in the repo)** | v2 + clinical Wikidata relations, intent-aware ranking, acronym expansion |

All v2/v3 choices were made on 60 `dev.json` questions. v3 was fixed as the final version **before** its test run.

## What changed

**v1 → v2**
1. Entity extraction: the prompt no longer contains example names (v1 copied "FOLFOX" into 83 and "EGFR" into 36 unrelated questions). Entities not mentioned in the question are dropped.
2. Triple ranking: only triples sharing content words with the question are kept (top 15, instead of 40 unranked).
3. Prompt: with no relevant triples the prompt is identical to Phase 1 zero-shot. With triples, the model is told they are optional (v1 asked it to say "the retrieved context was insufficient", which it did in 41 answers instead of answering).

**v2 → v3**
1. Clinical relations: a second SPARQL query fetches only medical properties (treatment, risk factor, symptoms, genetic association, side effects, examinations…) in both directions.
2. Intent-aware ranking: a triple gets +2 when its relation matches what the question asks (e.g. a treatment question and "drug or therapy used for treatment"). The minimum score is 2.
3. Acronym expansion: the extractor writes full names (CSCC → cutaneous squamous cell carcinoma), accepted when the initials match an acronym in the question.

## Accuracy — token recall (≥ 50% of the gold answer's content words)

| Subset | P1 zero-shot | P1 few-shot | P2 v1 | P2 v2 | **P2 v3** |
|---|---|---|---|---|---|
| **Overall** (411) | **64.0%** | 55.7% | 47.7% | 61.6% | 61.8% |
| Fact Retrieval (222) | **81.1%** | 73.0% | 57.2% | 77.9% | 78.4% |
| Complex Reasoning (106) | **56.6%** | 46.2% | 49.1% | 55.7% | 53.8% |
| Contextual Summarize (53) | **41.5%** | 30.2% | 32.1% | 39.6% | 39.6% |
| Creative Generation (30) | 3.3% | **6.7%** | 0.0% | 0.0% | **6.7%** |

## Hallucination rate (token recall)

| Subset | P1 zero-shot | P1 few-shot | P2 v1 | P2 v2 | P2 v3 |
|---|---|---|---|---|---|
| Overall | **36.0%** | 44.3% | 52.3% | 38.4% | 38.2% |
| Fact Retrieval | **18.9%** | 27.0% | 42.8% | 22.1% | 21.6% |
| Complex Reasoning | **43.4%** | 53.8% | 50.9% | 44.3% | 46.2% |

Substring match stays uninformative (0–2%). No setup abstains.

## Effect of retrieval (v3 vs P1 zero-shot on the same questions)

| Questions | n | P1 zero-shot | P2 v3 |
|---|---|---|---|
| No relevant triples (prompt = P1, answers identical) | 237 (58%) | 66.7% | 66.7% |
| With triples (mean 3.4 in prompt) | 174 | **60.3%** | 55.2% |
| — Fact Retrieval | 67 | **85.1%** | 76.1% |
| — Complex Reasoning | 57 | **59.6%** | 54.4% |

With triples, 15 correct P1 answers became wrong and 6 wrong ones became correct (v1: 62 vs 7; v2: 19 vs 9).

**Upper bound:** the triples retrieved contain ≥ 50% of the gold answer's words for only 35 test questions, and P1 already answered 33 of them correctly. Even perfect use of Wikidata could fix about 2 of P1's 148 errors (~0.5 pp).

## Timing

| | P1 zero-shot | P2 v1 | P2 v2 | P2 v3 |
|---|---|---|---|---|
| Generation per question | 4.8 s (median) | ~7 s | 5.8 s (median) | 11.3 s (mean)* |
| Retrieval per question (mean) | — | 3.7 s | 3.5 s | 4.8 s |

*Inflated by MPS memory growth on the Mac; the run was restarted from its checkpoint several times, which does not change outputs (determinism verified).

## Conclusions

1. **v1 was mostly a bug**: fixing entity extraction and filtering triples recovers +14 pp (47.7% → 61.6%).
2. **Better Wikidata retrieval does not help further** (v3 61.8% ≈ v2 61.6%), and **no version beats the baseline** (64.0%). The clinical triples are correct but generic (e.g. common AML drugs), while the gold answers carry corpus-specific detail.
3. **The bottleneck is the knowledge source, not the pipeline**: Wikidata contains the answer for ~0.5% of P1's errors. A 3B model already knows what Wikidata knows.
4. **The FR/CR gap is unchanged** (~24 pp in v3), so general-purpose KG retrieval does not address RQ1. This motivates Phase 3: GraphRAG over a graph built from the oncology corpus.
5. **Same with Llama 3.2 1B:** on the full test set, Phase 1 1B 60.6% vs Phase 2 v3 1B 59.1%. A +3.4 pp gain seen on 60 dev questions did not hold. See `now-summary.md`.

Full results (v3): `outputs/phase2/wikidata_rag_results.json` (3B) and `outputs/model_1b/phase2/wikidata_rag_results_smoke.json` (1B). v1/v2 numbers above are kept for history; their result files were removed.
