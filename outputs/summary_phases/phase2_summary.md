# Phase 2 — Wikidata RAG vs Phase 1 baseline (summary)

**Setup:** Llama 3.2 3B Instruct · greedy decoding · same 411 questions from `test.json` · Mac (MPS, fp16)

All design choices were made on `dev.json` questions; the pipeline was fixed **before** its test run.

## Pipeline

1. **Entity extraction:** the model lists the medical entities in the question. Acronyms are expanded (CSCC → cutaneous squamous cell carcinoma, accepted when the initials match an acronym in the question). Entities not mentioned in the question are dropped.
2. **Entity linking:** each entity is searched in Wikidata (`wbsearchentities`) to get its QID.
3. **Triple retrieval (SPARQL):** 1-hop/2-hop triples plus a query restricted to clinical properties (treatment, risk factor, symptoms, genetic association, side effects, examinations…), in both directions.
4. **Ranking:** only triples sharing content words with the question are kept. A triple gets +2 when its relation matches what the question asks (e.g. a treatment question and "drug or therapy used for treatment"). Minimum score 2, top 15 in the prompt.
5. **Generation:** with relevant triples, they are added to the Phase 1 zero-shot prompt as optional background facts. With none, the prompt is identical to Phase 1 zero-shot.

## Accuracy — token recall (≥ 50% of the gold answer's content words)

| Subset | P1 zero-shot | P1 few-shot | **Phase 2** |
|---|---|---|---|
| **Overall** (411) | **64.0%** | 55.7% | 61.8% |
| Fact Retrieval (222) | **81.1%** | 73.0% | 78.4% |
| Complex Reasoning (106) | **56.6%** | 46.2% | 53.8% |
| Contextual Summarize (53) | **41.5%** | 30.2% | 39.6% |
| Creative Generation (30) | 3.3% | **6.7%** | **6.7%** |

## Hallucination rate (token recall)

| Subset | P1 zero-shot | P1 few-shot | Phase 2 |
|---|---|---|---|
| Overall | **36.0%** | 44.3% | 38.2% |
| Fact Retrieval | **18.9%** | 27.0% | 21.6% |
| Complex Reasoning | **43.4%** | 53.8% | 46.2% |

Substring match stays uninformative (0–2%). No setup abstains.

## Effect of retrieval (Phase 2 vs P1 zero-shot on the same questions)

| Questions | n | P1 zero-shot | Phase 2 |
|---|---|---|---|
| No relevant triples (prompt = P1, answers identical) | 237 (58%) | 66.7% | 66.7% |
| With triples (mean 3.4 in prompt) | 174 | **60.3%** | 55.2% |
| — Fact Retrieval | 67 | **85.1%** | 76.1% |
| — Complex Reasoning | 57 | **59.6%** | 54.4% |

With triples, 15 correct P1 answers became wrong and 6 wrong ones became correct.

**Upper bound:** the triples retrieved contain ≥ 50% of the gold answer's words for only 35 test questions, and P1 already answered 33 of them correctly. Even perfect use of Wikidata could fix about 2 of P1's 148 errors (~0.5 pp).

## Timing

| | P1 zero-shot | Phase 2 |
|---|---|---|
| Generation per question | 4.8 s (median) | 11.3 s (mean)* |
| Retrieval per question (mean) | — | 4.8 s |

*Inflated by MPS memory growth on the Mac; the run was restarted from its checkpoint several times, which does not change outputs (determinism verified).

## Conclusions

1. **Wikidata RAG does not beat the baseline** (61.8% vs 64.0%). The clinical triples are correct but generic (e.g. common AML drugs), while the gold answers carry corpus-specific detail.
2. **The bottleneck is the knowledge source, not the pipeline**: Wikidata contains the answer for ~0.5% of P1's errors. A 3B model already knows what Wikidata knows.
3. **The FR/CR gap is unchanged** (~24 pp), so general-purpose KG retrieval does not address RQ1. This motivates Phase 3: GraphRAG over a graph built from the oncology corpus.

Full results: `outputs/phase2/wikidata_rag_results.json`.
