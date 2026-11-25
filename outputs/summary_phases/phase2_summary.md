# Phase 2 — Wikidata RAG vs Phase 1 baseline (summary)

**Setup:** Llama 3.2 3B Instruct · greedy decoding · same 411 questions from `test.json` · Mac (MPS, fp16) · up to 40 Wikidata triples (1-hop/2-hop) in the prompt

## Accuracy — token recall (≥ 50% of the gold answer's content words)

| Subset | P1 zero-shot | P1 few-shot | **P2 Wikidata RAG** |
|---|---|---|---|
| **Overall** (411) | **64.0%** | 55.7% | 47.7% |
| Fact Retrieval (222) | **81.1%** | 73.0% | 57.2% |
| Complex Reasoning (106) | **56.6%** | 46.2% | 49.1% |
| Contextual Summarize (53) | **41.5%** | 30.2% | 32.1% |
| Creative Generation (30) | 3.3% | **6.7%** | 0.0% |

## Hallucination rate (token recall)

| Subset | P1 zero-shot | P1 few-shot | P2 Wikidata RAG |
|---|---|---|---|
| Overall | **36.0%** | 44.3% | 52.3% |
| Fact Retrieval | **18.9%** | 27.0% | 42.8% |
| Complex Reasoning | **43.4%** | 53.8% | 50.9% |

Substring match: 0.0% / 1.9% / 1.2% overall (still uninformative). No setup abstains.

## Effect of retrieval (P2 vs P1 zero-shot on the same questions)

| Questions | n | P1 zero-shot | P2 RAG |
|---|---|---|---|
| No triples retrieved | 219 (53.3%) | 60.3% | 54.8% |
| With triples (mean 31.8) | 192 | **68.2%** | 39.6% |
| — Fact Retrieval with triples | 121 | 83.5% | 46.3% |
| — Complex Reasoning with triples | 43 | 53.5% | 39.5% |

Triples turned 62 correct P1 answers into wrong ones and fixed only 7.

## Timing and behaviour

| | P1 zero-shot | P1 few-shot | P2 RAG |
|---|---|---|---|
| Time per question (median) | 4.8 s | 5.2 s | 7.2 s generation + 3.7 s retrieval (mean) |
| Tokens per answer (median) | 53 | 34 | 43 |
| Truncated answers | 10 | 23 | 3 |

## Conclusions

1. **Wikidata RAG makes the model worse** (−16 pp vs zero-shot); the gap between FR and CR shrinks only because FR drops.
2. **Retrieved triples are mostly noise**: generic encyclopedic facts, not the clinical facts the questions ask about.
3. **Entity extraction bug:** the extractor copies the examples from its own prompt — "FOLFOX" was linked in 83 questions and "EGFR" in 36 (e.g. FOLFOX + EGFR for a thyroid-cancer question). Must be fixed before drawing final conclusions.
4. **Soft abstention not counted:** 41 answers say "the retrieved context was insufficient" instead of answering; the evaluator counts them as hallucinations, not abstentions.
5. **Coverage is low:** 53% of questions get no triples (acronyms and specific clinical terms are not found in Wikidata). This supports building a domain graph from the corpus (GraphRAG, Phase 3).

## Example

| Question | Gold | P1 zero-shot | P2 RAG (entities: FOLFOX, EGFR) |
|---|---|---|---|
| Targeted therapies for progressive/metastatic thyroid cancer? | Lenvatinib, sorafenib, cabozantinib | *…lenvatinib, cabozantinib…* ✔ | *"The retrieved context was insufficient…"* ✘ |

Full results: `outputs/phase2/wikidata_rag_results.json`.
