# Phase 2 — Wikidata RAG vs Phase 1 baseline (summary)

**Setup:** Llama 3.2 3B Instruct · greedy decoding · same 411 questions from `test.json` · Mac (MPS, fp16)

- **v1** (`wikidata_rag_results_v1.json`): original pipeline, up to 40 unranked triples.
- **v2** (`wikidata_rag_results.json`): fixes below, tuned on 60 `dev.json` questions only.

## v2 fixes

1. **Entity extraction:** the prompt no longer contains example names (v1 copied "FOLFOX" into 83 and "EGFR" into 36 unrelated questions); entities not mentioned in the question are dropped.
2. **Triple ranking:** only triples whose relation/object share content words with the question are kept (top 15). Mean triples in the prompt: 31.8 → 4.3.
3. **Prompt:** with no relevant triples the prompt is identical to Phase 1 zero-shot; with triples, the model is told they are optional (v1 asked it to say "the retrieved context was insufficient", which it did in 41 answers instead of answering).

## Accuracy — token recall (≥ 50% of the gold answer's content words)

| Subset | P1 zero-shot | P1 few-shot | P2 v1 | **P2 v2** |
|---|---|---|---|---|
| **Overall** (411) | **64.0%** | 55.7% | 47.7% | 61.6% |
| Fact Retrieval (222) | **81.1%** | 73.0% | 57.2% | 77.9% |
| Complex Reasoning (106) | **56.6%** | 46.2% | 49.1% | 55.7% |
| Contextual Summarize (53) | **41.5%** | 30.2% | 32.1% | 39.6% |
| Creative Generation (30) | 3.3% | **6.7%** | 0.0% | 0.0% |

## Hallucination rate (token recall)

| Subset | P1 zero-shot | P1 few-shot | P2 v1 | P2 v2 |
|---|---|---|---|---|
| Overall | **36.0%** | 44.3% | 52.3% | 38.4% |
| Fact Retrieval | **18.9%** | 27.0% | 42.8% | 22.1% |
| Complex Reasoning | **43.4%** | 53.8% | 50.9% | 44.3% |

Substring match stays uninformative (0–2%). No setup abstains.

## Effect of retrieval (P2 v2 vs P1 zero-shot on the same questions)

| Questions | n | P1 zero-shot | P2 v2 |
|---|---|---|---|
| No relevant triples (prompt = P1) | 144 (35%) | 63.2% | 63.2% |
| With triples | 267 | **64.4%** | 60.7% |
| — Fact Retrieval | 131 | **85.5%** | 80.2% |
| — Complex Reasoning | 79 | **55.7%** | 54.4% |

With triples, 19 correct P1 answers became wrong and 9 wrong ones became correct (v1: 62 vs 7).

## Timing

| | P1 zero-shot | P2 v1 | P2 v2 |
|---|---|---|---|
| Generation per question (median) | 4.8 s | ~7 s | 5.8 s |
| Retrieval per question (mean) | — | 3.7 s | 3.5 s |

## Conclusions

1. **v1 was mostly a bug**: fixing entity extraction and filtering triples recovers +14 pp (47.7% → 61.6%).
2. **Even fixed, Wikidata RAG does not beat the baseline** (−2.4 pp overall, −1 pp on Complex Reasoning). Wikidata's generic facts rarely contain the clinical detail the questions ask about, and the 3B model already knows the general facts.
3. **The FR/CR gap is unchanged** (~22 pp), so general-purpose KG retrieval does not address RQ1. This motivates Phase 3: GraphRAG over a graph built from the oncology corpus itself.
4. Methodology: all v2 choices were made on `dev.json` (60 questions, where v2 tied P1 at 56.7%); `test.json` was run once.

Full results: `outputs/phase2/wikidata_rag_results.json` (v2) and `wikidata_rag_results_v1.json` (v1).
