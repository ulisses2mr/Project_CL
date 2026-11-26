# Current status: Phase 1 vs Phase 2 (v3)

Same 411 test questions, greedy decoding, Mac (MPS). Metric: token recall (an answer counts as correct if it contains ≥ 50% of the gold answer's content words).

## Llama 3.2 3B Instruct (main model)

| Subset | Phase 1 (no retrieval) | Phase 2 v3 (Wikidata RAG) | Difference |
|---|---|---|---|
| **Overall** (411) | **64.0%** | 61.8% | −2.2 |
| Fact Retrieval (222) | **81.1%** | 78.4% | −2.7 |
| Complex Reasoning (106) | **56.6%** | 53.8% | −2.8 |
| Hallucination rate | **36.0%** | 38.2% | +2.2 |

## Llama 3.2 1B Instruct (extra experiment)

| Subset | Phase 1 (no retrieval) | Phase 2 v3 (Wikidata RAG) | Difference |
|---|---|---|---|
| **Overall** (411) | **60.6%** | 59.1% | −1.5 |
| Fact Retrieval (222) | 77.0% | 77.0% | 0.0 |
| Complex Reasoning (106) | **53.8%** | 50.0% | −3.8 |
| Hallucination rate | **39.4%** | 40.9% | +1.5 |

## Where the difference comes from

| | 3B | 1B |
|---|---|---|
| Questions with no relevant Wikidata triples (answer identical to Phase 1) | 237 | 217 |
| Questions with triples | 174 | 194 |
| Of those: answers made wrong by the triples | 15 | 19 |
| Of those: answers fixed by the triples | 6 | 13 |

## In short

- Wikidata RAG does **not** beat the model on its own, with either model size.
- The triples help the 1B more than the 3B (13 fixed vs 6), but not enough to offset the answers they break.
- The cause is the knowledge source: Wikidata holds general facts the model already knows, not the specific oncology details the benchmark asks about.
- The 1B is only 3.4 pp below the 3B without retrieval, so model size matters less than expected on this metric.
- Next: Phase 3 (GraphRAG over the oncology corpus), where the answers actually are.
