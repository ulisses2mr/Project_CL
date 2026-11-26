# Current status: Phase 1 vs Phase 2 (v3)

Llama 3.2 3B Instruct · same 411 test questions · greedy decoding · Mac (MPS). Metric: token recall (an answer counts as correct if it contains ≥ 50% of the gold answer's content words).

| Subset | Phase 1 (no retrieval) | Phase 2 v3 (Wikidata RAG) | Difference |
|---|---|---|---|
| **Overall** (411) | **64.0%** | 61.8% | −2.2 |
| Fact Retrieval (222) | **81.1%** | 78.4% | −2.7 |
| Complex Reasoning (106) | **56.6%** | 53.8% | −2.8 |
| Hallucination rate | **36.0%** | 38.2% | +2.2 |

## Where the difference comes from

| | n |
|---|---|
| Questions with no relevant Wikidata triples (answer identical to Phase 1) | 237 |
| Questions with triples | 174 |
| Of those: answers made wrong by the triples | 15 |
| Of those: answers fixed by the triples | 6 |

## In short

- Wikidata RAG does **not** beat the model on its own.
- The cause is the knowledge source: Wikidata holds general facts the model already knows, not the specific oncology details the benchmark asks about. Even perfect use of the retrieved triples could fix only ~2 of Phase 1's 148 errors.
- Next: Phase 3 (GraphRAG over the oncology corpus), where the answers actually are.
