# Phase 1 — Isolated LLM Baseline (summary)

**Setup:** Llama 3.2 3B Instruct · greedy decoding · 411 questions from `test.json` · Mac (MPS, fp16)

## Plan metric — substring match

| Subset | Zero-shot | Few-shot |
|---|---|---|
| Overall (411) | 0.0% | 1.9% |
| Fact Retrieval (222) | 0.0% | 3.6% |
| Complex Reasoning (106) | 0.0% | 0.0% |

## Secondary metric — token recall (≥ 50% of the gold answer's content words)

| Subset | Acc. zero-shot | Acc. few-shot | Hall. zero-shot | Hall. few-shot |
|---|---|---|---|---|
| **Overall** (411) | **64.0%** | 55.7% | 36.0% | 44.3% |
| Fact Retrieval (222) | **81.1%** | 73.0% | 18.9% | 27.0% |
| Complex Reasoning (106) | **56.6%** | 46.2% | 43.4% | 53.8% |
| Contextual Summarize (53) | 41.5% | 30.2% | 58.5% | 69.8% |
| Creative Generation (30) | 3.3% | 6.7% | 96.7% | 93.3% |

Abstention: 0% (Phase 1 never abstains).

## Timing and behaviour

| | Zero-shot | Few-shot |
|---|---|---|
| Time per question (median) | 4.8 s | 5.2 s |
| Tokens per answer (median) | 53 | 34 |
| Truncated answers (256 tokens) | 10 | 23 |

## Conclusions

1. **Complex Reasoning hallucinates ~2× more than Fact Retrieval** (43% vs 19% zero-shot) — the gap RAG/GraphRAG should close (RQ1).
2. **Substring match does not work on this dataset**: gold answers are full sentences, so it scores 0–2% even for correct answers. A better metric (e.g. token F1 or an LLM judge) must be agreed before Phase 2.
3. **Few-shot is not really worse**: its answers are shorter and more precise, but token recall rewards longer answers.
4. **Main hallucination pattern**: acronyms expanded to the wrong disease (e.g. CSCC → "carcinoma in situ of the cervix"), plus fabricated statistics and entities.
5. **The model is as confident when wrong as when right** (similar log-probs) — mean log-prob alone is not enough for abstention (Phase 4).

## Examples

| Type | Gold | Model | Issue |
|---|---|---|---|
| Fact Retrieval | *Basal cell carcinoma (BCC) is the most common type of skin cancer.* | *Basal cell carcinoma is the most common type of skin cancer, accounting for…* | Correct, but substring counts it as a hallucination |
| Complex Reasoning | High-risk **cutaneous** SCC (perineural invasion, grade…) | *…carcinoma in situ **of the cervix** (CSCC)…* | Acronym expanded to the wrong disease |
| Creative Generation | Liver imaging report | *…guidelines of the AALD…* | Fabricated organisation (the real one is AASLD) |

## Notes

- No leakage: all few-shot examples come from `dev.json` and none appear in `test.json`.
- Results were obtained on a Mac. If Phase 2 runs on a Colab T4, re-run this baseline there (~30 min) so phases are comparable.
- Full results (predictions and log-probs): `outputs/phase1/{zero_shot,few_shot}_results.json`.
