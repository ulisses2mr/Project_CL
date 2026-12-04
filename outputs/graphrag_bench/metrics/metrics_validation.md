# Veracity metrics: validation (synthetic set)

Labelled set from GraphRAG-Bench dev: 160 train / 80 test questions (957 / 480 answers). Everything is fitted on train and reported on test.

Two separate decisions:

- **Correct**: the answer states the gold fact and does not contradict it (extra detail is allowed).
- **Unsupported content**: some claim of the answer is not backed by the reference (gold + evidence). This is a hallucination *risk*, not an error: true extra detail is also unsupported by the reference.

## Correctness

Combined score (sign-constrained logistic regression): AUROC **0.940** (0.922–0.957), balanced accuracy **85.8%** at threshold 0.366. Embedding only (cosine BioLORD >= 0.842): balanced accuracy 58.5%.

| Feature | AUROC (single) | 95% CI | Weight in combination |
|---|---|---|---|
| nli_entails_gold | 0.921 | 0.900–0.944 | +1.08 |
| nli_contradiction (lower = better) | 0.869 | 0.842–0.895 | -1.35 |
| nli_claim_mean | 0.857 | 0.832–0.883 | not used |
| nli_supported | 0.831 | 0.809–0.851 | not used |
| claim_coverage | 0.797 | 0.764–0.831 | +0.95 |
| nli_claim_min | 0.774 | 0.750–0.797 | not used |
| unsupported_rate (lower = better) | 0.713 | 0.682–0.746 | not used |
| claim_support | 0.697 | 0.661–0.733 | not used |
| sim_biolord | 0.632 | 0.585–0.682 | +0.00 |
| sim_bge | 0.627 | 0.587–0.667 | +0.00 |
| bertscore_r | 0.526 | 0.490–0.561 | +0.18 |
| bertscore_f1 | 0.449 | 0.411–0.487 | not used |
| bertscore_p | 0.370 | 0.330–0.411 | not used |

| Variant | Label | Combined | Embedding only | n |
|---|---|---|---|---|
| paraphrase | correct | 98.8% | 60.0% | 80 |
| expanded | correct | 98.8% | 63.7% | 80 |
| added_fact | correct | 88.8% | 43.8% | 80 |
| wrong | wrong | 62.5% | 41.2% | 80 |
| contradiction | wrong | 95.0% | 53.8% | 80 |
| other_answer | wrong | 71.2% | 88.8% | 80 |

| Type | Combined | Embedding only | n |
|---|---|---|---|
| Fact Retrieval | 85.0% | 62.2% | 246 |
| Complex Reasoning | 84.6% | 51.2% | 162 |
| Contextual Summarize | 91.7% | 62.5% | 72 |

## Unsupported content

Weakest-claim NLI support (nli_claim_min) < 0.002 -> unsupported. AUROC **0.958** (0.933–0.980), balanced accuracy **86.9%** (paraphrase / expanded = supported vs added_fact = unsupported, n = 240).

| Variant | Classified correctly |
|---|---|
| paraphrase | 91.2% |
| expanded | 91.2% |
| added_fact | 82.5% |
