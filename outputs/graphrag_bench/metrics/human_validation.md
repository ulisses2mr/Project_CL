# Veracity metrics: validation against human labels

102 real answers (baseline_instruct, llama_3b, med_post_trained; setups few_shot, rag, zero_shot), labelled blind to the metric scores. 'partial' counted as not correct. Labels: 46 correct, 37 partial, 19 wrong; 80 with unsupported content.

## Calibrated on human labels (grouped 5-fold cross-validation)

| Decision | n | Agreement | Cohen's κ | Balanced acc. | AUROC | Human rate | Metric rate |
|---|---|---|---|---|---|---|---|
| Correct (combined) | 102 | 66.7% | 0.34 | 67.5% | 0.770 | 45.1% | 56.9% |
| Correct (embedding only, BioLORD) | 102 | 64.7% | 0.30 | 65.5% | 0.694 | 45.1% | 56.9% |
| Unsupported content (supported = positive) | 102 | 80.4% | 0.44 | 72.7% | 0.756 | 21.6% | 23.5% |

## Calibrated on the synthetic set only (no human labels used)

| Decision | n | Agreement | Cohen's κ | Balanced acc. | AUROC | Human rate | Metric rate |
|---|---|---|---|---|---|---|---|
| Correct (combined) | 102 | 73.5% | 0.47 | 73.6% | 0.808 | 45.1% | 48.0% |
| Correct (embedding only, BioLORD) | 102 | 62.7% | 0.23 | 61.2% | 0.694 | 45.1% | 33.3% |
| Unsupported content (supported = positive) | 102 | 63.7% | 0.24 | 67.0% | 0.756 | 21.6% | 46.1% |

## Single features vs human 'correct' (AUROC)

| Feature | AUROC |
|---|---|
| nli_entails_gold | 0.758 |
| bertscore_r | 0.757 |
| nli_contradiction (lower = better) | 0.745 |
| sim_bge | 0.722 |
| claim_coverage | 0.714 |
| bertscore_f1 | 0.712 |
| sim_biolord | 0.694 |
| claim_support | 0.686 |
| bertscore_p | 0.625 |
| nli_claim_min | 0.585 |
| unsupported_rate (lower = better) | 0.568 |
| nli_claim_mean | 0.554 |
| nli_supported | 0.546 |

## By subset (cross-validated metric)

| Subset | n | Human correct | Metric correct | Agreement |
|---|---|---|---|---|
| setup=few_shot | 34 | 35.3% | 44.1% | 67.6% |
| setup=rag | 34 | 52.9% | 67.6% | 67.6% |
| setup=zero_shot | 34 | 47.1% | 58.8% | 64.7% |
| model=baseline_instruct | 21 | 28.6% | 61.9% | 57.1% |
| model=llama_3b | 60 | 55.0% | 58.3% | 70.0% |
| model=med_post_trained | 21 | 33.3% | 47.6% | 66.7% |
| question_type=Complex Reasoning | 30 | 40.0% | 50.0% | 63.3% |
| question_type=Contextual Summarize | 18 | 22.2% | 61.1% | 50.0% |
| question_type=Fact Retrieval | 54 | 55.6% | 59.3% | 74.1% |
