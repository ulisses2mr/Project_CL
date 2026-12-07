### baseline_instruct_zero_shot

| Subset | n | Accuracy [95% CI] | Hallucination | Unsupported content | Abstention | Contradiction | veracity | cosine BioLORD | BERTScore F1 | claim support | claim coverage | unsupported claims | weakest claim (NLI) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| overall | 411 | 34.5% [30.1%, 39.3%] | 65.5% | 62.8% | 0.0% | 19.2% | 0.329 ± 0.030 | 0.678 ± 0.021 | 0.210 ± 0.023 | 0.649 ± 0.019 | 0.687 ± 0.020 | 0.966 ± 0.015 | 0.148 ± 0.033 |
| Fact Retrieval | 222 | 40.5% [34.3%, 47.1%] | 59.5% | 71.6% | 0.0% | 26.6% | 0.364 ± 0.046 | 0.658 ± 0.031 | 0.242 ± 0.036 | 0.665 ± 0.030 | 0.712 ± 0.029 | 0.953 ± 0.025 | 0.131 ± 0.043 |
| Complex Reasoning | 106 | 32.1% [24.0%, 41.5%] | 67.9% | 66.0% | 0.0% | 15.1% | 0.334 ± 0.052 | 0.654 ± 0.034 | 0.180 ± 0.032 | 0.638 ± 0.029 | 0.708 ± 0.027 | 0.980 ± 0.018 | 0.077 ± 0.048 |
| Creative Generation | 30 | 0.0% [-0.0%, 11.4%] | 100.0% | 3.3% | 0.0% | 6.7% | 0.052 ± 0.017 | 0.694 ± 0.065 | 0.079 ± 0.071 | 0.601 ± 0.052 | 0.399 ± 0.044 | 1.000 ± 0.000 | 0.533 ± 0.165 |
| Contextual Summarize | 53 | 34.0% [22.7%, 47.4%] | 66.0% | 52.8% | 0.0% | 3.8% | 0.326 ± 0.067 | 0.800 ± 0.044 | 0.215 ± 0.045 | 0.633 ± 0.041 | 0.704 ± 0.034 | 0.969 ± 0.039 | 0.149 ± 0.091 |

### baseline_instruct_few_shot

| Subset | n | Accuracy [95% CI] | Hallucination | Unsupported content | Abstention | Contradiction | veracity | cosine BioLORD | BERTScore F1 | claim support | claim coverage | unsupported claims | weakest claim (NLI) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| overall | 411 | 28.0% [23.9%, 32.5%] | 72.0% | 57.4% | 0.0% | 19.5% | 0.272 ± 0.029 | 0.637 ± 0.025 | 0.203 ± 0.032 | 0.642 ± 0.024 | 0.626 ± 0.025 | 0.962 ± 0.017 | 0.220 ± 0.039 |
| Fact Retrieval | 222 | 35.1% [29.2%, 41.6%] | 64.9% | 61.7% | 0.0% | 25.2% | 0.310 ± 0.044 | 0.626 ± 0.036 | 0.238 ± 0.049 | 0.663 ± 0.035 | 0.657 ± 0.036 | 0.947 ± 0.028 | 0.215 ± 0.053 |
| Complex Reasoning | 106 | 24.5% [17.3%, 33.5%] | 75.5% | 64.2% | 0.0% | 14.2% | 0.260 ± 0.050 | 0.586 ± 0.052 | 0.152 ± 0.061 | 0.613 ± 0.047 | 0.608 ± 0.047 | 0.986 ± 0.016 | 0.144 ± 0.065 |
| Creative Generation | 30 | 0.0% [-0.0%, 11.4%] | 100.0% | 3.3% | 0.0% | 10.0% | 0.055 ± 0.018 | 0.682 ± 0.049 | 0.083 ± 0.036 | 0.571 ± 0.042 | 0.390 ± 0.042 | 1.000 ± 0.000 | 0.536 ± 0.170 |
| Contextual Summarize | 53 | 20.8% [12.0%, 33.5%] | 79.2% | 56.6% | 0.0% | 11.3% | 0.262 ± 0.058 | 0.763 ± 0.056 | 0.226 ± 0.068 | 0.657 ± 0.049 | 0.666 ± 0.051 | 0.956 ± 0.053 | 0.213 ± 0.108 |

### baseline_instruct_rag

| Subset | n | Accuracy [95% CI] | Hallucination | Unsupported content | Abstention | Contradiction | veracity | cosine BioLORD | BERTScore F1 | claim support | claim coverage | unsupported claims | weakest claim (NLI) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| overall | 411 | 38.4% [33.9%, 43.2%] | 61.6% | 50.1% | 0.0% | 12.9% | 0.353 ± 0.033 | 0.648 ± 0.028 | 0.187 ± 0.036 | 0.639 ± 0.026 | 0.644 ± 0.027 | 0.928 ± 0.024 | 0.299 ± 0.043 |
| Fact Retrieval | 222 | 45.5% [39.1%, 52.1%] | 54.5% | 50.9% | 0.0% | 17.6% | 0.400 ± 0.049 | 0.624 ± 0.041 | 0.222 ± 0.057 | 0.650 ± 0.041 | 0.664 ± 0.041 | 0.893 ± 0.040 | 0.318 ± 0.059 |
| Complex Reasoning | 106 | 35.8% [27.4%, 45.3%] | 64.2% | 62.3% | 0.0% | 9.4% | 0.346 ± 0.058 | 0.614 ± 0.050 | 0.164 ± 0.062 | 0.637 ± 0.046 | 0.656 ± 0.047 | 0.948 ± 0.037 | 0.201 ± 0.075 |
| Creative Generation | 30 | 3.3% [0.6%, 16.7%] | 96.7% | 0.0% | 0.0% | 0.0% | 0.058 ± 0.027 | 0.700 ± 0.071 | 0.033 ± 0.068 | 0.597 ± 0.057 | 0.359 ± 0.045 | 1.000 ± 0.000 | 0.750 ± 0.139 |
| Contextual Summarize | 53 | 34.0% [22.7%, 47.4%] | 66.0% | 50.9% | 0.0% | 7.5% | 0.334 ± 0.069 | 0.789 ± 0.055 | 0.174 ± 0.058 | 0.615 ± 0.054 | 0.692 ± 0.051 | 0.995 ± 0.011 | 0.161 ± 0.096 |

### baseline_instruct_graphrag_hybrid

| Subset | n | Accuracy [95% CI] | Hallucination | Unsupported content | Abstention | Contradiction | veracity | cosine BioLORD | BERTScore F1 | claim support | claim coverage | unsupported claims | weakest claim (NLI) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| overall | 411 | 48.7% [43.9%, 53.5%] | 51.3% | 54.3% | 0.0% | 12.9% | 0.431 ± 0.032 | 0.732 ± 0.017 | 0.285 ± 0.021 | 0.723 ± 0.015 | 0.738 ± 0.016 | 0.926 ± 0.024 | 0.228 ± 0.039 |
| Fact Retrieval | 222 | 57.2% [50.6%, 63.5%] | 42.8% | 56.8% | 0.0% | 18.5% | 0.489 ± 0.047 | 0.736 ± 0.023 | 0.376 ± 0.028 | 0.772 ± 0.021 | 0.788 ± 0.018 | 0.884 ± 0.042 | 0.218 ± 0.052 |
| Complex Reasoning | 106 | 49.1% [39.7%, 58.4%] | 50.9% | 65.1% | 0.0% | 5.7% | 0.432 ± 0.054 | 0.687 ± 0.032 | 0.213 ± 0.030 | 0.692 ± 0.025 | 0.739 ± 0.019 | 0.965 ± 0.029 | 0.117 ± 0.056 |
| Creative Generation | 30 | 0.0% [-0.0%, 11.4%] | 100.0% | 3.3% | 0.0% | 13.3% | 0.054 ± 0.023 | 0.707 ± 0.053 | 0.039 ± 0.041 | 0.626 ± 0.038 | 0.372 ± 0.039 | 1.000 ± 0.000 | 0.722 ± 0.146 |
| Contextual Summarize | 53 | 39.6% [27.6%, 53.1%] | 60.4% | 50.9% | 0.0% | 3.8% | 0.400 ± 0.071 | 0.821 ± 0.038 | 0.184 ± 0.038 | 0.637 ± 0.041 | 0.736 ± 0.031 | 0.986 ± 0.019 | 0.213 ± 0.103 |

### Paired comparisons (same questions)

| A → B | Δ accuracy | B right, A wrong | A right, B wrong | McNemar p | Δ veracity | Wilcoxon p |
|---|---|---|---|---|---|---|
| baseline_instruct_zero_shot → baseline_instruct_few_shot | -6.6% | 35 | 62 | 0.0080 | -0.057 | 0.0001 |
| baseline_instruct_zero_shot → baseline_instruct_rag | +3.9% | 64 | 48 | 0.1561 | +0.024 | 0.1608 |
| baseline_instruct_zero_shot → baseline_instruct_graphrag_hybrid | +14.1% | 91 | 33 | 0.0000 | +0.103 | 0.0000 |
| baseline_instruct_few_shot → baseline_instruct_rag | +10.5% | 79 | 36 | 0.0001 | +0.081 | 0.0000 |
| baseline_instruct_few_shot → baseline_instruct_graphrag_hybrid | +20.7% | 110 | 25 | 0.0000 | +0.159 | 0.0000 |
| baseline_instruct_rag → baseline_instruct_graphrag_hybrid | +10.2% | 64 | 22 | 0.0000 | +0.079 | 0.0000 |
