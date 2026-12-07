# Phase 3 results (med_post_trained): GraphRAG vs the other setups

RQ1: does the graph help more on Complex Reasoning? Compare the per-type rows below.

### GraphRAG vs rag

| Type | n | Acc rag | Acc GraphRAG | Δ acc | GraphRAG right, rag wrong | rag right, GraphRAG wrong | McNemar p | Δ veracity [95% CI] |
|---|---|---|---|---|---|---|---|---|
| overall | 411 | 40.1% | 41.1% | +1.0% | 41 | 37 | 0.7343 | -0.000 [-0.024, +0.025] |
| Contextual Summarize | 53 | 28.3% | 32.1% | +3.8% | 7 | 5 | 0.7744 | +0.021 [-0.043, +0.090] |
| Complex Reasoning | 106 | 41.5% | 34.0% | -7.5% | 12 | 20 | 0.2153 | -0.067 [-0.120, -0.015] |
| Fact Retrieval | 222 | 47.7% | 52.3% | +4.5% | 22 | 12 | 0.1214 | +0.027 [-0.009, +0.061] |
| Creative Generation | 30 | 0.0% | 0.0% | +0.0% | 0 | 0 | 1.0000 | +0.001 [-0.026, +0.029] |

### GraphRAG vs few_shot

| Type | n | Acc few_shot | Acc GraphRAG | Δ acc | GraphRAG right, few_shot wrong | few_shot right, GraphRAG wrong | McNemar p | Δ veracity [95% CI] |
|---|---|---|---|---|---|---|---|---|
| overall | 411 | 30.7% | 41.1% | +10.5% | 71 | 28 | 0.0000 | +0.078 [+0.049, +0.110] |
| Contextual Summarize | 53 | 24.5% | 32.1% | +7.5% | 6 | 2 | 0.2891 | +0.044 [-0.004, +0.099] |
| Complex Reasoning | 106 | 23.6% | 34.0% | +10.4% | 17 | 6 | 0.0347 | +0.050 [-0.002, +0.107] |
| Fact Retrieval | 222 | 39.2% | 52.3% | +13.1% | 48 | 19 | 0.0005 | +0.113 [+0.064, +0.161] |
| Creative Generation | 30 | 3.3% | 0.0% | -3.3% | 0 | 1 | 1.0000 | -0.019 [-0.057, +0.016] |

### GraphRAG vs zero_shot

| Type | n | Acc zero_shot | Acc GraphRAG | Δ acc | GraphRAG right, zero_shot wrong | zero_shot right, GraphRAG wrong | McNemar p | Δ veracity [95% CI] |
|---|---|---|---|---|---|---|---|---|
| overall | 411 | 37.5% | 41.1% | +3.6% | 56 | 41 | 0.1548 | +0.034 [+0.003, +0.066] |
| Contextual Summarize | 53 | 26.4% | 32.1% | +5.7% | 5 | 2 | 0.4531 | +0.008 [-0.047, +0.065] |
| Complex Reasoning | 106 | 34.9% | 34.0% | -0.9% | 11 | 12 | 1.0000 | -0.010 [-0.061, +0.041] |
| Fact Retrieval | 222 | 46.4% | 52.3% | +5.9% | 40 | 27 | 0.1421 | +0.067 [+0.019, +0.116] |
| Creative Generation | 30 | 0.0% | 0.0% | +0.0% | 0 | 0 | 1.0000 | -0.006 [-0.039, +0.025] |

## GPC diagnostics

411 questions; empty graph context for 10 (2.4%); mean share of question entities linked to a node 0.82; mean GPC 0.636.

| Subset | n | mean GPC (correct) | mean GPC (wrong) | AUROC(GPC → correct) |
|---|---|---|---|---|
| overall | 411 | 0.658 | 0.622 | 0.542 |
| Fact Retrieval | 222 | 0.685 | 0.658 | 0.532 |
| Complex Reasoning | 106 | 0.606 | 0.633 | 0.448 |
| Creative Generation | 30 | nan | 0.510 | n/a |
| Contextual Summarize | 53 | 0.577 | 0.585 | 0.503 |

| GPC band | n | accuracy |
|---|---|---|
| GPC = 0 | 10 | 20.0% |
| 0 < GPC < 0.5 | 81 | 37.0% |
| 0.5 <= GPC < 1 | 264 | 41.7% |
| GPC = 1 | 56 | 48.2% |

## Examples (GraphRAG vs RAG)

### Successes: GraphRAG correct, RAG wrong

**[Fact Retrieval]** Which therapy is used for hormone receptor-positive breast cancer?

- gold: Endocrine therapy is used for hormone receptor-positive breast cancer.
- RAG (0.01): !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
- GraphRAG (0.96, GPC 1.00): Endocrine therapy is used for hormone receptor-positive breast cancer.
- graph facts: endocrine therapy -[recommended for]-> hormone receptorpositive breast cancer; endocrine therapy -[blocks]-> hormones; hormone therapy -[blocks]-> hormones; endocrine therapy -[recommended for]-> er-positive breast cancer; breast cancer -[treats]-> hormone therapy; breast cancer -[recommended for]-> hormone therapy

**[Fact Retrieval]** What chromosomal abnormality is characteristic of CML?

- gold: The Philadelphia chromosome (Ph) is characteristic of CML.
- RAG (0.01): The chromosomal abnormality characteristic of CML is the fusion of chromosome 9 and chromosome 22.
- GraphRAG (0.94, GPC 0.50): The chromosomal abnormality characteristic of CML is the Philadelphia chromosome (Ph).
- graph facts: cml -[is caused by]-> single, specific abnormal gene; philadelphia chromosome -[is the hallmark of]-> cml; chronic myeloid leukemia -[caused by]-> single, specific abnormal gene; philadelphia chromosome -[causes]-> chronic myeloid leukemia; chronic myeloid leukemia -[caused by]-> abnormal gene

**[Fact Retrieval]** Which cancer subtype arises from mucus-secreting cells in the esophagus?

- gold: Esophageal adenocarcinoma arises from mucus-secreting cells.
- RAG (0.01): The cancer subtype that arises from mucus-secreting cells in the esophagus is squamous cell carcinoma.
- GraphRAG (0.93, GPC 0.50): The cancer subtype that arises from mucus-secreting cells in the esophagus is adenocarcinoma.
- graph facts: adenocarcinoma -[starts in]-> mucusmaking cells; esophageal adenocarcinoma -[starts]-> in the mucus-making cells; mucosa -[contains]-> mucus glands; adenocarcinoma -[forms]-> mucus; esophagus wall -[contains]-> mucus; adenocarcinoma -[starts in]-> cells lining esophagus

### Failures: RAG correct, GraphRAG wrong

**[Fact Retrieval]** Do benign adrenal tumors metastasize?

- gold: Benign adrenal tumors do not metastasize.
- RAG (0.95): Benign adrenal tumors do not metastasize to other parts of the body. This means that they do not spread to other organs or tissues.
- GraphRAG (0.04, GPC 0.42): Benign adrenal tumors do not usually metastasize, but they can be found in the body through imaging tests. If they are found, they may be treated to prevent them from spreading to other parts of the body.
- graph facts: adrenal cancer -[causes]-> adrenal glands; adrenal glands -[treats]-> adrenal tumor; adrenal tumor -[diagnosed by]-> biopsy; kidney cancer -[diagnosed by]-> adrenal tumor; adrenocortical carcinoma -[is]-> adrenal cancer; adrenal gland -[sits on]-> kidney

**[Fact Retrieval]** What is a common presenting symptom of MGZL?

- gold: A large mediastinal mass is a common presenting symptom of MGZL.
- RAG (0.86): A common presenting symptom of MGZL is a mass in the chest that can be hard to feel.
- GraphRAG (0.00, GPC 0.50): A common presenting symptom of MGZL is fatigue.
- graph facts: cll -[symptoms include]-> fatigue; cll -[related to]-> weight loss; mgzl -[may be treated with]-> rituximab; rituximab -[causes]-> joint pain; symptoms -[includes]-> fatigue; symptoms -[treated by]-> medication
