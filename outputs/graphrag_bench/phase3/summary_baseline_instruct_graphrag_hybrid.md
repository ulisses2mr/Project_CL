# Phase 3 results (baseline_instruct): GraphRAG vs the other setups

RQ1: does the graph help more on Complex Reasoning? Compare the per-type rows below.

### GraphRAG vs rag

| Type | n | Acc rag | Acc GraphRAG | Δ acc | GraphRAG right, rag wrong | rag right, GraphRAG wrong | McNemar p | Δ veracity [95% CI] |
|---|---|---|---|---|---|---|---|---|
| overall | 411 | 38.4% | 48.7% | +10.2% | 64 | 22 | 0.0000 | +0.079 [+0.049, +0.108] |
| Contextual Summarize | 53 | 34.0% | 39.6% | +5.7% | 8 | 5 | 0.5811 | +0.066 [-0.001, +0.137] |
| Complex Reasoning | 106 | 35.8% | 49.1% | +13.2% | 17 | 3 | 0.0026 | +0.087 [+0.037, +0.136] |
| Fact Retrieval | 222 | 45.5% | 57.2% | +11.7% | 39 | 13 | 0.0004 | +0.089 [+0.047, +0.136] |
| Creative Generation | 30 | 3.3% | 0.0% | -3.3% | 0 | 1 | 1.0000 | -0.004 [-0.037, +0.021] |

### GraphRAG vs few_shot

| Type | n | Acc few_shot | Acc GraphRAG | Δ acc | GraphRAG right, few_shot wrong | few_shot right, GraphRAG wrong | McNemar p | Δ veracity [95% CI] |
|---|---|---|---|---|---|---|---|---|
| overall | 411 | 28.0% | 48.7% | +20.7% | 110 | 25 | 0.0000 | +0.159 [+0.128, +0.192] |
| Contextual Summarize | 53 | 20.8% | 39.6% | +18.9% | 13 | 3 | 0.0213 | +0.138 [+0.070, +0.206] |
| Complex Reasoning | 106 | 24.5% | 49.1% | +24.5% | 30 | 4 | 0.0000 | +0.172 [+0.121, +0.225] |
| Fact Retrieval | 222 | 35.1% | 57.2% | +22.1% | 67 | 18 | 0.0000 | +0.180 [+0.128, +0.234] |
| Creative Generation | 30 | 0.0% | 0.0% | +0.0% | 0 | 0 | 1.0000 | -0.000 [-0.019, +0.021] |

### GraphRAG vs zero_shot

| Type | n | Acc zero_shot | Acc GraphRAG | Δ acc | GraphRAG right, zero_shot wrong | zero_shot right, GraphRAG wrong | McNemar p | Δ veracity [95% CI] |
|---|---|---|---|---|---|---|---|---|
| overall | 411 | 34.5% | 48.7% | +14.1% | 91 | 33 | 0.0000 | +0.103 [+0.072, +0.135] |
| Contextual Summarize | 53 | 34.0% | 39.6% | +5.7% | 10 | 7 | 0.6291 | +0.074 [+0.007, +0.137] |
| Complex Reasoning | 106 | 32.1% | 49.1% | +17.0% | 22 | 4 | 0.0005 | +0.098 [+0.054, +0.146] |
| Fact Retrieval | 222 | 40.5% | 57.2% | +16.7% | 59 | 22 | 0.0000 | +0.125 [+0.074, +0.179] |
| Creative Generation | 30 | 0.0% | 0.0% | +0.0% | 0 | 0 | 1.0000 | +0.002 [-0.019, +0.028] |

## GPC diagnostics

411 questions; empty graph context for 10 (2.4%); mean share of question entities linked to a node 0.82; mean GPC 0.636.

| Subset | n | mean GPC (correct) | mean GPC (wrong) | AUROC(GPC → correct) |
|---|---|---|---|---|
| overall | 411 | 0.665 | 0.609 | 0.565 |
| Fact Retrieval | 222 | 0.688 | 0.650 | 0.534 |
| Complex Reasoning | 106 | 0.640 | 0.609 | 0.540 |
| Creative Generation | 30 | nan | 0.510 | n/a |
| Contextual Summarize | 53 | 0.587 | 0.580 | 0.493 |

| GPC band | n | accuracy |
|---|---|---|
| GPC = 0 | 10 | 30.0% |
| 0 < GPC < 0.5 | 81 | 44.4% |
| 0.5 <= GPC < 1 | 264 | 48.9% |
| GPC = 1 | 56 | 57.1% |

## Examples (GraphRAG vs RAG)

### Successes: GraphRAG correct, RAG wrong

**[Fact Retrieval]** How does chronic hepatitis C infection affect liver cancer risk?

- gold: Chronic hepatitis C infection increases the risk of liver cancer.
- RAG (0.00): !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
- GraphRAG (0.96, GPC 0.54): Chronic hepatitis C infection increases the risk of developing liver cancer.
- graph facts: hepatitis c -[causes]-> liver cancer; liver cancer -[caused by hepatitis]-> body; liver -[is affected by]-> liver cancer; hepatitis c -[causes]-> cirrhosis; hepatitis c virus -[causes]-> cirrhosis; hcc -[causes]-> liver cancer

**[Fact Retrieval]** When may fertility-sparing surgery be considered in ovarian cancer?

- gold: Fertility-sparing surgery may be considered for select early-stage cases.
- RAG (0.00): !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
- GraphRAG (0.94, GPC 0.62): Fertility-sparing surgery can be considered in early-stage ovarian cancer if the cancer has not spread beyond the ovaries.
- graph facts: ovarian cancer -[recommended for]-> surgery; hysterectomy -[removes]-> ovaries; ovaries -[affected by]-> ovarian cancer; ovarian cancer -[recommended for]-> hormone therapy; ovarian cancer -[treated by]-> hysterectomy; ovarian cancer -[may signal]-> health problems

**[Fact Retrieval]** Which therapy is used for hormone receptor-positive breast cancer?

- gold: Endocrine therapy is used for hormone receptor-positive breast cancer.
- RAG (0.01): !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
- GraphRAG (0.93, GPC 1.00): The therapy used for hormone receptor-positive breast cancer is hormonal therapy.
- graph facts: endocrine therapy -[recommended for]-> hormone receptorpositive breast cancer; endocrine therapy -[blocks]-> hormones; hormone therapy -[blocks]-> hormones; endocrine therapy -[recommended for]-> er-positive breast cancer; breast cancer -[treats]-> hormone therapy; breast cancer -[recommended for]-> hormone therapy

### Failures: RAG correct, GraphRAG wrong

**[Fact Retrieval]** What is the biomarker for cortisol-producing adenoma?

- gold: Cortisol is the biomarker for cortisol-producing adenoma.
- RAG (0.92): The biomarker for cortisol-producing adenoma is elevated levels of cortisol in the blood.
- GraphRAG (0.04, GPC 0.25): The biomarker for cortisol-producing adenoma is dehydroepiandrosterone (DHEA).
- graph facts: adrenal cortex -[makes]-> cortisol; adenoma -[is]-> adrenal gland tumor; cushing syndrome -[causes]-> cortisol; adrenal cortex -[makes]-> aldosterone; adenoma -[can be]-> functioning or nonfunctioning; adrenal cortex -[makes]-> dehydroepiandrosterone

**[Fact Retrieval]** What characterizes Stage 1 colon cancer?

- gold: Stage 1 colon cancer invades second or third layer of colon wall, no lymph node involvement.
- RAG (0.92): Stage 1 colon cancer is characterized by the presence of cancer cells within the second and third layers of the colon wall, but there is no evidence of cancer spreading to nearby lymph nodes or outside the colon.
- GraphRAG (0.04, GPC 0.60): Stage 1 colon cancer is characterized by the presence of cancer cells within the outer layer of the colon wall, which does not extend beyond the first layer of the colon wall. This stage indicates that there is no cancer present in the surrounding lymph nodes…
- graph facts: pancreatic cancer -[has five stages of]-> stage 1; tumor size -[can be any]-> tumor; cscc -[treats]-> tumor; cscc -[monitored for]-> lymph node involvement; pancreatic cancer -[forms]-> tumor; stage 1 -[consists of]-> tumor that is 4 centimeters or smaller
