# Phase 3 results (llama_3b): GraphRAG vs the other setups

RQ1: does the graph help more on Complex Reasoning? Compare the per-type rows below.

### GraphRAG vs rag

| Type | n | Acc rag | Acc GraphRAG | Δ acc | GraphRAG right, rag wrong | rag right, GraphRAG wrong | McNemar p | Δ veracity [95% CI] |
|---|---|---|---|---|---|---|---|---|
| overall | 411 | 53.0% | 56.4% | +3.4% | 43 | 29 | 0.1249 | +0.020 [-0.001, +0.042] |
| Contextual Summarize | 53 | 35.8% | 45.3% | +9.4% | 11 | 6 | 0.3323 | +0.023 [-0.025, +0.076] |
| Complex Reasoning | 106 | 51.9% | 51.9% | +0.0% | 13 | 13 | 1.0000 | +0.001 [-0.040, +0.046] |
| Fact Retrieval | 222 | 64.0% | 68.0% | +4.1% | 19 | 10 | 0.1360 | +0.029 [-0.001, +0.064] |
| Creative Generation | 30 | 6.7% | 6.7% | +0.0% | 0 | 0 | 1.0000 | +0.015 [-0.008, +0.047] |

### GraphRAG vs few_shot

| Type | n | Acc few_shot | Acc GraphRAG | Δ acc | GraphRAG right, few_shot wrong | few_shot right, GraphRAG wrong | McNemar p | Δ veracity [95% CI] |
|---|---|---|---|---|---|---|---|---|
| overall | 411 | 43.3% | 56.4% | +13.1% | 89 | 35 | 0.0000 | +0.080 [+0.048, +0.113] |
| Contextual Summarize | 53 | 26.4% | 45.3% | +18.9% | 14 | 4 | 0.0309 | +0.087 [+0.029, +0.148] |
| Complex Reasoning | 106 | 39.6% | 51.9% | +12.3% | 25 | 12 | 0.0470 | +0.079 [+0.011, +0.142] |
| Fact Retrieval | 222 | 55.0% | 68.0% | +13.1% | 48 | 19 | 0.0005 | +0.087 [+0.043, +0.137] |
| Creative Generation | 30 | 0.0% | 6.7% | +6.7% | 2 | 0 | 0.5000 | +0.020 [-0.010, +0.054] |

### GraphRAG vs zero_shot

| Type | n | Acc zero_shot | Acc GraphRAG | Δ acc | GraphRAG right, zero_shot wrong | zero_shot right, GraphRAG wrong | McNemar p | Δ veracity [95% CI] |
|---|---|---|---|---|---|---|---|---|
| overall | 411 | 49.9% | 56.4% | +6.6% | 73 | 46 | 0.0168 | +0.045 [+0.014, +0.078] |
| Contextual Summarize | 53 | 28.3% | 45.3% | +17.0% | 14 | 5 | 0.0636 | +0.054 [-0.009, +0.118] |
| Complex Reasoning | 106 | 52.8% | 51.9% | -0.9% | 21 | 22 | 1.0000 | -0.011 [-0.082, +0.059] |
| Fact Retrieval | 222 | 59.9% | 68.0% | +8.1% | 37 | 19 | 0.0222 | +0.071 [+0.028, +0.119] |
| Creative Generation | 30 | 3.3% | 6.7% | +3.3% | 1 | 0 | 1.0000 | +0.031 [-0.009, +0.075] |

## GPC diagnostics

411 questions; empty graph context for 10 (2.4%); mean share of question entities linked to a node 0.82; mean GPC 0.636.

| Subset | n | mean GPC (correct) | mean GPC (wrong) | AUROC(GPC → correct) |
|---|---|---|---|---|
| overall | 411 | 0.645 | 0.625 | 0.519 |
| Fact Retrieval | 222 | 0.681 | 0.653 | 0.526 |
| Complex Reasoning | 106 | 0.604 | 0.646 | 0.433 |
| Creative Generation | 30 | 0.727 | 0.494 | 0.723 |
| Contextual Summarize | 53 | 0.506 | 0.646 | 0.296 |

| GPC band | n | accuracy |
|---|---|---|
| GPC = 0 | 10 | 40.0% |
| 0 < GPC < 0.5 | 81 | 53.1% |
| 0.5 <= GPC < 1 | 264 | 56.1% |
| GPC = 1 | 56 | 66.1% |

## Examples (GraphRAG vs RAG)

### Successes: GraphRAG correct, RAG wrong

**[Fact Retrieval]** What is assessed to determine treatment eligibility for glioma?

- gold: Performance status is assessed to determine treatment eligibility.
- RAG (0.02): The type of glioma, tumor location, and patient's overall health are assessed to determine treatment eligibility for glioma.
- GraphRAG (0.93, GPC 0.71): Performance status and tumor size are assessed to determine treatment eligibility for glioma.
- graph facts: glioma -[treats]-> treatment; glioma -[recommended for]-> imaging tests; glioma -[recommended for]-> mri; glioma -[has]-> mutation; glioma -[diagnosed by]-> grade; glioma -[recommended for]-> surgery

**[Fact Retrieval]** Which radiation therapies are used for local control in cervical cancer?

- gold: External beam radiation therapy (EBRT) and brachytherapy are used.
- RAG (0.03): Intensity-modulated radiation therapy (IMRT) and stereotactic body radiation therapy (SBRT) are used for local control in cervical cancer.
- GraphRAG (0.94, GPC 0.42): External beam radiation therapy (EBRT) and brachytherapy are used for local control in cervical cancer.
- graph facts: radiation therapy -[recommended for]-> cervical cancer; external beam radiation therapy -[recommended for]-> cervical cancer; cervical cancer -[recommended for]-> brachytherapy; cancer -[spreads]-> cervix; cervix -[treated by]-> brachytherapy; cervical cancer -[starts]-> cervix

**[Fact Retrieval]** What type of care extends and enhances life for people with lung cancer?

- gold: Supportive care extends and enhances life for people with lung cancer.
- RAG (0.07): Supportive care.
- GraphRAG (0.95, GPC 0.50): Supportive care extends and enhances life for people with lung cancer.
- graph facts: palliative care -[is]-> recommended; treatment -[is]-> recommended; hospice care -[available for]-> metastatic cervical cancer; spiritual support -[available for]-> metastatic cervical cancer; stage 1 cancers -[not]-> recommended; stage 2a cancers -[not]-> recommended

### Failures: RAG correct, GraphRAG wrong

**[Complex Reasoning]** Why is actinic keratosis considered a risk factor for CSCC, and how is it managed to prevent progression?

- gold: Actinic keratosis is a precancerous lesion that can progress to CSCC and is managed with photodynamic therapy, cryotherapy, or topical treatments.
- RAG (0.87): Actinic keratosis is considered a risk factor for squamous cell skin cancer (CSCC) because it is an area of scaly or rough skin caused by prolonged sun exposure, which may progress to CSCC. Actinic keratoses are managed through regular monitoring by a doctor …
- GraphRAG (0.03, GPC 0.73): Actinic keratosis is considered a risk factor for squamous cell skin cancer (CSCC) because it is an area of scaly or rough skin caused by prolonged sun exposure, which increases the risk of CSCC developing. Actinic keratosis is managed through regular monitor…
- graph facts: actinic keratosis -[increases risk of]-> squamous cell skin cancer; actinic keratosis -[causes]-> skin cancer; cscc -[recommended for]-> surgical excision; cscc -[monitored for]-> skin cancer; cscc -[diagnosed by]-> surgery; cscc -[treats]-> cancer

**[Complex Reasoning]** What methods are used to assess both nutritional status and speech/swallowing function in nasopharyngeal carcinoma patients?

- gold: Nutrition assessment and speech and swallowing assessment are used in NPC patients.
- RAG (0.80): Patients with nasopharyngeal carcinoma may undergo a nutrition assessment with a nutritionist or dietitian, and a speech and swallowing assessment with a speech or swallowing therapist to evaluate their nutritional status and speech/swallowing function, respe…
- GraphRAG (0.13, GPC 0.55): Speech and swallowing assessment is tested by the ability to swallow, speak, and speech therapist, while nutritional status is assessed by a nutritionist or dietician, and a nutrition expert.
- graph facts: oropharynx -[is part of]-> mouth; nasopharyngeal carcinoma -[has grown into]-> oropharynx; nasopharyngeal carcinoma -[connects]-> esophagus; esophageal cancer -[diagnosed by]-> nutritional assessment; head and neck cancer -[diagnosed by]-> pet scan; head and neck cancer -[treated with]-> fiberoptic scope
