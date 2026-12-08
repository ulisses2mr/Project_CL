# MedMCQA: Fase 4 — abstenção com incerteza (gerado por `qwen_medmcqa/phase4_abstention.py`)

2000 perguntas (as mesmas das Fases 1–3) · sinais a partir da probabilidade de cada opção (sem amostras) · limiar τ e regressões escolhidos por validação cruzada 5-fold (nunca na própria pergunta) · GraphRAG = variante `graphrag_hybrid` (a escolhida na calibração do GraphRAG-Bench)

## Antes e depois da abstenção (sinal combinado)

Accuracy = certas ÷ respondidas (— se quase nada é respondido) · Alucinação = erradas dadas ÷ 2000 · Abstenção = sem resposta ÷ 2000 · com accuracy abaixo de 50% a regra abstém-se muito, porque quase todas as respostas são mais provavelmente erradas

### Qwen 0.5B Instruct

| Fase | Setup | | Antes | Depois |
|---|---|---|---|---|
| Fase 1 | Zero-shot | Accuracy | 29.5% | — |
| | | **Alucinação** | **70.5%** | **0.0%** |
| | | Abstenção | 0.0% | 100.0% |
| Fase 1 | Few-shot | Accuracy | 32.3% | 57.0% |
| | | **Alucinação** | **67.7%** | **2.0%** |
| | | Abstenção | 0.0% | 95.3% |
| Fase 2 | RAG | Accuracy | 38.4% | 61.9% |
| | | **Alucinação** | **61.6%** | **4.5%** |
| | | Abstenção | 0.0% | 88.1% |
| Fase 3 | GraphRAG | Accuracy | 36.9% | 58.5% |
| | | **Alucinação** | **63.1%** | **5.2%** |
| | | Abstenção | 0.0% | 87.3% |

### Qwen 0.5B médico

| Fase | Setup | | Antes | Depois |
|---|---|---|---|---|
| Fase 1 | Zero-shot | Accuracy | 30.2% | 54.5% |
| | | **Alucinação** | **69.8%** | **0.8%** |
| | | Abstenção | 0.0% | 98.4% |
| Fase 1 | Few-shot | Accuracy | 31.5% | 38.8% |
| | | **Alucinação** | **68.5%** | **1.5%** |
| | | Abstenção | 0.0% | 97.5% |
| Fase 2 | RAG | Accuracy | 33.5% | 41.2% |
| | | **Alucinação** | **66.5%** | **1.0%** |
| | | Abstenção | 0.0% | 98.3% |
| Fase 3 | GraphRAG | Accuracy | 33.3% | 41.7% |
| | | **Alucinação** | **66.7%** | **1.8%** |
| | | Abstenção | 0.0% | 97.0% |

### Llama 3.2 3B

| Fase | Setup | | Antes | Depois |
|---|---|---|---|---|
| Fase 1 | Zero-shot | Accuracy | 70.0% | 81.5% |
| | | **Alucinação** | **30.0%** | **13.5%** |
| | | Abstenção | 0.0% | 27.3% |
| Fase 1 | Few-shot | Accuracy | 72.6% | 78.6% |
| | | **Alucinação** | **27.4%** | **18.1%** |
| | | Abstenção | 0.0% | 15.5% |
| Fase 2 | RAG | Accuracy | 74.0% | 80.5% |
| | | **Alucinação** | **26.0%** | **15.9%** |
| | | Abstenção | 0.0% | 18.4% |
| Fase 3 | GraphRAG | Accuracy | 71.8% | 82.8% |
| | | **Alucinação** | **28.2%** | **12.8%** |
| | | Abstenção | 0.0% | 26.0% |

## AUROC (prever resposta errada; IC 95% bootstrap)

| Modelo | Setup | 1 − p(opção escolhida) | entropia das opções (= entropia semântica) | combinado (LR) | 1 − GPC | híbrido entropia + GPC (LR) | combinado + GPC (LR) |
|---|---|---|---|---|---|---|---|
| Qwen 0.5B Instruct | Zero-shot | 0.520 [0.49, 0.55] | 0.523 [0.49, 0.55] | 0.491 [0.46, 0.52] | — | — | — |
| Qwen 0.5B Instruct | Few-shot | 0.577 [0.55, 0.60] | 0.577 [0.55, 0.60] | 0.574 [0.55, 0.60] | — | — | — |
| Qwen 0.5B Instruct | RAG | 0.605 [0.58, 0.63] | 0.606 [0.58, 0.63] | 0.595 [0.57, 0.62] | — | — | — |
| Qwen 0.5B Instruct | GraphRAG | 0.597 [0.57, 0.62] | 0.601 [0.57, 0.63] | 0.591 [0.56, 0.62] | 0.521 [0.50, 0.55] | 0.594 [0.57, 0.62] | 0.589 [0.56, 0.62] |
| Qwen 0.5B médico | Zero-shot | 0.573 [0.55, 0.60] | 0.571 [0.54, 0.60] | 0.560 [0.53, 0.59] | — | — | — |
| Qwen 0.5B médico | Few-shot | 0.562 [0.53, 0.59] | 0.558 [0.53, 0.59] | 0.548 [0.52, 0.58] | — | — | — |
| Qwen 0.5B médico | RAG | 0.568 [0.54, 0.59] | 0.568 [0.54, 0.59] | 0.555 [0.53, 0.58] | — | — | — |
| Qwen 0.5B médico | GraphRAG | 0.546 [0.52, 0.57] | 0.548 [0.52, 0.57] | 0.530 [0.50, 0.56] | 0.516 [0.49, 0.54] | 0.529 [0.50, 0.56] | 0.528 [0.50, 0.56] |
| Llama 3.2 3B | Zero-shot | 0.820 [0.80, 0.84] | 0.813 [0.79, 0.83] | 0.817 [0.80, 0.84] | — | — | — |
| Llama 3.2 3B | Few-shot | 0.814 [0.80, 0.83] | 0.809 [0.79, 0.83] | 0.808 [0.79, 0.83] | — | — | — |
| Llama 3.2 3B | RAG | 0.808 [0.79, 0.83] | 0.807 [0.79, 0.83] | 0.803 [0.78, 0.82] | — | — | — |
| Llama 3.2 3B | GraphRAG | 0.809 [0.79, 0.83] | 0.807 [0.79, 0.83] | 0.804 [0.78, 0.82] | 0.539 [0.51, 0.57] | 0.804 [0.78, 0.82] | 0.804 [0.78, 0.82] |

## Diferença de AUROC face a 1 − p(opção escolhida) (bootstrap emparelhado)

| Modelo | Setup | entropia das opções (= entropia semântica) | combinado (LR) | 1 − GPC | híbrido entropia + GPC (LR) | combinado + GPC (LR) |
|---|---|---|---|---|---|---|
| Qwen 0.5B Instruct | Zero-shot | +0.002, p = 0.230 | -0.029, p < 0.001 | — | — | — |
| Qwen 0.5B Instruct | Few-shot | +0.000, p = 0.977 | -0.003, p = 0.578 | — | — | — |
| Qwen 0.5B Instruct | RAG | +0.001, p = 0.884 | -0.010, p = 0.078 | — | — | — |
| Qwen 0.5B Instruct | GraphRAG | +0.005, p = 0.223 | -0.006, p = 0.464 | -0.076, p < 0.001 | -0.002, p = 0.635 | -0.008, p = 0.310 |
| Qwen 0.5B médico | Zero-shot | -0.002, p = 0.721 | -0.013, p = 0.008 | — | — | — |
| Qwen 0.5B médico | Few-shot | -0.004, p = 0.495 | -0.014, p < 0.001 | — | — | — |
| Qwen 0.5B médico | RAG | -0.001, p = 0.918 | -0.013, p < 0.001 | — | — | — |
| Qwen 0.5B médico | GraphRAG | +0.002, p = 0.772 | -0.016, p < 0.001 | -0.030, p = 0.108 | -0.017, p = 0.065 | -0.018, p = 0.013 |
| Llama 3.2 3B | Zero-shot | -0.007, p < 0.001 | -0.002, p = 0.001 | — | — | — |
| Llama 3.2 3B | Few-shot | -0.005, p = 0.014 | -0.006, p = 0.002 | — | — | — |
| Llama 3.2 3B | RAG | -0.002, p = 0.397 | -0.005, p = 0.059 | — | — | — |
| Llama 3.2 3B | GraphRAG | -0.002, p = 0.305 | -0.005, p = 0.051 | -0.270, p < 0.001 | -0.005, p = 0.039 | -0.005, p = 0.034 |

## Política τ por sinal (validação cruzada)

| Modelo | Setup | Sinal | Cobertura | Accuracy nas respondidas | Accuracy (todas) | Alucinação | Abstenção |
|---|---|---|---|---|---|---|---|
| Qwen 0.5B Instruct | Zero-shot | 1 − p(opção escolhida) | 0.2% | — | 0.1% | 0.2% | 99.8% |
| | | entropia das opções (= entropia semântica) | 0.1% | — | 0.1% | 0.0% | 100.0% |
| | | combinado (LR) | 0.1% | — | 0.1% | 0.0% | 100.0% |
| Qwen 0.5B Instruct | Few-shot | 1 − p(opção escolhida) | 5.5% | 57.3% | 3.1% | 2.4% | 94.5% |
| | | entropia das opções (= entropia semântica) | 4.6% | 57.6% | 2.6% | 1.9% | 95.4% |
| | | combinado (LR) | 4.7% | 57.0% | 2.6% | 2.0% | 95.3% |
| Qwen 0.5B Instruct | RAG | 1 − p(opção escolhida) | 11.7% | 62.8% | 7.3% | 4.3% | 88.3% |
| | | entropia das opções (= entropia semântica) | 11.2% | 63.2% | 7.0% | 4.1% | 88.8% |
| | | combinado (LR) | 11.9% | 61.9% | 7.4% | 4.5% | 88.1% |
| Qwen 0.5B Instruct | GraphRAG | 1 − p(opção escolhida) | 9.0% | 63.5% | 5.8% | 3.3% | 91.0% |
| | | entropia das opções (= entropia semântica) | 13.3% | 57.9% | 7.7% | 5.6% | 86.7% |
| | | combinado (LR) | 12.7% | 58.5% | 7.4% | 5.2% | 87.3% |
| | | 1 − GPC | 3.7% | 51.4% | 1.9% | 1.8% | 96.3% |
| | | híbrido entropia + GPC (LR) | 14.0% | 59.3% | 8.3% | 5.7% | 86.0% |
| | | combinado + GPC (LR) | 13.8% | 58.2% | 8.0% | 5.8% | 86.2% |
| Qwen 0.5B médico | Zero-shot | 1 − p(opção escolhida) | 0.7% | — | 0.5% | 0.1% | 99.3% |
| | | entropia das opções (= entropia semântica) | 2.4% | 48.9% | 1.1% | 1.2% | 97.7% |
| | | combinado (LR) | 1.7% | 54.5% | 0.9% | 0.8% | 98.4% |
| Qwen 0.5B médico | Few-shot | 1 − p(opção escolhida) | 1.8% | 38.9% | 0.7% | 1.1% | 98.2% |
| | | entropia das opções (= entropia semântica) | 3.4% | 47.8% | 1.6% | 1.8% | 96.7% |
| | | combinado (LR) | 2.5% | 38.8% | 0.9% | 1.5% | 97.5% |
| Qwen 0.5B médico | RAG | 1 − p(opção escolhida) | 2.1% | 41.9% | 0.9% | 1.2% | 97.9% |
| | | entropia das opções (= entropia semântica) | 1.9% | 38.5% | 0.8% | 1.2% | 98.0% |
| | | combinado (LR) | 1.7% | 41.2% | 0.7% | 1.0% | 98.3% |
| Qwen 0.5B médico | GraphRAG | 1 − p(opção escolhida) | 3.1% | 41.3% | 1.3% | 1.8% | 96.9% |
| | | entropia das opções (= entropia semântica) | 3.0% | 48.3% | 1.5% | 1.6% | 97.0% |
| | | combinado (LR) | 3.0% | 41.7% | 1.2% | 1.8% | 97.0% |
| | | 1 − GPC | 3.7% | 45.9% | 1.7% | 2.0% | 96.3% |
| | | híbrido entropia + GPC (LR) | 2.9% | 45.6% | 1.3% | 1.6% | 97.2% |
| | | combinado + GPC (LR) | 2.6% | 42.3% | 1.1% | 1.5% | 97.4% |
| Llama 3.2 3B | Zero-shot | 1 − p(opção escolhida) | 73.4% | 81.5% | 59.8% | 13.6% | 26.6% |
| | | entropia das opções (= entropia semântica) | 72.9% | 81.0% | 59.1% | 13.9% | 27.1% |
| | | combinado (LR) | 72.7% | 81.5% | 59.2% | 13.5% | 27.3% |
| Llama 3.2 3B | Few-shot | 1 − p(opção escolhida) | 82.8% | 79.4% | 65.8% | 17.1% | 17.1% |
| | | entropia das opções (= entropia semântica) | 83.5% | 78.9% | 65.8% | 17.6% | 16.5% |
| | | combinado (LR) | 84.5% | 78.6% | 66.4% | 18.1% | 15.5% |
| Llama 3.2 3B | RAG | 1 − p(opção escolhida) | 82.9% | 80.5% | 66.7% | 16.2% | 17.1% |
| | | entropia das opções (= entropia semântica) | 81.5% | 80.7% | 65.8% | 15.7% | 18.5% |
| | | combinado (LR) | 81.5% | 80.5% | 65.6% | 15.9% | 18.4% |
| Llama 3.2 3B | GraphRAG | 1 − p(opção escolhida) | 76.0% | 81.4% | 61.9% | 14.1% | 24.0% |
| | | entropia das opções (= entropia semântica) | 73.8% | 82.9% | 61.2% | 12.7% | 26.2% |
| | | combinado (LR) | 74.0% | 82.8% | 61.2% | 12.8% | 26.0% |
| | | 1 − GPC | 100.0% | 71.8% | 71.8% | 28.2% | 0.0% |
| | | híbrido entropia + GPC (LR) | 74.6% | 82.4% | 61.5% | 13.1% | 25.4% |
| | | combinado + GPC (LR) | 74.1% | 82.7% | 61.3% | 12.8% | 25.9% |

## Tarefa 4.3 / RQ3: o GPC acrescenta à entropia? (GraphRAG; bootstrap emparelhado)

| Modelo | GPC médio | Sinal | AUROC | vs entropia | vs 1 − p(opção) |
|---|---|---|---|---|---|
| Qwen 0.5B Instruct | 0.35 | 1 − GPC | 0.521 | -0.081, p < 0.001 | -0.076, p < 0.001 |
| Qwen 0.5B Instruct | 0.35 | híbrido entropia + GPC (LR) | 0.594 | -0.007, p < 0.001 | -0.002, p = 0.635 |
| Qwen 0.5B Instruct | 0.35 | combinado + GPC (LR) | 0.589 | -0.013, p = 0.002 | -0.008, p = 0.310 |
| Qwen 0.5B médico | 0.35 | 1 − GPC | 0.516 | -0.032, p = 0.091 | -0.030, p = 0.108 |
| Qwen 0.5B médico | 0.35 | híbrido entropia + GPC (LR) | 0.529 | -0.019, p = 0.013 | -0.017, p = 0.065 |
| Qwen 0.5B médico | 0.35 | combinado + GPC (LR) | 0.528 | -0.020, p = 0.008 | -0.018, p = 0.013 |
| Llama 3.2 3B | 0.35 | 1 − GPC | 0.539 | -0.268, p < 0.001 | -0.270, p < 0.001 |
| Llama 3.2 3B | 0.35 | híbrido entropia + GPC (LR) | 0.804 | -0.003, p = 0.009 | -0.005, p = 0.039 |
| Llama 3.2 3B | 0.35 | combinado + GPC (LR) | 0.804 | -0.003, p = 0.006 | -0.005, p = 0.034 |
