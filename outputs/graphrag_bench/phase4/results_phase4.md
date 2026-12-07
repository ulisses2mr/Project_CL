# Fase 4: resultados (gerado por `graphrag_bench/abstention.py`)

## AUROC (prever resposta errada, teste; IC 95% bootstrap)

| Modelo | Setup | n | log-prob | entropia semântica | entropia semântica (pesada) | dispersão (embeddings) | combinado (LR) | 1 − GPC | híbrido SE + GPC (LR) | combinado + GPC (LR) |
|---|---|---|---|---|---|---|---|---|---|---|
| Llama 3.2 3B | zero-shot | 381 | 0.602 [0.55, 0.66] | 0.592 [0.53, 0.65] | 0.591 [0.53, 0.65] | 0.653 [0.60, 0.71] | 0.660 [0.61, 0.71] | — | — | — |
| Llama 3.2 3B | few-shot | 381 | 0.615 [0.56, 0.67] | 0.690 [0.64, 0.74] | 0.690 [0.64, 0.74] | 0.684 [0.63, 0.74] | 0.706 [0.65, 0.76] | — | — | — |
| Llama 3.2 3B | RAG | 380 | 0.630 [0.57, 0.69] | 0.618 [0.56, 0.67] | 0.618 [0.56, 0.67] | 0.616 [0.56, 0.67] | 0.652 [0.60, 0.71] | — | — | — |
| Llama 3.2 3B | GraphRAG | 380 | 0.659 [0.61, 0.71] | 0.656 [0.60, 0.71] | 0.657 [0.60, 0.71] | 0.619 [0.56, 0.68] | 0.683 [0.63, 0.74] | 0.484 [0.43, 0.54] | 0.600 [0.54, 0.66] | 0.634 [0.58, 0.69] |

## Diferença de AUROC face à log-prob (bootstrap emparelhado)

| Modelo | Setup | entropia semântica | entropia semântica (pesada) | dispersão (embeddings) | combinado (LR) | 1 − GPC | híbrido SE + GPC (LR) | combinado + GPC (LR) |
|---|---|---|---|---|---|---|---|---|
| Llama 3.2 3B | zero-shot | -0.010, p = 0.788 | -0.011, p = 0.778 | +0.052, p = 0.154 | +0.059, p = 0.015 | — | — | — |
| Llama 3.2 3B | few-shot | +0.075, p = 0.000 | +0.076, p = 0.000 | +0.070, p = 0.027 | +0.091, p = 0.000 | — | — | — |
| Llama 3.2 3B | RAG | -0.012, p = 0.643 | -0.012, p = 0.646 | -0.014, p = 0.592 | +0.022, p = 0.328 | — | — | — |
| Llama 3.2 3B | GraphRAG | -0.003, p = 0.877 | -0.002, p = 0.923 | -0.041, p = 0.189 | +0.023, p = 0.070 | -0.175, p = 0.000 | -0.059, p = 0.041 | -0.025, p = 0.177 |

## AURAC (accuracy média nas respondidas, cobertura 10–100%)

| Modelo | Setup | sem abstenção | log-prob | entropia semântica | entropia semântica (pesada) | dispersão (embeddings) | combinado (LR) | 1 − GPC | híbrido SE + GPC (LR) | combinado + GPC (LR) |
|---|---|---|---|---|---|---|---|---|---|---|
| Llama 3.2 3B | zero-shot | 53.5% | 60.5% | 60.9% | 59.5% | 63.2% | 64.0% | — | — | — |
| Llama 3.2 3B | few-shot | 46.7% | 56.6% | 60.2% | 60.1% | 59.7% | 61.5% | — | — | — |
| Llama 3.2 3B | RAG | 56.7% | 66.2% | 65.2% | 65.0% | 65.0% | 67.2% | — | — | — |
| Llama 3.2 3B | GraphRAG | 60.4% | 71.7% | 70.9% | 70.8% | 68.7% | 71.9% | 60.6% | 67.1% | 69.8% |

## Política τ (escolhido na calibração: abster quando errar é mais provável)

| Modelo | Setup | Sinal | Cobertura | Accuracy nas respondidas | Accuracy (todas) | Alucinação | Abstenção |
|---|---|---|---|---|---|---|---|
| Llama 3.2 3B | zero-shot | sem abstenção | 100.0% | 53.5% | 53.5% | 46.5% | 0.0% |
| | | log-prob | 52.5% | 59.5% | 31.2% | 21.3% | 47.5% |
| | | entropia semântica | 33.1% | 61.9% | 20.5% | 12.6% | 66.9% |
| | | entropia semântica (pesada) | 34.1% | 61.5% | 21.0% | 13.1% | 65.9% |
| | | dispersão (embeddings) | 64.6% | 63.4% | 40.9% | 23.6% | 35.4% |
| | | combinado (LR) | 53.0% | 62.4% | 33.1% | 19.9% | 47.0% |
| Llama 3.2 3B | few-shot | sem abstenção | 100.0% | 46.7% | 46.7% | 53.3% | 0.0% |
| | | log-prob | 12.9% | 69.4% | 8.9% | 3.9% | 87.1% |
| | | entropia semântica | 24.1% | 70.7% | 17.1% | 7.1% | 75.9% |
| | | entropia semântica (pesada) | 24.1% | 70.7% | 17.1% | 7.1% | 75.9% |
| | | dispersão (embeddings) | 23.4% | 66.3% | 15.5% | 7.9% | 76.6% |
| | | combinado (LR) | 40.9% | 62.8% | 25.7% | 15.2% | 59.1% |
| Llama 3.2 3B | RAG | sem abstenção | 99.7% | 56.8% | 56.7% | 43.0% | 0.3% |
| | | log-prob | 66.1% | 63.1% | 41.7% | 24.4% | 33.9% |
| | | entropia semântica | 79.3% | 60.6% | 48.0% | 31.2% | 20.7% |
| | | entropia semântica (pesada) | 74.5% | 60.2% | 44.9% | 29.7% | 25.5% |
| | | dispersão (embeddings) | 66.1% | 62.7% | 41.5% | 24.7% | 33.9% |
| | | combinado (LR) | 69.6% | 62.6% | 43.6% | 26.0% | 30.4% |
| Llama 3.2 3B | GraphRAG | sem abstenção | 99.7% | 60.5% | 60.4% | 39.4% | 0.3% |
| | | log-prob | 38.3% | 74.7% | 28.6% | 9.7% | 61.7% |
| | | entropia semântica | 61.9% | 67.4% | 41.7% | 20.2% | 38.1% |
| | | entropia semântica (pesada) | 61.4% | 67.1% | 41.2% | 20.2% | 38.6% |
| | | dispersão (embeddings) | 89.5% | 63.3% | 56.7% | 32.8% | 10.5% |
| | | combinado (LR) | 52.2% | 71.9% | 37.5% | 14.7% | 47.8% |
| | | 1 − GPC | 50.7% | 59.1% | 29.9% | 20.7% | 49.3% |
| | | híbrido SE + GPC (LR) | 52.8% | 70.6% | 37.3% | 15.5% | 47.2% |
| | | combinado + GPC (LR) | 55.4% | 67.3% | 37.3% | 18.1% | 44.6% |

## Cobertura alvo 80% (limiar da calibração)

| Modelo | Setup | Sinal | Cobertura | Accuracy nas respondidas | Accuracy (todas) | Alucinação | Abstenção |
|---|---|---|---|---|---|---|---|
| Llama 3.2 3B | zero-shot | sem abstenção | 100.0% | 53.5% | 53.5% | 46.5% | 0.0% |
| | | log-prob | 81.9% | 56.7% | 46.5% | 35.4% | 18.1% |
| | | entropia semântica | 84.5% | 55.6% | 47.0% | 37.5% | 15.5% |
| | | entropia semântica (pesada) | 83.5% | 55.7% | 46.5% | 37.0% | 16.5% |
| | | dispersão (embeddings) | 81.1% | 58.6% | 47.5% | 33.6% | 18.9% |
| | | combinado (LR) | 83.2% | 58.7% | 48.8% | 34.4% | 16.8% |
| Llama 3.2 3B | few-shot | sem abstenção | 100.0% | 46.7% | 46.7% | 53.3% | 0.0% |
| | | log-prob | 87.4% | 48.3% | 42.3% | 45.1% | 12.6% |
| | | entropia semântica | 81.9% | 51.9% | 42.5% | 39.4% | 18.1% |
| | | entropia semântica (pesada) | 81.4% | 52.3% | 42.5% | 38.8% | 18.6% |
| | | dispersão (embeddings) | 82.4% | 51.0% | 42.0% | 40.4% | 17.6% |
| | | combinado (LR) | 79.8% | 52.0% | 41.5% | 38.3% | 20.2% |
| Llama 3.2 3B | RAG | sem abstenção | 99.7% | 56.8% | 56.7% | 43.0% | 0.3% |
| | | log-prob | 80.3% | 58.8% | 47.2% | 33.1% | 19.7% |
| | | entropia semântica | 78.7% | 60.7% | 47.8% | 31.0% | 21.3% |
| | | entropia semântica (pesada) | 76.9% | 60.8% | 46.7% | 30.2% | 23.1% |
| | | dispersão (embeddings) | 77.4% | 62.0% | 48.0% | 29.4% | 22.6% |
| | | combinado (LR) | 77.4% | 61.7% | 47.8% | 29.7% | 22.6% |
| Llama 3.2 3B | GraphRAG | sem abstenção | 99.7% | 60.5% | 60.4% | 39.4% | 0.3% |
| | | log-prob | 80.8% | 64.9% | 52.5% | 28.3% | 19.2% |
| | | entropia semântica | 77.4% | 64.4% | 49.9% | 27.6% | 22.6% |
| | | entropia semântica (pesada) | 75.9% | 65.1% | 49.3% | 26.5% | 24.1% |
| | | dispersão (embeddings) | 79.0% | 65.1% | 51.4% | 27.6% | 21.0% |
| | | combinado (LR) | 80.1% | 65.6% | 52.5% | 27.6% | 19.9% |
| | | 1 − GPC | 81.4% | 59.7% | 48.6% | 32.8% | 18.6% |
| | | híbrido SE + GPC (LR) | 79.3% | 62.6% | 49.6% | 29.7% | 20.7% |
| | | combinado + GPC (LR) | 78.5% | 65.6% | 51.4% | 27.0% | 21.5% |

## Cobertura alvo 60% (limiar da calibração)

| Modelo | Setup | Sinal | Cobertura | Accuracy nas respondidas | Accuracy (todas) | Alucinação | Abstenção |
|---|---|---|---|---|---|---|---|
| Llama 3.2 3B | zero-shot | sem abstenção | 100.0% | 53.5% | 53.5% | 46.5% | 0.0% |
| | | log-prob | 64.3% | 57.6% | 37.0% | 27.3% | 35.7% |
| | | entropia semântica | 59.3% | 57.5% | 34.1% | 25.2% | 40.7% |
| | | entropia semântica (pesada) | 59.3% | 57.5% | 34.1% | 25.2% | 40.7% |
| | | dispersão (embeddings) | 63.8% | 63.0% | 40.2% | 23.6% | 36.2% |
| | | combinado (LR) | 61.2% | 61.4% | 37.5% | 23.6% | 38.8% |
| Llama 3.2 3B | few-shot | sem abstenção | 100.0% | 46.7% | 46.7% | 53.3% | 0.0% |
| | | log-prob | 65.6% | 51.2% | 33.6% | 32.0% | 34.4% |
| | | entropia semântica | 60.4% | 56.1% | 33.9% | 26.5% | 39.6% |
| | | entropia semântica (pesada) | 59.8% | 56.1% | 33.6% | 26.2% | 40.2% |
| | | dispersão (embeddings) | 64.8% | 55.5% | 36.0% | 28.9% | 35.2% |
| | | combinado (LR) | 61.2% | 56.7% | 34.6% | 26.5% | 38.8% |
| Llama 3.2 3B | RAG | sem abstenção | 99.7% | 56.8% | 56.7% | 43.0% | 0.3% |
| | | log-prob | 57.7% | 65.0% | 37.5% | 20.2% | 42.3% |
| | | entropia semântica | 55.9% | 63.4% | 35.4% | 20.5% | 44.1% |
| | | entropia semântica (pesada) | 56.7% | 63.4% | 36.0% | 20.7% | 43.3% |
| | | dispersão (embeddings) | 55.9% | 63.4% | 35.4% | 20.5% | 44.1% |
| | | combinado (LR) | 56.4% | 64.2% | 36.2% | 20.2% | 43.6% |
| Llama 3.2 3B | GraphRAG | sem abstenção | 99.7% | 60.5% | 60.4% | 39.4% | 0.3% |
| | | log-prob | 57.7% | 69.1% | 39.9% | 17.8% | 42.3% |
| | | entropia semântica | 59.8% | 68.4% | 40.9% | 18.9% | 40.2% |
| | | entropia semântica (pesada) | 58.8% | 68.8% | 40.4% | 18.4% | 41.2% |
| | | dispersão (embeddings) | 66.4% | 66.4% | 44.1% | 22.3% | 33.6% |
| | | combinado (LR) | 57.2% | 71.6% | 40.9% | 16.3% | 42.8% |
| | | 1 − GPC | 60.9% | 58.2% | 35.4% | 25.5% | 39.1% |
| | | híbrido SE + GPC (LR) | 55.1% | 70.0% | 38.6% | 16.5% | 44.9% |
| | | combinado + GPC (LR) | 55.4% | 67.3% | 37.3% | 18.1% | 44.6% |

## Tarefa 4.3 / RQ3: o GPC acrescenta à entropia semântica? (GraphRAG; bootstrap emparelhado)

| Modelo | Sinal | AUROC | vs entropia semântica (pesada) | vs log-prob | pesos da LR (calibração) |
|---|---|---|---|---|---|
| Llama 3.2 3B | 1 − GPC | 0.484 | -0.173, p = 0.000 | -0.175, p = 0.000 | — |
| Llama 3.2 3B | híbrido SE + GPC (LR) | 0.600 | -0.057, p = 0.002 | -0.059, p = 0.041 | {'se_weighted': 0.473, 'gpc': 0.433} |
| Llama 3.2 3B | combinado + GPC (LR) | 0.634 | -0.023, p = 0.303 | -0.025, p = 0.177 | {'neg_logprob': 0.454, 'se_weighted': 0.201, 'emb_dispersion': 0.101, 'gpc': 0.406} |

## AUROC por tipo de pergunta

| Modelo | Setup | Sinal | Complex Reasoning | Contextual Summarize | Fact Retrieval |
|---|---|---|---|---|---|
| Llama 3.2 3B | zero-shot | log-prob | 0.577 | 0.719 | 0.557 |
| Llama 3.2 3B | zero-shot | entropia semântica (pesada) | 0.508 | 0.818 | 0.572 |
| Llama 3.2 3B | zero-shot | combinado (LR) | 0.640 | 0.865 | 0.616 |
| Llama 3.2 3B | few-shot | log-prob | 0.635 | 0.542 | 0.574 |
| Llama 3.2 3B | few-shot | entropia semântica (pesada) | 0.697 | 0.614 | 0.681 |
| Llama 3.2 3B | few-shot | combinado (LR) | 0.747 | 0.628 | 0.689 |
| Llama 3.2 3B | RAG | log-prob | 0.578 | 0.599 | 0.613 |
| Llama 3.2 3B | RAG | entropia semântica (pesada) | 0.490 | 0.646 | 0.634 |
| Llama 3.2 3B | RAG | combinado (LR) | 0.584 | 0.653 | 0.655 |
| Llama 3.2 3B | GraphRAG | log-prob | 0.679 | 0.608 | 0.635 |
| Llama 3.2 3B | GraphRAG | entropia semântica (pesada) | 0.569 | 0.511 | 0.696 |
| Llama 3.2 3B | GraphRAG | combinado (LR) | 0.680 | 0.578 | 0.683 |
| Llama 3.2 3B | GraphRAG | 1 − GPC | 0.423 | 0.296 | 0.526 |
| Llama 3.2 3B | GraphRAG | híbrido SE + GPC (LR) | 0.515 | 0.391 | 0.636 |
