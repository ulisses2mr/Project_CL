# Fase 4: alucinação por afirmações (gerado por `graphrag_bench/claim_analysis.py`)

Llama 3.2 3B, 381 perguntas de teste. Política de abstenção: a mesma de `results_phase4.md` (sinal combinado).

- **Erro:** resposta dada e não correta (o que antes se chamava alucinação; inclui respostas incompletas).
- **Alucinação:** resposta errada com ≥ 1 afirmação sem apoio no corpus.
- **Algo sem apoio:** resposta, certa ou errada, com ≥ 1 afirmação sem apoio. É um limite superior: sem apoio não quer dizer falso.
- **Algo contradito:** só auxiliar. Ver a validação do verificador: o NLI marca afirmações verdadeiras sem apoio quase tantas vezes como as falsas plausíveis.

## Antes e depois da abstenção

| Setup | Medida | Antes (todas) | Depois (todas) | Antes (respondidas) | Depois (respondidas) | Nas abstidas | Respondidas − abstidas (pontos, IC 95%) |
|---|---|---|---|---|---|---|---|
| zero-shot | erro | 46.5% | 19.9% | 46.5% | 37.6% | 56.4% | -18.8 [-28.6, -9.3], p = 0.000 |
| zero-shot | **alucinação** | 40.4% | 16.5% | 40.4% | 31.2% | 50.8% | -19.6 [-29.2, -9.9], p = 0.002 |
| zero-shot | algo sem apoio | 79.3% | 38.1% | 79.3% | 71.8% | 87.7% | -15.9 [-23.7, -7.8], p = 0.000 |
| zero-shot | algo contradito (auxiliar) | 15.2% | 6.0% | 15.2% | 11.4% | 19.6% | -8.2 [-15.2, -1.0], p = 0.028 |
| few-shot | erro | 53.3% | 15.2% | 53.3% | 37.2% | 64.4% | -27.3 [-37.8, -17.1], p = 0.000 |
| few-shot | **alucinação** | 42.3% | 8.9% | 42.3% | 21.8% | 56.4% | -34.6 [-43.8, -25.1], p = 0.000 |
| few-shot | algo sem apoio | 67.2% | 18.4% | 67.2% | 44.9% | 82.7% | -37.8 [-46.6, -28.5], p = 0.000 |
| few-shot | algo contradito (auxiliar) | 12.9% | 3.9% | 12.9% | 9.6% | 15.1% | -5.5 [-12.0, +1.2], p = 0.105 |
| RAG | erro | 43.0% | 26.0% | 43.2% | 37.4% | 56.5% | -19.2 [-29.2, -8.4], p = 0.000 |
| RAG | **alucinação** | 17.8% | 8.4% | 17.9% | 12.1% | 31.3% | -19.2 [-29.0, -9.9], p = 0.000 |
| RAG | algo sem apoio | 32.3% | 16.5% | 32.4% | 23.8% | 52.2% | -28.4 [-38.4, -17.7], p = 0.000 |
| RAG | algo contradito (auxiliar) | 6.0% | 2.9% | 6.1% | 4.2% | 10.4% | -6.3 [-12.5, -0.8], p = 0.023 |
| GraphRAG | erro | 39.4% | 14.7% | 39.5% | 28.1% | 51.9% | -23.8 [-33.7, -14.1], p = 0.000 |
| GraphRAG | **alucinação** | 19.7% | 4.7% | 19.7% | 9.0% | 31.5% | -22.4 [-30.2, -14.4], p = 0.000 |
| GraphRAG | algo sem apoio | 35.7% | 10.8% | 35.8% | 20.6% | 52.5% | -31.9 [-41.1, -22.7], p = 0.000 |
| GraphRAG | algo contradito (auxiliar) | 6.3% | 2.4% | 6.3% | 4.5% | 8.3% | -3.8 [-8.6, +1.0], p = 0.126 |

Abstenção: zero-shot 47.0%, few-shot 59.1%, RAG 30.4%, GraphRAG 47.8%.

## Afirmações (sem abstenção)

| Setup | Afirmações por resposta | Apoiadas | Contraditas | Não verificáveis |
|---|---|---|---|---|
| zero-shot | 1.27 | 26.8% | 12.0% | 61.2% |
| few-shot | 1.05 | 34.4% | 12.5% | 53.1% |
| RAG | 1.11 | 69.7% | 6.1% | 24.1% |
| GraphRAG | 1.10 | 65.9% | 6.0% | 28.2% |

## De que são feitos os erros

| Setup | Erradas: algo sem apoio (alucinação) | Erradas: tudo apoiado (incompletas ou ao lado) | Certas: algo sem apoio |
|---|---|---|---|
| zero-shot | 87.0% | 13.0% | 72.5% |
| few-shot | 79.3% | 20.7% | 53.4% |
| RAG | 41.5% | 58.5% | 25.5% |
| GraphRAG | 50.0% | 50.0% | 26.5% |

## Que sinal prevê cada medida? (AUROC, IC 95%)

O combinado é treinado na calibração para cada medida.

| Setup | Medida | log-prob | entropia semântica (pesada) | dispersão (embeddings) | combinado (LR) |
|---|---|---|---|---|---|
| zero-shot | erro | 0.602 [0.55, 0.66] | 0.591 [0.53, 0.65] | 0.653 [0.60, 0.71] | 0.660 [0.61, 0.71] |
| zero-shot | **alucinação** | 0.623 [0.57, 0.68] | 0.597 [0.54, 0.65] | 0.658 [0.60, 0.71] | 0.672 [0.61, 0.72] |
| zero-shot | algo sem apoio | 0.671 [0.60, 0.74] | 0.634 [0.56, 0.70] | 0.584 [0.51, 0.65] | 0.699 [0.63, 0.76] |
| zero-shot | algo contradito (auxiliar) | 0.531 [0.45, 0.60] | 0.608 [0.52, 0.69] | 0.537 [0.46, 0.61] | 0.464 [0.38, 0.54] |
| few-shot | erro | 0.615 [0.56, 0.67] | 0.690 [0.64, 0.74] | 0.684 [0.63, 0.74] | 0.706 [0.65, 0.76] |
| few-shot | **alucinação** | 0.688 [0.64, 0.74] | 0.732 [0.68, 0.78] | 0.681 [0.63, 0.73] | 0.745 [0.70, 0.79] |
| few-shot | algo sem apoio | 0.786 [0.74, 0.84] | 0.745 [0.69, 0.80] | 0.660 [0.60, 0.72] | 0.796 [0.75, 0.84] |
| few-shot | algo contradito (auxiliar) | 0.551 [0.47, 0.63] | 0.558 [0.47, 0.64] | 0.577 [0.50, 0.66] | 0.573 [0.49, 0.66] |
| RAG | erro | 0.630 [0.57, 0.69] | 0.618 [0.56, 0.67] | 0.616 [0.56, 0.67] | 0.652 [0.60, 0.71] |
| RAG | **alucinação** | 0.737 [0.67, 0.80] | 0.683 [0.62, 0.75] | 0.621 [0.55, 0.69] | 0.745 [0.69, 0.81] |
| RAG | algo sem apoio | 0.766 [0.72, 0.82] | 0.696 [0.64, 0.75] | 0.613 [0.55, 0.67] | 0.756 [0.71, 0.81] |
| RAG | algo contradito (auxiliar) | 0.770 [0.66, 0.87] | 0.615 [0.50, 0.74] | 0.621 [0.50, 0.74] | 0.743 [0.64, 0.84] |
| GraphRAG | erro | 0.659 [0.61, 0.71] | 0.657 [0.60, 0.71] | 0.619 [0.56, 0.68] | 0.683 [0.63, 0.74] |
| GraphRAG | **alucinação** | 0.757 [0.70, 0.81] | 0.711 [0.65, 0.77] | 0.655 [0.58, 0.72] | 0.730 [0.67, 0.79] |
| GraphRAG | algo sem apoio | 0.758 [0.71, 0.81] | 0.717 [0.66, 0.77] | 0.654 [0.60, 0.71] | 0.747 [0.70, 0.79] |
| GraphRAG | algo contradito (auxiliar) | 0.614 [0.51, 0.72] | 0.561 [0.44, 0.68] | 0.535 [0.41, 0.65] | 0.586 [0.48, 0.69] |

## Diferença entre setups (pontos, sem abstenção, bootstrap emparelhado)

| Comparação | erro | **alucinação** | algo sem apoio | algo contradito (auxiliar) |
|---|---|---|---|---|
| GraphRAG − RAG | -3.7 [-8.4, +0.8], p = 0.127 | +1.8 [-2.1, +6.0], p = 0.394 | +3.4 [-1.3, +8.1], p = 0.172 | +0.3 [-2.4, +2.9], p = 0.896 |
| GraphRAG − zero-shot | -7.1 [-12.6, -1.6], p = 0.016 | -20.7 [-26.2, -15.0], p = 0.000 | -43.6 [-49.1, -38.1], p = 0.000 | -8.9 [-13.1, -5.0], p = 0.000 |
| RAG − zero-shot | -3.4 [-8.9, +2.4], p = 0.259 | -22.6 [-27.8, -17.3], p = 0.000 | -47.0 [-52.5, -41.7], p = 0.000 | -9.2 [-13.4, -5.2], p = 0.000 |
| few-shot − zero-shot | +6.8 [+2.6, +11.5], p = 0.003 | +1.8 [-2.6, +6.6], p = 0.472 | -12.1 [-16.8, -7.6], p = 0.000 | -2.4 [-6.8, +1.8], p = 0.276 |

## Validação do verificador

Afirmações de verdade conhecida, de 100 perguntas `dev` que não foram usadas para escolher os modelos nem o limiar.

| Tipo | Verdade | n | Apoiadas | Contraditas | Não verificáveis |
|---|---|---|---|---|---|
| evidence | verdadeira | 238 | 93.7% | 0.8% | 5.5% |
| paraphrase | verdadeira | 106 | 65.1% | 5.7% | 29.2% |
| wrong | falsa | 102 | 26.5% | 14.7% | 58.8% |
| contradiction | falsa | 102 | 13.7% | 73.5% | 12.7% |

AUROC do apoio (verdadeira vs falsa): 0.914; só grafo 0.855; só pesquisa densa 0.903.

## Sensibilidade aos limiares (sem abstenção)

Cada célula: alucinação / algo sem apoio.

| P(apoio) ≥ | P(contradição) ≥ | zero-shot | few-shot | RAG | GraphRAG |
|---|---|---|---|---|---|
| 0.1 | 0.5 | 29.7% / 54.1% | 29.1% / 43.8% | 7.6% / 13.1% | 8.1% / 16.3% |
| 0.2 | 0.5 | 40.4% / 79.3% | 42.3% / 67.2% | 17.8% / 32.3% | 19.7% / 35.7% |
| 0.3 | 0.5 | 44.1% / 88.5% | 46.7% / 76.4% | 24.1% / 44.4% | 24.1% / 45.7% |
| 0.5 | 0.5 | 45.1% / 95.3% | 49.9% / 83.7% | 28.9% / 57.0% | 29.9% / 58.8% |
| 0.2 | 0.9 | 40.4% / 79.3% | 42.3% / 67.2% | 17.8% / 32.3% | 19.7% / 35.7% |

## GPC só com entidades que estão na pergunta (RQ3)

O GPC usa as entidades listadas pelo LLM, mas só 14.5% aparecem na pergunta; em 29.2% das perguntas não aparece nenhuma. AUROC para prever erros: GPC original 0.484 [0.43, 0.54]; só com entidades da pergunta 0.508 [0.46, 0.56].
