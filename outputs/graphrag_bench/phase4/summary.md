# GraphRAG-Bench (medicina): Fase 4 — abstenção com incerteza (Llama 3.2 3B)

381 perguntas de teste (sem Creative Generation) · as mesmas respostas greedy das Fases 1, 2 e 3 + 10 respostas amostradas por pergunta (temperatura 0.7) · limiar de abstenção escolhido no split de calibração (189 perguntas) e aplicado ao teste · correção pela métrica de veracidade das Fases 1–2 · Mac (MPS)

## Llama 3.2 3B: antes e depois da Fase 4 (381 perguntas do teste)

| Fase | Setup | | Antes (sem abstenção) | Depois (com abstenção) |
|---|---|---|---|---|
| Fase 1 | Zero-shot | Accuracy | 53.5% | 62.4% |
| | | **Alucinação** | **46.5%** | **19.9%** |
| | | Abstenção | 0.0% | 47.0% |
| Fase 1 | Few-shot | Accuracy | 46.7% | 62.8% |
| | | **Alucinação** | **53.3%** | **15.2%** |
| | | Abstenção | 0.0% | 59.1% |
| Fase 2 | RAG | Accuracy | 56.8% | 62.6% |
| | | **Alucinação** | **43.0%** | **26.0%** |
| | | Abstenção | 0.3% | 30.4% |
| Fase 3 | GraphRAG | Accuracy | 60.5% | 71.9% |
| | | **Alucinação** | **39.4%** | **14.7%** |
| | | Abstenção | 0.3% | 47.8% |

- **Accuracy** = respostas certas ÷ perguntas respondidas. **Alucinação** = respostas erradas dadas ÷ 381 (um "não sei" não conta). **Abstenção** = perguntas sem resposta ÷ 381 (antes, o RAG e o GraphRAG já tinham 1 resposta vazia cada).
- **GraphRAG:** a variante híbrida da Fase 3 (excertos do RAG + factos do grafo), escolhida na calibração entre as 3 variantes (ver `../phase3/primary_variant.json`).
- **Depois:** sinal combinado (log-prob + entropia semântica + dispersão dos embeddings, regressão logística treinada na calibração); o modelo abstém-se quando, segundo o sinal, errar é mais provável do que acertar. O limiar τ é escolhido no split de calibração e aplicado ao teste.

## Que sinal deteta melhor as respostas erradas? (AUROC, IC 95% bootstrap)

| Sinal | Zero-shot | Few-shot | RAG | GraphRAG |
|---|---|---|---|---|
| log-prob (referência, sem amostras) | 0.602 [0.55, 0.66] | 0.615 [0.56, 0.67] | 0.630 [0.57, 0.69] | 0.659 [0.61, 0.71] |
| entropia semântica | 0.592 [0.53, 0.65] | 0.690 [0.64, 0.74] | 0.618 [0.56, 0.68] | 0.656 [0.60, 0.71] |
| dispersão dos embeddings (BioLORD) | 0.653 [0.60, 0.71] | 0.684 [0.63, 0.74] | 0.616 [0.56, 0.67] | 0.619 [0.56, 0.68] |
| **combinado** | **0.660** [0.61, 0.71] | **0.706** [0.65, 0.76] | **0.652** [0.60, 0.71] | **0.683** [0.63, 0.74] |

Diferença face à log-prob (bootstrap emparelhado, mesmas perguntas):

| Sinal | Zero-shot | Few-shot | RAG | GraphRAG |
|---|---|---|---|---|
| entropia semântica | −0.010, p = 0.79 | **+0.075, p < 0.001** | −0.012, p = 0.67 | −0.002, p = 0.92 |
| dispersão dos embeddings | +0.052, p = 0.15 | **+0.070, p = 0.03** | −0.014, p = 0.65 | −0.041, p = 0.19 |
| combinado | **+0.059, p = 0.02** | **+0.091, p < 0.001** | +0.022, p = 0.27 | +0.023, p = 0.07 |

A curva completa (accuracy nas respondidas vs % de perguntas respondidas) está em `figures/accuracy_coverage.png`.

## Tarefa 4.3 / RQ3: o GPC acrescenta à entropia semântica? (GraphRAG, teste)

| Sinal | AUROC | vs entropia semântica | vs log-prob |
|---|---|---|---|
| 1 − GPC (Graph Path Completeness) | 0.484 [0.43, 0.54] | −0.173, p < 0.001 | −0.175, p < 0.001 |
| híbrido entropia semântica + GPC (LR) | 0.600 [0.54, 0.66] | −0.057, p = 0.002 | −0.059, p = 0.04 |
| combinado + GPC (LR) | 0.634 [0.58, 0.69] | −0.023, p = 0.30 | −0.025, p = 0.18 |

**Não.** O GPC sozinho está ao nível do acaso (0.48); juntá-lo à entropia semântica piora o AUROC no teste (0.657 → 0.600), apesar de a regressão lhe dar peso na calibração (sobreajuste a 189 perguntas). No híbrido o modelo também lê os excertos do RAG, por isso a completude do caminho no grafo pouco diz sobre se a resposta está certa.

## Em resumo

- **A abstenção corta a alucinação para menos de metade** nos 4 setups (46.5% → 19.9%, 53.3% → 15.2%, 43.0% → 26.0%, 39.4% → 14.7%) e sobe a accuracy nas respondidas para ~62–63% (72% no GraphRAG). O preço é deixar 30–59% das perguntas sem resposta.
- **O GraphRAG é o melhor ponto de partida:** começa com a maior accuracy (60.5%) e a menor alucinação (39.4%), e com abstenção chega à menor alucinação de todas (14.7%) e à maior accuracy nas respondidas (71.9%), abstendo-se em 47.8%. O RAG é o que menos se abstém (30.4%).
- **A entropia semântica só ganha à log-prob no few-shot** (+0.075, p < 0.001). No zero-shot e no RAG empata. No RAG as amostras concordam muito mais (30% das perguntas com um só significado, contra 6% no zero-shot), por isso a variação entre amostras diz menos.
- **O sinal combinado é o melhor nos 3 setups**, com significância no zero-shot e no few-shot. Na regressão, o maior peso vai para a entropia semântica nos 3 setups.
- **Os AUROC são modestos (0.60–0.71).** A métrica exige resposta correta *e completa*; muitas respostas "erradas" são incompletas mas dadas com confiança, e isso nenhum sinal de incerteza apanha.

## Como funciona

1. **Amostras:** para cada pergunta, além da resposta greedy (a que é avaliada), 10 respostas amostradas a temperatura 0.7 com o mesmo prompt da Fase 1/2 (mesmos exemplos e mesmos excertos), até 128 tokens.
2. **Sinais de incerteza** (`graphrag_bench/uncertainty.py`):
   - **log-prob:** média dos log-probs dos tokens da resposta greedy (não precisa de amostras).
   - **entropia semântica** (Farquhar et al., 2024): as 10 amostras são agrupadas por significado (NLI DeBERTa-v3-large nos dois sentidos: equivalentes se uma implica a outra e nenhuma contradiz); entropia sobre a proporção de amostras em cada grupo. A versão "pesada" usa as probabilidades das amostras.
   - **dispersão dos embeddings:** 1 − semelhança média (BioLORD) entre as 10 amostras.
   - **combinado:** regressão logística sobre os três, treinada no split de calibração.
3. **Limiar τ:** escolhido na calibração para maximizar (certas − erradas) entre as respondidas, ou seja, abster quando errar é mais provável do que acertar. Nunca é escolhido no teste.

## Limitações

- **Só Llama 3.2 3B:** a métrica de veracidade é fiável no Llama (κ 0.63) mas não nos Qwen (κ 0.21); com rótulos ruidosos o AUROC ficaria subestimado. O código suporta os Qwen.
- **A correção vem da métrica automática**, não de rótulos humanos; erros da métrica passam para o AUROC.
- **Calibração pequena** (189 perguntas): o τ tem algum ruído. No few-shot, com accuracy abaixo de 50%, a regra "abster quando errar é mais provável" abstém-se muito (59% com o combinado; 76–87% com um só sinal).
- **GPC na variante híbrida:** o GPC foi avaliado na variante escolhida na calibração (excertos + factos); na variante só com factos do grafo poderia dizer mais, mas essa variante tem accuracy muito mais baixa (47.1% na calibração).
- **Greedy da Fase 3 pergunta a pergunta:** em lotes de 4 o MPS bloqueava em alguns prompts (memória > 20 GB); as respostas do GraphRAG foram geradas uma a uma (mesmo modelo e prompt, sem padding).
- **Amostras com otimizações de MPS** (camadas lineares em 2-D, atenção sem cópia das keys/values): a mesma conta, verificada com diferença 0.0 nos logits; as respostas greedy usam exatamente o código das Fases 1–2.

## Ficheiros

- GraphRAG: `../phase3/llama_3b_graphrag_hybrid.json` e `_calibration.json` (respostas greedy + 10 amostras, GPC por pergunta).
- `{setup}.json`, `{setup}_calibration.json` (`llama_3b_*`) — respostas greedy + 10 amostras (teste e calibração); `*_calibration_scored.json` — calibração avaliada pela métrica.
- `signals/llama_3b_{setup}_{split}.jsonl` — sinais por pergunta (incluindo os grupos de significado).
- `results_phase4.md` — todas as tabelas (por sinal, coberturas 80%/60%, AURAC, por tipo de pergunta); `abstention_results.json` — os mesmos números em JSON.
- `figures/accuracy_coverage.png` — curvas accuracy vs cobertura.
- `rationales_llama_3b_calibration.jsonl`, `retrieval_medcpt_calibration.jsonl` — query e excertos do RAG para a calibração.
- Código: `graphrag_bench/phases.py --samples 10`, `graphrag_bench/generation.py`, `graphrag_bench/uncertainty.py`, `graphrag_bench/abstention.py`.
