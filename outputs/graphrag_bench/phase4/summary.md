# GraphRAG-Bench (medicina): Fase 4 — abstenção com incerteza (Llama 3.2 3B)

381 perguntas de teste (sem Creative Generation) · as mesmas respostas greedy das Fases 1, 2 e 3 + 10 respostas amostradas por pergunta (temperatura 0.7) · limiar de abstenção escolhido no split de calibração (189 perguntas) e aplicado ao teste · correção pela métrica de veracidade das Fases 1–2 · alucinação por afirmações, verificadas no corpus · Mac (MPS)

## Llama 3.2 3B: antes e depois da Fase 4 (381 perguntas do teste)

| Fase | Setup | | Antes (sem abstenção) | Depois (com abstenção) |
|---|---|---|---|---|
| Fase 1 | Zero-shot | Accuracy | 53.5% | 62.4% |
| | | Erro | 46.5% | 19.9% |
| | | **Alucinação** | **40.4%** | **16.5%** |
| | | Abstenção | 0.0% | 47.0% |
| Fase 1 | Few-shot | Accuracy | 46.7% | 62.8% |
| | | Erro | 53.3% | 15.2% |
| | | **Alucinação** | **42.3%** | **8.9%** |
| | | Abstenção | 0.0% | 59.1% |
| Fase 2 | RAG | Accuracy | 56.8% | 62.6% |
| | | Erro | 43.0% | 26.0% |
| | | **Alucinação** | **17.8%** | **8.4%** |
| | | Abstenção | 0.3% | 30.4% |
| Fase 3 | GraphRAG | Accuracy | 60.5% | 71.9% |
| | | Erro | 39.4% | 14.7% |
| | | **Alucinação** | **19.7%** | **4.7%** |
| | | Abstenção | 0.3% | 47.8% |

- **Accuracy** = respostas certas ÷ perguntas respondidas. As outras medidas são ÷ 381 e um "não sei" não conta como erro nem como alucinação.
- **Erro** = resposta dada e não correta. Era a medida a que antes chamávamos alucinação, mas também conta respostas verdadeiras e incompletas.
- **Alucinação** = resposta errada **e** com pelo menos uma afirmação sem apoio no corpus médico. O resto dos erros (todas as afirmações apoiadas) são respostas incompletas ou ao lado.
- **GraphRAG:** a variante híbrida da Fase 3 (excertos do RAG + factos do grafo), escolhida na calibração entre as 3 variantes (ver `../phase3/primary_variant.json`).
- **Depois:** sinal combinado (log-prob + entropia semântica + dispersão dos embeddings, regressão logística treinada na calibração); o modelo abstém-se quando, segundo o sinal, errar é mais provável do que acertar. O limiar τ é escolhido no split de calibração e aplicado ao teste. A política não mudou com a nova medida: as respostas dadas são as mesmas.

## Alucinação por afirmações (`claim_support.py`, tabelas em `results_claims.md`)

Cada resposta é dividida em afirmações. Para cada uma procuram-se até 6 excertos do corpus (3 pelo grafo, 3 por pesquisa densa MedCPT) e o MiniCheck-RoBERTa-large decide se algum a apoia. Não usa a resposta de referência e o corpus é o mesmo para todos os setups; o contexto que cada setup recebeu não conta.

- **Com contexto, os erros mudam de natureza.** No zero-shot 87% das respostas erradas têm algo sem apoio; no RAG são 42% e no GraphRAG 50%. As restantes só dizem coisas apoiadas pelo corpus, mas são incompletas ou ao lado.
- **O RAG reduz a alucinação para menos de metade face ao zero-shot** (40.4% → 17.8%, p < 0.001), embora a redução do erro não seja significativa (p = 0.26). **O GraphRAG não alucina menos do que o RAG** (19.7% vs 17.8%, diferença não significativa).
- **A abstenção acerta no alvo:** entre as perguntas respondidas a alucinação também desce (zero-shot 40.4% → 31.2%, few-shot 42.3% → 21.8%, RAG 17.9% → 12.1%, GraphRAG 19.7% → 9.0%), e é 19 a 35 pontos mais frequente nas perguntas deixadas sem resposta (p ≤ 0.002).
- **A incerteza prevê melhor a alucinação do que o erro** no few-shot, no RAG e no GraphRAG (AUROC do combinado 0.73–0.75, contra 0.65–0.71); no zero-shot é igual (0.67 vs 0.66).

**Validação do verificador** (100 perguntas `dev` que não serviram para escolher modelos nem limiar): reconhece como apoiadas 94% das frases de evidência do dataset e 65% das paráfrases verdadeiras; deixa passar como apoiadas 27% das respostas erradas e 14% das contradições. AUROC 0.91. O NLI DeBERTa em excertos inteiros, testado primeiro, ficou em 0.78 nas 70 perguntas de desenho, contra 0.90 do MiniCheck.

**Cuidados**
- **Sem apoio não quer dizer falso.** Na leitura de uma amostra ainda aparecem afirmações verdadeiras marcadas, sobretudo frases longas com vários factos. Por isso 27% (RAG, GraphRAG) a 73% (zero-shot) das respostas *certas* também têm algo sem apoio, e a medida exige que a resposta esteja errada.
- **O nível depende do limiar, a ordem não:** com P(apoio) ≥ 0.1 a 0.5 a alucinação vai de 30% a 45% no zero-shot e de 8% a 29% no RAG; RAG e GraphRAG ficam sempre bem abaixo do zero-shot e do few-shot.
- **O corpus é o mesmo que alimenta o RAG e o GraphRAG**, o que os favorece: uma resposta que copia um excerto fica apoiada.
- **"Contradito pelo corpus" é só auxiliar.** O NLI apanha 74% das contradições diretas, mas marca afirmações verdadeiras sem apoio quase tantas vezes como as falsas plausíveis (16% das paráfrases sem apoio vs 20% das respostas erradas sem apoio).
- **A definição final (errada e sem apoio) foi fixada depois de ler respostas do teste**, quando se viu que o rótulo "contradito" não era fiável. Os modelos e o limiar foram escolhidos só em `dev`.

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

**Não.** O GPC usa as entidades listadas pelo LLM ("mencionadas ou necessárias"), e só 14.5% aparecem mesmo na pergunta. Recalculado só com essas, continua ao nível do acaso (0.508 [0.46, 0.56]), por isso a conclusão não depende das entidades inventadas. O GPC sozinho está ao nível do acaso (0.48); juntá-lo à entropia semântica piora o AUROC no teste (0.657 → 0.600), apesar de a regressão lhe dar peso na calibração (sobreajuste a 189 perguntas). No híbrido o modelo também lê os excertos do RAG, por isso a completude do caminho no grafo pouco diz sobre se a resposta está certa.

## Em resumo

- **A abstenção corta a alucinação para menos de metade** nos 4 setups (40.4% → 16.5%, 42.3% → 8.9%, 17.8% → 8.4%, 19.7% → 4.7%) e o erro também desce (46.5% → 19.9%, 53.3% → 15.2%, 43.0% → 26.0%, 39.4% → 14.7%). A accuracy nas respondidas sobe para ~62–63% (72% no GraphRAG). O preço é deixar 30–59% das perguntas sem resposta.
- **O GraphRAG com abstenção é o melhor ponto final:** 71.9% de accuracy nas respondidas, 14.7% de erro e 4.7% de alucinação, abstendo-se em 47.8%. O RAG é o que menos se abstém (30.4%).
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
- `claims/*.jsonl` — afirmações de cada resposta, excertos usados e probabilidades; `claims/control.jsonl` — validação do verificador. `results_claims.md` e `claim_results.json` — a Fase 4 com a medida por afirmações.
- `figures/accuracy_coverage.png` — curvas accuracy vs cobertura.
- `rationales_llama_3b_calibration.jsonl`, `retrieval_medcpt_calibration.jsonl` — query e excertos do RAG para a calibração.
- Código: `graphrag_bench/phases.py --samples 10`, `graphrag_bench/generation.py`, `graphrag_bench/uncertainty.py`, `graphrag_bench/abstention.py`, `graphrag_bench/claim_support.py`, `graphrag_bench/claim_analysis.py`.
