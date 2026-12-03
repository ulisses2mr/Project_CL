# MedMCQA: Fase 1 vs Fase 2 (RAG manuais + StatPearls)

2000 perguntas de teste (amostra fixa, seed 42) · resposta = letra com maior probabilidade · opções numa ordem aleatória por pergunta (igual para todos os modelos e colunas) · acaso = 25% · Mac (MPS, fp16)

| Modelo | Fase 1 zero-shot | Fase 1 few-shot | Fase 2: RAG manuais + StatPearls |
|---|---|---|---|
| Qwen 0.5B Instruct | 29.6% (591/2000) | 32.3% (646/2000) | **38.4% (768/2000)** |
| Qwen 0.5B médico | 30.2% (605/2000) | 31.5% (630/2000) | **33.5% (670/2000)** |
| Llama 3.2 3B | 70.0% (1400/2000) | 72.7% (1453/2000) | **74.0% (1479/2000)** |

## Significância (teste de McNemar exato, emparelhado nas mesmas 2000 perguntas)

| Modelo | Few-shot vs zero-shot | RAG vs zero-shot | RAG vs few-shot |
|---|---|---|---|
| Qwen 0.5B Instruct | +2.8 pp, p = 0.010 | +8.8 pp, p < 0.001 | +6.1 pp, p < 0.001 |
| Qwen 0.5B médico | +1.2 pp, p = 0.19 | +3.2 pp, p = 0.001 | +2.0 pp, p = 0.069 |
| Llama 3.2 3B | +2.6 pp, p = 0.005 | +4.0 pp, p < 0.001 | +1.3 pp, p = 0.23 |

Intervalos de confiança a 95% (Wilson): cerca de ±2 pp em cada célula.

## Em resumo

- **O RAG é a melhor coluna nos 3 modelos.** Ganha ao zero-shot com significância em todos; ao few-shot com significância no Qwen Instruct, quase no Qwen médico (p = 0.069), e não no Llama (+1.3 pp).
- **Quanto menos o modelo sabe, mais ganha com as passagens:** Qwen Instruct +6.1 pp, Qwen médico +2.0 pp, Llama +1.3 pp face ao few-shot.
- **Ordem aleatória das opções:** sem ela, o Qwen Instruct respondia "A" em 91% das perguntas e o zero-shot parecia melhor do que o few-shot só por sorte da letra. Com as opções baralhadas, as respostas ficam distribuídas pelas 4 letras e o few-shot ganha ao zero-shot nos 3 modelos.
- **Com incerteza (Llama):** ficar com a resposta mais confiante entre few-shot e RAG dá 76.7% (1534/2000), acima das duas colunas sozinhas. Nos Qwen não ajuda (Instruct 38.2%, médico 33.6%).

## Como funciona a Fase 2

1. **Corpus (um índice, 342 262 excertos):** os 18 manuais médicos do MedRAG (Harrison, Robbins, Gray, Katzung, First Aid, …; 125 847 excertos) + StatPearls (9 654 artigos do NCBI, divididos por secção em excertos de até 1000 caracteres, sem secções não clínicas).
2. **Query:** o Llama 3B escreve 2–3 frases sobre os factos médicos que a pergunta exige; a pergunta + essa justificação é a query (gerada uma vez, partilhada pelos 3 modelos).
3. **Pesquisa:** MedCPT (NCBI) — Query Encoder contra o índice do Article Encoder, top 32.
4. **Filtro:** o MedCPT Cross-Encoder reordena os 32 e ficam os 3 melhores com nota positiva (1997 perguntas com 3 excertos, 3 com 1–2).
5. **Resposta:** os excertos + 3 exemplos kNN (as perguntas do dev mais parecidas, sem quase-duplicados do teste) + a pergunta com as opções na ordem aleatória.

Os 3 modelos recebem exatamente os mesmos excertos e os mesmos exemplos.

## Limitações

- A query usa a justificação do Llama, que pode trazer a opinião dele sobre a resposta; isto pode ajudar os Qwen. Numa verificação nas primeiras 500 perguntas, o Qwen Instruct também melhorava nas perguntas que o Llama errava, por isso o ganho não é só cópia do Llama.
- A Fase 2 muda duas coisas face ao few-shot da Fase 1: as passagens e os exemplos (kNN em vez de exemplos aleatórios da mesma disciplina). A diferença RAG − few-shot mede as duas juntas.
- Uma única ordem aleatória por pergunta: remove o viés da letra em média, mas acrescenta algum ruído por pergunta.
- Os manuais e o StatPearls não foram filtrados contra o MedMCQA; não há indício de fuga, mas não foi verificado.

## Ficheiros

- `phase1/{modelo}_{zero_shot,few_shot}_sample2000.json` — Fase 1.
- `phase2/{modelo}_rag_sample2000.json` — Fase 2.
- `phase2/knn_examples.jsonl`, `phase2/rationales_llama_3b.jsonl`, `phase2/retrieval_medcpt_corpus.jsonl` — exemplos kNN, justificações do Llama e excertos recuperados (partilhados).
- Código: `qwen_medmcqa/phase1_baseline.py`, `qwen_medmcqa/phase2_rag.py`, `qwen_medmcqa/retrieval.py`.
