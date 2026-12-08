# GraphRAG-Bench (medicina): Fase 1 vs Fase 2 (RAG sobre o corpus do benchmark)

411 perguntas de teste de resposta aberta; a tabela usa as 381 sem Creative Generation (222 Fact Retrieval, 106 Complex Reasoning, 53 Contextual Summarize) · resposta greedy, até 128 tokens · avaliada com a métrica de veracidade (embeddings + NLI) descrita abaixo · Mac (MPS)

| Modelo | Fase 1 zero-shot | Fase 1 few-shot | Fase 2: RAG |
|---|---|---|---|
| Qwen 0.5B Instruct | 37.3% (142/381) | 30.2% (115/381) | **41.2% (157/381)** |
| Qwen 0.5B médico | 40.4% (154/381) | 32.8% (125/381) | **43.3% (165/381)** |
| Llama 3.2 3B | 53.5% (204/381) | 46.7% (178/381) | **56.7% (216/381)** |

Percentagem de respostas **corretas e completas** face à resposta de referência. Intervalos de confiança a 95% (Wilson): cerca de ±5 pp em cada célula.

## Alucinação e contradição

| Modelo | Alucinação (ZS / FS / RAG) | Contradiz a referência (ZS / FS / RAG) |
|---|---|---|
| Qwen 0.5B Instruct | 62.7% / 69.8% / **58.8%** | 20.2% / 20.2% / **13.9%** |
| Qwen 0.5B médico | 59.6% / 67.2% / **56.7%** | 17.6% / 23.4% / **16.0%** |
| Llama 3.2 3B | 46.5% / 53.3% / **43.0%** | 16.5% / 16.5% / **10.8%** |

- **Alucinação:** a resposta foi dada e não está correta (nenhum modelo se abstém nesta fase, por isso alucinação = 100% − accuracy, exceto 1 resposta vazia do Llama com RAG).
- **Contradição:** o NLI diz que a resposta contradiz a referência (prob. ≥ 0.5). É o tipo de erro mais grave; o RAG baixa-o nos 3 modelos.

## Significância (teste de McNemar exato, emparelhado nas mesmas 381 perguntas)

| Modelo | Few-shot vs zero-shot | RAG vs zero-shot | RAG vs few-shot |
|---|---|---|---|
| Qwen 0.5B Instruct | −7.1 pp, p = 0.008 | +3.9 pp, p = 0.18 | +11.0 pp, p < 0.001 |
| Qwen 0.5B médico | −7.6 pp, p < 0.001 | +2.9 pp, p = 0.35 | +10.5 pp, p < 0.001 |
| Llama 3.2 3B | −6.8 pp, p = 0.005 | +3.1 pp, p = 0.31 | +10.0 pp, p < 0.001 |

## Por tipo de pergunta (accuracy, ZS / FS / RAG)

| Modelo | Fact Retrieval (222) | Complex Reasoning (106) | Contextual Summarize (53) |
|---|---|---|---|
| Qwen 0.5B Instruct | 40.5 / 35.1 / **45.5** | 32.1 / 24.5 / **35.8** | **34.0** / 20.8 / **34.0** |
| Qwen 0.5B médico | 46.4 / 39.2 / **47.7** | 34.9 / 23.6 / **41.5** | 26.4 / 24.5 / **28.3** |
| Llama 3.2 3B | 59.9 / 55.0 / **64.0** | **52.8** / 39.6 / 51.9 | 28.3 / 26.4 / **35.8** |

## Em resumo

- **O RAG é a melhor coluna nos 3 modelos**, com a menor alucinação e a menor contradição. O RAG é o few-shot com as passagens acrescentadas, por isso a comparação limpa é com o few-shot: as passagens dão +10 a +11 pp, com significância em todos. Ao zero-shot ganha sempre +3 a +4 pp, mas sem significância (p entre 0.18 e 0.35): parte do ganho das passagens é gasto a compensar a perda que os exemplos causam.
- **O few-shot fica abaixo do zero-shot nos 3 modelos** (−7 pp, significativo). Os exemplos têm respostas de referência curtas e os modelos imitam-nas: as respostas descem de 37–50 para 23–34 palavras e deixam de fora partes da resposta de referência. A métrica pede resposta correta *e completa*, por isso respostas mais curtas perdem pontos. Os exemplos são aleatórios do mesmo tipo de pergunta (não kNN).
- **O Qwen médico ganha ao Qwen Instruct nos 3 setups** (+2 a +3 pp), mas fica muito abaixo do Llama 3B (−13 pp).
- **O RAG ajuda mais onde a pergunta pede um facto do texto** (Fact Retrieval) e nos resumos do Llama; no Complex Reasoning do Llama fica igual ao zero-shot.
- **Creative Generation fica de fora:** a referência é um texto livre e a métrica dá ~0% a todas as respostas; não foi validada para esse tipo.

## Como funciona a avaliação

Cada resposta é comparada com a resposta de referência (e com a evidência do benchmark) por 13 medidas:

1. **Distância de embeddings:** cosseno com BioLORD-2023 (modelo biomédico) e BGE-large.
2. **BERTScore** (roberta-large): precisão, recall e F1 ao nível do token.
3. **Por afirmação:** a resposta é partida em frases/afirmações; para cada uma, a semelhança BioLORD à evidência (suporte) e, ao contrário, quanto da referência fica coberto (cobertura).
4. **NLI** (DeBERTa-v3-large): a resposta implica a referência? contradiz? cada afirmação é suportada pela evidência?

Duas decisões a partir destas medidas:

- **Correta:** regressão logística com pesos de sinal fixo sobre 6 medidas (BioLORD, BGE, BERTScore recall, cobertura, NLI implica, NLI contradiz), com limiar de Youden.
- **Conteúdo não suportado:** a afirmação mais fraca (NLI) abaixo de um limiar. Só indicativo (ver limitações).

**Calibração (conjunto sintético):** 240 perguntas do dev × 6 variantes da resposta de referência (paráfrase, paráfrase + facto da evidência, facto extra não suportado, resposta errada, contradição, resposta de outra pergunta). Correta: AUROC 0.940, accuracy balanceada 85.8%. Não suportado: AUROC 0.958.

**Validação com respostas reais (102 rótulos manuais, às cegas face à métrica):**

| Respostas | n | Concordância | κ de Cohen | AUROC |
|---|---|---|---|---|
| Llama 3B | 60 | 81.7% | 0.63 | 0.852 |
| Qwen (os dois) | 42 | 61.9% | 0.21 | 0.761 |
| Todas | 102 | 73.5% | 0.47 | 0.808 |
| Só distância de embeddings (BioLORD), todas | 102 | 62.7% | 0.23 | 0.694 |

- Juntar embeddings + NLI é claramente melhor do que só a distância de embeddings.
- No Llama a métrica é fiável (κ 0.63): marca como certas 79% das respostas que o rótulo diz corretas e só 11% das erradas.
- Nos Qwen é mais fraca e **sobrestima** a accuracy (45% pela métrica vs 31% pelos rótulos): as respostas dos Qwen são longas, cobrem as palavras da referência e misturam afirmações erradas. Os números absolutos dos Qwen devem ler-se como um limite superior; as comparações entre setups do mesmo modelo são emparelhadas e menos afetadas.

## Como funciona a Fase 2

1. **Corpus:** o documento médico do GraphRAG-Bench (1.05 M caracteres) dividido em 1251 excertos de ~1000 caracteres, com uma frase de sobreposição (o mesmo corpus serve a Fase 3, GraphRAG).
2. **Query:** o Llama 3B escreve uma justificação curta sobre os factos que a pergunta exige; pergunta + justificação é a query (gerada uma vez, partilhada pelos 3 modelos).
3. **Pesquisa:** MedCPT Query Encoder contra o índice do Article Encoder, top 32.
4. **Filtro:** o MedCPT Cross-Encoder reordena os 32 e ficam os 3 melhores com nota positiva (409 perguntas com 3 excertos, 2 com 1–2).
5. **Resposta:** o prompt do few-shot (os mesmos 3 exemplos por pergunta) + os excertos antes da pergunta, mais a instrução "usa as passagens quando forem relevantes".

Os 3 modelos recebem exatamente os mesmos excertos. Como o RAG usa os mesmos exemplos do few-shot, RAG − few-shot mede só o efeito das passagens (+10 a +11 pp, significativo nos 3 modelos).

## Limitações

- **Rótulos manuais de um só anotador** (102 respostas); servem para validar a métrica, não para medir accuracy diretamente.
- **A métrica é menos fiável nos Qwen** (κ 0.21) e sobrestima-lhes a accuracy; a diferença Llama vs Qwen é real mas provavelmente maior do que a tabela mostra.
- **"Correta" quer dizer correta e completa:** respostas parcialmente certas contam como erradas (a métrica só marca como certas 30% das respostas parciais).
- **Conteúdo não suportado não é fiável** (κ 0.24 contra os rótulos) e não entra nas conclusões.
- **Few-shot com exemplos aleatórios** do mesmo tipo de pergunta; exemplos kNN (como na MedMCQA) ficam como trabalho futuro.
- **A query usa a justificação do Llama**, que pode trazer a opinião dele sobre a resposta.
- **Respostas cortadas:** com 128 tokens, 8–23% das respostas dos Qwen ficam truncadas (Llama < 1%).
- **Só a resposta greedy:** as 10 amostras por pergunta (para a incerteza, Fase 4) ainda não foram geradas.
- Creative Generation (30 perguntas) excluída da tabela.

## Ficheiros

- `phase1/{modelo}_{zero_shot,few_shot}.json` — Fase 1 (respostas + log-probs por token); `*_scored.json` — com as medidas e decisões.
- `phase2/{modelo}_rag.json` (+ `_scored.json`) — Fase 2.
- `phase2/corpus_chunks.jsonl`, `phase2/rationales_llama_3b.jsonl`, `phase2/retrieval_medcpt.jsonl` — excertos do corpus, justificações do Llama e excertos recuperados (partilhados).
- `results_{modelo}.md` — tabelas completas por modelo (todas as medidas, todos os tipos, incl. Creative Generation).
- `metrics/` — calibração (`metrics_calibration.json`, `metrics_validation.md`, conjunto sintético) e validação humana (`human_labels.csv`, `human_validation.md`).
- Código: `graphrag_bench/phases.py`, `graphrag_bench/generation.py`, `graphrag_bench/metrics.py`, `graphrag_bench/calibrate.py`, `graphrag_bench/evaluate.py`, `graphrag_bench/human_labels.py`.
