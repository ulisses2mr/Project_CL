# MedMCQA: Fase 3 (GraphRAG) vs Fases 1–2 — 2000 perguntas

| Modelo | Variante | Accuracy | vs zero-shot | vs few-shot | vs RAG | GPC médio | sem factos |
|---|---|---|---|---|---|---|---|
| Qwen 0.5B Instruct | GraphRAG híbrido (excertos do RAG + factos) | 36.9% (737/2000) | +7.3 pp, p = 7.17e-11 | +4.5 pp, p = 0.000265 | -1.6 pp, p = 0.0323 | 0.35 | 131 |
| Qwen 0.5B médico | GraphRAG híbrido (excertos do RAG + factos) | 33.3% (666/2000) | +3.0 pp, p = 0.00476 | +1.8 pp, p = 0.127 | -0.2 pp, p = 0.822 | 0.35 | 131 |
| Llama 3.2 3B | GraphRAG híbrido (excertos do RAG + factos) | 71.8% (1436/2000) | +1.8 pp, p = 0.114 | -0.9 pp, p = 0.445 | -2.1 pp, p = 0.00281 | 0.35 | 131 |

McNemar exato, emparelhado nas mesmas perguntas (diferença de accuracy, GraphRAG − base).

## GPC (Graph Path Completeness)

| Modelo | Variante | GPC (certas) | GPC (erradas) | AUROC do GPC para "certa" | AUROC da confiança (prob. da letra) |
|---|---|---|---|---|---|
| Qwen 0.5B Instruct | GraphRAG híbrido (excertos do RAG + factos) | 0.36 | 0.34 | 0.521 | 0.597 |
| Qwen 0.5B médico | GraphRAG híbrido (excertos do RAG + factos) | 0.36 | 0.35 | 0.516 | 0.546 |
| Llama 3.2 3B | GraphRAG híbrido (excertos do RAG + factos) | 0.36 | 0.33 | 0.539 | 0.809 |

## Grafo

1907 excertos (os da Fase 2), 1767 com triplos, 15582 nós, 17099 arestas, maior componente 11414 nós.
