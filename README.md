# Mitigating LLM Hallucinations via RAG — MedMCQA

Does retrieval of medical text improve small local LLMs on medical
multiple-choice questions? Three models are compared on a fixed sample of 2000
MedMCQA test questions:

| Phase | Setup |
| --- | --- |
| 1 | Isolated LLM: zero-shot and few-shot |
| 2 | RAG: MedCPT retrieval over 18 medical textbooks + StatPearls |

Models: Qwen2.5-0.5B-Instruct, a community Qwen2.5-0.5B medical model, and
Llama 3.2 3B Instruct.

## Layout

```
qwen_medmcqa/            # all code (see qwen_medmcqa/README.md)
  prepare_data.py        # download MedMCQA, write fixed splits
  phase1_baseline.py     # Phase 1: zero-shot + few-shot
  phase2_rag.py          # Phase 2: corpus, index, retrieval, RAG answers
  retrieval.py           # MedCPT encoders, kNN examples, RAG prompt
  models.py, prompts.py, scoring.py, config.py
data/
  medmcqa/               # MedMCQA splits (gitignored, re-downloadable)
  medcorpus/             # textbooks, StatPearls, MedCPT index (gitignored)
outputs/qwen_medmcqa/
  phase1/, phase2/       # one record per question + metrics
  summary.md             # results
docs/                    # proposal and literature review
```

## Results

See [`outputs/qwen_medmcqa/summary.md`](outputs/qwen_medmcqa/summary.md).

## Running

```bash
uv sync                                          # or: pip install -r requirements.txt
python qwen_medmcqa/prepare_data.py
python qwen_medmcqa/phase1_baseline.py --sample 2000
python qwen_medmcqa/phase2_rag.py --sample 2000
```

Details (models, scoring, random option order, corpus, outputs) are in
[`qwen_medmcqa/README.md`](qwen_medmcqa/README.md). `HF_TOKEN` goes in `.env`
(see `.env.example`); the Llama weights are gated on Hugging Face.
