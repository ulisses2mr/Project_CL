# MedMCQA — Phase 1 (zero/few-shot) & Phase 2 (RAG over textbooks + StatPearls)

This package writes only to `data/medmcqa/`, `data/medcorpus/` and
`outputs/qwen_medmcqa/`.

## Models

| Short name | Hugging Face id | Role |
| --- | --- | --- |
| `baseline_instruct` | `Qwen/Qwen2.5-0.5B-Instruct` | Official Qwen instruct baseline |
| `med_post_trained` | `Rumiii/Qwen2.5-0.5B-Med-Post-Trained-92k` | Community medical model (continued pre-training on ~92k PubMed abstracts, then SFT on UltraChat) |
| `llama_3b` | `meta-llama/Llama-3.2-3B-Instruct` | Main model of the project; also writes the RAG retrieval queries |

The medical model is an unpublished community upload and was trained from the
**base** Qwen2.5-0.5B, not from the Instruct model — report it as such and back
any claim with these measured numbers.

### Environment compatibility

The medical repo was uploaded by `transformers` 5: its `tokenizer.json` uses a
merge serialisation that the pinned `tokenizers==0.19` cannot parse, and its
config stores the RoPE base under the new `rope_parameters` key. Its vocabulary,
merges and added tokens are identical to Qwen2.5-0.5B, so `models.py` loads the
official `Qwen/Qwen2.5-0.5B-Instruct` tokenizer for it and explicitly sets
`rope_theta=1e6` (the Qwen2.5 value; without the override the 4.44 config
silently falls back to 10000). Both overrides live in `config.py`.

## Dataset and splits

MedMCQA's `test` split hides labels (`cop = -1`), so the labelled `validation`
split (4,183 questions) is downloaded once and split 70/10/20 with
`RANDOM_SEED = 42`, exactly like the original project's fixed-split policy:

| Split | Questions | File |
| --- | ---: | --- |
| dev | 2,929 | `data/medmcqa/splits/dev.json` |
| calibration | 418 | `data/medmcqa/splits/calibration.json` |
| test | 836 | `data/medmcqa/splits/test.json` |

The splits are fixed — `prepare_data.py` refuses to overwrite them without
`--force`. The raw JSON copy is re-downloadable and gitignored. Fields kept:
`id, question, opa..opd, cop, choice_type, exp, subject_name, topic_name`.

## Scoring

Both phases score the four options instead of free-generating an answer: the
next-token probabilities of `A`, `B`, `C`, `D` are combined (summing the
`"A"` and `" A"` token variants), normalised with a softmax, and the argmax is
the prediction. Every record therefore stores `option_probs`,
`option_logprobs`, `confidence`, `predicted_index`, `gold_index` and
`correct`, which also makes a later abstention/calibration phase possible.
`prediction` is the letter (`"A"`…`"D"`); `predicted_answer`/`gold_answer` are
the option texts.

## Commands

```bash
# Data (writes data/medmcqa/, uses .hf-cache/ for HF downloads)
uv run qwen_medmcqa/prepare_data.py

# Offline unit tests (no model weights, no network)
uv run qwen_medmcqa/tests/test_scoring.py
uv run qwen_medmcqa/tests/test_data.py

# Phase 1: zero-shot + few-shot, 3 models, fixed sample of 2000 test questions
python qwen_medmcqa/phase1_baseline.py --sample 2000
python qwen_medmcqa/phase1_baseline.py --sample 2000 --model llama_3b --setup few_shot

# Phase 2: RAG (MedCPT over textbooks + StatPearls), 3 models
python qwen_medmcqa/phase2_rag.py --index-only         # build the corpus index once
python qwen_medmcqa/phase2_rag.py --sample 2000
```

On a Mac set `PYTORCH_ENABLE_MPS_FALLBACK=1` (``generate`` uses an op MPS lacks).
Runs write `_limitN` files for limited runs, so a smoke run never overwrites a
full result. Interrupted runs resume from `.partial.jsonl`.

## Random option order

Every question is scored with its 4 options in a seeded random order (the same
for every model and setup, `models.option_order`) and the probabilities are
mapped back to A–D. Small models that do not know the answer pick the first
letter (Qwen Instruct answered "A" 91% of the time with the original order);
with the shuffle that becomes a random option, so zero-shot vs few-shot vs RAG
compares knowledge, not letter bias.

## Phase 2: RAG over textbooks + StatPearls

Corpus in `data/medcorpus/` (gitignored, 342,262 passages): the 18 MedRAG
textbooks (125,847 passages) and StatPearls (9,654 NCBI articles split per
section into <= 1000-character passages, non-clinical sections dropped).
Per question: Llama 3B writes a 2–3 sentence rationale (once); question +
rationale is the MedCPT query; top 32 by dense search are reranked by the MedCPT
cross-encoder and the best 3 with a positive score are kept; the model answers
with the passages + 3 kNN dev examples (most similar dev questions, test
near-duplicates removed). Retrieval is shared: all models see the same passages.

## Outputs

| File | Contents |
| --- | --- |
| `outputs/qwen_medmcqa/phase1/{model}_{zero_shot,few_shot}_sample2000.json` | one record per question + metrics (`option_order`, `shown_prediction`) |
| `outputs/qwen_medmcqa/phase2/{model}_rag_sample2000.json` | same + `passages`, `few_shot_ids` |
| `outputs/qwen_medmcqa/phase2/{knn_examples,rationales_llama_3b,retrieval_medcpt_corpus}.jsonl` | shared kNN examples, Llama rationales, retrieved passages |
| `outputs/qwen_medmcqa/summary.md` | results |

## Notes

- Hardware: 0.5B runs on CPU in fp32 (~1 s/question for zero-shot on this
  machine, ~4 s for few-shot because prompts are longer); CUDA/MPS use fp16.
- Few-shot (Phase 1): 3 dev examples of the same `subject_name`, deterministic
  per question id, falling back to the whole dev split for small subjects.
  Phase 2 uses kNN dev examples instead (see above).
- MedMCQA `choice_type="multi"` questions still have exactly one gold option,
  so letter scoring applies unchanged.
- Metrics: to define...
