# Qwen2.5-0.5B on MedMCQA — Phase 1 & Phase 2

The original Llama 3.2 / GraphRAG-Bench code under `src/`, its splits and its
outputs are untouched; this package writes only to `data/medmcqa/` and
`outputs/qwen_medmcqa/`.

## Models

| Short name | Hugging Face id | Role |
| --- | --- | --- |
| `baseline_instruct` | `Qwen/Qwen2.5-0.5B-Instruct` | Official Qwen instruct baseline |
| `med_post_trained` | `Rumiii/Qwen2.5-0.5B-Med-Post-Trained-92k` | Community medical model (continued pre-training on ~92k PubMed abstracts, then SFT on UltraChat) |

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
uv run qwen_medmcqa/tests/test_phase1.py
uv run qwen_medmcqa/tests/test_phase2.py

# Phase 1: zero-shot + few-shot, both models
uv run qwen_medmcqa/phase1_baseline.py --preview 3        # prompts + predictions
uv run qwen_medmcqa/phase1_baseline.py --limit 5          # smoke run
uv run qwen_medmcqa/phase1_baseline.py                    # full test split

# One model / one setup only
uv run qwen_medmcqa/phase1_baseline.py --model med_post_trained --setup zero_shot

# Phase 2: Wikidata RAG, both models
uv run qwen_medmcqa/phase2_wikidata.py --preview 3
uv run qwen_medmcqa/phase2_wikidata.py --no-llm --limit 20  # retrieval only
uv run qwen_medmcqa/phase2_wikidata.py --limit 5
uv run qwen_medmcqa/phase2_wikidata.py
```

`uv run qwen_medmcqa/...` works too when the project `.venv` is the active
environment. Runs write `_limitN` files for limited runs, so a smoke run never
overwrites a full result. Interrupted runs resume from `.partial.jsonl`.

## Outputs

| File | Contents |
| --- | --- |
| `outputs/qwen_medmcqa/phase1/{model}_{zero_shot,few_shot}.json` | one record per test question + metrics |
| `outputs/qwen_medmcqa/phase2/{model}_wikidata_rag.json` | same + `retrieved_entities`, `unmatched_entities`, `num_triples`, `retrieval_failed`, `retrieval_time_s` |

Phase 2 reuses the model-agnostic `src/wikidata_client.py` (QID search, 1-hop /
2-hop SPARQL, on-disk cache, 429/timeout handling). Entities are extracted from
the **question plus its options**, because MedMCQA stems are often too terse to
name an entity ("This specific sign is seen in:"); the answer prompt itself
contains only the question, options and retrieved triples. The triple prompt is
capped at 40 bullets, with an explicit no-context fallback when retrieval
returns nothing. Cache files live in
`outputs/qwen_medmcqa/phase2/cache/` (gitignored); delete them to force fresh
lookups.

## Notes

- Hardware: 0.5B runs on CPU in fp32 (~1 s/question for zero-shot on this
  machine, ~4 s for few-shot because prompts are longer); CUDA/MPS use fp16.
- Few-shot sampling: 3 dev examples of the same `subject_name`, deterministic
  per question id, falling back to the whole dev split for small subjects.
- MedMCQA `choice_type="multi"` questions still have exactly one gold option,
  so letter scoring applies unchanged.
- Metrics: to define...
