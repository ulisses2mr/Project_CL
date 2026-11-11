**Project Context & Objectives**

* **Goal:** Mitigate LLM hallucinations via GraphRAG and Uncertainty-Aware Abstention, evaluated across three Research Questions (RQ1: Augmentation layers, RQ2: Hybrid estimators, RQ3: Lightweight GPC).
* **Phase 0:** Lock in environment, dataset splits, and evaluation metrics (Answer Accuracy, Hallucination Rate) to ensure trustworthy, comparable results.
* **Phase 1:** Establish the isolated LLM baseline using Llama 3.2 3B (zero-shot/few-shot) to measure raw hallucination rates and capture token log-probabilities.
* **Phase 2:** Implement flat structured retrieval (Wikidata RAG) to measure the hallucination reduction gap before advancing to complex GraphRAG.


### JOÃO : Environment, Evaluation Harness & Baseline Models

| Task | Description | Objective (Done When) |
| --- | --- | --- |
| **0.1 — Verify GPU & Model** | Accept Llama 3.2 3B/1B licenses, add HF token to `.env`, and write `check_env.py` to test CUDA/VRAM and run a forward pass. **Note: Test configurations with Google Colab if Llama 3B cannot be run locally.** | The model successfully loads and generates a short, coherent answer without errors. |
| **0.3 — Shared Evaluation Harness** | Write `src/evaluate.py` to calculate Answer Accuracy, Hallucination Rate (non-null answer missing the gold substring), and Abstention Rate (`None` prediction) overall and per-type. | The script passes a 3-record synthetic test covering correct, hallucinated, and abstained outputs. |
| **1.1 — Inference & Log-Probs** | Write `generate_with_logprobs(prompt)` for Llama 3.2 3B with greedy decoding (`temperature=0`). Must return the prediction, mean log-prob, and per-token log-probs. | Returns a prediction, a numeric mean log-prob, and a non-empty list of finite negative token log-probs. |
| **1.2 — Zero-Shot Prompt** | Write `build_prompt_zero_shot(question)` defining the LLM as a medical oncology expert. Ensure no duplicate chat templates are applied. | 5 manual test outputs look like plausible, short medical answers without garbled text or refusals. |
| **1.3 — Few-Shot Prompt** | Write `build_prompt_few_shot(question, examples)`. Sample `k=3` matching question-type examples strictly from `dev.json` using `RANDOM_SEED`. | Few-shot prompts for 5 manual examples format correctly, with shots matching the target question's type. |
| **1.4 — Run Zero-Shot Baseline** | Execute `generate_with_logprobs` across `test.json` using the zero-shot prompt. Save to `outputs/phase1/zero_shot_results.json`. Read 10 raw outputs. | The file exists, record count matches `test.json`, and metrics successfully print. |
| **1.5 — Run Few-Shot Baseline** | Execute `generate_with_logprobs` across `test.json` using the few-shot prompt. Save to `outputs/phase1/few_shot_results.json`. | The file exists, and zero-shot vs. few-shot accuracy/hallucination comparisons are noted. |
| **1.6 — Record Phase 1 Results** | Document baseline metrics (Accuracy, Hallucination Rate) overall and per-type. Note inference times and 3–5 hallucination patterns. | Baseline numbers are documented as the foundational comparison point for the Nov 26 checkpoint. |

### ULISSES : Data Setup & Wikidata RAG Pipeline

| Task | Description | Objective (Done When) |
| --- | --- | --- |
| **0.2 — Download & Inspect Dataset** | Load GraphRAG-Bench ("medical", "test" split) via `datasets`. Save raw copy to `data/raw/graphrag_bench_medical.json`. Note exact field names, count types (Fact Retrieval vs Complex Reasoning), and update `config.py`. | You can print a question, its gold answer, and its type for any record by index. |
| **2.1 — Understand Retrieval Architecture** | Diagram the 4-step pipeline: Entity extraction → Wikidata QID search → SPARQL triple fetch → Prompt injection. | You understand the architecture and expect Wikidata's oncology coverage to be incomplete. |
| **2.2 — Write Entity Extraction** | Write `extract_entities(question)` to prompt the LLM to output a JSON array of 5 medical entities. Handle JSON parsing errors and stop-words. | Returns a clean list of string entities for ≥ 80% of 10–15 manual test examples. |
| **2.3 — Write Wikidata Search** | Write `search_wikidata_entity(name)` using `wbsearchentities` API. Include a custom `User-Agent` and a 300ms sleep to respect rate limits. | `search_wikidata_entity("pembrolizumab")` successfully returns a non-null QID. |
| **2.4 — Write SPARQL Retrieval** | Write `fetch_triples(qid)` to run 1-hop (cap: 30) and 2-hop (cap: 20) SPARQL queries. Format as `(subject, predicate, object)` and wrap in try/except for timeouts. | Returns a non-empty list for at least one known oncology QID and fails gracefully on timeouts. |
| **2.5 — Assemble Pipeline** | Write `retrieve_context(question)` chaining 2.2–2.4. Run a 20-question dry run on the dev set to monitor rate limits (429 errors) and estimate full runtime. | The 20-question dry run completes without errors, yielding a runtime estimate for the test set. |
| **2.6 — Write RAG Prompt** | Write `build_rag_prompt(question, triples)`. Include a fallback branch instructing the model to use parametric knowledge if 0 triples are retrieved. Cap triples at 40. | Produces well-formed prompts for both the populated-triples and empty-triples scenarios. |
| **2.7 — Run Wikidata RAG** | Run pipeline on `test.json`. Save outputs (predictions, log-probs, matched entities, triple count) to `outputs/phase2/wikidata_rag_results.json`. | The output JSON exists and its record count perfectly matches `test.json`. |
| **2.8 — Record Phase 2 Results** | Calculate Accuracy and Hallucination Rates (overall and per-type). Record retrieval failure rate (0 triples) and average triples retrieved. Save 3–5 examples of success/failure. | Diagnostics and comparison to Phase 1 are documented and ready for the Nov 26 checkpoint. |
