# Task List — Phase 0, 1 & 2
**Project:** Mitigating LLM Hallucinations via GraphRAG and Uncertainty-Aware Abstention  
**Target checkpoint:** Nov 26

---

## Project Goals (summary)

The project asks three research questions, all answered by comparing the four setups incrementally:

1. **RQ1 — Augmentation layers:** By how much does each retrieval layer (RAG, then GraphRAG) reduce hallucination rate relative to an isolated LLM, and does the gain differ between Fact Retrieval and Complex Reasoning questions?
2. **RQ2 — Hybrid estimator:** Does combining semantic entropy and Graph Path Completeness (GPC) achieve a better accuracy–coverage trade-off than either signal alone?
3. **RQ3 — Lightweight GPC:** Can GPC improve answer reliability without any additional LLM sampling?

Phases 0–2 establish the baselines and the first augmentation layer needed to answer RQ1. The literature grounds these choices: Peng et al. (2024) motivate moving from flat vector retrieval to graph-structured retrieval; Farquhar et al. (2024) motivate semantic entropy as an abstention signal; and Xiang et al. (2025) provide the analytical frame for when graphs help over standard RAG.

---

## Phase 0 — Environment, Data & Evaluation Harness

> **Objectives**
> This phase has no research output of its own — it exists entirely to make the results of Phases 1–4 trustworthy and comparable. The key commitment is fixing a single random seed and a single set of splits before any model is run, so that every phase is evaluated on exactly the same questions. The evaluation harness must be written and tested here because Answer Accuracy and Hallucination Rate are the primary metrics for RQ1; getting their definitions wrong (e.g. treating abstentions as hallucinations) would corrupt every downstream comparison. The literature does not prescribe a specific correctness scorer for open-domain medical QA, so the substring-match definition adopted here is a deliberate, documented simplification — its limitations should be acknowledged in the final report.


### Task 0.1 — Verify GPU access and model loading

- Accept the Llama 3.2 3B/1B Instruct licence on the Hugging Face model page (`meta-llama/Llama-3.2-3B-Instruct`) with both accounts
- Add your Hugging Face token to `.env`
- Write a short check script (`src/check_env.py`) that:
  - Prints whether CUDA is available and the GPU name and VRAM
  - Loads Llama 3.2 3B Instruct (4-bit quantisation if under 16 GB VRAM)
  - Runs a single forward pass on a one-sentence prompt and prints the decoded output
- Run the script and confirm the model loads and produces coherent output
- If CUDA is unavailable, to use Google Colab

**Done when:** the model loads and generates a short answer without errors.

---

### Task 0.2 — Download and inspect the dataset

- Load the GraphRAG-Bench medical subset from Hugging Face (`datasets` library, config `"medical"`, split `"test"`)
- Save a raw copy to `data/raw/graphrag_bench_medical.json` — this file is never modified
- Open the file and inspect 5–10 records manually; note down the exact field names for: the question text, the gold answer, and the question type
- Count how many questions are tagged `"Fact Retrieval"` and how many `"Complex Reasoning"`
- Update `config.py` with the correct field name constants if they differ from the defaults assumed in the harness

**Done when:** you can print a question, its gold answer, and its type for any record by index.

---

### Task 0.3 — Write and test the shared evaluation harness

- Write `src/evaluate.py` with a single `evaluate(records)` function that takes a list of prediction records and returns a metrics dictionary
- The function must compute: Answer Accuracy, Hallucination Rate, and Abstention Rate — both overall and broken down by question type
- Define hallucination as: the model produced a non-null answer that does not contain the gold answer (case-insensitive substring match)
- Define abstention as: the prediction field is `None`
- The function must also compute accuracy over answered questions only (needed for Phase 4's coverage–accuracy trade-off)
- Write a `save_results(records, metrics, path)` function that writes both to a single JSON file — every phase uses this to save outputs
- Test the harness on a synthetic 3-record dataset covering all three outcomes (correct, hallucination, abstention) and assert the expected values before moving on

**Done when:** the synthetic test passes and both members understand exactly what each metric means.

---

## Phase 1 — Isolated LLM Baseline

> **Objectives**
> This phase establishes the hallucination baseline that every subsequent phase is measured against — it is the anchor for RQ1. Running the model on parametric knowledge alone (zero-shot and few-shot) quantifies how often Llama 3.2 3B Instruct fabricates answers on oncology questions without any external grounding. This directly reflects the core problem the project addresses: LLMs relying solely on static parametric knowledge produce misleading answers without adequate user protection (Farquhar et al., 2024). The choice of a resource-constrained 3B model is deliberate — it maximises the expected hallucination rate, making improvements from retrieval augmentation more visible, and it exposes token log-probabilities which are needed as the simplest uncertainty baseline in Phase 4. The per-type breakdown (Fact Retrieval vs. Complex Reasoning) is essential: Xiang et al. (2025) show that graph structures help more on multi-hop complex queries than on simple fact look-ups, and this phase sets the baseline to verify that claim in Phase 3.

### Task 1.1 — Write the inference function with log-probability logging

- Write `src/phase1_baseline.py` with a `generate_with_logprobs(prompt)` function that:
  - Runs Llama 3.2 3B Instruct on the prompt with greedy decoding (`temperature=0`)
  - Returns the decoded prediction string, the mean log-probability of all generated tokens, and the full per-token log-probability list
- The per-token log-probs are essential — they feed directly into the log-probability baseline estimator in Phase 4. If you skip them now you will need to re-run all inference later
- Verify on a single example that the returned log-probs are finite negative numbers (not `-inf` or `0`). If you see `-inf`, check your `bitsandbytes` version — 4-bit quantisation can break score extraction on some versions; fall back to 8-bit if needed

**Done when:** a single call to `generate_with_logprobs` returns a prediction, a numeric mean log-prob, and a non-empty list of per-token log-probs.

---

### Task 1.2 — Write the zero-shot prompt

- Write a `build_prompt_zero_shot(question)` function that wraps the question in a system instruction identifying the assistant as a medical oncology expert and asking for a concise factual answer
- Print the prompt for 5 test questions and read the outputs manually — check that the model is not refusing to answer, looping, or producing garbled text
- If the model's chat template is being applied by the tokenizer automatically, make sure you are not also adding a system message manually — doing both will break the prompt format

**Done when:** zero-shot outputs on 5 manual examples look like plausible short medical answers.

---

### Task 1.3 — Write the few-shot prompt

- Write a `build_prompt_few_shot(question, examples)` function that prepends `FEW_SHOT_K=3` question–answer pairs before the target question
- Always sample the few-shot examples from `data/splits/dev.json`, never from calibration or test
- Sample by question type: if the target is a Complex Reasoning question, draw the 3 shots from Complex Reasoning questions in dev; same for Fact Retrieval
- Use `RANDOM_SEED` when sampling so shots are identical across runs

**Done when:** few-shot prompts for 5 manual examples look correct and the shots match the question type.

---

### Task 1.4 — Run zero-shot over the full test set

- Run `generate_with_logprobs` on every question in `data/splits/test.json` using the zero-shot prompt
- For each record, store: the original fields, the prediction, the mean log-prob, the per-token log-prob list, and a `"setup": "zero_shot"` tag
- Save to `outputs/phase1/zero_shot_results.json` using `save_results`
- Confirm the output file has the same number of records as `test.json`
- Read 10 predictions manually and note any obvious failure patterns (refusals, hallucinated drug names, truncated answers)

**Done when:** `zero_shot_results.json` exists, record count matches, and metrics are printed.

---

### Task 1.5 — Run few-shot over the full test set

- Repeat Task 1.4 using the few-shot prompt
- Save to `outputs/phase1/few_shot_results.json`
- Compare Answer Accuracy and Hallucination Rate between zero-shot and few-shot — if few-shot is significantly worse, check that the shots are not leaking test questions

**Done when:** `few_shot_results.json` exists and the zero-shot vs. few-shot comparison is recorded in your project notes.

---

### Task 1.6 — Record Phase 1 results for Checkpoint 1

Write down the following in your project notes (a shared doc or the README is fine):

- Answer Accuracy: overall, Fact Retrieval only, Complex Reasoning only — for both zero-shot and few-shot
- Hallucination Rate: same breakdowns
- Rough inference time per question
- 3–5 examples of hallucinated answers with observations about failure patterns

These are the numbers you present at Checkpoint 1 (Nov 26) as the baseline. Every subsequent phase is compared against them.

---

## Phase 2 — Wikidata RAG

> **Objectives**
> This phase introduces the first augmentation layer — flat structured retrieval — to partially answer RQ1. By retrieving 1-hop and 2-hop Wikidata triples and injecting them as context, the pipeline moves from pure parametric knowledge toward externally grounded generation. The expected outcome is a modest reduction in hallucination rate on Fact Retrieval questions, with limited benefit on Complex Reasoning questions where the answer requires multi-hop inference across a domain-specific graph that Wikidata cannot supply. This is not a failure of the phase: the proposal explicitly frames Wikidata as a controlled comparison of flat structured retrieval, not as RAG's upper bound. The diagnostic value is in measuring *how much* flat retrieval helps and *where* it falls short — the gap between Wikidata RAG and Phase 1 on Complex Reasoning questions is precisely what motivates the NCCN-based GraphRAG in Phase 3. This design mirrors the incremental setup comparison principle from Xiang et al. (2025), where differences across setups are attributable only to the knowledge source, since the generator is held constant.

### Task 2.1 — Understand the retrieval architecture

Before writing any code, draw (on paper or a whiteboard) the three-step pipeline for one question:

1. The question text goes into an entity extractor → list of medical entity names
2. Each entity name is searched in Wikidata via `wbsearchentities` → QID
3. Each QID is queried via SPARQL for 1-hop and 2-hop triples → list of (subject, predicate, object) strings
4. The triples are formatted as context and prepended to the prompt → LLM generates an answer

Confirm both members understand why Wikidata's oncology coverage will be incomplete for many questions — this is by design, not a bug. The expected result is a modest (not dramatic) improvement over Phase 1, isolating the effect of flat structured retrieval before moving to the richer NCCN-based graph in Phase 3.

---

### Task 2.2 — Write the entity extraction step

- Write an `extract_entities(question)` function that prompts Llama 3.2 3B Instruct to extract medical entities from the question and return them as a JSON array
- The prompt should specify entity types: drugs, diseases, genes, treatments, biomarkers
- After writing, test manually on 10–15 questions from the test set and read the raw outputs:
  - Is the output a valid JSON array? If not, add post-processing to handle common failure modes (prose wrapping, markdown fences, comma-separated strings)
  - Are drug combinations (e.g. "FOLFOX", "R-CHOP") extracted as single entities or split incorrectly?
  - Are question words ("What", "Which") being extracted as entities? Add a stop-list if so
- Cap the output at 5 entities per question to bound retrieval time

**Done when:** `extract_entities` returns a clean list of strings for at least 80% of your 10–15 test examples.

---

### Task 2.3 — Write the Wikidata entity search step

- Write a `search_wikidata_entity(name)` function that calls the Wikidata `wbsearchentities` API and returns the top-1 QID for a given entity name, or `None` if no result is found
- Set a custom `User-Agent` header identifying your project — the Wikidata API requires this
- Test on a handful of known oncology terms: "pembrolizumab", "EGFR", "non-small cell lung cancer", "BRCA1". Confirm you get valid QIDs (e.g. Q417281 for pembrolizumab)
- Add a 300 ms sleep after each API call — this keeps you under Wikidata's rate limit for the full test set run

**Done when:** `search_wikidata_entity("pembrolizumab")` returns a non-null QID.

---

### Task 2.4 — Write the SPARQL triple retrieval step

- Write a `fetch_triples(qid)` function that runs two SPARQL queries against `query.wikidata.org`:
  - **1-hop:** retrieve all (property, value) pairs for the entity, filtered to English labels, capped at 30 results
  - **2-hop:** retrieve (intermediate entity, property, value) chains, capped at 20 results
- Format each result as a human-readable string, e.g. `"pembrolizumab -- drug interaction --> nivolumab"`
- Wrap both queries in try/except — SPARQL timeouts are common on Wikidata and should not crash the pipeline
- Test on 3–4 QIDs you verified in Task 2.3 and inspect the returned triples for relevance

**Done when:** `fetch_triples` returns a non-empty list for at least one known oncology QID, and silently returns an empty list on timeout.

---

### Task 2.5 — Assemble the full retrieval pipeline and test for rate limits

- Write a `retrieve_context(question)` function that chains Tasks 2.2–2.4: extract entities → look up QIDs → fetch triples → return all triples plus the list of matched entities
- Do a dry run on 20 questions from the dev set (not test) and check:
  - What fraction return zero triples? This is your expected retrieval failure rate
  - Are there any HTTP 429 (rate limit) errors? If so, increase the sleep to 1.0 s
  - How long does retrieval take per question? Multiply by test set size to estimate total runtime; if it exceeds 2 hours, increase the entity cap or reduce SPARQL result limits

**Done when:** 20-question dry run completes without errors and you have a runtime estimate for the full test set.

---

### Task 2.6 — Write the augmented generation prompt

- Write a `build_rag_prompt(question, triples)` function with two branches:
  - **With triples:** format triples as a bulleted list under a "Knowledge triples:" heading, then append the question
  - **Without triples (empty list):** use a fallback prompt that tells the model no context was retrieved and asks it to answer from parametric knowledge, explicitly flagging the lack of retrieved context
- The fallback branch is important — it means zero-retrieval questions still get an answer, so you can measure the hallucination rate on that sub-group separately
- Cap the triples passed to the prompt at 40 to avoid overflowing the context window

**Done when:** `build_rag_prompt` produces a well-formed prompt for both the with-triples and without-triples cases.

---

### Task 2.7 — Run the full Wikidata RAG pipeline over the test set

- Run the full pipeline (retrieval + generation) on every record in `data/splits/test.json`
- For each record, store: all original fields, prediction, mean log-prob, per-token log-probs, the list of matched entities, the number of retrieved triples, and `"setup": "wikidata_rag"`
- Save to `outputs/phase2/wikidata_rag_results.json`
- Confirm record count matches `test.json`

**Done when:** `wikidata_rag_results.json` exists with the correct record count.

---

### Task 2.8 — Record Phase 2 results and prepare for Checkpoint 1

Compute and record in your project notes:

- Answer Accuracy and Hallucination Rate: overall and per question type, compared to Phase 1 (zero-shot and few-shot)
- Retrieval failure rate: fraction of questions where `num_triples == 0`, broken down by question type
- Average number of triples retrieved for questions where retrieval succeeded
- 3–5 examples where retrieval helped (hallucination avoided) and 3–5 where it did not (retrieval failed or returned irrelevant triples)

These diagnostics, alongside the Phase 1 baseline numbers, are what you present at **Checkpoint 1 on Nov 26**. The expected narrative: flat Wikidata retrieval gives a modest improvement on Fact Retrieval but limited benefit on Complex Reasoning, motivating the graph-structured approach in Phase 3.
