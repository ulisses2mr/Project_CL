**Project Context & Objectives**

* **Goal:** Mitigate LLM hallucinations via GraphRAG and Uncertainty-Aware Abstention, evaluated across three Research Questions (RQ1: Augmentation layers, RQ2: Hybrid estimators, RQ3: Lightweight GPC).
* **Where we are (Deadline 1):** Phase 1 (zero-/few-shot) and Phase 2 (RAG with MedCPT over 18 medical textbooks + StatPearls) are done on MedMCQA (multiple choice, 2000 test questions, 3 models). The RAG beats zero-shot on all 3 models and few-shot on Qwen Instruct (`outputs/qwen_medmcqa/summary.md`).
* **Why a new dataset:** multiple choice cannot measure hallucination in free text, and Phase 4's main signal (semantic entropy) needs open answers to cluster by meaning. Deadline 2 moves Phases 1–4 to the **GraphRAG-Bench medical** questions (open-ended answers; fixed splits already in `data/splits/`: dev 1440, calibration 205, test 411; types Fact Retrieval, Complex Reasoning, Contextual Summarize, Creative Generation).
* **Phase 1/2 (new dataset):** re-run the isolated LLM and the RAG on open-ended questions.
* **New metrics:** score free-text answers by embedding distance to the gold answer, instead of exact substring match.
* **Phase 3:** GraphRAG over the same corpus, scored with the same metrics.
* **Phase 4:** uncertainty-aware abstention (log-prob, semantic entropy, GPC) on the new results.

**Shared contract (agree before anyone runs anything)**

| Item | Decision |
| --- | --- |
| Questions | GraphRAG-Bench medical, fixed dev / calibration / test splits, `RANDOM_SEED = 42`. Committed once, never regenerated. |
| Corpus | **One corpus for Phase 2 and Phase 3**, so RAG vs GraphRAG differ only by the retrieval structure (default: the corpus shipped with GraphRAG-Bench medical; textbooks + StatPearls only if both phases use it). |
| Models | Llama 3.2 3B Instruct (main); Qwen 0.5B Instruct and Qwen 0.5B médico if time allows. |
| Output record | `id, question, question_type, gold_answer, prediction, mean_logprob, token_logprobs, samples[], setup, model, context` (passages for RAG, paths / subgraph for GraphRAG). |
| Metrics | One script (`evaluate.py`, Task M.1–M.3) used by every phase. |

### JOÃO : New dataset — Phase 1 & 2, embedding metrics

| Task | Description | Objective (Done When) |
| --- | --- | --- |
| **D.1 — Load the open-ended dataset** | Reuse the fixed GraphRAG-Bench medical splits in `data/splits/` (fields `question`, `answer`, `question_type`, `evidence`); download the GraphRAG-Bench medical corpus. Decide whether Contextual Summarize and Creative Generation stay in the evaluation (their gold answers are long and open). | Any record can be printed by index with its gold answer and type; the corpus is on disk; the type decision is documented. |
| **1.1 — Free-text generation** | Greedy generation with per-token log-probs (`mean_logprob`, `token_logprobs`), plus **N = 10 sampled answers** (temperature 0.7) per question for Phase 4. Short-answer instruction ("answer in 1–2 sentences"). | One call returns the greedy answer, finite negative log-probs and 10 samples. |
| **1.2 — Phase 1 zero-shot / few-shot** | Zero-shot and few-shot (k = 3 dev examples of the same `question_type`) over the test split, all models in the contract. | `phase1/{model}_{zero_shot,few_shot}.json` exist with the record count of `test.json`. |
| **2.1 — Phase 2 RAG** | Reuse the MedCPT pipeline (query = question + Llama rationale → dense top-32 → cross-encoder → top 3) on the agreed corpus. Same prompt as few-shot plus passages. | `phase2/{model}_rag.json` exists; retrieval is shared across models; passages are saved per question. |
| **M.1 — Embedding similarity metric** | Embed prediction and gold answer (e.g. a sentence-embedding model such as BGE / all-MiniLM, and MedCPT as a medical alternative) and compute cosine similarity per answer. | Every record has `sim_to_gold`; the metric runs on all phases from one script. |
| **M.2 — Calibrate "correct"** | Hand-label ~100 dev answers (correct / partly / wrong). Pick the similarity threshold that best matches the labels; report agreement (accuracy, Cohen's κ). Keep substring match and token recall as sensitivity checks. | A documented threshold with its agreement with human labels. |
| **M.3 — Metrics report** | Accuracy (sim ≥ threshold), Hallucination Rate (answered and below threshold), mean similarity with 95% CI, per `question_type`; paired tests between setups. | One table per phase, same format as `summary.md`. |

### ULISSES : GraphRAG (Phase 3)

| Task | Description | Objective (Done When) |
| --- | --- | --- |
| **3.1 — Build the knowledge graph** | Extract entities and relations from the agreed corpus into a graph (nodes = medical entities, edges = typed relations, each linked to its source passage). | Graph saved with node/edge counts and 10 manually checked edges. |
| **3.2 — Graph retrieval** | For each question: link question entities to graph nodes, retrieve the relevant subgraph / paths (1–2 hops), rank and cap them. | Retrieval runs on 20 dev questions with a runtime estimate. |
| **3.3 — Run GraphRAG** | Same models, same prompt as Phase 2 with the graph context instead of passages; greedy answer + log-probs + 10 samples (same format as 1.1). | `phase3/{model}_graphrag.json` exists with the test record count and the shared record format. |
| **3.4 — Graph Path Completeness (GPC)** | Per question: fraction of the question's entities connected by retrieved paths (or the definition agreed with João); saved as `gpc` in each record. | Every Phase 3 record has `gpc` ∈ [0, 1]. |
| **3.5 — Phase 3 results** | Score with `evaluate.py` (M.1–M.3); compare with Phase 1 and 2 overall and per `question_type` (RQ1: does the graph help more on Complex Reasoning?). | Table + 3–5 success and failure examples. |

### OPEN — whoever finishes first : Uncertainty-Aware Abstention (Phase 4)

Not assigned yet: taken by whichever member finishes their tasks first. It can start as soon as Phase 1–2 outputs exist (with the 10 samples per question from Task 1.1); only 4.3 needs Phase 3.

| Task | Description | Objective (Done When) |
| --- | --- | --- |
| **4.1 — Uncertainty signals** | Per question: mean log-prob (baseline), **semantic entropy** (cluster the 10 samples by meaning with an NLI model or embedding threshold, entropy over clusters). | Each record has `logprob_score` and `semantic_entropy`. |
| **4.2 — Abstention curves** | Threshold τ chosen on the calibration split; accuracy–coverage curves and AUROC for each signal and each setup (P1, P2, P3). | Curves and AUROC table for log-prob vs semantic entropy. |
| **4.3 — Hybrid with GPC (RQ2, RQ3)** | When Phase 3 outputs exist: combine semantic entropy with GPC (Task 3.4); compare hybrid vs each signal alone, and GPC alone (no extra sampling). | RQ2 and RQ3 answered with numbers. |

### Dependencies and order

1. Contract + D.1 first (João), so both members use the same questions and corpus.
2. M.1–M.3 before any comparison; Phase 3 uses the same script.
3. Phase 4 (open task) starts on Phase 1–2 outputs (log-prob and semantic entropy need no graph); GPC and the hybrid (4.3) are added when Phase 3 is delivered.
