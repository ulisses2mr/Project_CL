"""Retrieval pieces for the Phase 2 RAG (MedCPT over textbooks + StatPearls).

- MedCPT encoders (query / article / cross-encoder) for dense retrieval and
  reranking;
- kNN few-shot: the k dev questions most similar to the test question
  (MedCPT query embeddings), with near-duplicates of the test question removed
  (leakage control);
- the RAG prompt (retrieved passages + kNN examples) and batched generation
  for the Llama rationales used as retrieval queries.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

from qwen_medmcqa.config import (
    CORPUS_DIR,
    FEW_SHOT_K,
    GOLD_FIELD,
    ID_FIELD,
    LETTERS,
    QUESTION_FIELD,
)
from qwen_medmcqa.models import pick_device
from qwen_medmcqa.prompts import (
    MC_SYSTEM,
    _answer_instruction,
    format_question_block,
    option_texts,
)

QUERY_ENCODER = "ncbi/MedCPT-Query-Encoder"
ARTICLE_ENCODER = "ncbi/MedCPT-Article-Encoder"
CROSS_ENCODER = "ncbi/MedCPT-Cross-Encoder"
INDEX_DIR = CORPUS_DIR / "index"
DEV_INDEX = INDEX_DIR / "dev_questions.npy"

KNN_CANDIDATES = 50
JACCARD_MAX = 0.6
_TOKEN_RE = re.compile(r"[a-z0-9]+")


# ----------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------
def load_jsonl(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    lines = path.read_text(encoding="utf-8").splitlines()
    return {
        row[ID_FIELD]: row
        for row in (json.loads(line) for line in lines if line.strip())
    }


def _tokens(text: str) -> set[str]:
    return set(_TOKEN_RE.findall(str(text).lower()))


def is_near_duplicate(a: dict, b: dict) -> bool:
    """Same question in another split: stem token Jaccard >= 0.6 or >= 3 identical options."""
    ta, tb = _tokens(a[QUESTION_FIELD]), _tokens(b[QUESTION_FIELD])
    jaccard = len(ta & tb) / len(ta | tb) if ta | tb else 1.0
    oa = {o.strip().lower() for o in option_texts(a)}
    ob = {o.strip().lower() for o in option_texts(b)}
    return jaccard >= JACCARD_MAX or len(oa & ob) >= 3


# ----------------------------------------------------------------------------
# MedCPT
# ----------------------------------------------------------------------------
_ENCODERS: dict[str, tuple] = {}


def encoder(model_id: str):
    if model_id not in _ENCODERS:
        device = pick_device()
        dtype = (
            torch.float32 if device == "cpu" else torch.float16
        )  # fp16 is plenty for retrieval
        cls = (
            AutoModelForSequenceClassification
            if model_id == CROSS_ENCODER
            else AutoModel
        )
        tok = AutoTokenizer.from_pretrained(model_id)
        model = cls.from_pretrained(model_id).to(device=device, dtype=dtype).eval()
        _ENCODERS[model_id] = (tok, model, device)
    return _ENCODERS[model_id]


def release_encoders() -> None:
    _ENCODERS.clear()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


@torch.no_grad()
def embed(model_id: str, texts, *, max_length: int) -> np.ndarray:
    """[CLS] embeddings. ``texts`` is (strings,) for queries or (titles, contents) for articles."""
    tok, model, device = encoder(model_id)
    enc = tok(
        *texts,
        truncation=True,
        padding=True,
        max_length=max_length,
        return_tensors="pt",
    ).to(device)
    return model(**enc).last_hidden_state[:, 0, :].float().cpu().numpy()


@torch.no_grad()
def cross_scores(
    query: str, passages: list[str], *, max_length: int = 512
) -> list[float]:
    """MedCPT cross-encoder relevance logits (higher = more relevant)."""
    if not passages:
        return []
    tok, model, device = encoder(CROSS_ENCODER)
    enc = tok(
        [query] * len(passages),
        passages,
        truncation=True,
        padding=True,
        max_length=max_length,
        return_tensors="pt",
    ).to(device)
    return model(**enc).logits[:, 0].float().cpu().tolist()


# ----------------------------------------------------------------------------
# kNN few-shot over dev
# ----------------------------------------------------------------------------
def build_dev_index(
    dev: list[dict], *, batch_size: int = 128, progress=lambda x, **_: x
) -> np.ndarray:
    if DEV_INDEX.exists():
        index = np.load(DEV_INDEX)
        if len(index) == len(dev):
            return index.astype(np.float32)
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    order = sorted(range(len(dev)), key=lambda i: len(format_question_block(dev[i])))
    out = None
    for start in progress(range(0, len(order), batch_size), desc="index dev questions"):
        idx = order[start : start + batch_size]
        emb = embed(
            QUERY_ENCODER,
            ([format_question_block(dev[i]) for i in idx],),
            max_length=256,
        )
        if out is None:
            out = np.zeros((len(dev), emb.shape[1]), dtype=np.float32)
        out[idx] = emb
    np.save(DEV_INDEX, out.astype(np.float16))
    return out


def knn_examples(
    records: list[dict],
    dev: list[dict],
    index: np.ndarray,
    *,
    k: int = FEW_SHOT_K,
    batch_size: int = 64,
) -> dict[str, dict]:
    """Per test question: the k most similar dev questions that are not near-duplicates."""
    out = {}
    for start in range(0, len(records), batch_size):
        batch = records[start : start + batch_size]
        q = embed(
            QUERY_ENCODER, ([format_question_block(r) for r in batch],), max_length=256
        )
        scores = q @ index.T
        top = np.argsort(-scores, axis=1)[:, :KNN_CANDIDATES]
        for record, cand, row in zip(batch, top, scores):
            kept, filtered = [], 0
            for i in cand:
                if dev[i][ID_FIELD] == record[ID_FIELD] or is_near_duplicate(
                    record, dev[i]
                ):
                    filtered += 1
                    continue
                kept.append(int(i))
                if len(kept) == k:
                    break
            out[record[ID_FIELD]] = {
                "dev_idx": kept,
                "scores": [round(float(row[i]), 3) for i in kept],
                "near_duplicates_filtered": filtered,
            }
    return out


def shared_knn(
    test: list[dict], dev: list[dict], store_path: Path, progress=lambda x, **_: x
) -> dict[str, list[dict]]:
    """kNN examples per test question (cached in ``store_path``), least similar first."""
    store = load_jsonl(store_path)
    todo = [r for r in test if r[ID_FIELD] not in store]
    if todo:
        found = knn_examples(todo, dev, build_dev_index(dev, progress=progress))
        store_path.parent.mkdir(parents=True, exist_ok=True)
        with open(store_path, "a", encoding="utf-8") as fout:
            for r in todo:
                store[r[ID_FIELD]] = {ID_FIELD: r[ID_FIELD], **found[r[ID_FIELD]]}
                fout.write(json.dumps(store[r[ID_FIELD]]) + "\n")
        release_encoders()
    return {
        r[ID_FIELD]: list(reversed([dev[i] for i in store[r[ID_FIELD]]["dev_idx"]]))
        for r in test
    }


# ----------------------------------------------------------------------------
# Prompts
# ----------------------------------------------------------------------------
def context_block(passages: list[str]) -> str:
    if not passages:
        return ""
    shown = "\n\n".join(f"[{i}] {p}" for i, p in enumerate(passages, 1))
    return (
        "Passages retrieved from medical references (they may be incomplete or irrelevant; "
        "use them only if they help, otherwise rely on your own medical knowledge):\n\n"
        f"{shown}\n\n"
    )


def build_knn_prompt(
    record: dict, examples: list[dict], *, context: str = ""
) -> list[dict[str, str]]:
    """kNN few-shot: examples as prior turns (least similar first), then the question."""
    messages = [{"role": "system", "content": MC_SYSTEM}]
    for ex in examples:
        messages.append(
            {
                "role": "user",
                "content": f"{format_question_block(ex)}\n\n{_answer_instruction()}",
            }
        )
        messages.append({"role": "assistant", "content": LETTERS[int(ex[GOLD_FIELD])]})
    messages.append(
        {
            "role": "user",
            "content": f"{context}{format_question_block(record)}\n\n{_answer_instruction()}",
        }
    )
    return messages


# ----------------------------------------------------------------------------
# Batched generation (Llama rationales)
# ----------------------------------------------------------------------------
@torch.no_grad()
def generate_batch(
    messages_list: list[list[dict[str, str]]],
    model_id: str,
    *,
    max_new_tokens: int,
    sample: bool = False,
    temperature: float = 0.7,
    top_p: float = 0.95,
    seed: int = 0,
) -> list[str]:
    """Generate for several prompts at once (left padding)."""
    from qwen_medmcqa.models import _stop_token_ids, apply_chat_template, load_model

    tokenizer, model = load_model(model_id)
    texts = [apply_chat_template(tokenizer, m) for m in messages_list]
    side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    try:
        enc = tokenizer(
            texts, return_tensors="pt", padding=True, add_special_tokens=False
        ).to(model.device)
    finally:
        tokenizer.padding_side = side
    kwargs = {"do_sample": False}
    if sample:
        torch.manual_seed(seed)
        kwargs = {"do_sample": True, "temperature": temperature, "top_p": top_p}
    out = model.generate(
        **enc,
        max_new_tokens=max_new_tokens,
        eos_token_id=_stop_token_ids(tokenizer, model),
        pad_token_id=tokenizer.pad_token_id,
        **kwargs,
    )
    gen = out[:, enc["input_ids"].shape[1] :]
    texts_out = [tokenizer.decode(g, skip_special_tokens=True).strip() for g in gen]
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    return texts_out
