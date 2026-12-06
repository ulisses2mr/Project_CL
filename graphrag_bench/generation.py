"""Free-text generation with per-token log-probs and sampled answers (Task 1.1).

``greedy_batch`` returns, per prompt, the greedy answer with the log-prob of
every generated token (``token_logprobs``) and their mean (``mean_logprob``).
``sample_answers`` returns N answers sampled at temperature 0.7 for one
prompt, each with its own mean log-prob (Phase 4: semantic entropy).

Log-probs are those of the generated tokens under the model's distribution
(``compute_transition_scores`` with ``normalize_logits=True``); the stop token
is excluded.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qwen_medmcqa.models import _stop_token_ids, apply_chat_template, load_model

TEMPERATURE = 0.7
TOP_P = (
    1.0  # plain temperature sampling, so sample log-probs match the model distribution
)


def _encode_left(tokenizer, model, messages_list):
    texts = [apply_chat_template(tokenizer, m) for m in messages_list]
    side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    try:
        return tokenizer(
            texts, return_tensors="pt", padding=True, add_special_tokens=False
        ).to(model.device)
    finally:
        tokenizer.padding_side = side


def _decode(tokenizer, model, out, prompt_len: int) -> list[dict]:
    """Text + log-probs of each generated sequence, cut at the first stop token."""
    stops = set(_stop_token_ids(tokenizer, model)) | {tokenizer.pad_token_id}
    scores = model.compute_transition_scores(
        out.sequences, out.scores, normalize_logits=True
    )
    gen = out.sequences[:, prompt_len:]
    results = []
    for seq, lp in zip(gen.tolist(), scores.float().cpu().tolist()):
        n = next((i for i, t in enumerate(seq) if t in stops), len(seq))
        token_lp = [round(x, 5) for x in lp[:n]]
        results.append(
            {
                "text": tokenizer.decode(seq[:n], skip_special_tokens=True).strip(),
                "token_logprobs": token_lp,
                "mean_logprob": sum(token_lp) / len(token_lp) if token_lp else None,
                "num_tokens": n,
                "truncated": n == len(seq),
            }
        )
    return results


@torch.no_grad()
def greedy_batch(
    messages_list: list[list[dict]], model_id: str, *, max_new_tokens: int
) -> list[dict]:
    tokenizer, model = load_model(model_id)
    enc = _encode_left(tokenizer, model, messages_list)
    out = model.generate(
        **enc,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        eos_token_id=_stop_token_ids(tokenizer, model),
        pad_token_id=tokenizer.pad_token_id,
        output_scores=True,
        return_dict_in_generate=True,
    )
    res = _decode(tokenizer, model, out, enc["input_ids"].shape[1])
    _free()
    return res


@torch.no_grad()
def sample_answers(
    messages: list[dict], model_id: str, *, n: int, max_new_tokens: int, seed: int
) -> list[dict]:
    tokenizer, model = load_model(model_id)
    enc = _encode_left(tokenizer, model, [messages])
    torch.manual_seed(seed)
    out = model.generate(
        **enc,
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=TEMPERATURE,
        top_p=TOP_P,
        num_return_sequences=n,
        eos_token_id=_stop_token_ids(tokenizer, model),
        pad_token_id=tokenizer.pad_token_id,
        output_scores=True,
        return_dict_in_generate=True,
    )
    res = _decode(tokenizer, model, out, enc["input_ids"].shape[1])
    _free()
    return res


def _free() -> None:
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
