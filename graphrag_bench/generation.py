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
from contextlib import contextmanager
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qwen_medmcqa.models import _stop_token_ids, apply_chat_template, load_model  # noqa: E402

TEMPERATURE = 0.7


def _encode_left(tokenizer, model, messages_list):
    texts = [apply_chat_template(tokenizer, m) for m in messages_list]
    side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    try:
        return tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    finally:
        tokenizer.padding_side = side


def _decode(tokenizer, model, out, prompt_len: int) -> list[dict]:
    """Text + log-probs of each generated sequence, cut at the first stop token."""
    stops = set(_stop_token_ids(tokenizer, model)) | {tokenizer.pad_token_id}
    scores = model.compute_transition_scores(out.sequences, out.scores, normalize_logits=True)
    gen = out.sequences[:, prompt_len:]
    results = []
    for seq, lp in zip(gen.tolist(), scores.float().cpu().tolist()):
        n = next((i for i, t in enumerate(seq) if t in stops), len(seq))
        token_lp = [round(x, 5) for x in lp[:n]]
        results.append({
            "text": tokenizer.decode(seq[:n], skip_special_tokens=True).strip(),
            "token_logprobs": token_lp,
            "mean_logprob": sum(token_lp) / len(token_lp) if token_lp else None,
            "num_tokens": n,
            "truncated": n == len(seq),
        })
    return results


@torch.no_grad()
def greedy_batch(messages_list: list[list[dict]], model_id: str, *, max_new_tokens: int) -> list[dict]:
    tokenizer, model = load_model(model_id)
    enc = _encode_left(tokenizer, model, messages_list)
    out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                         eos_token_id=_stop_token_ids(tokenizer, model), pad_token_id=tokenizer.pad_token_id,
                         output_scores=True, return_dict_in_generate=True)
    res = _decode(tokenizer, model, out, enc["input_ids"].shape[1])
    _free()
    return res


def _flat_linear(self, x):
    return F.linear(x.reshape(-1, x.shape[-1]), self.weight, self.bias).reshape(*x.shape[:-1], -1)


_SDPA = F.scaled_dot_product_attention


def _gqa_sdpa(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, **kw):
    """Grouped-query attention without copying K/V for every query head.

    During decoding (one query position, no mask) the q heads that share a
    K/V head are stacked as extra query rows of that head, so the result is
    identical to repeat_kv + attention (checked: max logit difference 0.0)."""
    b, hq, lq, d = q.shape
    hk = k.shape[1]
    if hq != hk:
        r = hq // hk
        if lq == 1 and attn_mask is None:
            return _SDPA(q.reshape(b, hk, r, d), k, v, dropout_p=dropout_p, **kw).reshape(b, hq, 1, d)
        k = k[:, :, None].expand(b, hk, r, *k.shape[2:]).reshape(b, hq, *k.shape[2:])
        v = v[:, :, None].expand(b, hk, r, *v.shape[2:]).reshape(b, hq, *v.shape[2:])
    return _SDPA(q, k, v, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, **kw)


@contextmanager
def _fast_decoding(model):
    """Two MPS (torch 2.3 / transformers 4.44) work-arounds for sampling; same maths.

    1. nn.Linear gets 2-D inputs ([n, d] instead of [n, 1, d]): on MPS the
       3-D form runs n separate products and reads the weights n times
       (10 Llama samples: 629 -> 174 ms per step).
    2. Grouped-query attention without ``repeat_kv``: transformers copies the
       whole K/V cache 3x (Llama) per layer and per step; on ~1700-token RAG
       prompts that is ~0.6 GB of copies per sample per step and pushes MPS
       into swap (2 samples: 409 -> 143 ms per step).
    Only used for sampling, so greedy answers keep the exact Phase 1/2 code path.
    """
    import transformers.models.llama.modeling_llama as llama
    import transformers.models.qwen2.modeling_qwen2 as qwen2

    patch_attn = getattr(model.config, "_attn_implementation", "") == "sdpa"
    saved = (torch.nn.Linear.forward, F.scaled_dot_product_attention, llama.repeat_kv, qwen2.repeat_kv)
    torch.nn.Linear.forward = _flat_linear
    if patch_attn:
        F.scaled_dot_product_attention = _gqa_sdpa
        llama.repeat_kv = qwen2.repeat_kv = lambda x, n_rep: x
    try:
        yield
    finally:
        torch.nn.Linear.forward, F.scaled_dot_product_attention, llama.repeat_kv, qwen2.repeat_kv = saved


@torch.no_grad()
def sample_answers(messages: list[dict], model_id: str, *, n: int, max_new_tokens: int, seed: int) -> list[dict]:
    """N answers sampled at ``TEMPERATURE`` for one prompt.

    Hand-written sampling loop instead of ``generate(num_return_sequences=n)``:
    the prompt is encoded once and its KV cache copied n times, and only the
    last position's logits are computed. With transformers 4.44, ``generate``
    re-encodes the prompt n times and keeps fp32 logits for every prompt
    position (~8 GB for a RAG prompt with Llama 3B), which does not fit in 16 GB.
    Token log-probs are those of the sampling distribution (temperature
    applied), as ``compute_transition_scores`` on sampled outputs gives.
    """
    _, model = load_model(model_id)
    with _fast_decoding(model):
        return _sample(messages, model_id, n=n, max_new_tokens=max_new_tokens, seed=seed)


KV_BUDGET_BYTES = 1.0e9  # KV cache of the samples decoded together (stay well inside MPS memory)


def _kv_bytes_per_token(model) -> int:
    c = model.config
    head_dim = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
    kv_heads = getattr(c, "num_key_value_heads", None) or c.num_attention_heads
    return c.num_hidden_layers * 2 * kv_heads * head_dim * 2  # K and V, fp16


def _sample(messages: list[dict], model_id: str, *, n: int, max_new_tokens: int, seed: int) -> list[dict]:
    """Encode the prompt once, then decode the n samples in groups whose KV cache
    fits ``KV_BUDGET_BYTES`` (all 10 at once for short prompts; groups of ~4
    for Llama 3B on RAG prompts of ~1700 tokens, which otherwise exceed the
    memory MPS can use on a 16 GB Mac and stall in swap)."""
    tokenizer, model = load_model(model_id)
    enc = _encode_left(tokenizer, model, [messages])
    dev = model.device
    stops = torch.tensor(sorted(set(_stop_token_ids(tokenizer, model))), device=dev)
    torch.manual_seed(seed)  # sampling runs on the device (no per-step copy of the vocabulary to the CPU)

    out = model.model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], use_cache=True)
    prompt_past = out.past_key_values
    if not isinstance(prompt_past, tuple):
        prompt_past = prompt_past.to_legacy_cache()
    prompt_logits = model.lm_head(out.last_hidden_state[:, -1]).float()
    del out
    total_len = enc["input_ids"].shape[1] + max_new_tokens
    group = max(1, min(n, int(KV_BUDGET_BYTES // (_kv_bytes_per_token(model) * total_len))))

    res = []
    for g0 in range(0, n, group):
        k = min(group, n - g0)
        res += _decode_group(tokenizer, model, prompt_past, prompt_logits, enc["attention_mask"], stops,
                             k=k, max_new_tokens=max_new_tokens)
        _free()
    del prompt_past
    _free()
    return res


def _decode_group(tokenizer, model, prompt_past, prompt_logits, prompt_mask, stops, *, k: int,
                  max_new_tokens: int) -> list[dict]:
    dev = model.device
    past = tuple((kk.repeat_interleave(k, 0), vv.repeat_interleave(k, 0)) for kk, vv in prompt_past)
    logits = prompt_logits.repeat(k, 1)
    attn = prompt_mask.repeat(k, 1)
    finished = torch.zeros(k, dtype=torch.bool, device=dev)
    lengths = torch.full((k,), max_new_tokens, dtype=torch.long)
    tokens, logps = [], []
    for step in range(max_new_tokens):
        logp = torch.log_softmax(logits / TEMPERATURE, dim=-1)
        nxt = torch.multinomial(logp.exp(), 1).squeeze(1)
        tokens.append(nxt)
        logps.append(logp.gather(1, nxt[:, None]).squeeze(1))
        hit = (nxt[:, None] == stops[None, :]).any(1) & ~finished
        lengths = torch.where(hit.cpu(), torch.full_like(lengths, step), lengths)
        finished |= hit
        if bool(finished.all()):
            break
        attn = torch.cat([attn, torch.ones((k, 1), dtype=attn.dtype, device=dev)], dim=1)
        step_out = model(input_ids=nxt[:, None], attention_mask=attn, past_key_values=past, use_cache=True)
        past = step_out.past_key_values
        logits = step_out.logits[:, -1].float()
        if step % 4 == 3:  # the cache grows by one token per step; MPS keeps the old buffers otherwise
            del step_out
            _free()
    seqs = torch.stack(tokens, 1).cpu().tolist()
    lps = torch.stack(logps, 1).float().cpu().tolist()
    del past, logits
    res = []
    for seq, lp, m in zip(seqs, lps, lengths.tolist()):
        token_lp = [round(x, 5) for x in lp[:m]]
        res.append({
            "text": tokenizer.decode(seq[:m], skip_special_tokens=True).strip(),
            "token_logprobs": token_lp,
            "mean_logprob": sum(token_lp) / len(token_lp) if token_lp else None,
            "num_tokens": m,
            "truncated": m == max_new_tokens,
        })
    return res


def _free() -> None:
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
