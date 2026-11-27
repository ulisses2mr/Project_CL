"""Qwen2.5 loading plus letter-probability scoring and greedy generation.

Both models in ``config.MODELS`` are small enough to run without quantisation:
fp16 on CUDA/MPS, fp32 on CPU. The chat template is applied exactly once here.
``score_choices`` reads the next-token logits for A/B/C/D instead of decoding
generated text, which is deterministic and works for models that do not follow
output-format instructions well (the medical model is one of those, per its
model card).
"""

from __future__ import annotations

import os
from functools import lru_cache

# isort: off
# Imported first so config can set HF_HOME before transformers is imported.
from qwen_medmcqa.config import (
    LETTERS,
    MAX_ENTITY_TOKENS,
    MODEL_CONFIG_OVERRIDES,
    TOKENIZER_OVERRIDES,
)

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer
# isort: on

# from_pretrained's precision argument was renamed torch_dtype -> dtype in
# transformers 4.56 (transformers 5.x deprecates torch_dtype).
_TF_MAJOR_MINOR = tuple(int(x) for x in transformers.__version__.split(".")[:2])
DTYPE_KWARG = "dtype" if _TF_MAJOR_MINOR >= (4, 56) else "torch_dtype"


# ----------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------
def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _clear_sampling_defaults(model: AutoModelForCausalLM) -> None:
    """Drop the sampling defaults from the model's generation config.

    ``generate_text`` is always greedy (``do_sample=False``), but Qwen ships a
    generation config with temperature/top_p/top_k set, which makes
    transformers warn that those values are ignored.
    """
    for name in ("temperature", "top_p", "top_k"):
        setattr(model.generation_config, name, None)


@lru_cache(maxsize=4)
def load_model(model_id: str) -> tuple[AutoTokenizer, AutoModelForCausalLM]:
    """Load and cache tokenizer + model (fp16 on GPU, fp32 on CPU)."""
    token = os.getenv("HF_TOKEN") or None
    device = pick_device()
    dtype = torch.float32 if device == "cpu" else torch.float16

    kwargs: dict = {"token": token, DTYPE_KWARG: dtype}
    if device == "cuda":
        kwargs["device_map"] = "auto"
    kwargs.update(MODEL_CONFIG_OVERRIDES.get(model_id, {}))

    tokenizer_id = TOKENIZER_OVERRIDES.get(model_id, model_id)
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_id, token=token)
    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    if device != "cuda":  # with device_map="auto" the model is already placed
        model.to(device)
    model.eval()
    _clear_sampling_defaults(model)

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    print(f"Loaded {model_id} on {device} ({kwargs[DTYPE_KWARG]})")
    return tokenizer, model


# ----------------------------------------------------------------------------
# Prompt encoding
# ----------------------------------------------------------------------------
def apply_chat_template(tokenizer, messages: list[dict[str, str]]) -> str:
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )


def _encode(tokenizer, model, messages: list[dict[str, str]]):
    """Chat-template the messages and tokenize them on the model's device."""
    text = apply_chat_template(tokenizer, messages)
    return tokenizer(text, return_tensors="pt", add_special_tokens=False).to(
        model.device
    )


# ----------------------------------------------------------------------------
# Letter-probability scoring
# ----------------------------------------------------------------------------
@lru_cache(maxsize=4)
def _letter_token_ids(model_id: str) -> tuple[tuple[int, ...], ...]:
    """Token ids that can start each option letter ("A" and " A")."""
    tokenizer, _ = load_model(model_id)
    per_letter: list[tuple[int, ...]] = []
    for letter in LETTERS:
        ids: list[int] = []
        for text in (letter, f" {letter}"):
            encoded = tokenizer.encode(text, add_special_tokens=False)
            if len(encoded) == 1:  # only unambiguous single-token variants
                ids.append(encoded[0])
        if not ids:
            ids = [tokenizer.encode(letter, add_special_tokens=False)[-1]]
        per_letter.append(tuple(sorted(set(ids))))
    return tuple(per_letter)


@torch.no_grad()
def score_choices(messages: list[dict[str, str]], model_id: str) -> dict:
    """Probability of each option letter as the model's next token.

    The probability of a letter is the summed probability mass of its token
    variants ("A" and " A"), then the four letter scores are normalised with a
    softmax. Returns ``option_probs``, ``option_logprobs`` and ``confidence``
    (the probability of the selected letter).
    """
    tokenizer, model = load_model(model_id)
    inputs = _encode(tokenizer, model, messages)
    # Only the logits are needed, so skip building a KV cache.
    logits = model(**inputs, use_cache=False).logits[0, -1].float()
    token_logprobs = torch.log_softmax(logits, dim=-1)

    letter_scores = torch.stack(
        [
            torch.logsumexp(
                token_logprobs[torch.tensor(ids, device=logits.device)], dim=0
            )
            for ids in _letter_token_ids(model_id)
        ]
    )
    option_logprobs = torch.log_softmax(letter_scores, dim=0)
    option_probs = option_logprobs.exp()
    pred = int(option_probs.argmax())
    return {
        "option_probs": option_probs.tolist(),
        "option_logprobs": option_logprobs.tolist(),
        "confidence": float(option_probs[pred]),
    }


# ----------------------------------------------------------------------------
# Greedy generation
# ----------------------------------------------------------------------------
def _stop_token_ids(tokenizer, model) -> list[int]:
    """EOS ids from the model config plus the tokenizer's EOS and <|im_end|>.

    The medical model's generation config stops on <|endoftext|> while the
    shared Qwen tokenizer uses <|im_end|>, so stop on all of them.
    """
    eos = model.generation_config.eos_token_id
    if eos is None:
        stop_ids: set[int] = set()
    else:
        stop_ids = set(eos if isinstance(eos, list) else [eos])
    for token_id in (
        tokenizer.eos_token_id,
        tokenizer.convert_tokens_to_ids("<|im_end|>"),
    ):
        if token_id is not None:
            stop_ids.add(token_id)
    return sorted(stop_ids)


@torch.no_grad()
def generate_text(
    messages: list[dict[str, str]],
    model_id: str,
    max_new_tokens: int = MAX_ENTITY_TOKENS,
) -> str:
    """Greedy generation used for entity extraction (single-letter scoring uses score_choices)."""
    tokenizer, model = load_model(model_id)
    inputs = _encode(tokenizer, model, messages)
    out = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        eos_token_id=_stop_token_ids(tokenizer, model),
        pad_token_id=tokenizer.pad_token_id,
    )
    prompt_len = inputs["input_ids"].shape[1]
    return tokenizer.decode(out[0][prompt_len:], skip_special_tokens=True).strip()
