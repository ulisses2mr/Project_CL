"""Model loading plus letter-probability scoring (in a random option order).

Both models in ``config.MODELS`` are small enough to run without quantisation:
fp16 on CUDA/MPS, fp32 on CPU. The chat template is applied exactly once here.
``score_choices`` reads the next-token logits for A/B/C/D instead of decoding
generated text, which is deterministic and works for models that do not follow
output-format instructions well (the medical model is one of those, per its
model card).
"""

from __future__ import annotations

import hashlib
import math
import os
import random
from functools import lru_cache

# isort: off
# Imported first so config can set HF_HOME before transformers is imported.
from qwen_medmcqa.config import (
    GOLD_FIELD,
    ID_FIELD,
    LETTERS,
    MODEL_CONFIG_OVERRIDES,
    OPTION_FIELDS,
    RANDOM_SEED,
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

    Generation here is greedy unless sampling is requested explicitly, but Qwen
    ships a generation config with temperature/top_p/top_k set, which makes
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
# Llama 3.x templates insert "Today Date: ..."; pin it so prompts do not depend on
# when they run. Qwen templates ignore it.
CHAT_TEMPLATE_DATE = "26 Jul 2024"


def apply_chat_template(tokenizer, messages: list[dict[str, str]]) -> str:
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        date_string=CHAT_TEMPLATE_DATE,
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


_MPS_CALLS = 0


def _release_mps_cache(every: int = 25) -> None:
    """Prompts change length every call, so the MPS allocator keeps caching new
    blocks; give them back to the OS every ``every`` calls."""
    global _MPS_CALLS
    if not torch.backends.mps.is_available():
        return
    _MPS_CALLS += 1
    if _MPS_CALLS % every == 0:
        torch.mps.empty_cache()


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
    # Only the next-token logits are needed: run the decoder without a KV cache and
    # project just the last position onto the vocabulary. Projecting every position
    # (model(...).logits) costs seq_len x vocab per call (~0.4 GB for a 1.5k-token
    # prompt with Qwen's 152k vocabulary) and made the MPS cache grow without bound.
    hidden = model.base_model(**inputs, use_cache=False).last_hidden_state[:, -1]
    logits = model.get_output_embeddings()(hidden)[0].float()
    token_logprobs = torch.log_softmax(logits, dim=-1)
    _release_mps_cache()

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
# Random option order (removes the "always A" position bias)
# ----------------------------------------------------------------------------
def option_order(question_id: str) -> list[int]:
    """Seeded random order of the 4 options for one question.

    ``order[pos]`` is the original option shown at position ``pos``. It depends
    only on the question id, so every model and every setup sees the same order.
    """
    digest = hashlib.sha256(f"{RANDOM_SEED}:order:{question_id}".encode()).hexdigest()
    order = [0, 1, 2, 3]
    random.Random(int(digest[:12], 16)).shuffle(order)
    return order


def reorder(record: dict, order: list[int]) -> dict:
    """Copy of ``record`` with its options shown in ``order`` (gold index remapped)."""
    options = [str(record[field]) for field in OPTION_FIELDS]
    out = dict(record)
    for field, original in zip(OPTION_FIELDS, order):
        out[field] = options[original]
    out[GOLD_FIELD] = order.index(int(record[GOLD_FIELD]))
    return out


def score_in_random_order(record: dict, build_messages, model_id: str) -> dict:
    """Score the question with its options in a random order, mapped back to A-D.

    A model that does not know the answer tends to pick the first letter; with
    the options shuffled, that letter is a random option instead of always the
    original A. ``build_messages(shown_record)`` returns the chat messages.
    """
    order = option_order(str(record[ID_FIELD]))
    shown = score_choices(build_messages(reorder(record, order)), model_id)
    probs = [0.0] * 4
    for pos, original in enumerate(order):
        probs[original] = shown["option_probs"][pos]
    pred = max(range(4), key=probs.__getitem__)
    return {
        "option_probs": probs,
        "option_logprobs": [math.log(max(p, 1e-12)) for p in probs],
        "confidence": probs[pred],
        "option_order": order,
        "shown_prediction": LETTERS[order.index(pred)],
    }


# ----------------------------------------------------------------------------
# Generation helpers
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
