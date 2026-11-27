"""Model loading and greedy generation with token log-probabilities.

Shared by check_env.py, phase1_baseline.py and later phases (Phase 2 reuses
`generate_with_logprobs` so the generator is held constant across setups).

Device priority: CUDA (4-bit if LOAD_IN_4BIT and bitsandbytes is installed)
> Apple MPS (fp16) > CPU (fp32).
"""

from __future__ import annotations

import math
import os
import sys
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Some ops used by generate() (e.g. torch.isin) lack MPS kernels in torch 2.3; fall back to CPU.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.config import LOAD_IN_4BIT, MAX_NEW_TOKENS, MODEL_ID

Messages = list[dict[str, str]]
CHAT_TEMPLATE_DATE = (
    "26 Jul 2024"  # Llama 3.2 template default; fixed for reproducibility
)

# from_pretrained's precision argument was renamed torch_dtype -> dtype in
# transformers 4.56. The Mac env pins 4.44 (only torch_dtype); Colab ships 5.x
# (torch_dtype deprecated). Pick the name the installed version understands.
_TF_MAJOR_MINOR = tuple(int(x) for x in transformers.__version__.split(".")[:2])
DTYPE_KWARG = "dtype" if _TF_MAJOR_MINOR >= (4, 56) else "torch_dtype"


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@lru_cache(maxsize=2)
def load_model(model_id: str = MODEL_ID, verbose: bool = True):
    """Load (and cache) tokenizer + model. Returns (tokenizer, model)."""
    token = os.getenv("HF_TOKEN") or None
    device = pick_device()
    kwargs: dict = {"token": token}
    quant = "none"
    if device == "cuda":
        kwargs["device_map"] = "auto"
        kwargs[DTYPE_KWARG] = torch.float16
        if LOAD_IN_4BIT:
            try:
                import bitsandbytes  # noqa: F401
                from transformers import BitsAndBytesConfig

                kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_quant_type="nf4",
                )
                quant = "4-bit nf4"
            except ImportError:
                print("WARNING: bitsandbytes not installed — loading in fp16")
    elif device == "mps":
        kwargs[DTYPE_KWARG] = torch.float16
    else:
        kwargs[DTYPE_KWARG] = torch.float32

    tokenizer = AutoTokenizer.from_pretrained(model_id, token=token)
    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    if device != "cuda":
        model.to(device)
    model.eval()
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    if verbose:
        print(
            f"Loaded {model_id} on {device} (dtype={kwargs[DTYPE_KWARG]}, quant={quant})"
        )
    return tokenizer, model


def apply_chat_template(tokenizer, messages: Messages) -> str:
    """Render chat messages exactly once with the model's own template.

    Prompt builders return plain message lists and never add special tokens
    themselves, so the template (and its <|begin_of_text|>) is applied only here.
    """
    # Llama 3.x templates insert "Today Date: ..."; newer transformers fill it with the
    # real date, which would make prompts depend on when/where they run. Pin it.
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        date_string=CHAT_TEMPLATE_DATE,
    )


@torch.no_grad()
def generate_with_logprobs(
    prompt: Messages | str,
    model_id: str = MODEL_ID,
    max_new_tokens: int = MAX_NEW_TOKENS,
) -> dict:
    """Greedy decoding (temperature=0) with per-token log-probabilities.

    `prompt` is a list of chat messages (preferred; the chat template is applied
    here) or an already-templated string.

    Returns {"prediction": str, "mean_logprob": float, "token_logprobs": [float],
    "tokens": [str], "num_tokens": int}. Log-probs are taken from the raw
    (unprocessed) logits via log_softmax and cover the generated content
    tokens, excluding the end-of-turn/eos token.
    """
    tokenizer, model = load_model(model_id)
    text = prompt if isinstance(prompt, str) else apply_chat_template(tokenizer, prompt)
    # The template already contains <|begin_of_text|>; don't add it twice.
    inputs = tokenizer(text, return_tensors="pt", add_special_tokens=False).to(
        model.device
    )

    out = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        temperature=None,
        top_p=None,
        num_beams=1,
        output_logits=True,
        return_dict_in_generate=True,
        pad_token_id=tokenizer.pad_token_id,
    )
    prompt_len = inputs["input_ids"].shape[1]
    gen_ids = out.sequences[0, prompt_len:].tolist()

    special = set(tokenizer.all_special_ids)
    token_logprobs: list[float] = []
    kept_ids: list[int] = []
    for step, tok_id in enumerate(gen_ids):
        if tok_id in special:
            if tok_id in _eos_ids(model, tokenizer):
                break
            continue
        logits = out.logits[step][0].float()
        lp = torch.log_softmax(logits, dim=-1)[tok_id].item()
        token_logprobs.append(lp)
        kept_ids.append(tok_id)

    prediction = tokenizer.decode(kept_ids, skip_special_tokens=True).strip()
    finite = [x for x in token_logprobs if math.isfinite(x)]
    mean_lp = sum(finite) / len(finite) if finite else float("nan")

    # Release per-call GPU buffers. On MPS the caching allocator otherwise keeps
    # growing with every distinct prompt length (observed >20 GB on a 16 GB Mac,
    # pushing the model into swap). Does not affect outputs.
    del out, inputs
    if model.device.type == "mps":
        torch.mps.empty_cache()
    elif model.device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "prediction": prediction,
        "mean_logprob": mean_lp,
        "token_logprobs": token_logprobs,
        "tokens": tokenizer.convert_ids_to_tokens(kept_ids),
        "num_tokens": len(kept_ids),
    }


def _eos_ids(model, tokenizer) -> set[int]:
    eos = model.generation_config.eos_token_id
    ids = set(eos if isinstance(eos, list) else [eos]) if eos is not None else set()
    if tokenizer.eos_token_id is not None:
        ids.add(tokenizer.eos_token_id)
    return ids
