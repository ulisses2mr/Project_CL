"""Environment sanity check (Phase 0, Step 1.3).

Run this before anything else — it is far cheaper to debug here than at 2 AM
before a checkpoint:

    python src/check_env.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.config import LOAD_IN_4BIT, MODEL_ID, BASIC_MODEL_ID


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL_ID, help=f"default: {MODEL_ID}")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help=f"check the small generator instead ({BASIC_MODEL_ID})",
    )
    args = parser.parse_args()
    model_id = BASIC_MODEL_ID if args.smoke else args.model

    print("Model   :", model_id)
    print("Python  :", sys.version.split()[0])
    print("torch   :", torch.__version__)
    import transformers

    print("transformers:", transformers.__version__)

    has_cuda = torch.cuda.is_available()
    print("CUDA available:", has_cuda)
    if has_cuda:
        props = torch.cuda.get_device_properties(0)
        print("GPU :", props.name)
        print("VRAM:", round(props.total_memory / 1e9, 1), "GB")


    kwargs = {"device_map": "auto"}
    if has_cuda:
        kwargs["torch_dtype"] = torch.float16
    else:
        print("WARNING: no GPU detected — loading in fp32 on CPU (very slow inference)")
        kwargs["torch_dtype"] = torch.float32

    if LOAD_IN_4BIT and has_cuda:
        try:
            import bitsandbytes  # noqa: F401

            kwargs["load_in_4bit"] = True
            print("Quantisation: 4-bit (bitsandbytes)")
        except ImportError:
            print("WARNING: bitsandbytes not installed — falling back to fp16")
    elif LOAD_IN_4BIT:
        print("Quantisation: disabled (needs a CUDA device)")

    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    model.eval()
    print("Model loaded successfully")
    
    tokenizer = AutoTokenizer.from_pretrained(model_id)

    # The Phase 4 uncertainty estimator depends on score extraction; fail early
    # if this combination produces unusable log-probs.
    inputs = tokenizer("Question: What is 2+2?\nAnswer:", return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=4,
            do_sample=False,
            return_dict_in_generate=True,
            output_scores=True,
        )
    if not out.scores:
        print("FAIL: output_scores=True returned no scores")
        return 1
    first = torch.nn.functional.log_softmax(out.scores[0][0], dim=-1)
    if not torch.isfinite(first).any():
        print("FAIL: log-probs are all -inf (see plan.md 4.5 — try load_in_8bit)")
        return 1
    print("Log-prob extraction OK (finite scores)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
