"""Environment sanity check (Task 0.1).

    uv run src/check_env.py            # Llama 3.2 3B Instruct
    uv run src/check_env.py --smoke    # Llama 3.2 1B Instruct (faster)

Checks: accelerator (CUDA / Apple MPS / CPU) and memory, HF token present,
model loads, one short chat generation is coherent, and token log-probs are
finite negative numbers (needed by the Phase 4 log-prob baseline).
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Some ops used by generate() (e.g. torch.isin) lack MPS kernels in torch 2.3; fall back to CPU.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import torch
import transformers

from src.config import BASIC_MODEL_ID, LOAD_IN_4BIT, MODEL_ID
from src.model_utils import generate_with_logprobs, load_model, pick_device


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", default=MODEL_ID, help=f"default: {MODEL_ID}")
    parser.add_argument(
        "--smoke", action="store_true", help=f"use {BASIC_MODEL_ID} instead"
    )
    args = parser.parse_args()
    model_id = BASIC_MODEL_ID if args.smoke else args.model

    print("Model        :", model_id)
    print("Python       :", sys.version.split()[0])
    print("torch        :", torch.__version__)
    print("transformers :", transformers.__version__)
    device = pick_device()
    print("Device       :", device)
    if device == "cuda":
        props = torch.cuda.get_device_properties(0)
        vram = props.total_memory / 1e9
        print(f"GPU          : {props.name} ({vram:.1f} GB VRAM)")
        if vram < 16 and not LOAD_IN_4BIT:
            print("WARNING: <16 GB VRAM with LOAD_IN_4BIT=0 — fp16 3B may not fit")
    elif device == "mps":
        print("GPU          : Apple Silicon (MPS, fp16, unified memory; no 4-bit)")
    else:
        print("WARNING: no GPU — fp32 on CPU will be very slow; consider Google Colab")
    print("HF_TOKEN set :", bool(os.getenv("HF_TOKEN")))

    t0 = time.time()
    try:
        load_model(model_id)
    except OSError as e:
        print(f"FAIL: could not load {model_id}: {e}")
        print("  -> accept the licence on the HF model page and put HF_TOKEN in .env")
        return 1
    print(f"Model loaded in {time.time() - t0:.1f}s")

    msgs = [{"role": "user", "content": "In one sentence, what is chemotherapy?"}]
    t0 = time.time()
    res = generate_with_logprobs(msgs, model_id=model_id, max_new_tokens=48)
    print(f"Generation ({time.time() - t0:.1f}s): {res['prediction']!r}")

    lps = res["token_logprobs"]
    if not res["prediction"] or not lps:
        print("FAIL: empty generation")
        return 1
    if not all(math.isfinite(x) and x <= 0 for x in lps):
        print(
            "FAIL: log-probs not finite/negative — with 4-bit try LOAD_IN_4BIT=0 or 8-bit"
        )
        return 1
    print(
        f"Log-probs OK : {len(lps)} tokens, mean={res['mean_logprob']:.3f}, first={lps[:3]}"
    )
    print("Environment check PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
