"""Shared configuration for all phases.

Every phase imports its constants from here — do not redeclare them in
phase-specific files. Paths are resolved against the repository root so the
scripts behave the same whether they are run from the root or elsewhere.
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

try:
    from dotenv import load_dotenv
    # loads HF_TOKEN / LOAD_IN_4BIT from .env
    load_dotenv(ROOT / ".env")
except ImportError:
    pass

RANDOM_SEED = 42
MODEL_ID = "meta-llama/Llama-3.2-3B-Instruct"
BASIC_MODEL_ID = "meta-llama/Llama-3.2-1B-Instruct"

DATA_DIR = str(ROOT / "data") + os.sep
OUTPUT_DIR = str(ROOT / "outputs") + os.sep

# Split proportions (of the ~2062 questions)
CALIB_FRAC = 0.10  # ~206 questions, used only for threshold τ in Phase 4
TEST_FRAC = 0.20  # ~412 questions, held out until final evaluation
# Remaining ~1444 questions: available for few-shot sampling / dev

# Inference
MAX_NEW_TOKENS = 256    # maximum length of the answer the language model is allowed to generate for each question, might be worth changing
TEMPERATURE = 0.0  # randomness of the model's text generation, 0.0 enforces greedy decoding, the model's answers are completely reproducible for the baseline phases (Phases 0–3), Phase 4 needs higher temperature (0.7) for semantic entropy sampling, which requires diverse, randomized outputs
FEW_SHOT_K = 3     # number of example question-answer pairs (shots) injected into prompt for the few-shot evaluation setup, for each test question, the pipeline samples this number of examples (k=3) from the development dataset to show the model how to format its answers

# Loading. 4-bit needs ~8 GB VRAM and bitsandbytes; set LOAD_IN_4BIT=0 in .env
LOAD_IN_4BIT = os.getenv("LOAD_IN_4BIT", "1") not in {"0", "false", "False", ""}
