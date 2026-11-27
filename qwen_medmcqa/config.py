"""Configuration for the Qwen2.5-0.5B models on the MedMCQA dataset.

Paths are resolved against the repository root, and the Hugging Face cache is
kept inside the project (``.hf-cache/``, gitignored) unless HF_HOME is already
set, so weights and dataset files never leave the repository.
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Must happen before transformers / datasets / huggingface_hub are imported.
os.environ.setdefault("HF_HOME", str(ROOT / ".hf-cache"))

try:
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")  # HF_TOKEN for gated or rate-limited downloads
except ImportError:
    pass

RANDOM_SEED = 42

# Baseline = official Qwen instruct model. Med = community continued-pretrained /
# SFT model trained from Qwen2.5-0.5B (not from the Instruct model) — see
# load_new.md. Keys are used as short model names in output filenames.
MODELS = {
    "baseline_instruct": "Qwen/Qwen2.5-0.5B-Instruct",
    "med_post_trained": "Rumiii/Qwen2.5-0.5B-Med-Post-Trained-92k",
}
DEFAULT_MODELS = tuple(MODELS)

# The community repo was uploaded by transformers 5: its tokenizer.json serialises
# merges in a format tokenizers 0.19 cannot parse, and its config stores the RoPE
# base under the new "rope_parameters" key. The files are otherwise identical to
# Qwen2.5-0.5B (same vocab, merges and added tokens), so reuse the official
# tokenizer and restore rope_theta=1e6, the Qwen2.5 value.
MED_MODEL_ID = MODELS["med_post_trained"]
TOKENIZER_OVERRIDES = {MED_MODEL_ID: "Qwen/Qwen2.5-0.5B-Instruct"}
MODEL_CONFIG_OVERRIDES = {MED_MODEL_ID: {"rope_theta": 1_000_000.0}}


def model_slug(model_id: str) -> str:
    """Short, filename-safe name for a config key or Hugging Face model id."""
    for key, hub_id in MODELS.items():
        if model_id in (key, hub_id):
            return key
    return model_id.rstrip("/").split("/")[-1].replace(".", "_")


def resolve_model(name: str) -> str:
    """Accept either a config key or a full Hugging Face model id."""
    return MODELS.get(name, name)


# ── MedMCQA ───────────────────────────────────────────────────────────────────
DATASET_ID = "openlifescienceai/medmcqa"
ID_FIELD = "id"
QUESTION_FIELD = "question"
OPTION_FIELDS = ("opa", "opb", "opc", "opd")
GOLD_FIELD = "cop"  # 0=A, 1=B, 2=C, 3=D  the answer  
SUBJECT_FIELD = "subject_name"
TOPIC_FIELD = "topic_name"
LETTERS = ("A", "B", "C", "D")

# ── Paths ─────────────────────────────────────────────────────────────────────
DATA_DIR = ROOT / "data" / "medmcqa"
SPLITS_DIR = DATA_DIR / "splits"
DEV_PATH = SPLITS_DIR / "dev.json"
CALIB_PATH = SPLITS_DIR / "calibration.json"
TEST_PATH = SPLITS_DIR / "test.json"

OUTPUT_DIR = ROOT / "outputs" / "qwen_medmcqa"
PHASE1_DIR = OUTPUT_DIR / "phase1"
PHASE2_DIR = OUTPUT_DIR / "phase2"
CACHE_DIR = PHASE2_DIR / "cache"

# ── Fixed split proportions (same policy as the original project) ────────────
CALIB_FRAC = 0.10  # reserved for a future abstention threshold
TEST_FRAC = 0.20  # held out until the final comparison
FEW_SHOT_K = 3

# ── Inference ─────────────────────────────────────────────────────────────────
MAX_ENTITY_TOKENS = 64
ENTITY_LIMIT = 5
TRIPLE_PROMPT_CAP = 40
WIKIDATA_SLEEP_S = 0.3
