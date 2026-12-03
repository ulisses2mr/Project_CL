"""Prompt builders for MedMCQA multiple-choice questions.

All prompts are chat-message lists; the model's chat template is applied once
in :mod:`qwen_medmcqa.models`, never here.
"""

from __future__ import annotations

from qwen_medmcqa.config import LETTERS, OPTION_FIELDS, QUESTION_FIELD

MC_SYSTEM = (
    "You are a medical expert answering a multiple-choice exam question. "
    "Reply with exactly one letter — A, B, C or D — and nothing else."
)


def option_texts(record: dict) -> list[str]:
    """The four option texts in A/B/C/D order."""
    return [str(record[field]) for field in OPTION_FIELDS]


def format_question_block(record: dict) -> str:
    lines = [f"Question: {record[QUESTION_FIELD]}"]
    for letter, text in zip(LETTERS, option_texts(record)):
        lines.append(f"{letter}. {text}")
    return "\n".join(lines)


def _answer_instruction() -> str:
    return "Answer with a single letter (A, B, C or D) and nothing else.\nAnswer:"


def build_zero_shot_prompt(record: dict) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": MC_SYSTEM},
        {
            "role": "user",
            "content": f"{format_question_block(record)}\n\n{_answer_instruction()}",
        },
    ]


def build_few_shot_prompt(record: dict, examples: list[dict]) -> list[dict[str, str]]:
    """Shots are prior user/assistant turns; each assistant answer is just a letter."""
    messages: list[dict[str, str]] = [{"role": "system", "content": MC_SYSTEM}]
    for example in examples:
        gold = int(example["cop"])
        messages.append(
            {
                "role": "user",
                "content": f"{format_question_block(example)}\n\n{_answer_instruction()}",
            }
        )
        messages.append({"role": "assistant", "content": LETTERS[gold]})
    messages.append(
        {
            "role": "user",
            "content": f"{format_question_block(record)}\n\n{_answer_instruction()}",
        }
    )
    return messages
