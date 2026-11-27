"""Prompt builders for MedMCQA multiple-choice questions.

All prompts are chat-message lists; the model's chat template is applied once
in :mod:`qwen_medmcqa.models`, never here.
"""

from __future__ import annotations

from qwen_medmcqa.config import (
    ENTITY_LIMIT,
    LETTERS,
    OPTION_FIELDS,
    QUESTION_FIELD,
    TRIPLE_PROMPT_CAP,
)

MC_SYSTEM = (
    "You are a medical expert answering a multiple-choice exam question. "
    "Reply with exactly one letter — A, B, C or D — and nothing else."
)

ENTITY_SYSTEM = (
    "You extract medical entities from text. Reply with a JSON array of strings "
    "and nothing else — no prose, no markdown fences, no explanation."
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


def build_rag_prompt(record: dict, triples: list[str]) -> list[dict[str, str]]:
    """Grounded prompt when triples exist, explicit no-context fallback otherwise."""
    triples = [str(t).strip() for t in triples if str(t).strip()]
    if triples:
        shown = "\n".join(f"- {triple}" for triple in triples[:TRIPLE_PROMPT_CAP])
        context = (
            "Use the following knowledge triples, retrieved from Wikidata, to answer the "
            "question. If they are insufficient, answer from your own medical knowledge.\n\n"
            f"Knowledge triples:\n{shown}\n\n"
        )
    else:
        context = (
            "No relevant structured knowledge was retrieved for this question. "
            "Answer from your own medical knowledge.\n\n"
        )
    user = f"{context}{format_question_block(record)}\n\n{_answer_instruction()}"
    return [{"role": "system", "content": MC_SYSTEM}, {"role": "user", "content": user}]


def build_entity_prompt(question: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": ENTITY_SYSTEM},
        {
            "role": "user",
            "content": (
                "Extract the medical entities (drugs, diseases, genes, treatments, "
                "biomarkers) from the question below. Use the exact names as they appear; "
                'do not split drug combinations (keep "FOLFOX" as one entity). Return at '
                f'most {ENTITY_LIMIT} entities as a JSON array, e.g. ["EGFR", "gefitinib"].\n\n'
                f"Question: {question}\nEntities:"
            ),
        },
    ]
