"""Task 2.2: LLM entity extraction + a no-LLM heuristic for retrieval-only testing.

The model is imported lazily inside extract_entities, so importing this module
never loads torch.
"""

from __future__ import annotations

import json
import re
import sys
from typing import TYPE_CHECKING

from src.config import MODEL_ID

if TYPE_CHECKING:  # only for annotations
    from src.model_utils import Messages

ENTITY_LIMIT = 5
ENTITY_MAX_NEW_TOKENS = 64

ENTITY_SYSTEM_PROMPT = (
    "You extract medical entities from text. You reply with a JSON array of strings "
    "and nothing else — no prose, no markdown fences, no explanation."
)

ENTITY_STOPWORDS = frozenset(
    """a an the and or of in on at to for from by with without into over under about between
    is are was were be been being do does did done has have had can could should would may
    might must will shall what which who whom whose when where why how this that these those
    it its their there here i you we they he she them his her our your
    question questions answer answers entity entities json list array none null
    n/a na nothing all any each both either some more most other such than
    patient patients doctor doctors medical medicine oncology oncologic cancer cancers
    treatment treatments therapy therapies drug drugs disease diseases gene genes
    biomarker biomarkers option options following recommend recommended
    cannot cant unable sorry apologise apologize information provided context based""".split()
)

_FENCE_RE = re.compile(r"```(?:json)?", re.IGNORECASE)
_BULLET_RE = re.compile(r"^\s*(?:[-*•·]|\d+[.)])\s*")
_PREFIX_RE = re.compile(r"^\s*entities?\s*:\s*", re.IGNORECASE)


def build_entity_extraction_prompt(question: str) -> "Messages":
    return [
        {"role": "system", "content": ENTITY_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                "Extract the medical entities from the question below. Entity types to "
                "look for: drugs, diseases, genes, treatments, biomarkers. Use the exact "
                "names as they appear in the question — do not add entities that are not "
                "mentioned, and do not split drug combinations or multi-word names. "
                "If an entity is an abbreviation, write its full name instead, as meant "
                "in this question. Return at most 5 entities.\n"
                # No concrete entity names here: the 3B model copied them into its
                # answers (e.g. an example name like "FOLFOX" leaking into unrelated questions).
                "Reply with ONLY a JSON array of strings.\n\n"
                f"Question: {question}\nEntities:"
            ),
        },
    ]


def _json_list_candidates(text: str) -> list | None:
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        data = None
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for value in data.values():
            if isinstance(value, list):
                return value
    match = re.search(r"\[[^\[\]]*\]", text)
    if match:
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError:
            return None
        if isinstance(data, list):
            return data
    return None


def _clean_entity(value, *, strict: bool = False) -> str | None:
    raw = str(value).strip()
    if strict and (re.search(r"[.!?]", raw) or len(raw.split()) > 4):
        return None
    text = _BULLET_RE.sub("", raw).strip()
    text = text.strip("`\"'“”‘’[](){} ")
    text = re.sub(r"\s+", " ", text).strip(" .;:,")
    if not 2 <= len(text) <= 80:
        return None
    if not re.search(r"[A-Za-z]", text):
        return None
    words = [w.strip(".,;:()[]'\"") for w in text.casefold().split()]
    if all(w in ENTITY_STOPWORDS for w in words):
        return None
    if text.count(" ") > 6:
        return None
    return text


def parse_entity_list(raw: str) -> list[str]:
    """Turn the model's raw answer into a clean, de-duplicated entity list."""
    if not raw or not raw.strip():
        return []
    text = _FENCE_RE.sub(" ", raw).strip()
    candidates = _json_list_candidates(text)
    fallback = candidates is None
    if fallback:
        text = _PREFIX_RE.sub("", text)
        candidates = re.split(r"[,;\n]", text)

    out: list[str] = []
    seen: set[str] = set()
    for value in candidates:
        entity = _clean_entity(value, strict=fallback)
        if entity is None:
            continue
        key = entity.casefold()
        if key in seen:
            continue
        seen.add(key)
        out.append(entity)
        if len(out) == ENTITY_LIMIT:
            break
    return out


def _content_tokens(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.casefold()) if t not in ENTITY_STOPWORDS]


def ground_entities(entities: list[str], question: str) -> list[str]:
    """Keep only entities actually mentioned in the question.

    An entity is kept when every content token of it occurs in the question, so
    hallucinated or prompt-copied names never reach Wikidata.
    """
    q_tokens = set(re.findall(r"[a-z0-9]+", question.casefold()))
    acronyms = {a.casefold() for a in re.findall(r"\b[A-Z][A-Za-z0-9]*[A-Z][A-Za-z0-9]*\b", question)}
    kept = []
    for e in entities:
        toks = _content_tokens(e) or re.findall(r"[a-z0-9]+", e.casefold())
        if toks and all(t in q_tokens for t in toks):
            kept.append(e)
        elif _initials(e) in acronyms:  # expansion of an acronym in the question
            kept.append(e)
    return kept


def _initials(name: str) -> str:
    """'cutaneous squamous cell carcinoma' -> 'cscc' (hyphens split words)."""
    return "".join(w[0] for w in re.findall(r"[a-z0-9]+", name.casefold()))


def extract_entities(
    question: str, *, model_id: str = MODEL_ID, max_new_tokens: int = ENTITY_MAX_NEW_TOKENS
) -> list[str]:
    """Task 2.2: LLM → JSON array → clean list of strings (never raises on bad JSON)."""
    from src.model_utils import generate_with_logprobs  # lazy: keeps torch out of imports

    res = generate_with_logprobs(
        build_entity_extraction_prompt(question), model_id=model_id, max_new_tokens=max_new_tokens
    )
    entities = ground_entities(parse_entity_list(res["prediction"]), question)
    if not entities:
        print(f"WARNING: no entities parsed from {res['prediction']!r}", file=sys.stderr)
    return entities


def heuristic_entities(question: str) -> list[str]:
    """Test-only (no LLM): runs of non-stopword tokens, longest phrases first."""
    tokens = re.findall(r"[A-Za-z0-9][A-Za-z0-9\-/]*", question)
    runs, cur = [], []
    for tok in tokens:
        if tok.casefold() in ENTITY_STOPWORDS:
            if cur:
                runs.append(" ".join(cur))
                cur = []
        else:
            cur.append(tok)
    if cur:
        runs.append(" ".join(cur))
    runs.sort(key=lambda r: -len(r.split()))
    out: list[str] = []
    for r in runs:
        e = _clean_entity(r)
        if e and e.casefold() not in {x.casefold() for x in out}:
            out.append(e)
    return out[:ENTITY_LIMIT]