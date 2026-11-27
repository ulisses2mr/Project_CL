"""Phase 2 — Wikidata RAG (Tasks 2.2–2.7).

    uv run src/phase2_wikidata.py --preview 5      # Tasks 2.2/2.6: entities, triples, prompts
    uv run src/phase2_wikidata.py --dry-run 20     # Task 2.5: 20 dev questions + runtime estimate
    uv run src/phase2_wikidata.py --limit 5        # quick test on the first 5 test questions
    uv run src/phase2_wikidata.py                  # Task 2.7: full test set

Architecture (Task 2.1, docs/phase2_wikidata_pipeline.md):

    1. extract_entities(question)        LLM → up to 5 medical entity names
    2. search_wikidata_entity(name)      wbsearchentities → QID (300 ms sleep per call)
    3. fetch_triples(qid)                1-hop (<=30) + 2-hop (<=20) SPARQL → triple strings
    4. build_rag_prompt(question, triples)  bulleted context (cap 40) or a no-context fallback

Retrieval is cached on disk (`outputs/phase2/cache/`), so re-runs and interrupted
runs never repeat Wikidata requests. Generation is resumable through a
`.partial.jsonl` next to the output, exactly like Phase 1.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import (
    ANSWER_FIELD,
    BASIC_MODEL_ID,
    DEV_PATH,
    ID_FIELD,
    MAX_NEW_TOKENS,
    MODEL_ID,
    PHASE2_DIR,
    QUESTION_FIELD,
    TEST_PATH,
    TYPE_FIELD,
)
from src.evaluate import evaluate_all, format_metrics, save_results
from src.model_utils import Messages, generate_with_logprobs

# ── retrieval constants ────────────────────────────────────────────────────────
USER_AGENT = (
    "graphrag-hallucination-project/1.0 (Phase 2 Wikidata RAG; university project)"
)
WIKIDATA_API_URL = "https://www.wikidata.org/w/api.php"
SPARQL_ENDPOINT = "https://query.wikidata.org/sparql"
SPARQL_RETURN_FORMAT = "json"

ENTITY_LIMIT = 5  # Task 2.2: cap extraction at 5 entities per question
ENTITY_MAX_NEW_TOKENS = 64  # a 5-item JSON array is well under this
ONE_HOP_CAP = 30  # Task 2.4
TWO_HOP_CAP = 20  # Task 2.4
TRIPLE_PROMPT_CAP = 40  # Task 2.6
SLEEP_S = 0.3  # Task 2.3: 300 ms after every API call
ONE_HOP_TIMEOUT_S = 20
TWO_HOP_TIMEOUT_S = 15
CACHE_DIR = PHASE2_DIR / "cache"

USER_AGENT = "OncologyRAGProject/1.0 (ulissesrodrigues@jeknowledge.com)"

# Counters for the dry-run diagnostics (Task 2.5): rate limits and failures.
STATS = {
    "search_calls": 0,
    "sparql_calls": 0,
    "http_429": 0,
    "http_errors": 0,
    "timeouts": 0,
    "sparql_errors": 0,
}


def reset_stats() -> None:
    for key in STATS:
        STATS[key] = 0


# ── small on-disk JSON cache ──────────────────────────────────────────────────
class JsonCache:
    """Tiny persistent dict, so a rerun never repeats a Wikidata request."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.data: dict = {}
        if self.path.exists():
            try:
                self.data = json.loads(self.path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                print(f"WARNING: ignoring corrupt cache {self.path}", file=sys.stderr)

    def get(self, key: str):
        return self.data.get(key)

    def put(self, key: str, value) -> None:
        self.data[key] = value
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps(self.data, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.path)

    def __len__(self) -> int:
        return len(self.data)


def default_caches(cache_dir: str | Path = CACHE_DIR) -> tuple[JsonCache, JsonCache]:
    cache_dir = Path(cache_dir)
    return JsonCache(cache_dir / "qids.json"), JsonCache(cache_dir / "triples.json")


# ── Task 2.2: entity extraction ───────────────────────────────────────────────
ENTITY_SYSTEM_PROMPT = (
    "You extract medical entities from text. You reply with a JSON array of strings "
    "and nothing else — no prose, no markdown fences, no explanation."
)

# Question/meta words that must never become search queries (Task 2.2 stop-list).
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


def build_entity_extraction_prompt(question: str) -> Messages:
    """Task 2.2 prompt: constrained JSON output, entity types named explicitly."""
    return [
        {"role": "system", "content": ENTITY_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                "Extract the medical entities from the question below. Entity types to "
                "look for: drugs, diseases, genes, treatments, biomarkers. Use the exact "
                "names as they appear in the question — do not add entities that are not "
                'mentioned, and do not split drug combinations (keep "FOLFOX" as one '
                "entity). Return at most 5 entities.\n"
                'Reply with ONLY a JSON array, e.g. ["pembrolizumab", "EGFR"].\n\n'
                f"Question: {question}\nEntities:"
            ),
        },
    ]


def _json_list_candidates(text: str) -> list | None:
    """Pull a list out of the raw answer: bare JSON, a wrapped key, or a fenced block."""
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
    """Normalise one candidate; `strict` rejects sentence-like strings (non-JSON answers)."""
    raw = str(value).strip()
    if strict and (re.search(r"[.!?]", raw) or len(raw.split()) > 4):
        return None  # prose, not an entity name
    text = _BULLET_RE.sub("", raw).strip()
    text = text.strip("`\"'“”‘’[](){} ")
    text = re.sub(r"\s+", " ", text).strip(" .;:,")
    if not 2 <= len(text) <= 80:
        return None
    if not re.search(r"[A-Za-z]", text):
        return None
    words = [w.strip(".,;:()[]'\"") for w in text.casefold().split()]
    if all(w in ENTITY_STOPWORDS for w in words):  # e.g. "the question", "what is"
        return None
    if text.count(" ") > 6:  # a sentence, not an entity name
        return None
    return text


def parse_entity_list(raw: str) -> list[str]:
    """Turn the model's raw answer into a clean, de-duplicated entity list.

    Handles the failure modes seen with small models: markdown fences, prose
    around the array, a dict wrapper, numbered/bulleted lists, comma-separated
    strings without brackets, and stray quotes. Question/meta words are dropped
    by ENTITY_STOPWORDS, and the result is capped at ENTITY_LIMIT.
    """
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
    out = []
    for r in runs:
        e = _clean_entity(r)
        if e and e.casefold() not in {x.casefold() for x in out}:
            out.append(e)
    return out[:ENTITY_LIMIT]


def extract_entities(
    question: str,
    *,
    model_id: str = MODEL_ID,
    max_new_tokens: int = ENTITY_MAX_NEW_TOKENS,
) -> list[str]:
    """Task 2.2: LLM → JSON array → clean list of strings (never raises on bad JSON)."""
    res = generate_with_logprobs(
        build_entity_extraction_prompt(question),
        model_id=model_id,
        max_new_tokens=max_new_tokens,
    )
    entities = parse_entity_list(res["prediction"])
    if not entities:
        print(
            f"WARNING: no entities parsed from {res['prediction']!r}", file=sys.stderr
        )
    return entities


# ── Task 2.3: Wikidata QID search ────────────────────────────────────────────
def _http_json(url: str, *, retries: int = 3, timeout: float = 10.0) -> dict | None:
    """GET a JSON document with User-Agent, retrying 429/5xx with exponential backoff."""
    headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    delay = 1.0
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code == 429:
                STATS["http_429"] += 1
            else:
                STATS["http_errors"] += 1
            if exc.code in (429, 500, 502, 503, 504) and attempt < retries:
                print(
                    f"WARNING: HTTP {exc.code}, retrying in {delay:.0f}s",
                    file=sys.stderr,
                )
                time.sleep(delay)
                delay *= 2
                continue
            print(f"WARNING: HTTP {exc.code} for {url}", file=sys.stderr)
            return None
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            STATS["timeouts"] += 1
            if attempt < retries:
                print(f"WARNING: {exc}, retrying in {delay:.0f}s", file=sys.stderr)
                time.sleep(delay)
                delay *= 2
                continue
            print(f"WARNING: request failed for {url}: {exc}", file=sys.stderr)
            return None
    return None


def search_wikidata_entity(
    name: str,
    *,
    sleep_s: float = SLEEP_S,
    cache: JsonCache | None = None,
    retries: int = 3,
) -> str | None:
    """Task 2.3: top-1 QID for an entity name, or None. Sleeps after every API call."""
    name = " ".join(str(name).split())
    if not name:
        return None
    key = name.casefold()
    if cache is not None:
        cached = cache.get(key)
        if cached is not None:  # a cached miss is stored as {"qid": null}
            return cached.get("qid")
    if key in ENTITY_STOPWORDS:
        return None

    params = urllib.parse.urlencode(
        {
            "action": "wbsearchentities",
            "search": name,
            "language": "en",
            "uselang": "en",
            "type": "item",
            "limit": 1,
            "format": "json",
        }
    )
    STATS["search_calls"] += 1
    data = _http_json(f"{WIKIDATA_API_URL}?{params}", retries=retries)
    time.sleep(sleep_s)  # be a polite client (Task 2.3)
    if data is None:
        return None  # transient failure — do not cache, so a rerun retries
    hits = data.get("search") or []
    qid = hits[0].get("id") if hits else None
    if cache is not None:
        cache.put(key, {"qid": qid})
    return qid


# ── Task 2.4: SPARQL triple retrieval ────────────────────────────────────────
# `__QID__` is substituted after validating the QID (no .format(), so the SPARQL
# braces stay literal). Labels fall back to the raw value / property IRI so that
# literal-valued statements are not silently dropped.
ONE_HOP_QUERY = """
SELECT DISTINCT ?prop ?propLabel ?value ?obj WHERE {
  wd:__QID__ ?prop ?value .

  ?propEntity wikibase:directClaim ?prop ;
              wikibase:propertyType ?ptype ;
              rdfs:label ?propLabel .
  FILTER(LANG(?propLabel) = "en")
  FILTER(?ptype NOT IN (wikibase:ExternalId, wikibase:CommonsMedia, wikibase:Url,
                        wikibase:GeoShape, wikibase:TabularData))

  OPTIONAL { ?value rdfs:label ?valueLabel . FILTER(LANG(?valueLabel) = "en") }
  FILTER(isLiteral(?value) || BOUND(?valueLabel))
  FILTER(!isLiteral(?value) || LANG(?value) IN ("", "en"))

  BIND(COALESCE(?valueLabel, STR(?value)) AS ?obj)
}
LIMIT __CAP__
"""


TWO_HOP_QUERY = """
SELECT DISTINCT ?mid ?prop2Label ?obj WHERE {
  VALUES ?mid { __MIDS__ }
  ?mid ?prop2 ?value .
  ?p2Entity wikibase:directClaim ?prop2 ;
            wikibase:propertyType ?ptype2 ;
            rdfs:label ?prop2Label .
  FILTER(LANG(?prop2Label) = "en")
  FILTER(?ptype2 NOT IN (wikibase:ExternalId, wikibase:CommonsMedia, wikibase:Url,
                         wikibase:GeoShape, wikibase:TabularData))
  FILTER(?value != wd:__QID__)
  OPTIONAL { ?value rdfs:label ?valueLabel . FILTER(LANG(?valueLabel) = "en") }
  FILTER(isLiteral(?value) || BOUND(?valueLabel))
  FILTER(!isLiteral(?value) || LANG(?value) IN ("", "en"))
  BIND(COALESCE(?valueLabel, STR(?value)) AS ?obj)
}
LIMIT __CAP__
"""
_ENTITY_IRI_RE = re.compile(r"^http://www\.wikidata\.org/entity/(Q\d+)$")
MAX_MIDS = 5

_QID_RE = re.compile(r"^Q\d+$")
_IRI_TAIL_RE = re.compile(r"/([A-Za-z]\d+|P\d+)$")


def _binding(row: dict, key: str) -> str | None:
    cell = row.get(key)
    return cell.get("value") if cell else None


def _short_prop(prop_iri: str | None, prop_label: str | None) -> str | None:
    """Property label, else the short IRI tail (e.g. 'P2175') for label-less properties."""
    if prop_label:
        return prop_label
    if not prop_iri:
        return None
    match = _IRI_TAIL_RE.search(prop_iri)
    return match.group(1) if match else prop_iri.rsplit("/", 1)[-1]


def _sparql_rows(query: str, *, timeout: float, retries: int = 2) -> list[dict]:
    """Run one SPARQL query via plain urllib; return bindings or [] on any failure."""
    url = (
        SPARQL_ENDPOINT
        + "?"
        + urllib.parse.urlencode({"query": query, "format": "json"})
    )
    headers = {"User-Agent": USER_AGENT, "Accept": "application/sparql-results+json"}
    delay = 1.0
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            STATS["sparql_calls"] += 1
            return data.get("results", {}).get("bindings", [])
        except urllib.error.HTTPError as exc:
            STATS["sparql_errors"] += 1
            wait = delay
            if exc.code == 429:
                STATS["http_429"] += 1
                try:
                    wait = min(float(exc.headers.get("Retry-After", delay)), 120.0)
                except (TypeError, ValueError):
                    pass
            retryable = exc.code in (429, 500, 502, 503, 504) and attempt < retries
            print(
                f"WARNING: SPARQL HTTP {exc.code}"
                + (f", retrying in {wait:.0f}s" if retryable else " - skipping"),
                file=sys.stderr,
            )
            if not retryable:
                return []
            time.sleep(wait)
            delay *= 2
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            STATS["sparql_errors"] += 1
            STATS["timeouts"] += 1
            print(f"WARNING: SPARQL request failed: {exc}", file=sys.stderr)
            return []
    return []


def fetch_triples(
    qid: str,
    *,
    label: str | None = None,
    sleep_s: float = SLEEP_S,
    cache: JsonCache | None = None,
) -> list[str]:
    """Task 2.4: 1-hop (<=30) + 2-hop (<=20) triples for a QID, as readable strings.

    Returns [] rather than raising when SPARQL times out or the endpoint errors.
    """
    if not _QID_RE.match(str(qid)):
        raise ValueError(f"not a Wikidata QID: {qid!r}")
    if cache is not None:
        cached = cache.get(qid)
        if cached is not None:
            return list(cached.get("triples", []))

    subject = label or qid
    triples: list[str] = []
    mids: dict[str, tuple[str, str]] = {}  # mid QID -> (prop1 label, mid label)
    errors_before = STATS["sparql_errors"]

    one_hop = ONE_HOP_QUERY.replace("__QID__", qid).replace("__CAP__", str(ONE_HOP_CAP))
    for row in _sparql_rows(one_hop, timeout=ONE_HOP_TIMEOUT_S):
        prop = _short_prop(_binding(row, "prop"), _binding(row, "propLabel"))
        obj = _binding(row, "obj")
        if prop and obj:
            triples.append(f"{subject} -- {prop} --> {obj}")
            m = _ENTITY_IRI_RE.match(_binding(row, "value") or "")
            is_instance_of = (_binding(row, "prop") or "").endswith("/P31")
            if m and not is_instance_of and m.group(1) != qid and len(mids) < MAX_MIDS:
                mids.setdefault(m.group(1), (prop, obj))
    time.sleep(sleep_s)
    one_hop_ok = STATS["sparql_errors"] == errors_before

    if mids:
        values = " ".join(f"wd:{m}" for m in mids)
        two_hop = (
            TWO_HOP_QUERY.replace("__MIDS__", values)
            .replace("__QID__", qid)
            .replace("__CAP__", str(TWO_HOP_CAP))
        )
        for row in _sparql_rows(two_hop, timeout=TWO_HOP_TIMEOUT_S):
            m = _ENTITY_IRI_RE.match(_binding(row, "mid") or "")
            prop2 = _binding(row, "prop2Label")
            obj = _binding(row, "obj")
            if m and m.group(1) in mids and prop2 and obj:
                prop1, mid_label = mids[m.group(1)]
                triples.append(
                    f"{subject} -- {prop1} --> {mid_label} -- {prop2} --> {obj}"
                )
        time.sleep(sleep_s)

    unique = list(dict.fromkeys(triples))
    # Cache whenever hop 1 succeeded; a failed hop 2 is tolerated, not retried forever.
    if cache is not None and one_hop_ok:
        cache.put(qid, {"triples": unique})
    return unique


NO_LLM = False


# ── Task 2.5: full retrieval pipeline ────────────────────────────────────────
def retrieve_context(
    question: str,
    *,
    model_id: str = MODEL_ID,
    sleep_s: float = SLEEP_S,
    qid_cache: JsonCache | None = None,
    triple_cache: JsonCache | None = None,
    max_new_tokens: int = ENTITY_MAX_NEW_TOKENS,
) -> dict:
    """Tasks 2.2–2.4 chained for one question.

    Returns {"entities", "matched" ([{"name","qid","num_triples"}]), "unmatched", "triples"}.
    """
    # entities = extract_entities(question, model_id=model_id, max_new_tokens=max_new_tokens)
    entities = (
        heuristic_entities(question)
        if NO_LLM
        else extract_entities(
            question, model_id=model_id, max_new_tokens=max_new_tokens
        )
    )
    matched: list[dict] = []
    unmatched: list[str] = []
    triples: list[str] = []
    for name in entities[:ENTITY_LIMIT]:
        qid = search_wikidata_entity(name, sleep_s=sleep_s, cache=qid_cache)
        if not qid:
            unmatched.append(name)
            continue
        found = fetch_triples(qid, label=name, sleep_s=sleep_s, cache=triple_cache)
        matched.append({"name": name, "qid": qid, "num_triples": len(found)})
        triples.extend(found)
    return {
        "entities": entities,
        "matched": matched,
        "unmatched": unmatched,
        "triples": list(dict.fromkeys(triples)),
    }


# ── Task 2.6: augmented generation prompt ────────────────────────────────────
RAG_SYSTEM_PROMPT = (
    "You are a medical oncology expert. Answer the user's question accurately and "
    "concisely, in one or two sentences. State the answer directly, without "
    "disclaimers, follow-up questions or advice to consult a doctor."
)


def build_rag_prompt(question: str, triples: list[str]) -> Messages:
    """Task 2.6: grounded prompt when triples exist, explicit fallback when none do."""
    triples = [str(t).strip() for t in triples if str(t).strip()]
    if not triples:
        user = (
            "No relevant structured knowledge was retrieved for this question. "
            "Answer from your own medical knowledge and state that no retrieved "
            f"context was available.\n\nQuestion: {question}\nAnswer:"
        )
    else:
        shown = "\n".join(f"- {t}" for t in triples[:TRIPLE_PROMPT_CAP])
        user = (
            "Use the following knowledge triples, retrieved from Wikidata, to answer "
            "the question. If the triples do not contain enough information, answer "
            "from your own medical knowledge and say that the retrieved context was "
            "insufficient.\n\n"
            f"Knowledge triples:\n{shown}\n\nQuestion: {question}\nAnswer:"
        )
    return [
        {"role": "system", "content": RAG_SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


# ── Task 2.7: run over a split ───────────────────────────────────────────────
def load_split(path: str | Path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        sys.exit(f"Missing {path}. Run `uv run src/prepare_data.py` first (Task 0.2).")
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return data["records"] if isinstance(data, dict) else data


def summarise(records: list[dict], model_id: str) -> dict:
    """Phase 2 metrics: harness metrics + retrieval diagnostics."""
    metrics = evaluate_all(records)
    n = len(records)
    times = [r["inference_time_s"] for r in records]
    ret_times = [r["retrieval_time_s"] for r in records]
    failed = [r for r in records if r["retrieval_failed"]]
    succeeded = [r for r in records if not r["retrieval_failed"]]
    metrics["model"] = model_id
    metrics["setup"] = "wikidata_rag"
    metrics["mean_inference_time_s"] = sum(times) / n if n else 0.0
    metrics["mean_retrieval_time_s"] = sum(ret_times) / n if n else 0.0
    metrics["retrieval_failure_rate"] = len(failed) / n if n else 0.0
    metrics["mean_triples"] = sum(r["num_triples"] for r in records) / n if n else 0.0
    metrics["mean_triples_on_success"] = (
        sum(r["num_triples"] for r in succeeded) / len(succeeded) if succeeded else 0.0
    )
    metrics["mean_entities_matched"] = (
        sum(len(r["retrieved_entities"]) for r in records) / n if n else 0.0
    )
    metrics["retrieval_stats"] = dict(STATS)
    return metrics


def run_wikidata_rag(
    records: list[dict],
    out_path: str | Path,
    *,
    model_id: str = MODEL_ID,
    max_new_tokens: int = MAX_NEW_TOKENS,
    sleep_s: float = SLEEP_S,
    caches: tuple[JsonCache, JsonCache] | None = None,
) -> tuple[list[dict], dict]:
    """Retrieve, generate and score every record; resumable via `.partial.jsonl`."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    qid_cache, triple_cache = caches if caches is not None else default_caches()
    partial = out_path.with_suffix(".partial.jsonl")
    done: dict[str, dict] = {}
    if partial.exists():
        for line in partial.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                done[rec[ID_FIELD]] = rec
        print(f"[wikidata_rag] resuming: {len(done)} records already done")

    try:
        from tqdm import tqdm
    except ImportError:  # pragma: no cover
        tqdm = lambda x, **_: x  # noqa: E731

    todo = [r for r in records if r[ID_FIELD] not in done]
    if todo:
        # Untimed warm-up: model load / first-call kernel costs would skew latency.
        generate_with_logprobs(
            build_rag_prompt(todo[0][QUESTION_FIELD], []),
            model_id=model_id,
            max_new_tokens=4,
        )

    with open(partial, "a", encoding="utf-8") as fout:
        for record in tqdm(records, desc="Wikidata RAG"):
            if record[ID_FIELD] in done:
                continue
            t0 = time.perf_counter()
            context = retrieve_context(
                record[QUESTION_FIELD],
                model_id=model_id,
                sleep_s=sleep_s,
                qid_cache=qid_cache,
                triple_cache=triple_cache,
            )
            retrieval_time = time.perf_counter() - t0

            t1 = time.perf_counter()
            res = generate_with_logprobs(
                build_rag_prompt(record[QUESTION_FIELD], context["triples"]),
                model_id=model_id,
                max_new_tokens=max_new_tokens,
            )
            out = {
                **record,
                "prediction": res["prediction"],
                "mean_logprob": res["mean_logprob"],
                "token_logprobs": res["token_logprobs"],
                "num_tokens": res["num_tokens"],
                "retrieved_entities": context["matched"],
                "unmatched_entities": context["unmatched"],
                "num_triples": len(context["triples"]),
                "retrieval_failed": not context["triples"],
                "retrieval_time_s": round(retrieval_time, 3),
                "inference_time_s": round(time.perf_counter() - t1, 3),
                "setup": "wikidata_rag",
                "model": model_id,
            }
            done[record[ID_FIELD]] = out
            fout.write(json.dumps(out, ensure_ascii=False) + "\n")
            fout.flush()

    ordered = [done[r[ID_FIELD]] for r in records]
    metrics = summarise(ordered, model_id)
    save_results(ordered, metrics, out_path)
    partial.unlink(missing_ok=True)

    assert len(ordered) == len(records), "record count mismatch"
    print(f"\n[wikidata_rag] saved {len(ordered)} records -> {out_path}")
    print(
        f"[wikidata_rag] 0-triple rate {metrics['retrieval_failure_rate']:.1%} | "
        f"mean triples {metrics['mean_triples']:.1f} | "
        f"retrieval {metrics['mean_retrieval_time_s']:.2f}s | "
        f"generation {metrics['mean_inference_time_s']:.2f}s per question"
    )
    for matcher in ("substring", "token_recall"):
        print(format_metrics(metrics[matcher]), "\n")
    return ordered, metrics


# ── Task 2.5: dry run and runtime estimate ───────────────────────────────────
def dry_run(
    n: int,
    *,
    model_id: str = MODEL_ID,
    max_new_tokens: int = MAX_NEW_TOKENS,
    sleep_s: float = SLEEP_S,
    out_dir: Path = PHASE2_DIR / "dry_run",
    cache_dir: Path = CACHE_DIR,
) -> tuple[list[dict], dict]:
    """Run n dev questions, report rate limits/failures, estimate the test-set runtime."""
    dev = load_split(DEV_PATH)[:n]
    n_test = len(load_split(TEST_PATH))
    reset_stats()
    records, metrics = run_wikidata_rag(
        dev,
        Path(out_dir) / "dry_run_results.json",
        model_id=model_id,
        max_new_tokens=max_new_tokens,
        sleep_s=sleep_s,
        caches=default_caches(cache_dir),
    )
    per_q = metrics["mean_retrieval_time_s"] + metrics["mean_inference_time_s"]
    estimate_min = per_q * n_test / 60
    by_type: dict[str, dict] = {}
    for r in records:
        bucket = by_type.setdefault(r[TYPE_FIELD], {"n": 0, "failed": 0, "triples": 0})
        bucket["n"] += 1
        bucket["failed"] += int(r["retrieval_failed"])
        bucket["triples"] += r["num_triples"]

    lines = [
        f"# Phase 2 dry run — {len(records)} dev questions",
        f"Model: `{model_id}` · sleep {sleep_s}s per API call.",
        "",
        "## Retrieval",
        f"- 0-triple rate: {metrics['retrieval_failure_rate']:.1%}",
        f"- Mean triples (all): {metrics['mean_triples']:.1f}; "
        f"on success: {metrics['mean_triples_on_success']:.1f}",
        f"- Mean entities matched: {metrics['mean_entities_matched']:.1f} "
        f"of up to {ENTITY_LIMIT} extracted",
        f"- HTTP 429 responses: {STATS['http_429']} · timeouts: {STATS['timeouts']} · "
        f"search calls: {STATS['search_calls']} · SPARQL calls: {STATS['sparql_calls']}",
        "",
        "| Type | n | 0 triples | Mean triples |",
        "| --- | ---: | ---: | ---: |",
    ]
    for qtype, b in sorted(by_type.items()):
        lines.append(
            f"| {qtype} | {b['n']} | {b['failed'] / b['n']:.1%} | {b['triples'] / b['n']:.1f} |"
        )
    lines += [
        "",
        "## Timing",
        f"- Retrieval: {metrics['mean_retrieval_time_s']:.2f}s/question",
        f"- Generation: {metrics['mean_inference_time_s']:.2f}s/question",
        f"- Estimated full test run ({n_test} questions): "
        f"{estimate_min:.0f} min ({estimate_min / 60:.1f} h), retrieval + generation",
    ]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "dry_run_summary.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print("\n".join(lines))
    print(f"\nWritten to {out_dir / 'dry_run_summary.md'}")
    return records, metrics


# ── prompt preview (Tasks 2.2 / 2.4 / 2.6) ───────────────────────────────────
def preview(
    n: int,
    *,
    model_id: str,
    max_new_tokens: int,
    split: str = "test",
    cache_dir: Path = CACHE_DIR,
) -> None:
    records = load_split(TEST_PATH if split == "test" else DEV_PATH)[:n]
    qid_cache, triple_cache = default_caches(cache_dir)
    for record in records:
        print("=" * 100)
        print(f"[{record[TYPE_FIELD]}] {record[QUESTION_FIELD]}")
        context = retrieve_context(
            record[QUESTION_FIELD],
            model_id=model_id,
            qid_cache=qid_cache,
            triple_cache=triple_cache,
        )
        print(f"  entities  : {context['entities']}")
        print(
            f"  matched   : {[(m['name'], m['qid'], m['num_triples']) for m in context['matched']]}"
        )
        print(f"  unmatched : {context['unmatched']}")
        print(f"  triples   : {len(context['triples'])}")
        for triple in context["triples"][:5]:
            print(f"    - {triple}")
        prompt = build_rag_prompt(record[QUESTION_FIELD], context["triples"])
        print(
            f"  prompt    : {'fallback (0 triples)' if not context['triples'] else 'grounded'}"
        )
        print(f"  --- user message ---\n{prompt[1]['content']}\n")
        if NO_LLM:
            continue
        res = generate_with_logprobs(
            prompt, model_id=model_id, max_new_tokens=max_new_tokens
        )
        print(f"  PRED: {res['prediction']!r} (mean lp {res['mean_logprob']:.3f})")


def main() -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--dry-run",
        type=int,
        metavar="N",
        help="Task 2.5: N dev questions + runtime estimate",
    )
    p.add_argument(
        "--preview",
        type=int,
        metavar="N",
        help="print entities/triples/prompt for N questions",
    )
    p.add_argument(
        "--split", choices=("test", "dev"), default="test", help="split for --preview"
    )
    p.add_argument(
        "--limit", type=int, default=None, help="only the first N test questions"
    )
    p.add_argument("--smoke", action="store_true", help=f"use {BASIC_MODEL_ID}")
    p.add_argument("--model", default=MODEL_ID)
    p.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS)
    p.add_argument(
        "--sleep", type=float, default=SLEEP_S, help="seconds between Wikidata calls"
    )
    p.add_argument("--out-dir", type=Path, default=PHASE2_DIR)
    p.add_argument(
        "--cache-dir",
        type=Path,
        default=CACHE_DIR,
        help="QID/triple cache (point at Drive on Colab to survive disconnects)",
    )
    p.add_argument(
        "--no-llm", action="store_true", help="test retrieval only, heuristic entities"
    )
    args = p.parse_args()
    global NO_LLM
    NO_LLM = args.no_llm

    model_id = BASIC_MODEL_ID if args.smoke else args.model

    if args.preview:
        preview(
            args.preview,
            model_id=model_id,
            max_new_tokens=args.max_new_tokens,
            split=args.split,
            cache_dir=args.cache_dir,
        )
        return 0
    if args.dry_run:
        dry_run(
            args.dry_run,
            model_id=model_id,
            max_new_tokens=args.max_new_tokens,
            sleep_s=args.sleep,
            out_dir=args.out_dir / "dry_run",
            cache_dir=args.cache_dir,
        )
        return 0

    test = load_split(TEST_PATH)
    if args.limit:
        test = test[: args.limit]
    # Never overwrite the official full-run file with a partial/smoke run
    suffix = ("_smoke" if args.smoke else "") + (
        f"_limit{args.limit}" if args.limit else ""
    )
    run_wikidata_rag(
        test,
        args.out_dir / f"wikidata_rag_results{suffix}.json",
        model_id=model_id,
        max_new_tokens=args.max_new_tokens,
        sleep_s=args.sleep,
        caches=default_caches(args.cache_dir),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
