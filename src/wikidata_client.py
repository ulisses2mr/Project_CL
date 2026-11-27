"""Wikidata access: QID search (Task 2.3) and SPARQL triple retrieval (Task 2.4).

No model imports here, so this module loads instantly and runs on low-RAM machines.
"""

from __future__ import annotations

import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from src.config import PHASE2_DIR

USER_AGENT = "OncologyRAGProject/1.0 (ulissesrodrigues@jeknowledge.com)"
WIKIDATA_API_URL = "https://www.wikidata.org/w/api.php"
SPARQL_ENDPOINT = "https://query.wikidata.org/sparql"

ONE_HOP_CAP = 30
TWO_HOP_CAP = 20
MAX_MIDS = 5
SLEEP_S = 0.3
ONE_HOP_TIMEOUT_S = 20
TWO_HOP_TIMEOUT_S = 15
CACHE_DIR = PHASE2_DIR / "cache"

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


# ── on-disk JSON cache ────────────────────────────────────────────────────────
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


# ── Task 2.3: QID search ──────────────────────────────────────────────────────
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
    time.sleep(sleep_s)
    if data is None:
        return None  # transient failure: not cached, so a rerun retries
    hits = data.get("search") or []
    qid = hits[0].get("id") if hits else None
    if cache is not None:
        cache.put(key, {"qid": qid})
    return qid


# ── Task 2.4: SPARQL ──────────────────────────────────────────────────────────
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

_QID_RE = re.compile(r"^Q\d+$")
_ENTITY_IRI_RE = re.compile(r"^http://www\.wikidata\.org/entity/(Q\d+)$")
_IRI_TAIL_RE = re.compile(r"/([A-Za-z]\d+|P\d+)$")


def _binding(row: dict, key: str) -> str | None:
    cell = row.get(key)
    return cell.get("value") if cell else None


def _short_prop(prop_iri: str | None, prop_label: str | None) -> str | None:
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


# ── Targeted medical properties (both directions) ─────────────────────────
# The generic 1-hop query is capped at 30 rows and is dominated by non-clinical
# properties (labels, classifications, identifiers). This query asks only for the
# clinical relations the benchmark questions are about.
MEDICAL_PROPS = {
    "P2176": "drug or therapy used for treatment",
    "P2175": "medical condition treated",
    "P5642": "risk factor",
    "P780": "symptoms and signs",
    "P2293": "genetic association",
    "P828": "has cause",
    "P1542": "has effect",
    "P1909": "side effect",
    "P923": "medical examinations",
    "P4954": "may prevent",
    "P5131": "possible medical findings",
    "P1995": "health specialty",
    "P769": "significant drug interaction",
    "P3781": "has active ingredient",
}
# Reverse edges: "?x P2175 disease" means "disease is treated by ?x", etc.
MEDICAL_REVERSE = {
    "P2175": "drug or therapy used for treatment",
    "P2176": "medical condition treated",
    "P5642": "is a risk factor for",
    "P828": "causes",
    "P2293": "genetic association",
}
MEDICAL_CAP = 60

MEDICAL_QUERY = """
SELECT DISTINCT ?dir ?p ?obj WHERE {
  {
    VALUES ?p { __FWD__ }
    wd:__QID__ ?wdt ?value .
    ?pe wikibase:directClaim ?wdt . BIND(STRAFTER(STR(?pe), "entity/") AS ?p)
    FILTER(?p IN (__FWD_STR__))
    ?value rdfs:label ?obj . FILTER(LANG(?obj) = "en")
    BIND("f" AS ?dir)
  } UNION {
    ?value ?wdt wd:__QID__ .
    ?pe wikibase:directClaim ?wdt . BIND(STRAFTER(STR(?pe), "entity/") AS ?p)
    FILTER(?p IN (__REV_STR__))
    ?value rdfs:label ?obj . FILTER(LANG(?obj) = "en")
    BIND("r" AS ?dir)
  }
}
LIMIT __CAP__
"""


def fetch_medical_triples(
    qid: str,
    *,
    label: str | None = None,
    sleep_s: float = SLEEP_S,
    cache: JsonCache | None = None,
) -> list[str]:
    """Clinical-relation triples for a QID (forward and reverse); [] on failure."""
    if not _QID_RE.match(str(qid)):
        raise ValueError(f"not a Wikidata QID: {qid!r}")
    if cache is not None:
        cached = cache.get(qid)
        if cached is not None:
            return list(cached.get("triples", []))
    q = (
        MEDICAL_QUERY.replace("__QID__", qid)
        .replace("VALUES ?p { __FWD__ }\n", "")
        .replace("__FWD_STR__", ", ".join(f'"{p}"' for p in MEDICAL_PROPS))
        .replace("__REV_STR__", ", ".join(f'"{p}"' for p in MEDICAL_REVERSE))
        .replace("__CAP__", str(MEDICAL_CAP))
    )
    errors_before = STATS["sparql_errors"]
    subject = label or qid
    triples = []
    for row in _sparql_rows(q, timeout=ONE_HOP_TIMEOUT_S):
        p, obj, d = _binding(row, "p"), _binding(row, "obj"), _binding(row, "dir")
        name = (MEDICAL_PROPS if d == "f" else MEDICAL_REVERSE).get(p or "")
        if name and obj:
            triples.append(f"{subject} -- {name} --> {obj}")
    time.sleep(sleep_s)
    unique = list(dict.fromkeys(triples))
    if cache is not None and STATS["sparql_errors"] == errors_before:
        cache.put(qid, {"triples": unique})
    return unique
