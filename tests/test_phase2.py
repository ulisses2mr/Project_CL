"""Offline checks for the Phase 2 Wikidata RAG pipeline (Tasks 2.2–2.7).

No model and no network: the LLM generator, the Wikidata search call and the
SPARQL runner are patched, so these tests are cheap and deterministic.

    uv run tests/test_phase2.py
    uv run -m pytest tests/test_phase2.py
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import phase2_wikidata as p2

FR = "Fact Retrieval"


# ── Task 2.2: entity extraction parsing ──────────────────────────────────────
def test_parse_clean_json_array():
    assert p2.parse_entity_list('["pembrolizumab", "EGFR"]') == [
        "pembrolizumab",
        "EGFR",
    ]


def test_parse_markdown_fenced_array():
    raw = '```json\n["osimertinib", "non-small-cell lung cancer"]\n```'
    assert p2.parse_entity_list(raw) == ["osimertinib", "non-small-cell lung cancer"]


def test_parse_prose_wrapped_array():
    raw = 'Here are the entities:\n["FOLFOX", "colorectal cancer"]\nHope this helps!'
    assert p2.parse_entity_list(raw) == ["FOLFOX", "colorectal cancer"]


def test_parse_dict_wrapper():
    assert p2.parse_entity_list('{"entities": ["BRCA1", "breast cancer"]}') == [
        "BRCA1",
        "breast cancer",
    ]


def test_parse_comma_separated_fallback():
    assert p2.parse_entity_list("Pembrolizumab, EGFR; nivolumab") == [
        "Pembrolizumab",
        "EGFR",
        "nivolumab",
    ]


def test_parse_drops_stopwords_numbering_and_duplicates():
    raw = '["What", "1. pembrolizumab", "Pembrolizumab", "", "a", "the question"]'
    assert p2.parse_entity_list(raw) == ["pembrolizumab"]


def test_parse_caps_at_five_entities():
    raw = json.dumps([f"drug{i}" for i in range(9)])
    assert len(p2.parse_entity_list(raw)) == p2.ENTITY_LIMIT == 5


def test_parse_empty_and_garbage():
    assert p2.parse_entity_list("") == []
    assert p2.parse_entity_list("I cannot answer that.") == []


def test_extract_entities_uses_generator_and_cleans_output():
    with mock.patch(
        "src.model_utils.generate_with_logprobs",
        return_value={"prediction": '```json\n["EGFR", "gefitinib"]\n```'},
    ) as gen:
        assert p2.extract_entities("Is gefitinib an EGFR inhibitor?") == [
            "EGFR",
            "gefitinib",
        ]
    prompt = gen.call_args.args[0]
    assert prompt[0]["role"] == "system" and "JSON array" in prompt[1]["content"]


def test_extract_entities_drops_entities_not_in_question():
    # Regression: the model used to copy example names ("FOLFOX") into unrelated questions.
    with mock.patch(
        "src.model_utils.generate_with_logprobs",
        return_value={"prediction": '["FOLFOX", "thyroid cancer"]'},
    ):
        assert p2.extract_entities(
            "Which therapies treat metastatic thyroid cancer?"
        ) == ["thyroid cancer"]


# ── Task 2.3: Wikidata search ────────────────────────────────────────────────
class _FakeResp:
    def __init__(self, payload: dict):
        self._payload = payload

    def read(self) -> bytes:
        return json.dumps(self._payload).encode()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _patch_urlopen(payload):
    return mock.patch.object(
        p2.urllib.request, "urlopen", return_value=_FakeResp(payload)
    )


def test_search_returns_top_qid_and_caches():
    payload = {"search": [{"id": "Q13896859", "label": "pembrolizumab"}]}
    with tempfile.TemporaryDirectory() as d:
        cache = p2.JsonCache(Path(d) / "qids.json")
        with _patch_urlopen(payload) as urlopen:
            assert (
                p2.search_wikidata_entity("pembrolizumab", sleep_s=0, cache=cache)
                == "Q13896859"
            )
            assert urlopen.call_count == 1
            # second call is served from the cache, no HTTP request
            assert (
                p2.search_wikidata_entity("Pembrolizumab", sleep_s=0, cache=cache)
                == "Q13896859"
            )
            assert urlopen.call_count == 1
        assert p2.JsonCache(Path(d) / "qids.json").get("pembrolizumab") == {
            "qid": "Q13896859"
        }
    request = urlopen.call_args.args[0]
    assert "wbsearchentities" in request.full_url
    assert request.headers["User-agent"] == p2.USER_AGENT


def test_search_returns_none_on_no_hits():
    with _patch_urlopen({"search": []}):
        assert p2.search_wikidata_entity("not-a-real-drug", sleep_s=0) is None


def test_search_does_not_cache_transient_failure():
    with tempfile.TemporaryDirectory() as d:
        cache = p2.JsonCache(Path(d) / "qids.json")
        with mock.patch.object(p2, "_http_json", return_value=None):
            assert p2.search_wikidata_entity("EGFR", sleep_s=0, cache=cache) is None
        assert (
            cache.get("egfr") is None
        )  # a rerun will retry instead of remembering the miss


def test_search_skips_stopwords():
    with mock.patch.object(p2, "_http_json") as http:
        assert p2.search_wikidata_entity("treatment", sleep_s=0) is None
    http.assert_not_called()


# ── Task 2.4: SPARQL triple retrieval ───────────────────────────────────────
def _rows_one_hop():
    return [
        {
            "prop": {"value": "http://www.wikidata.org/prop/direct/P2175"},
            "propLabel": {"value": "medical condition treated"},
            "obj": {"value": "melanoma"},
        },
        {
            "prop": {"value": "http://www.wikidata.org/prop/direct/P31"},
            "obj": {"value": "pharmaceutical drug"},
        },  # label-less property → P-number fallback
    ]


def _rows_two_hop():
    return [
        {
            "mid": {"value": "http://www.wikidata.org/entity/Q187661"},
            "midLabel": {"value": "nivolumab"},
            "prop2": {"value": "http://www.wikidata.org/prop/direct/P2175"},
            "prop2Label": {"value": "medical condition treated"},
            "obj": {"value": "melanoma"},
        },
    ]


def test_fetch_triples_formats_and_dedupes():
    seen = []

    def fake_rows(query, *, timeout, retries=2):
        seen.append(query)
        return _rows_one_hop() if "LIMIT 30" in query else _rows_two_hop()

    with mock.patch.object(p2, "_sparql_rows", side_effect=fake_rows):
        triples = p2.fetch_triples("Q13896859", label="pembrolizumab", sleep_s=0)

    assert "pembrolizumab -- medical condition treated --> melanoma" in triples
    assert "pembrolizumab -- P31 --> pharmaceutical drug" in triples
    assert (
        "pembrolizumab --> nivolumab -- medical condition treated --> melanoma"
        in triples
    )
    assert len(triples) == len(set(triples))
    assert "wd:Q13896859" in seen[0] and "wd:Q13896859" in seen[1]


def test_fetch_triples_caches_and_survives_timeout():
    with tempfile.TemporaryDirectory() as d:
        cache = p2.JsonCache(Path(d) / "triples.json")
        with mock.patch.object(
            p2, "_sparql_rows", return_value=[]
        ):  # timeout → empty rows
            assert p2.fetch_triples("Q1", sleep_s=0, cache=cache) == []
        assert cache.get("Q1") == {"triples": []}


def test_fetch_triples_does_not_cache_a_throttled_result():
    def failing_rows(*_a, **_k):
        p2.STATS["sparql_errors"] += 1  # simulate a 429/timeout
        return []

    with tempfile.TemporaryDirectory() as d:
        cache = p2.JsonCache(Path(d) / "triples.json")
        with mock.patch.object(p2, "_sparql_rows", side_effect=failing_rows):
            assert p2.fetch_triples("Q1", sleep_s=0, cache=cache) == []
        assert (
            cache.get("Q1") is None
        )  # retried on the next run, not frozen as 0 triples


def test_fetch_triples_rejects_bad_qid():
    for bad in ("Q", "http://example.org", "Q12; DROP", ""):
        try:
            p2.fetch_triples(bad, sleep_s=0)
        except ValueError:
            continue
        raise AssertionError(f"{bad!r} should be rejected")


def test_sparql_failure_is_swallowed():
    from urllib.error import HTTPError

    err = HTTPError(
        p2.SPARQL_ENDPOINT, 429, "Too Many Requests", {"retry-after": "0"}, None
    )
    with (
        mock.patch.object(p2.time, "sleep"),
        mock.patch("SPARQLWrapper.SPARQLWrapper.query", side_effect=err),
    ):
        assert (
            p2._sparql_rows("SELECT * WHERE { ?s ?p ?o }", timeout=1, retries=2) == []
        )
    assert p2.STATS["http_429"] >= 1


# ── Task 2.5: retrieval chain ───────────────────────────────────────────────
def test_retrieve_context_chains_search_and_fetch():
    def fake_search(name, **_):
        return {"pembrolizumab": "Q13896859"}.get(name)

    def fake_fetch(qid, *, label=None, **_):
        return [f"{label} -- medical condition treated --> melanoma"]

    with (
        mock.patch.object(
            p2, "extract_entities", return_value=["pembrolizumab", "unknown thing"]
        ),
        mock.patch.object(p2, "search_wikidata_entity", side_effect=fake_search),
        mock.patch.object(p2, "fetch_triples", side_effect=fake_fetch),
        mock.patch.object(p2, "fetch_medical_triples", return_value=[]),
    ):
        ctx = p2.retrieve_context("question", sleep_s=0)

    assert ctx["entities"] == ["pembrolizumab", "unknown thing"]
    assert ctx["matched"] == [
        {"name": "pembrolizumab", "qid": "Q13896859", "num_triples": 1}
    ]
    assert ctx["unmatched"] == ["unknown thing"]
    assert ctx["triples"] == ["pembrolizumab -- medical condition treated --> melanoma"]


# ── Task 2.6: augmented prompt ──────────────────────────────────────────────
def test_rag_prompt_with_triples():
    triples = [f"drug{i} -- treats --> disease{i}" for i in range(60)]
    msgs = p2.build_rag_prompt("What treats melanoma?", triples)
    assert len(msgs) == 2 and msgs[0]["role"] == "system"
    user = msgs[1]["content"]
    assert "Background facts from Wikidata" in user and "melanoma" in user
    assert (
        sum(1 for line in user.splitlines() if line.startswith("- "))
        == p2.TRIPLE_PROMPT_CAP
        == 15
    )
    assert "drug59" not in user  # beyond the cap


def test_rag_prompt_without_triples_is_phase1_zero_shot():
    q = "What treats melanoma?"
    assert p2.build_rag_prompt(q, []) == p2.build_prompt_zero_shot(q)


def test_rag_prompt_ignores_blank_triples():
    assert p2.build_rag_prompt("q", ["", "  "]) == p2.build_prompt_zero_shot("q")


def test_rank_triples_keeps_only_question_relevant_ones():
    triples = [
        "AML -- instance of --> class of disease",
        "AML -- genetic association --> FLT3",
        "AML -- risk factor --> smoking",
        "AML -- risk factor --> benzene -- risk factor --> leukemia",
    ]
    ranked = p2.rank_triples("What are risk factors for developing AML?", triples)
    assert set(ranked) == {triples[2], triples[3]}
    assert all("instance of" not in t and "FLT3" not in t for t in ranked)


def test_rank_triples_boosts_relations_the_question_asks_about():
    triples = [
        "AML -- health specialty --> oncology",
        "AML -- drug or therapy used for treatment --> venetoclax",
        "AML -- symptoms and signs --> fatigue",
    ]
    assert p2.rank_triples("Which drugs treat AML?", triples) == [triples[1]]


def test_ground_entities_keeps_acronym_expansions():
    from src.entity_extraction import ground_entities

    q = "What is the treatment for high-risk CSCC?"
    assert ground_entities(["cutaneous squamous cell carcinoma", "FOLFOX"], q) == [
        "cutaneous squamous cell carcinoma"
    ]


# ── Task 2.7/2.8: record shape and diagnostics ──────────────────────────────
def _record(qid: str, qtype: str, triples: int, prediction: str) -> dict:
    return {
        "id": qid,
        "question": "q",
        "answer": "pembrolizumab",
        "question_type": qtype,
        "prediction": prediction,
        "mean_logprob": -0.5,
        "token_logprobs": [-0.5],
        "num_tokens": 5,
        "retrieved_entities": [{"name": "x", "qid": "Q1", "num_triples": triples}],
        "unmatched_entities": [],
        "num_triples": triples,
        "retrieval_failed": triples == 0,
        "retrieval_time_s": 2.0,
        "inference_time_s": 1.0,
        "setup": "wikidata_rag",
        "model": "m",
    }


def test_summarise_reports_retrieval_diagnostics():
    recs = [
        _record("a", FR, 4, "pembrolizumab is used"),
        _record("b", FR, 0, "no idea"),
        _record("c", FR, 6, "pembrolizumab"),
    ]
    m = p2.summarise(recs, "m")
    assert m["retrieval_failure_rate"] == 1 / 3
    assert m["mean_triples"] == 10 / 3
    assert m["mean_triples_on_success"] == 5.0
    assert m["mean_retrieval_time_s"] == 2.0 and m["mean_inference_time_s"] == 1.0
    assert m["substring"]["overall"]["accuracy"] == 2 / 3
    assert m["substring"]["overall"]["hallucination_rate"] == 1 / 3
    assert m["model"] == "m" and m["setup"] == "wikidata_rag"


def test_run_wikidata_rag_resumes_from_partial():
    recs = [_record("a", FR, 1, "pembrolizumab"), _record("b", FR, 1, "pembrolizumab")]
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "res.json"
        partial = out.with_suffix(".partial.jsonl")
        partial.write_text(
            json.dumps({**recs[0], "prediction": "cached"}) + "\n", encoding="utf-8"
        )
        fake_context = {"entities": [], "matched": [], "unmatched": [], "triples": []}
        with (
            mock.patch.object(
                p2, "retrieve_context", return_value=fake_context
            ) as retrieve,
            mock.patch.object(
                p2,
                "generate_with_logprobs",
                return_value={
                    "prediction": "pembrolizumab",
                    "mean_logprob": -0.1,
                    "token_logprobs": [-0.1],
                    "num_tokens": 1,
                },
            ),
        ):
            records, metrics = p2.run_wikidata_rag(
                recs,
                out,
                model_id="m",
                max_new_tokens=8,
                sleep_s=0,
                caches=(
                    p2.JsonCache(Path(d) / "q.json"),
                    p2.JsonCache(Path(d) / "t.json"),
                ),
            )
        assert [r["prediction"] for r in records] == ["cached", "pembrolizumab"]
        assert retrieve.call_count == 1  # the cached record was not retrieved again
        assert metrics["model"] == "m"
        assert len(json.loads(out.read_text())["records"]) == 2
        assert not partial.exists()  # resumed run cleans up its checkpoint


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS {name}")
    print("All Phase 2 pipeline checks passed.")
