"""Phase 3 library: knowledge graph, graph retrieval, Graph Path Completeness.

Pipeline (same corpus as Phase 2):
1. chunk the corpus (``chunk_documents``);
2. LLM triple extraction per chunk, resumable (``extract_all``);
3. normalise + merge into a typed directed multigraph (``build_graph``): nodes are
   medical entities, edges are (head, relation, tail) with the ids of the chunks
   that state them;
4. per question: link the question's entities to nodes, expand 1-2 hops, add
   shortest paths between linked entities, rank with the MedCPT cross-encoder,
   cap (``GraphRetriever.retrieve``);
5. GPC = share of the question's entities that end up mutually connected inside
   the retrieved subgraph (``gpc``).

No torch import here: the encoders arrive through ``Backend`` so the logic can be
tested with fakes (the real wiring is in phase3_graphrag.py).
"""

from __future__ import annotations

import json
import pickle
import random
import re
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import networkx as nx
import numpy as np

ID_FIELD = "id"


def read_jsonl(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    rows = (
        json.loads(l)
        for l in path.read_text(encoding="utf-8").splitlines()
        if l.strip()
    )
    return {r[ID_FIELD]: r for r in rows}


# ----------------------------------------------------------------------------
# Corpus -> chunks
# ----------------------------------------------------------------------------
def _docs_from_json(obj) -> list[str]:
    if isinstance(obj, str):
        return [obj]
    if isinstance(obj, list):
        return [d for o in obj for d in _docs_from_json(o)]
    if isinstance(obj, dict):
        for key in ("context", "text", "content", "corpus"):
            if isinstance(obj.get(key), str):
                return [obj[key]]
    return []


def load_corpus_documents(path: Path) -> list[str]:
    """Accept a .txt / .json / .jsonl file or a folder of them (format of the
    GraphRAG-Bench medical corpus is checked on first use: see the error below)."""
    path = Path(path)
    files = (
        sorted(p for p in path.rglob("*") if p.is_file()) if path.is_dir() else [path]
    )
    docs: list[str] = []
    for f in files:
        if f.suffix == ".txt":
            docs.append(f.read_text(encoding="utf-8"))
        elif f.suffix == ".json":
            docs += _docs_from_json(json.loads(f.read_text(encoding="utf-8")))
        elif f.suffix == ".jsonl":
            for line in f.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    docs += _docs_from_json(json.loads(line))
    docs = [d for d in docs if d.strip()]
    if not docs:
        raise ValueError(
            f"no text found in {path}: expected .txt, or .json(l) with a context/text/content string"
        )
    return docs


_SENT = re.compile(r"(?<=[.!?])\s+")


def _units(text: str, size: int):
    for para in re.split(r"\n+", text):
        para = para.strip()
        if not para:
            continue
        if len(para) <= size:
            yield para
            continue
        for sent in _SENT.split(para):
            while len(sent) > size:  # no punctuation at all: hard split
                yield sent[:size]
                sent = sent[size:]
            if sent.strip():
                yield sent.strip()


def chunk_documents(
    docs: list[str], *, size: int = 1200, overlap_units: int = 1
) -> list[dict]:
    """Greedy packing of paragraphs / sentences into chunks of <= ~size characters."""
    chunks: list[dict] = []

    def emit(doc: int, buf: list[str]) -> None:
        chunks.append(
            {ID_FIELD: f"c{len(chunks):06d}", "doc": doc, "content": " ".join(buf)}
        )

    for d, text in enumerate(docs):
        buf: list[str] = []
        length = 0
        for u in _units(text, size):
            if buf and length + len(u) + 1 > size:
                emit(d, buf)
                buf = buf[-overlap_units:] if overlap_units else []
                length = sum(len(x) + 1 for x in buf)
            buf.append(u)
            length += len(u) + 1
        if buf:
            emit(d, buf)
    return chunks


# ----------------------------------------------------------------------------
# Triple extraction
# ----------------------------------------------------------------------------
EXTRACT_SYSTEM = "You extract medical knowledge graphs from text."
EXTRACT_USER = (
    "Extract the medical facts in the passage as triples. Entities are diseases, drugs, tests, "
    "procedures, anatomy, biomarkers, stages or guidelines (2-5 words, no pronouns). Relations are "
    "short verb phrases (for example: treats, causes, diagnosed by, recommended for). "
    'Output ONLY a JSON list of ["head", "relation", "tail"], at most 12 triples.\n\n'
    "Passage:\n{chunk}\n\nJSON:"
)
# Regex rather than json.loads: an output cut off by max_new_tokens still yields its complete triples.
_TRIPLE = re.compile(r'\[\s*"([^"\[\]]+)"\s*,\s*"([^"\[\]]+)"\s*,\s*"([^"\[\]]+)"\s*\]')
_ARTICLE = re.compile(r"^(the|a|an)\s+")


def norm_entity(s: str) -> str:
    s = _ARTICLE.sub("", re.sub(r"\s+", " ", s.lower().strip()))
    s = s.strip(" .,;:()[]\"'")
    if len(s) < 2 or len(s.split()) > 8 or s.replace(" ", "").isdigit():
        return ""
    return s


def norm_relation(s: str) -> str:
    s = re.sub(r"\s+", " ", s.lower().strip()).strip(" .,;:()[]\"'")
    return s if s and len(s.split()) <= 6 else ""


# an entity ending in one of these is a broken triple (e.g. "cancer -[is]-> diagnosed by")
_DANGLING = {"by", "for", "of", "to", "with", "in", "on", "from", "as", "is", "are", "and", "or", "the"}


def parse_triples(raw: str) -> list[list[str]]:
    out, seen = [], set()
    for h, r, t in _TRIPLE.findall(raw):
        h, r, t = norm_entity(h), norm_relation(r), norm_entity(t)
        if h and t and (h.split()[-1] in _DANGLING or t.split()[-1] in _DANGLING):
            continue
        if h and r and t and h != t and (h, r, t) not in seen:
            seen.add((h, r, t))
            out.append([h, r, t])
    return out


def extract_messages(chunk: dict) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": EXTRACT_SYSTEM},
        {"role": "user", "content": EXTRACT_USER.format(chunk=chunk["content"])},
    ]


def extract_all(
    chunks: list[dict],
    generate: Callable[[list[list[dict[str, str]]]], list[str]],
    store_path: Path,
    *,
    batch: int = 8,
    progress=lambda x, **_: x,
) -> dict[str, dict]:
    """Triples per chunk, resumable: one JSON line per chunk in ``store_path``."""
    store = read_jsonl(store_path)
    todo = [c for c in chunks if c[ID_FIELD] not in store]
    store_path.parent.mkdir(parents=True, exist_ok=True)
    with open(store_path, "a", encoding="utf-8") as fout:
        for s in progress(range(0, len(todo), batch), desc="extract triples"):
            part = todo[s : s + batch]
            for c, raw in zip(part, generate([extract_messages(c) for c in part])):
                row = {
                    ID_FIELD: c[ID_FIELD],
                    "triples": parse_triples(raw),
                    "n_raw_chars": len(raw),
                }
                store[c[ID_FIELD]] = row
                fout.write(json.dumps(row, ensure_ascii=False) + "\n")
            fout.flush()
    return store


# ----------------------------------------------------------------------------
# Graph
# ----------------------------------------------------------------------------
def build_graph(chunks: list[dict], extracted: dict[str, dict]) -> nx.MultiDiGraph:
    """Nodes = normalised entities; one edge per distinct (head, relation, tail),
    holding the ids of every chunk that states it."""
    G = nx.MultiDiGraph()
    for c in chunks:
        for h, r, t in extracted.get(c[ID_FIELD], {}).get("triples", []):
            for n in (h, t):
                if n not in G:
                    G.add_node(n)
            if G.has_edge(h, t, key=r):
                if c[ID_FIELD] not in G[h][t][r]["chunks"]:
                    G[h][t][r]["chunks"].append(c[ID_FIELD])
            else:
                G.add_edge(
                    h, t, key=r, relation=r, head=h, tail=t, chunks=[c[ID_FIELD]]
                )
    return G


def graph_stats(G: nx.MultiDiGraph, n_chunks: int, n_chunks_with_triples: int) -> dict:
    comps = sorted((len(c) for c in nx.weakly_connected_components(G)), reverse=True)
    hubs = sorted(G.degree, key=lambda x: -x[1])[:10]
    return {
        "chunks": n_chunks,
        "chunks_with_triples": n_chunks_with_triples,
        "nodes": G.number_of_nodes(),
        "edges": G.number_of_edges(),
        "weak_components": len(comps),
        "largest_component": comps[0] if comps else 0,
        "mean_degree": (2 * G.number_of_edges() / G.number_of_nodes())
        if G.number_of_nodes()
        else 0.0,
        "top_hubs": [[n, d] for n, d in hubs],
    }


def save_graph(G, stats: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "graph.pkl", "wb") as f:
        pickle.dump(G, f)
    (out_dir / "stats.json").write_text(
        json.dumps(stats, indent=1, ensure_ascii=False), encoding="utf-8"
    )


def load_graph(out_dir: Path) -> nx.MultiDiGraph:
    with open(out_dir / "graph.pkl", "rb") as f:
        return pickle.load(f)


def write_edge_check(
    G, chunks: dict[str, str], path: Path, n: int = 10, seed: int = 42
) -> None:
    """Task 3.1: n random edges with their source passage, to verify by hand."""
    rnd = random.Random(seed)
    edges = sorted(G.edges(data=True), key=lambda e: (e[0], e[1], e[2]["relation"]))
    lines = ["# Manual edge check (mark OK / wrong)\n"]
    for h, t, d in rnd.sample(edges, min(n, len(edges))):
        src = chunks.get(d["chunks"][0], "")
        lines.append(f"- [ ] ({h}) -[{d['relation']}]-> ({t})\n  > {src[:400]}\n")
    path.write_text("\n".join(lines), encoding="utf-8")


# ----------------------------------------------------------------------------
# Question entities
# ----------------------------------------------------------------------------
def entity_messages(question: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": "You are a medical expert."},
        {
            "role": "user",
            "content": (
                "List the key medical entities (diseases, drugs, tests, procedures, anatomy, biomarkers, "
                "stages) mentioned or needed in this question. Output ONLY a JSON list of short strings.\n\n"
                f"Question: {question}\n\nJSON:"
            ),
        },
    ]


def parse_entities(raw: str) -> list[str]:
    ents = [norm_entity(e) for e in re.findall(r'"([^"\[\]]+)"', raw)]
    return list(dict.fromkeys(e for e in ents if e))


# ----------------------------------------------------------------------------
# Retrieval
# ----------------------------------------------------------------------------
@dataclass
class Backend:
    """Encoders, injected so this module needs no torch.

    name_embed(texts)          -> (n, d) L2-normalised; entity names <-> node names
    query_embed(texts)         -> (n, d) question vectors (dot-product space of triple_embed)
    triple_embed(heads, texts) -> (n, d) triple vectors
    cross(query, texts)        -> relevance logits
    """

    name_embed: Callable[[list[str]], np.ndarray]
    query_embed: Callable[[list[str]], np.ndarray]
    triple_embed: Callable[[list[str], list[str]], np.ndarray]
    cross: Callable[[str, list[str]], list[float]]


@dataclass
class RetrievalParams:
    link_thr: float = (
        0.85  # cosine of MedCPT CLS vectors is anisotropic: calibrate with `check`
    )
    hops: int = 2
    max_path_len: int = 3
    hub_cap: int = 30  # non-seed nodes with more edges than this are not expanded
    max_cand: int = 80  # candidates sent to the cross-encoder
    top_k: int = 20

    def tag(self) -> str:
        return f"thr{self.link_thr}_h{self.hops}_p{self.max_path_len}_k{self.top_k}"


class GraphRetriever:
    def __init__(
        self,
        G,
        names: list[str],
        name_emb: np.ndarray,
        backend: Backend,
        params: RetrievalParams | None = None,
    ):
        self.G, self.names, self.name_emb, self.b = G, names, name_emb, backend
        self.p = params or RetrievalParams()
        self.U = G.to_undirected(as_view=True)
        self.node_set = set(names)

    def link(self, entities: list[str]) -> list[dict]:
        """Exact match on the normalised name first, else nearest node by cosine >= link_thr."""
        ents = list(dict.fromkeys(e for e in (norm_entity(x) for x in entities) if e))
        out = {
            e: {"entity": e, "node": e, "sim": 1.0} for e in ents if e in self.node_set
        }
        rest = [e for e in ents if e not in out]
        if rest and len(self.names):
            sims = self.b.name_embed(rest) @ self.name_emb.T
            for e, row in zip(rest, sims):
                j = int(row.argmax())
                ok = float(row[j]) >= self.p.link_thr
                out[e] = {
                    "entity": e,
                    "node": self.names[j] if ok else None,
                    "sim": round(float(row[j]), 4),
                }
        return [out[e] for e in ents if e in out]

    def retrieve(self, question: str, entities: list[str]) -> dict:
        t0, p, U = time.perf_counter(), self.p, self.U
        links = self.link(entities)
        seeds = list(dict.fromkeys(l["node"] for l in links if l["node"]))
        cand: dict[tuple, dict] = {}

        def add(d: dict, on_path: bool = False) -> None:
            k = (d["head"], d["relation"], d["tail"])
            if k in cand:
                cand[k]["on_path"] |= on_path
            else:
                cand[k] = {"chunks": d["chunks"], "on_path": on_path}

        seen, frontier = set(seeds), set(seeds)
        for _ in range(p.hops):
            nxt = set()
            for n in frontier:
                if n not in seeds and U.degree(n) > p.hub_cap:
                    continue
                for _, other, _, d in U.edges(n, keys=True, data=True):
                    add(d)
                    nxt.add(other)
            frontier = nxt - seen
            seen |= nxt

        for i, a in enumerate(seeds):  # paths that connect two question entities
            for b in seeds[i + 1 :]:
                try:
                    path = nx.shortest_path(U, a, b)
                except nx.NetworkXNoPath:
                    continue
                if len(path) - 1 <= p.max_path_len:
                    for u, v in zip(path, path[1:]):
                        add(next(iter(U.get_edge_data(u, v).values())), on_path=True)

        triples: list[dict] = []
        if cand:
            keys = list(cand)
            texts = [f"{h} {r} {t}" for h, r, t in keys]
            if len(keys) > p.max_cand:  # dense prefilter, path edges always survive
                dense = (
                    self.b.triple_embed([k[0] for k in keys], texts)
                    @ self.b.query_embed([question])[0]
                )
                keep = set(np.argsort(-dense)[: p.max_cand].tolist()) | {
                    i for i, k in enumerate(keys) if cand[k]["on_path"]
                }
                keys = [keys[i] for i in sorted(keep)]
                texts = [f"{h} {r} {t}" for h, r, t in keys]
            ce = self.b.cross(question, texts)
            order = sorted(
                range(len(keys)), key=lambda i: (not cand[keys[i]]["on_path"], -ce[i])
            )
            for i in order[: p.top_k]:
                h, r, t = keys[i]
                triples.append(
                    {
                        "head": h,
                        "relation": r,
                        "tail": t,
                        "chunks": cand[keys[i]]["chunks"][:3],
                        "on_path": bool(cand[keys[i]]["on_path"]),
                        "ce": round(float(ce[i]), 3),
                    }
                )
        n_q = len(links)
        return {
            "entities": [l["entity"] for l in links],
            "links": links,
            "seeds": seeds,
            "n_question_entities": n_q,
            "n_linked": len(seeds),
            "triples": triples,
            "gpc": gpc(triples, seeds, n_q),
            "retrieval_seconds": round(time.perf_counter() - t0, 4),
        }


# ----------------------------------------------------------------------------
# GPC (Task 3.4)
# ----------------------------------------------------------------------------
def gpc(triples: list[dict], seeds: list[str], n_question_entities: int) -> float:
    """Graph Path Completeness in [0, 1].

    Size of the largest group of question entities that are mutually connected inside
    the retrieved subgraph, divided by the number of question entities. Entities that
    could not be linked, or that have no retrieved edge, count as not covered, so
    GPC drops both when linking fails and when retrieval does not reach across.
    """
    if n_question_entities == 0 or not triples:
        return 0.0
    H = nx.Graph()
    H.add_edges_from((t["head"], t["tail"]) for t in triples)
    best = max(
        (len(set(c) & set(seeds)) for c in nx.connected_components(H)), default=0
    )
    return min(1.0, best / n_question_entities)


# ----------------------------------------------------------------------------
# Prompt context
# ----------------------------------------------------------------------------
def format_context(
    triples: list[dict],
    chunk_text: dict[str, str] | None = None,
    n_source_chunks: int = 0,
) -> str:
    text = "\n".join(f"{t['head']} -[{t['relation']}]-> {t['tail']}" for t in triples)
    if n_source_chunks and chunk_text:
        counts = Counter(c for t in triples for c in t["chunks"])
        ids = [c for c, _ in counts.most_common(n_source_chunks)]
        text += "\n\nSource passages:\n" + "\n\n".join(
            f"[{i}] {chunk_text[c]}" for i, c in enumerate(ids, 1)
        )
    return text
