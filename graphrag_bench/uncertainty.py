"""Phase 4, Task 4.1: uncertainty signals per question (GraphRAG-Bench medical).

Input: ``outputs/graphrag_bench/phase4/{model}_{setup}[_calibration].json``
(greedy answer + 10 answers sampled at temperature 0.7, from ``phases.py
--samples 10``). Output: one row per question in
``phase4/signals/{model}_{setup}_{split}.jsonl``.

Signals (higher = more uncertain, so every signal is used the same way)
- ``neg_logprob``      minus the mean token log-prob of the greedy answer
                       (baseline: one forward pass, no sampling)
- ``se_discrete``      semantic entropy (Farquhar et al., 2024, Nature): the
                       samples are grouped into meaning clusters by
                       bidirectional entailment, entropy over the share of
                       samples in each cluster
- ``se_weighted``      the same entropy with each cluster weighted by the
                       (length-normalised) likelihood of its samples
- ``n_clusters``       number of meaning clusters among the samples
- ``emb_dispersion``   1 - mean pairwise cosine similarity of the samples
                       (BioLORD); embedding-only alternative to the clusters

Clustering. Each sample joins the first cluster whose representative (its
first member) is equivalent to it, else it opens a new cluster. Two answers
are equivalent when NLI (DeBERTa-v3-large, the model of the veracity metric)
finds no contradiction in either direction and entailment in at least one
direction (the non-strict criterion of Farquhar et al.). As in the paper, the
question is prepended to both answers so that they are compared as answers to
the same question.

    python graphrag_bench/uncertainty.py --models llama_3b --setups zero_shot few_shot rag --splits test calibration
"""

# ruff: noqa: E402
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from graphrag_bench import metrics
from graphrag_bench.phases import OUT_DIR, PHASE4_DIR, SETUPS, load_json, output_path

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover

    def tqdm(iterable, **_):
        return iterable


SIGNAL_DIR = PHASE4_DIR / "signals"
PHASE3_DIR = OUT_DIR / "phase3"
P4_SETUPS = (*SETUPS, "graphrag")  # Phase 3 GraphRAG runs (``phase3_graphrag.py run``) hold their own samples


def graphrag_tag() -> str:
    """The primary GraphRAG variant, chosen on the calibration split by ``phase3_select.py``."""
    choice = PHASE3_DIR / "primary_variant.json"
    return json.loads(choice.read_text(encoding="utf-8"))["variant"] if choice.exists() else "graphrag"


def samples_path(setup: str, model: str, split: str) -> Path:
    """Greedy answer + samples: phase4/ for Phases 1-2, phase3/ for GraphRAG."""
    if setup == "graphrag":
        return PHASE3_DIR / f"{model}_{graphrag_tag()}{'' if split == 'test' else '_' + split}.json"
    return output_path(setup, model, split, phase4=True)
SIGNALS = ("neg_logprob", "se_discrete", "se_weighted", "n_clusters", "emb_dispersion")


def signal_path(model: str, setup: str, split: str) -> Path:
    return SIGNAL_DIR / f"{model}_{setup}_{split}.jsonl"


def entropy(p: np.ndarray) -> float:
    p = p[p > 0] / p[p > 0].sum()
    return float(-(p * np.log(p)).sum())


class EquivalenceCache:
    """NLI between pairs of (question, answer) texts, both directions, cached."""

    def __init__(self) -> None:
        self.cache: dict[tuple[str, str], tuple[float, float]] = {}

    def fill(self, pairs: list[tuple[str, str]]) -> None:
        todo = sorted({p for p in pairs if p not in self.cache})
        if not todo:
            return
        probs = metrics.nli_probs([a for a, _ in todo], [b for _, b in todo], batch_size=16)
        for k, pair in enumerate(todo):
            self.cache[pair] = (float(probs["entailment"][k]), float(probs["contradiction"][k]))

    def label(self, a: str, b: str) -> str:
        """'entail' / 'contradict' / 'neutral' for a => b (argmax-free thresholds at 0.5)."""
        ent, con = self.cache[(a, b)]
        return "entail" if ent >= 0.5 else "contradict" if con >= 0.5 else "neutral"

    def equivalent(self, a: str, b: str, *, strict: bool) -> bool:
        ab, ba = self.label(a, b), self.label(b, a)
        if strict:
            return ab == ba == "entail"
        return "contradict" not in (ab, ba) and "entail" in (ab, ba)


def cluster(texts: list[str], nli: EquivalenceCache, *, strict: bool) -> list[int]:
    """Greedy clustering against each cluster's first member. Calls NLI lazily,
    one round of new pairs per sample (pairs are batched inside ``fill``)."""
    ids: list[int] = []
    reps: list[str] = []
    for t in texts:
        nli.fill([(t, r) for r in reps] + [(r, t) for r in reps])
        for c, r in enumerate(reps):
            if t == r or nli.equivalent(t, r, strict=strict):
                ids.append(c)
                break
        else:
            reps.append(t)
            ids.append(len(reps) - 1)
    return ids


def question_signals(rec: dict, nli: EquivalenceCache) -> dict | None:
    samples = [(" ".join(s.split()), lp) for s, lp in zip(rec["samples"], rec["sample_mean_logprobs"])]
    samples = [(s, lp) for s, lp in samples if s and lp is not None]
    if not samples:
        return None
    q = " ".join(rec["question"].split())
    texts = [f"{q} {s}" for s, _ in samples]
    ids = cluster(texts, nli, strict=False)
    n = max(ids) + 1
    counts = np.bincount(ids, minlength=n).astype(float)
    lik = np.exp(np.array([lp for _, lp in samples]))  # length-normalised sequence likelihood
    weights = np.array([lik[np.array(ids) == c].sum() for c in range(n)])
    emb = metrics.embed("biolord", [s for s, _ in samples])
    sim = emb @ emb.T
    iu = np.triu_indices(len(samples), 1)
    return {
        "neg_logprob": -rec["mean_logprob"] if rec.get("mean_logprob") is not None else None,
        "se_discrete": entropy(counts),
        "se_weighted": entropy(weights),
        "n_clusters": n,
        "emb_dispersion": float(1 - sim[iu].mean()) if len(iu[0]) else 0.0,
        "n_samples": len(samples),
        "clusters": ids,
    }


def run(model: str, setup: str, split: str, *, nli: EquivalenceCache) -> Path | None:
    src = samples_path(setup, model, split)
    if not src.exists():
        print(f"skip {src.name} (not generated yet)")
        return None
    recs = [r for r in load_json(src) if r["samples"]]
    out = signal_path(model, setup, split)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {}
    if out.exists():
        done = {r["id"]: r for r in map(json.loads, out.read_text(encoding="utf-8").splitlines()) if r}
    with open(out, "a", encoding="utf-8") as f:
        for k, r in enumerate(tqdm([r for r in recs if r["id"] not in done], desc=f"signals {model} {setup} {split}")):
            s = question_signals(r, nli)
            if s is None:
                continue
            f.write(json.dumps({"id": r["id"], "question_type": r["question_type"], **s}) + "\n")
            if k % 50 == 49:
                f.flush()
                nli.cache.clear()
                metrics.free_device_memory()
    return out


def load_signals(model: str, setup: str, split: str) -> dict[str, dict]:
    path = signal_path(model, setup, split)
    if not path.exists():
        return {}
    return {r["id"]: r for r in map(json.loads, path.read_text(encoding="utf-8").splitlines()) if r}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=["llama_3b", "baseline_instruct", "med_post_trained"])
    parser.add_argument("--setups", nargs="+", default=list(P4_SETUPS), choices=P4_SETUPS)
    parser.add_argument("--splits", nargs="+", default=["calibration", "test"])
    args = parser.parse_args()
    nli = EquivalenceCache()
    for m in args.models:
        for s in args.setups:
            for sp in args.splits:
                path = run(m, s, sp, nli=nli)
                if path:
                    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
