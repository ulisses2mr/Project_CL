"""Phase 4 with the claim-level hallucination measure of ``claim_support.py``.

Outcomes per answered question:
  error          the answer is not "correct" (metrics.py); until now called hallucination
  hallucination  error AND >= 1 claim without support in the corpus. The rest of the errors
                 (every claim supported) are incomplete or off-target answers
  unsupported    >= 1 claim without support, right or wrong answer: upper bound, NOT all false
  contradicted   >= 1 claim contradicted by the corpus. Only auxiliary: on the control set the
                 NLI model flags unsupported true claims almost as often as plausible false ones

The abstention policy is the one of ``abstention.py`` (combined signal, tau fitted on the
calibration errors), so the answers given are exactly the same. Rates over all questions fall
just because fewer are answered; the rates over the *answered* questions, and the comparison
answered vs abstained, say whether the policy really targets hallucinations.

    python graphrag_bench/claim_analysis.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from graphrag_bench.abstention import (
    FITTED,
    N_BOOT,
    SEED,
    SETUP_NAMES,
    SIGNALS,
    auroc,
    auroc_ci,
    best_tau,
    boot_idx,
    scored_calibration,
    scored_test,
    table,
)
from graphrag_bench.claim_support import (
    CLAIM_DIR,
    CON_THR,
    CONTROL_VARIANTS,
    LABELS,
    SUP_THR,
    label,
)
from graphrag_bench.graphrag import gpc, read_jsonl
from graphrag_bench.phases import PHASE4_DIR, SKIP_TYPES
from graphrag_bench.uncertainty import P4_SETUPS, load_signals

MODEL = "llama_3b"
GRAPH_RETRIEVAL = (
    PHASE4_DIR.parent / "phase3" / "retrieval_graph_test_thr0.85_h2_p3_k20.jsonl"
)
TARGETS = {
    "error": "erro",
    "hallucination": "**alucinação**",
    "unsupported": "algo sem apoio",
    "contradicted": "algo contradito (auxiliar)",
}
SHOWN = ("neg_logprob", "se_weighted", "emb_dispersion", "combined")
SENSITIVITY = [(0.1, 0.5), (0.2, 0.5), (0.3, 0.5), (0.5, 0.5), (0.2, 0.9)]


def pct(x: float) -> str:
    return "—" if x is None or np.isnan(x) else f"{100 * x:.1f}%"


def load(setup: str, split: str, sup: float = SUP_THR, con: float = CON_THR) -> dict:
    """Outcome arrays (one value per question) and the uncertainty signals."""
    records = (scored_test if split == "test" else scored_calibration)(MODEL, setup)
    signals = load_signals(MODEL, setup, split)
    claims = read_jsonl(CLAIM_DIR / f"{MODEL}_{setup}_{split}.jsonl")
    error, sig, _, empty = table(records, signals)
    ids = [
        r["id"]
        for r in records
        if r["question_type"] not in SKIP_TYPES and r["id"] in signals
    ]
    missing = [i for i in ids if i not in claims]
    if missing:
        raise ValueError(
            f"{setup} {split}: {len(missing)} answers without claims, run claim_support.py first"
        )
    labels = [[label(c, sup, con) for c in claims[i]["claims"]] for i in ids]
    count = {k: np.array([row.count(k) for row in labels]) for k in LABELS}
    unsupported = (count["contradicted"] + count["unverifiable"] > 0).astype(int)
    return {
        "ids": ids,
        "empty": empty,
        "sig": sig,
        "n_claims": np.array([len(x) for x in labels]),
        "count": count,
        "error": error.astype(int),
        "hallucination": error.astype(int) * unsupported,
        "unsupported": unsupported,
        "contradicted": (count["contradicted"] > 0).astype(int),
    }


def combined(cal: dict, test: dict, target: str) -> tuple[np.ndarray, np.ndarray]:
    """The ``combined`` signal of abstention.py, fitted on the calibration labels of ``target``."""
    feats = FITTED["combined"]
    Xc = np.column_stack([cal["sig"][f] for f in feats])[~cal["empty"]]
    Xt = np.column_stack([test["sig"][f] for f in feats])[~test["empty"]]
    sc = StandardScaler().fit(Xc)
    lr = LogisticRegression(C=1.0).fit(sc.transform(Xc), cal[target][~cal["empty"]])
    return lr.predict_proba(sc.transform(Xc))[:, 1], lr.predict_proba(sc.transform(Xt))[
        :, 1
    ]


def boot_diff(
    a: np.ndarray, b: np.ndarray, paired: bool
) -> tuple[float, float, float, float]:
    """mean(a) - mean(b), bootstrap 95% CI and two-sided p."""
    rng = np.random.default_rng(SEED)
    ia = rng.integers(0, len(a), size=(N_BOOT, len(a)))
    ib = ia if paired else rng.integers(0, len(b), size=(N_BOOT, len(b)))
    d = a[ia].mean(1) - b[ib].mean(1)
    p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
    return (
        float(a.mean() - b.mean()),
        *map(float, np.percentile(d, [2.5, 97.5])),
        float(p),
    )


def analyse(setup: str) -> dict:
    cal, test = load(setup, "calibration"), load(setup, "test")
    given = ~test["empty"]
    s_cal, s_test = combined(cal, test, "error")
    answered = given.copy()
    answered[given] = s_test <= best_tau(cal["error"][~cal["empty"]], s_cal)
    out = {
        "setup": setup,
        "n": len(given),
        "coverage": float(answered.mean()),
        "claims_per_answer": float(test["n_claims"][given].mean()),
        "claim_shares": {
            k: float(test["count"][k][given].sum() / test["n_claims"][given].sum())
            for k in LABELS
        },
    }
    for t in TARGETS:
        y = test[t]
        out[t] = {
            "before_all": float((y & given).mean()),
            "before_answered": float(y[given].mean()),
            "after_all": float((y & answered).mean()),
            "after_answered": float(y[answered].mean()),
            "abstained": float(y[given & ~answered].mean()),
            "answered_vs_abstained": boot_diff(
                y[answered], y[given & ~answered], paired=False
            ),
        }
        idx = boot_idx(int(given.sum()))
        scores = {k: test["sig"][k][given] for k in SHOWN if k != "combined"}
        scores["combined"] = combined(cal, test, t)[1]
        out[t]["auroc"] = {
            k: (auroc(y[given], s), *auroc_ci(y[given], s, idx))
            for k, s in scores.items()
        }
    e = test["error"][given] == 1
    uns = test["unsupported"][given] == 1
    out["wrong_unsupported"], out["correct_unsupported"] = (
        float(uns[e].mean()),
        float(uns[~e].mean()),
    )
    return out


def compare(a: str, b: str) -> dict:
    """Paired difference between two setups, over the same questions (no abstention)."""
    A, B = load(a, "test"), load(b, "test")
    pos = {i: j for j, i in enumerate(B["ids"])}
    order = [pos[i] for i in A["ids"]]
    return {
        t: boot_diff(A[t] * ~A["empty"], (B[t] * ~B["empty"])[order], paired=True)
        for t in TARGETS
    }


def control() -> dict:
    rows = read_jsonl(CLAIM_DIR / "control.jsonl")
    out = {}
    for v in CONTROL_VARIANTS:
        labs = [
            label(c)
            for k, r in rows.items()
            if k.split("|")[1] == v
            for c in r["claims"]
        ]
        out[v] = {"n": len(labs), **{k: labs.count(k) / len(labs) for k in LABELS}}
    true = np.array(
        [
            k.split("|")[1] in CONTROL_VARIANTS[:2]
            for k, r in rows.items()
            for _ in r["claims"]
        ]
    )
    claims = [c for r in rows.values() for c in r["claims"]]
    out["auroc"] = {
        k: auroc(true.astype(int), np.array([c[k] or 0.0 for c in claims]))
        for k in ("support", "support_graph", "support_dense")
    }
    out["n_questions"] = len({k.split("|")[0] for k in rows})
    return out


def sensitivity() -> list[dict]:
    rows = []
    for sup, con in SENSITIVITY:
        row = {"sup_thr": sup, "con_thr": con}
        for s in P4_SETUPS:
            d = load(s, "test", sup, con)
            row[s] = [
                float((d[t] & ~d["empty"]).mean())
                for t in ("hallucination", "unsupported")
            ]
        rows.append(row)
    return rows


def gpc_mentioned() -> dict:
    """GPC was computed over the entities listed by the LLM ("mentioned or needed"). How many
    are really in the question, and does GPC over only those detect wrong answers?"""

    def norm(x: str) -> str:
        return " " + re.sub(r"[^a-z0-9]+", " ", x.lower()).strip() + " "

    retrieval = read_jsonl(GRAPH_RETRIEVAL)
    inside, none, old, new, y = [], [], [], [], []
    for r in scored_test(MODEL, "graphrag"):
        if r["question_type"] in SKIP_TYPES or r.get("correct") is None:
            continue
        g, q = retrieval[r["id"]], norm(r["question"])
        links = [x for x in g["links"] if norm(x["entity"]) in q]
        inside += [norm(e) in q for e in g["entities"]]
        none.append(not links)
        seeds = list(dict.fromkeys(x["node"] for x in links if x["node"]))
        old.append(1 - g["gpc"])
        new.append(1 - gpc(g["triples"], seeds, len(links)))
        y.append(int(not r["correct"]))
    y, idx = np.array(y), boot_idx(len(y))
    return {
        "entities_in_question": float(np.mean(inside)),
        "questions_with_none": float(np.mean(none)),
        "auroc_gpc": (auroc(y, np.array(old)), *auroc_ci(y, np.array(old), idx)),
        "auroc_gpc_mentioned": (
            auroc(y, np.array(new)),
            *auroc_ci(y, np.array(new), idx),
        ),
    }


def diff(d) -> str:
    return f"{100 * d[0]:+.1f} [{100 * d[1]:+.1f}, {100 * d[2]:+.1f}], p = {d[3]:.3f}"


def markdown(res: list[dict], comps: dict, ctl: dict, sens: list[dict], g: dict) -> str:
    name = SETUP_NAMES
    L = [
        "# Fase 4: alucinação por afirmações (gerado por `graphrag_bench/claim_analysis.py`)",
        "",
        f"Llama 3.2 3B, {res[0]['n']} perguntas de teste. Política de abstenção: a mesma de `results_phase4.md` "
        "(sinal combinado).",
        "",
        "- **Erro:** resposta dada e não correta (o que antes se chamava alucinação; inclui respostas incompletas).",
        "- **Alucinação:** resposta errada com ≥ 1 afirmação sem apoio no corpus.",
        "- **Algo sem apoio:** resposta, certa ou errada, com ≥ 1 afirmação sem apoio. É um limite superior: "
        "sem apoio não quer dizer falso.",
        "- **Algo contradito:** só auxiliar. Ver a validação do verificador: o NLI marca afirmações verdadeiras "
        "sem apoio quase tantas vezes como as falsas plausíveis.",
        "",
        "## Antes e depois da abstenção",
        "",
        "| Setup | Medida | Antes (todas) | Depois (todas) | Antes (respondidas) | Depois (respondidas) | "
        "Nas abstidas | Respondidas − abstidas (pontos, IC 95%) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in res:
        for t, tn in TARGETS.items():
            x = r[t]
            L.append(
                f"| {name[r['setup']]} | {tn} | {pct(x['before_all'])} | {pct(x['after_all'])} | "
                f"{pct(x['before_answered'])} | {pct(x['after_answered'])} | {pct(x['abstained'])} | "
                f"{diff(x['answered_vs_abstained'])} |"
            )
    L += [
        "",
        "Abstenção: "
        + ", ".join(f"{name[r['setup']]} {pct(1 - r['coverage'])}" for r in res)
        + ".",
        "",
        "## Afirmações (sem abstenção)",
        "",
        "| Setup | Afirmações por resposta | Apoiadas | Contraditas | Não verificáveis |",
        "|---|---|---|---|---|",
    ]
    for r in res:
        c = r["claim_shares"]
        L.append(
            f"| {name[r['setup']]} | {r['claims_per_answer']:.2f} | "
            + " | ".join(pct(c[k]) for k in LABELS)
            + " |"
        )
    L += [
        "",
        "## De que são feitos os erros",
        "",
        "| Setup | Erradas: algo sem apoio (alucinação) | Erradas: tudo apoiado (incompletas ou ao lado) | "
        "Certas: algo sem apoio |",
        "|---|---|---|---|",
    ]
    for r in res:
        L.append(
            f"| {name[r['setup']]} | {pct(r['wrong_unsupported'])} | {pct(1 - r['wrong_unsupported'])} | "
            f"{pct(r['correct_unsupported'])} |"
        )
    L += [
        "",
        "## Que sinal prevê cada medida? (AUROC, IC 95%)",
        "",
        "O combinado é treinado na calibração para cada medida.",
        "",
        "| Setup | Medida | " + " | ".join(SIGNALS[k] for k in SHOWN) + " |",
        "|---|---|" + "---|" * len(SHOWN),
    ]
    for r in res:
        for t, tn in TARGETS.items():
            L.append(
                f"| {name[r['setup']]} | {tn} | "
                + " | ".join(
                    "{:.3f} [{:.2f}, {:.2f}]".format(*r[t]["auroc"][k]) for k in SHOWN
                )
                + " |"
            )
    L += [
        "",
        "## Diferença entre setups (pontos, sem abstenção, bootstrap emparelhado)",
        "",
        "| Comparação | " + " | ".join(TARGETS.values()) + " |",
        "|---|" + "---|" * len(TARGETS),
    ]
    for (a, b), c in comps.items():
        L.append(
            f"| {name[a]} − {name[b]} | "
            + " | ".join(diff(c[t]) for t in TARGETS)
            + " |"
        )
    L += [
        "",
        "## Validação do verificador",
        "",
        f"Afirmações de verdade conhecida, de {ctl['n_questions']} perguntas `dev` que não foram usadas para escolher "
        "os modelos nem o limiar.",
        "",
        "| Tipo | Verdade | n | Apoiadas | Contraditas | Não verificáveis |",
        "|---|---|---|---|---|---|",
    ]
    for v in CONTROL_VARIANTS:
        x = ctl[v]
        L.append(
            f"| {v} | {'verdadeira' if v in CONTROL_VARIANTS[:2] else 'falsa'} | {x['n']} | "
            + " | ".join(pct(x[k]) for k in LABELS)
            + " |"
        )
    a = ctl["auroc"]
    L += [
        "",
        f"AUROC do apoio (verdadeira vs falsa): {a['support']:.3f}; só grafo {a['support_graph']:.3f}; "
        f"só pesquisa densa {a['support_dense']:.3f}.",
        "",
        "## Sensibilidade aos limiares (sem abstenção)",
        "",
        "Cada célula: alucinação / algo sem apoio.",
        "",
        "| P(apoio) ≥ | P(contradição) ≥ | "
        + " | ".join(name[s] for s in P4_SETUPS)
        + " |",
        "|---|---|" + "---|" * len(P4_SETUPS),
    ]
    for r in sens:
        L.append(
            f"| {r['sup_thr']} | {r['con_thr']} | "
            + " | ".join(f"{pct(r[s][0])} / {pct(r[s][1])}" for s in P4_SETUPS)
            + " |"
        )
    L += [
        "",
        "## GPC só com entidades que estão na pergunta (RQ3)",
        "",
        f"O GPC usa as entidades listadas pelo LLM, mas só {pct(g['entities_in_question'])} aparecem na pergunta; "
        f"em {pct(g['questions_with_none'])} das perguntas não aparece nenhuma. AUROC para prever erros: "
        "GPC original {:.3f} [{:.2f}, {:.2f}]".format(*g["auroc_gpc"])
        + "; só com entidades da pergunta {:.3f} [{:.2f}, {:.2f}].".format(
            *g["auroc_gpc_mentioned"]
        ),
    ]
    return "\n".join(L) + "\n"


def main() -> int:
    res = [analyse(s) for s in P4_SETUPS]
    pairs = [
        ("graphrag", "rag"),
        ("graphrag", "zero_shot"),
        ("rag", "zero_shot"),
        ("few_shot", "zero_shot"),
    ]
    comps = {p: compare(*p) for p in pairs}
    ctl, sens, g = control(), sensitivity(), gpc_mentioned()
    (PHASE4_DIR / "claim_results.json").write_text(
        json.dumps(
            {
                "setups": res,
                "comparisons": {f"{a}-{b}": c for (a, b), c in comps.items()},
                "control": ctl,
                "sensitivity": sens,
                "gpc_mentioned": g,
            },
            indent=1,
        ),
        encoding="utf-8",
    )
    text = markdown(res, comps, ctl, sens, g)
    (PHASE4_DIR / "results_claims.md").write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
