"""Phase 4 on MedMCQA: uncertainty-aware abstention on multiple choice.

Same idea as ``graphrag_bench/abstention.py``, adapted to multiple choice:

- The answer is the option with the highest probability, so no sampling is
  needed: the distribution over the 4 options (``option_probs``, saved by
  Phases 1-3) gives the uncertainty directly.
- Signals (higher = more likely wrong):
    ``maxprob``   1 - probability of the chosen option (baseline)
    ``entropy``   entropy of the option distribution. Each option is one
                  meaning, so this is the semantic entropy computed exactly
                  instead of estimated from samples.
    ``combined``  logistic regression on both
  GraphRAG only (Task 4.3 / RQ3): ``gpc`` = 1 - Graph Path Completeness,
  ``se_gpc`` = LR(entropy, gpc), ``combined_gpc`` = LR(maxprob, entropy, gpc).
- No calibration split on MedMCQA: the abstention threshold tau (and the LR
  weights) are fitted by 5-fold cross-validation on the 2000 questions. For
  each fold they are fitted on the other 4 folds and applied to it, so no
  question is judged with a tau chosen on itself. tau maximises
  (#correct - #wrong) among answered questions (abstain when being wrong is
  more likely), as on GraphRAG-Bench.
- AUROC of the fitted signals uses their out-of-fold scores; 95% CIs and
  paired differences by bootstrap (1000 resamples).

    python qwen_medmcqa/phase4_abstention.py                      # every model with results
    python qwen_medmcqa/phase4_abstention.py --models baseline_instruct
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from graphrag_bench.abstention import auroc, auroc_ci, auroc_diff, best_tau, boot_idx  # noqa: E402
from qwen_medmcqa.config import DEFAULT_MODELS, OUTPUT_DIR, PHASE1_DIR, PHASE2_DIR  # noqa: E402

PHASE3_DIR = OUTPUT_DIR / "phase3"
PHASE4_DIR = OUTPUT_DIR / "phase4"
SAMPLE = 2000
FOLDS = 5
SEED = 42
PRIMARY_CHOICE = ROOT / "outputs" / "graphrag_bench" / "phase3" / "primary_variant.json"

MODEL_NAMES = {"baseline_instruct": "Qwen 0.5B Instruct", "med_post_trained": "Qwen 0.5B médico",
               "llama_3b": "Llama 3.2 3B"}
SETUPS = ("zero_shot", "few_shot", "rag", "graphrag")
SETUP_NAMES = {"zero_shot": "Zero-shot", "few_shot": "Few-shot", "rag": "RAG", "graphrag": "GraphRAG"}
PHASE = {"zero_shot": "Fase 1", "few_shot": "Fase 1", "rag": "Fase 2", "graphrag": "Fase 3"}
SIGNALS = {"maxprob": "1 − p(opção escolhida)", "entropy": "entropia das opções (= entropia semântica)",
           "combined": "combinado (LR)", "gpc": "1 − GPC", "se_gpc": "híbrido entropia + GPC (LR)",
           "combined_gpc": "combinado + GPC (LR)"}
BASE = ("maxprob", "entropy", "combined")
GPC_SIGNALS = ("gpc", "se_gpc", "combined_gpc")
FITTED = {"combined": ("maxprob", "entropy"), "se_gpc": ("entropy", "gpc"),
          "combined_gpc": ("maxprob", "entropy", "gpc")}
MAIN_SIGNAL = "combined"


def graphrag_variant() -> str:
    if PRIMARY_CHOICE.exists():
        return json.loads(PRIMARY_CHOICE.read_text(encoding="utf-8"))["variant"]
    return "graphrag"


def results_path(model: str, setup: str) -> Path:
    if setup in ("zero_shot", "few_shot"):
        return PHASE1_DIR / f"{model}_{setup}_sample{SAMPLE}.json"
    if setup == "rag":
        return PHASE2_DIR / f"{model}_rag_sample{SAMPLE}.json"
    return PHASE3_DIR / f"{model}_{graphrag_variant()}_sample{SAMPLE}.json"


def load_records(path: Path) -> list[dict] | None:
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    recs = data["records"] if isinstance(data, dict) else data
    return sorted(recs, key=lambda r: r["id"])


def raw_signals(recs: list[dict]) -> dict[str, np.ndarray]:
    p = np.array([r["option_probs"] for r in recs], dtype=float)
    p = p / p.sum(1, keepdims=True)
    sig = {"maxprob": 1 - p.max(1), "entropy": -(p * np.log(np.clip(p, 1e-12, 1))).sum(1)}
    if all("gpc" in r for r in recs):
        sig["gpc"] = 1 - np.array([r["gpc"] for r in recs], dtype=float)
    return sig


def cross_validate(y: np.ndarray, sig: dict[str, np.ndarray]) -> tuple[dict, dict]:
    """Out-of-fold scores of the fitted signals and the CV abstention policy of every signal."""
    folds = list(KFold(FOLDS, shuffle=True, random_state=SEED).split(y))
    scores = dict(sig)
    for name, feats in FITTED.items():
        if not all(f in sig for f in feats):
            continue
        X = np.column_stack([sig[f] for f in feats])
        oof = np.empty(len(y))
        for tr, te in folds:
            sc = StandardScaler().fit(X[tr])
            lr = LogisticRegression(C=1.0).fit(sc.transform(X[tr]), y[tr])
            oof[te] = lr.predict_proba(sc.transform(X[te]))[:, 1]
        scores[name] = oof
    policy = {}
    for name, s in scores.items():
        answered = np.zeros(len(y), dtype=bool)
        if name in FITTED:  # tau on the training folds' own fitted scores
            feats = FITTED[name]
            X = np.column_stack([sig[f] for f in feats])
            for tr, te in folds:
                sc = StandardScaler().fit(X[tr])
                lr = LogisticRegression(C=1.0).fit(sc.transform(X[tr]), y[tr])
                tau = best_tau(y[tr], lr.predict_proba(sc.transform(X[tr]))[:, 1])
                answered[te] = lr.predict_proba(sc.transform(X[te]))[:, 1] <= tau
        else:
            for tr, te in folds:
                answered[te] = s[te] <= best_tau(y[tr], s[tr])
        k, n = int(answered.sum()), len(y)
        right = int(((1 - y) * answered).sum())
        policy[name] = {"coverage": k / n, "abstention": 1 - k / n, "accuracy_all": right / n,
                        "selective_accuracy": right / k if k else float("nan"), "hallucination": (k - right) / n}
    return scores, policy


def analyse(model: str, setup: str) -> dict | None:
    recs = load_records(results_path(model, setup))
    if recs is None:
        return None
    y = np.array([0 if r["correct"] else 1 for r in recs])
    sig = raw_signals(recs)
    scores, policy = cross_validate(y, sig)
    idx = boot_idx(len(y))
    out = {"model": model, "setup": setup, "n": len(y), "accuracy": float(1 - y.mean()),
           "auroc": {}, "auroc_ci": {}, "vs_maxprob": {}, "vs_entropy": {}, "policy": policy}
    for name, s in scores.items():
        out["auroc"][name] = auroc(y, s)
        out["auroc_ci"][name] = auroc_ci(y, s, idx)
        if name != "maxprob":
            d, lo, hi, p = auroc_diff(y, s, scores["maxprob"], idx)
            out["vs_maxprob"][name] = {"diff": d, "ci": [lo, hi], "p": p}
        if name in GPC_SIGNALS:
            d, lo, hi, p = auroc_diff(y, s, scores["entropy"], idx)
            out["vs_entropy"][name] = {"diff": d, "ci": [lo, hi], "p": p}
    if "gpc" in sig:
        out["mean_gpc"] = float(1 - sig["gpc"].mean())
    return out


# ----------------------------------------------------------------------------
# Markdown
# ----------------------------------------------------------------------------
def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def sel(pol: dict) -> str:
    """Accuracy among answered; "—" when (almost) nothing is answered."""
    return pct(pol["selective_accuracy"]) if pol["coverage"] >= 0.01 else "—"


def pval(p: float) -> str:
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def markdown(results: list[dict]) -> str:
    models = list(dict.fromkeys(r["model"] for r in results))
    L = ["# MedMCQA: Fase 4 — abstenção com incerteza (gerado por `qwen_medmcqa/phase4_abstention.py`)", "",
         f"{SAMPLE} perguntas (as mesmas das Fases 1–3) · sinais a partir da probabilidade de cada opção "
         f"(sem amostras) · limiar τ e regressões escolhidos por validação cruzada {FOLDS}-fold "
         "(nunca na própria pergunta) · GraphRAG = variante "
         f"`{graphrag_variant()}` (a escolhida na calibração do GraphRAG-Bench)", ""]
    L += ["## Antes e depois da abstenção (sinal combinado)", "",
          "Accuracy = certas ÷ respondidas (— se quase nada é respondido) · Alucinação = erradas dadas ÷ 2000 · "
          "Abstenção = sem resposta ÷ 2000 · com accuracy abaixo de 50% a regra abstém-se muito, porque quase "
          "todas as respostas são mais provavelmente erradas", ""]
    for m in models:
        L += [f"### {MODEL_NAMES.get(m, m)}", "", "| Fase | Setup | | Antes | Depois |", "|---|---|---|---|---|"]
        for r in (x for x in results if x["model"] == m):
            pol = r["policy"][MAIN_SIGNAL]
            ph, st = PHASE[r["setup"]], SETUP_NAMES[r["setup"]]
            L += [f"| {ph} | {st} | Accuracy | {pct(r['accuracy'])} | {sel(pol)} |",
                  f"| | | **Alucinação** | **{pct(1 - r['accuracy'])}** | **{pct(pol['hallucination'])}** |",
                  f"| | | Abstenção | 0.0% | {pct(pol['abstention'])} |"]
        L.append("")
    L += ["## AUROC (prever resposta errada; IC 95% bootstrap)", "",
          "| Modelo | Setup | " + " | ".join(SIGNALS.values()) + " |",
          "|---|---|" + "---|" * len(SIGNALS)]
    for r in results:
        cells = [f"{r['auroc'][k]:.3f} [{r['auroc_ci'][k][0]:.2f}, {r['auroc_ci'][k][1]:.2f}]"
                 if k in r["auroc"] else "—" for k in SIGNALS]
        L.append(f"| {MODEL_NAMES.get(r['model'], r['model'])} | {SETUP_NAMES[r['setup']]} | " + " | ".join(cells) + " |")
    L += ["", "## Diferença de AUROC face a 1 − p(opção escolhida) (bootstrap emparelhado)", "",
          "| Modelo | Setup | " + " | ".join(SIGNALS[k] for k in SIGNALS if k != "maxprob") + " |",
          "|---|---|" + "---|" * (len(SIGNALS) - 1)]
    for r in results:
        cells = [f"{r['vs_maxprob'][k]['diff']:+.3f}, {pval(r['vs_maxprob'][k]['p'])}" if k in r["vs_maxprob"] else "—"
                 for k in SIGNALS if k != "maxprob"]
        L.append(f"| {MODEL_NAMES.get(r['model'], r['model'])} | {SETUP_NAMES[r['setup']]} | " + " | ".join(cells) + " |")
    L += ["", "## Política τ por sinal (validação cruzada)", "",
          "| Modelo | Setup | Sinal | Cobertura | Accuracy nas respondidas | Accuracy (todas) | Alucinação | Abstenção |",
          "|---|---|---|---|---|---|---|---|"]
    for r in results:
        first = True
        for k in SIGNALS:
            if k not in r["policy"]:
                continue
            p = r["policy"][k]
            head = f"| {MODEL_NAMES.get(r['model'], r['model'])} | {SETUP_NAMES[r['setup']]} |" if first else "| | |"
            L.append(f"{head} {SIGNALS[k]} | {pct(p['coverage'])} | {sel(p)} | "
                     f"{pct(p['accuracy_all'])} | {pct(p['hallucination'])} | {pct(p['abstention'])} |")
            first = False
    gp = [r for r in results if r["vs_entropy"]]
    if gp:
        L += ["", "## Tarefa 4.3 / RQ3: o GPC acrescenta à entropia? (GraphRAG; bootstrap emparelhado)", "",
              "| Modelo | GPC médio | Sinal | AUROC | vs entropia | vs 1 − p(opção) |", "|---|---|---|---|---|---|"]
        for r in gp:
            for k in GPC_SIGNALS:
                if k in r["vs_entropy"]:
                    e, m_ = r["vs_entropy"][k], r["vs_maxprob"][k]
                    L.append(f"| {MODEL_NAMES.get(r['model'], r['model'])} | {r['mean_gpc']:.2f} | {SIGNALS[k]} | "
                             f"{r['auroc'][k]:.3f} | {e['diff']:+.3f}, {pval(e['p'])} | {m_['diff']:+.3f}, {pval(m_['p'])} |")
    return "\n".join(L) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", choices=DEFAULT_MODELS, default=list(DEFAULT_MODELS))
    args = ap.parse_args()
    results = [r for m in args.models for s in SETUPS if (r := analyse(m, s)) is not None]
    if not results:
        print("no results found")
        return 1
    PHASE4_DIR.mkdir(parents=True, exist_ok=True)
    (PHASE4_DIR / "abstention_results.json").write_text(json.dumps(results, indent=1, default=float), encoding="utf-8")
    md = markdown(results)
    (PHASE4_DIR / "results_phase4.md").write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
