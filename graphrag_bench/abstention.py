"""Phase 4, Task 4.2: uncertainty-aware abstention (GraphRAG-Bench medical).

For each model x setup, with the signals of ``uncertainty.py`` and the
"correct" decision of the veracity metric (``metrics.py``):

1. Discrimination on the test split: AUROC of each signal for predicting a
   wrong answer (95% bootstrap CI), and the paired AUROC difference
   semantic entropy - log-prob (bootstrap p-value).
2. Accuracy-coverage curves: accuracy over the answered questions when the
   most uncertain ones are left unanswered; AURAC = mean selective accuracy
   over coverages 10%..100%.
3. Abstention policy: the threshold tau is fitted on the calibration split
   (never on test) and applied to test. tau maximises correct - wrong
   answers on calibration (abstain when a wrong answer is more likely than a
   right one). Also fixed coverages (80%, 60%) via calibration quantiles.
4. ``combined``: logistic regression on log-prob + semantic entropy +
   embedding dispersion, fitted on calibration.
5. Task 4.3 (GraphRAG only, Phase 3 runs): ``gpc`` = 1 - Graph Path
   Completeness of the retrieved subgraph, and two hybrids fitted on
   calibration: ``se_gpc`` (semantic entropy + 1 - GPC) and ``combined_gpc``
   (the three signals of ``combined`` + 1 - GPC). RQ3: paired AUROC
   difference of each hybrid against semantic entropy alone.

Creative Generation is excluded, as in Phases 1-2.

    python graphrag_bench/abstention.py            # all models and setups available
"""

# ruff: noqa: E402
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from graphrag_bench.phases import PHASE4_DIR, SKIP_TYPES, load_json, output_path
from graphrag_bench.uncertainty import P4_SETUPS, load_signals, samples_path

MODELS = ("llama_3b", "baseline_instruct", "med_post_trained")
MODEL_NAMES = {"llama_3b": "Llama 3.2 3B", "baseline_instruct": "Qwen 0.5B Instruct",
               "med_post_trained": "Qwen 0.5B médico"}
SETUP_NAMES = {"zero_shot": "zero-shot", "few_shot": "few-shot", "rag": "RAG", "graphrag": "GraphRAG"}
SIGNALS = {"neg_logprob": "log-prob", "se_discrete": "entropia semântica",
           "se_weighted": "entropia semântica (pesada)", "emb_dispersion": "dispersão (embeddings)",
           "combined": "combinado (LR)", "gpc": "1 − GPC", "se_gpc": "híbrido SE + GPC (LR)",
           "combined_gpc": "combinado + GPC (LR)"}
BASE_SIGNALS = ("neg_logprob", "se_discrete", "se_weighted", "emb_dispersion")
GPC_SIGNALS = ("gpc", "se_gpc", "combined_gpc")  # GraphRAG only (Task 4.3)
FITTED = {"combined": ("neg_logprob", "se_weighted", "emb_dispersion"),
          "se_gpc": ("se_weighted", "gpc"),
          "combined_gpc": ("neg_logprob", "se_weighted", "emb_dispersion", "gpc")}
DIFF_KEYS = ("se_discrete", "se_weighted", "emb_dispersion", "combined", *GPC_SIGNALS)
COVERAGES = (0.8, 0.6)
N_BOOT = 2000
SEED = 42


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def scored_calibration(model: str, setup: str) -> list[dict] | None:
    """Greedy calibration answers scored with the veracity metric (cached)."""
    src = samples_path(setup, model, "calibration")
    if not src.exists():
        return None
    dst = src.with_name(src.stem + "_scored.json")
    if dst.exists() and dst.stat().st_mtime >= src.stat().st_mtime:
        return load_json(dst)
    from graphrag_bench import metrics

    recs = metrics.score_records(load_json(src))
    keep = [{k: v for k, v in r.items() if k not in ("token_logprobs", "nli_claim_scores")} for r in recs]
    dst.write_text(json.dumps({"records": keep}, ensure_ascii=False), encoding="utf-8")
    return keep


def scored_test(model: str, setup: str) -> list[dict] | None:
    """Test correctness from the Phase 1/2/3 scoring (same greedy answers)."""
    p = samples_path(setup, model, "test") if setup == "graphrag" else output_path(setup, model, "test")
    p = p.with_name(p.stem + "_scored.json")
    return load_json(p) if p.exists() else None


def table(records: list[dict], signals: dict[str, dict]):
    """y_wrong, signals, question types and ``abst`` (empty greedy answer: counted as an
    abstention in every row, as in Phases 1-2, and left out of AUROC / curves)."""
    rows = [r for r in records if r["question_type"] not in SKIP_TYPES and r["id"] in signals]
    abst = np.array([bool(r.get("abstained")) or r.get("correct") is None for r in rows])
    y_wrong = np.array([0 if (r.get("correct") or a) else 1 for r, a in zip(rows, abst)])
    sig = {k: np.array([signals[r["id"]][k] if signals[r["id"]].get(k) is not None else np.nan for r in rows],
                       dtype=float) for k in BASE_SIGNALS}
    if all("gpc" in r for r in rows):  # GraphRAG: uncertainty = 1 - GPC of the retrieved subgraph
        sig["gpc"] = np.array([1 - r["gpc"] for r in rows], dtype=float)
    return y_wrong, sig, [r["question_type"] for r in rows], abst


# ----------------------------------------------------------------------------
# Statistics
# ----------------------------------------------------------------------------
def auroc(y_wrong: np.ndarray, s: np.ndarray) -> float:
    ok = ~np.isnan(s)
    return float(roc_auc_score(y_wrong[ok], s[ok])) if len(set(y_wrong[ok])) == 2 else float("nan")


def boot_idx(n: int) -> np.ndarray:
    return np.random.default_rng(SEED).integers(0, n, size=(N_BOOT, n))


def auroc_ci(y: np.ndarray, s: np.ndarray, idx: np.ndarray) -> tuple[float, float]:
    vals = [auroc(y[i], s[i]) for i in idx]
    return tuple(np.nanpercentile(vals, [2.5, 97.5]))


def auroc_diff(y: np.ndarray, a: np.ndarray, b: np.ndarray, idx: np.ndarray) -> tuple[float, float, float]:
    """AUROC(a) - AUROC(b), paired bootstrap 95% CI and two-sided p."""
    d = np.array([auroc(y[i], a[i]) - auroc(y[i], b[i]) for i in idx])
    d = d[~np.isnan(d)]
    p = 2 * min((d <= 0).mean(), (d >= 0).mean())
    return auroc(y, a) - auroc(y, b), *np.percentile(d, [2.5, 97.5]), min(p, 1.0)


def coverage_curve(y_wrong: np.ndarray, s: np.ndarray, grid=np.linspace(0.1, 1.0, 10)) -> list[float]:
    """Selective accuracy when only the most confident `c` share is answered."""
    order = np.argsort(s, kind="stable")  # most confident first
    correct = 1 - y_wrong[order]
    return [float(correct[: max(1, int(round(c * len(s))))].mean()) for c in grid]


def apply_threshold(y_wrong: np.ndarray, s: np.ndarray, tau: float, abst: np.ndarray | None = None) -> dict:
    answered = (s <= tau) & (~abst if abst is not None else True)
    n = len(s)
    k = int(answered.sum())
    right = int(((1 - y_wrong) * answered).sum())
    return {"coverage": k / n, "abstention": 1 - k / n, "accuracy": right / n,
            "selective_accuracy": right / k if k else float("nan"), "hallucination": (k - right) / n,
            "tau": float(tau)}


def best_tau(y_wrong: np.ndarray, s: np.ndarray) -> float:
    """tau maximising (#correct - #wrong) among answered on calibration."""
    cands = np.unique(np.concatenate([s, [np.inf]]))
    gain = [((1 - 2 * y_wrong) * (s <= t)).sum() for t in cands]
    return float(cands[int(np.argmax(gain))])


# ----------------------------------------------------------------------------
# Analysis
# ----------------------------------------------------------------------------
def analyse(model: str, setup: str) -> dict | None:
    test, cal = scored_test(model, setup), scored_calibration(model, setup)
    s_test, s_cal = load_signals(model, setup, "test"), load_signals(model, setup, "calibration")
    if not (test and cal and s_test and s_cal):
        return None
    y_all, sig_all, types_all, abst = table(test, s_test)
    yc_all, sigc_all, _, abstc = table(cal, s_cal)
    # AUROC, curves and the fitted combination use the answered questions; policies count
    # the empty greedy answers as abstentions (n stays 381)
    y, types = y_all[~abst], list(np.array(types_all)[~abst])
    sig = {k: v[~abst] for k, v in sig_all.items()}
    yc, sigc = yc_all[~abstc], {k: v[~abstc] for k, v in sigc_all.items()}
    # hybrids: logistic regressions fitted on calibration, applied to test
    weights = {}
    for name, feats in FITTED.items():
        if not all(f in sig and f in sigc for f in feats):
            continue
        Xc = np.column_stack([sigc[f] for f in feats])
        Xt = np.column_stack([sig[f] for f in feats])
        okc = ~np.isnan(Xc).any(1)
        scaler = StandardScaler().fit(Xc[okc])
        lr = LogisticRegression(C=1.0).fit(scaler.transform(Xc[okc]), yc[okc])
        sigc[name] = np.where(okc, lr.predict_proba(scaler.transform(np.nan_to_num(Xc)))[:, 1], np.nan)
        okt = ~np.isnan(Xt).any(1)
        sig[name] = np.where(okt, lr.predict_proba(scaler.transform(np.nan_to_num(Xt)))[:, 1], np.nan)
        weights[name] = dict(zip(feats, lr.coef_[0].round(3).tolist()))

    idx = boot_idx(len(y))
    out = {"model": model, "setup": setup, "n_test": int(len(y)), "n_cal": int(len(yc)),
           "accuracy_full": float((1 - y_all)[~abst].sum() / len(y_all)),
           "hallucination_full": float(y_all[~abst].sum() / len(y_all)), "abstention_full": float(abst.mean()),
           "cal_accuracy_full": float(1 - yc.mean()),
           "weights": weights, "signals": {}}
    for k in [k for k in SIGNALS if k in sig]:
        s = np.nan_to_num(sig[k], nan=np.nanmax(sig[k]))  # missing signal -> treated as most uncertain
        sc = np.nan_to_num(sigc[k], nan=np.nanmax(sigc[k]))
        res = {"auroc": auroc(y, s), "auroc_ci": auroc_ci(y, s, idx), "curve": coverage_curve(y, s)}
        res["aurac"] = float(np.mean(res["curve"]))
        s_full = np.full(len(y_all), np.inf)
        s_full[~abst] = s
        res["policy"] = apply_threshold(y_all, s_full, best_tau(yc, sc), abst)
        for c in COVERAGES:
            res[f"at_{int(c * 100)}"] = apply_threshold(y_all, s_full, float(np.quantile(sc, c)), abst)
        res["auroc_by_type"] = {t: auroc(y[np.array(types) == t], s[np.array(types) == t]) for t in sorted(set(types))}
        out["signals"][k] = res
    for k in [k for k in ("se_discrete", "se_weighted", "emb_dispersion", "combined", *GPC_SIGNALS) if k in sig]:
        d, lo, hi, p = auroc_diff(y, np.nan_to_num(sig[k], nan=1e9), np.nan_to_num(sig["neg_logprob"], nan=1e9), idx)
        out["signals"][k]["vs_logprob"] = {"diff": d, "ci": (lo, hi), "p": p}
    for k in [k for k in GPC_SIGNALS if k in sig]:  # RQ3: does GPC add to semantic entropy?
        d, lo, hi, p = auroc_diff(y, np.nan_to_num(sig[k], nan=1e9), np.nan_to_num(sig["se_weighted"], nan=1e9), idx)
        out["signals"][k]["vs_se"] = {"diff": d, "ci": (lo, hi), "p": p}
    return out


def plot(results: list[dict], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models = [m for m in MODELS if any(r["model"] == m for r in results)]
    setups = [s for s in P4_SETUPS if any(r["setup"] == s for r in results)]
    fig, axes = plt.subplots(len(models), len(setups), figsize=(4 * len(setups), 3.4 * len(models)),
                             squeeze=False, sharex=True)
    grid = np.linspace(0.1, 1.0, 10)
    colors = {"neg_logprob": "#4C78A8", "se_discrete": "#F58518", "se_weighted": "#E45756",
              "emb_dispersion": "#72B7B2", "combined": "#54A24B", "gpc": "#B279A2", "se_gpc": "#9D755D",
              "combined_gpc": "#222222"}
    for i, m in enumerate(models):
        for j, s in enumerate(setups):
            ax = axes[i][j]
            r = next((x for x in results if x["model"] == m and x["setup"] == s), None)
            if r is None:
                ax.set_axis_off()
                continue
            for k, name in [(k, n) for k, n in SIGNALS.items() if k in r["signals"]]:
                ax.plot(grid * 100, np.array(r["signals"][k]["curve"]) * 100, marker="o", ms=3,
                        color=colors[k], label=f"{name} (AUROC {r['signals'][k]['auroc']:.2f})")
            ax.axhline(r["accuracy_full"] * 100, color="grey", ls=":", lw=1)
            ax.set_title(f"{MODEL_NAMES[m]} · {SETUP_NAMES[s]}", fontsize=10)
            ax.set_ylim(0, 100)
            ax.grid(alpha=0.3)
            ax.legend(fontsize=6.5, loc="lower left")
            if j == 0:
                ax.set_ylabel("accuracy nas respondidas (%)")
            if i == len(models) - 1:
                ax.set_xlabel("cobertura (% de perguntas respondidas)")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def _cell(r: dict, k: str, fmt) -> str:
    return fmt(r["signals"][k]) if k in r["signals"] else "—"


def markdown(results: list[dict]) -> str:
    L = ["# Fase 4: resultados (gerado por `graphrag_bench/abstention.py`)", ""]
    L += ["## AUROC (prever resposta errada, teste; IC 95% bootstrap)", "",
          "| Modelo | Setup | n | " + " | ".join(SIGNALS.values()) + " |",
          "|---|---|---|" + "---|" * len(SIGNALS)]
    for r in results:
        cells = [_cell(r, k, lambda v: f"{v['auroc']:.3f} [{v['auroc_ci'][0]:.2f}, {v['auroc_ci'][1]:.2f}]")
                 for k in SIGNALS]
        L.append(f"| {MODEL_NAMES[r['model']]} | {SETUP_NAMES[r['setup']]} | {r['n_test']} | " + " | ".join(cells) + " |")
    L += ["", "## Diferença de AUROC face à log-prob (bootstrap emparelhado)", "",
          "| Modelo | Setup | " + " | ".join(SIGNALS[k] for k in DIFF_KEYS) + " |",
          "|---|---|" + "---|" * len(DIFF_KEYS)]
    for r in results:
        cells = [_cell(r, k, lambda v: f"{v['vs_logprob']['diff']:+.3f}, p = {v['vs_logprob']['p']:.3f}")
                 for k in DIFF_KEYS]
        L.append(f"| {MODEL_NAMES[r['model']]} | {SETUP_NAMES[r['setup']]} | " + " | ".join(cells) + " |")
    L += ["", "## AURAC (accuracy média nas respondidas, cobertura 10–100%)", "",
          "| Modelo | Setup | sem abstenção | " + " | ".join(SIGNALS.values()) + " |", "|---|---|---|" + "---|" * len(SIGNALS)]
    for r in results:
        L.append(f"| {MODEL_NAMES[r['model']]} | {SETUP_NAMES[r['setup']]} | {pct(r['accuracy_full'])} | "
                 + " | ".join(_cell(r, k, lambda v: pct(v["aurac"])) for k in SIGNALS) + " |")
    for key, title in [("policy", "Política τ (escolhido na calibração: abster quando errar é mais provável)"),
                       ("at_80", "Cobertura alvo 80% (limiar da calibração)"),
                       ("at_60", "Cobertura alvo 60% (limiar da calibração)")]:
        L += ["", f"## {title}", "",
              "| Modelo | Setup | Sinal | Cobertura | Accuracy nas respondidas | Accuracy (todas) | Alucinação | Abstenção |",
              "|---|---|---|---|---|---|---|---|"]
        for r in results:
            L.append(f"| {MODEL_NAMES[r['model']]} | {SETUP_NAMES[r['setup']]} | sem abstenção | "
                     f"{pct(1 - r['abstention_full'])} | {pct(r['accuracy_full'] / (1 - r['abstention_full']))} | "
                     f"{pct(r['accuracy_full'])} | {pct(r['hallucination_full'])} | {pct(r['abstention_full'])} |")
            for k in [k for k in SIGNALS if k in r["signals"]]:
                p = r["signals"][k][key]
                L.append(f"| | | {SIGNALS[k]} | {pct(p['coverage'])} | {pct(p['selective_accuracy'])} | "
                         f"{pct(p['accuracy'])} | {pct(p['hallucination'])} | {pct(p['abstention'])} |")
    gp = [r for r in results if "se_gpc" in r["signals"]]
    if gp:
        L += ["", "## Tarefa 4.3 / RQ3: o GPC acrescenta à entropia semântica? (GraphRAG; bootstrap emparelhado)", "",
              "| Modelo | Sinal | AUROC | vs entropia semântica (pesada) | vs log-prob | pesos da LR (calibração) |",
              "|---|---|---|---|---|---|"]
        for r in gp:
            for k in GPC_SIGNALS:
                v = r["signals"][k]
                L.append(f"| {MODEL_NAMES[r['model']]} | {SIGNALS[k]} | {v['auroc']:.3f} | "
                         f"{v['vs_se']['diff']:+.3f}, p = {v['vs_se']['p']:.3f} | "
                         f"{v['vs_logprob']['diff']:+.3f}, p = {v['vs_logprob']['p']:.3f} | "
                         f"{r['weights'].get(k, '—')} |")
    L += ["", "## AUROC por tipo de pergunta", "", "| Modelo | Setup | Sinal | " + " | ".join(
        sorted(results[0]["signals"]["neg_logprob"]["auroc_by_type"])) + " |", "|---|---|---|---|---|---|"]
    for r in results:
        for k in [k for k in ("neg_logprob", "se_weighted", "combined", "gpc", "se_gpc") if k in r["signals"]]:
            bt = r["signals"][k]["auroc_by_type"]
            L.append(f"| {MODEL_NAMES[r['model']]} | {SETUP_NAMES[r['setup']]} | {SIGNALS[k]} | "
                     + " | ".join(f"{bt[t]:.3f}" for t in sorted(bt)) + " |")
    return "\n".join(L) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=list(MODELS))
    parser.add_argument("--setups", nargs="+", default=list(P4_SETUPS), choices=P4_SETUPS)
    args = parser.parse_args()
    results = []
    for m in args.models:
        for s in args.setups:
            r = analyse(m, s)
            if r is None:
                print(f"skip {m} {s} (missing samples, signals or calibration answers)")
                continue
            results.append(r)
            print(f"{m} {s}: AUROC " + ", ".join(f"{k} {v['auroc']:.3f}" for k, v in r["signals"].items()))
    if not results:
        return 1
    (PHASE4_DIR / "abstention_results.json").write_text(json.dumps(results, indent=1, default=float), encoding="utf-8")
    (PHASE4_DIR / "results_phase4.md").write_text(markdown(results), encoding="utf-8")
    plot(results, PHASE4_DIR / "figures" / "accuracy_coverage.png")
    print(PHASE4_DIR / "results_phase4.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
