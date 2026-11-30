#!/usr/bin/env python3
"""
Statistical analysis of Continuous RUL Benchmark results.

Inputs : benchmark runs.csv (+ optional TCT-ablation runs.csv)
Outputs: <out>/REPORT.md, stats.json, cd_diagram.png, tct_ablation.csv

1. Friedman test over datasets on mean continuous RMSE + average ranks and the
   Nemenyi critical difference (CD) at alpha = 0.05 (Demsar, 2006), CD diagram.
2. Proposed vs. every baseline: paired Wilcoxon signed-rank tests over
   (dataset, seed) pairs on continuous RMSE, Holm-corrected; win counts.
3. Effect of TCT on the same architecture (CATT+TCT vs CATT, TCN+TCT vs TCN):
   RMSE, RMSE<=30, TCE, last-window PHM - paired Wilcoxon over (dataset, seed).
4. Protocol sensitivity: Kendall tau between continuous and last-window
   rankings per dataset, and whether the winner changes.
5. TCT component ablation: each variant vs CATT+TCT (paired), if provided.
6-10. Smoothing-only baselines, validation-selected lambda, published consistency methods vs.
   smoothing, prognostic metrics, stability metrics of the multi-view paper.
11. Consistency skill vs. the constant predictor (Skill@h) and the RMSE-TCE Pareto front; skill
   columns missing from older runs are back-filled from the saved predictions.
12. N-CMAPSS cruise track (CruiseBench protocol), if --cruise-runs is given.

Usage:
  python ml_pipeline/analyze_results.py --runs results/crb_2026-11-27_T4_full/benchmark/runs.csv \
      [--ablation-runs OUT/tct_ablation/runs.csv] [--cruise-runs OUT/cruise/runs.csv] --out OUT/analysis
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark import SKILL_HORIZONS, trajectory_skill  # noqa: E402

PROPOSED = ["CATT+TCT", "CATT", "TCN+TCT"]
TCT_PAIRS = [("CATT+TCT", "CATT"), ("TCN+TCT", "TCN")]
METRICS = {"rmse": "Continuous RMSE", "rmse_critical": "RMSE (RUL<=30)", "tce": "TCE", "last_phm": "Last-window PHM"}
# CruiseBench (Cheng & Miao 2026) Table 6.1, eta = 5 %, RMSE mean +- SD over 5 runs (best test epoch)
CRUISEBENCH_ETA5 = {
    "TSMixer": {"CRUISE-DS01": "2.25 ± 0.38", "CRUISE-DS02": "2.41 ± 0.03", "CRUISE-DS03": "2.14 ± 0.03",
                "CRUISE-DS05": "2.60 ± 0.31", "CRUISE-DS07": "4.30 ± 0.25"},
    "TCN": {"CRUISE-DS01": "2.63 ± 0.25", "CRUISE-DS02": "2.52 ± 0.26", "CRUISE-DS03": "2.50 ± 0.07",
            "CRUISE-DS05": "3.03 ± 0.12", "CRUISE-DS07": "4.31 ± 0.27"},
    "GRU": {"CRUISE-DS01": "6.69 ± 1.81", "CRUISE-DS02": "2.02 ± 0.15", "CRUISE-DS03": "2.33 ± 0.11",
            "CRUISE-DS05": "4.44 ± 4.38", "CRUISE-DS07": "8.63 ± 1.53"},
    "LSTM": {"CRUISE-DS01": "10.30 ± 1.47", "CRUISE-DS02": "6.17 ± 3.45", "CRUISE-DS03": "7.46 ± 4.47",
             "CRUISE-DS05": "11.85 ± 0.94", "CRUISE-DS07": "12.17 ± 0.20"},
}


def load(path) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df[df["status"] == "ok"].copy()


def holm(pvals: list[float]) -> list[float]:
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj.tolist()


def paired(df: pd.DataFrame, a: str, b: str, metric: str):
    x = df[df.model == a].set_index(["dataset", "seed"])[metric]
    y = df[df.model == b].set_index(["dataset", "seed"])[metric]
    common = x.index.intersection(y.index)
    x, y = x.loc[common].astype(float), y.loc[common].astype(float)
    ok = x.notna() & y.notna()
    x, y = x[ok], y[ok]
    if len(x) < 5:
        return None
    d = x - y
    try:
        p = float(stats.wilcoxon(x, y, zero_method="zsplit").pvalue) if (d != 0).any() else 1.0
    except ValueError:
        p = float("nan")
    return {"n_pairs": int(len(d)), "mean_diff": float(d.mean()), "median_diff": float(d.median()),
            "a_better": int((d < 0).sum()), "b_better": int((d > 0).sum()), "p": p}


def backfill_skill(df: pd.DataFrame, run_dirs: list[Path]) -> pd.DataFrame:
    """Fill Skill@h columns missing in older runs from OUT/predictions/<dataset>/<model>__s<seed>.npz."""
    cols = [f"{k}{h}" for h in SKILL_HORIZONS for k in ("tce_h", "tce_skill_h")] + \
        [f"tce_h{h}_ref" for h in SKILL_HORIZONS]
    df = df.copy()
    for c in cols:
        if c not in df.columns:
            df[c] = np.nan
    need = df[[f"tce_h{h}" for h in SKILL_HORIZONS]].isna().any(axis=1)
    filled = 0
    for i in df.index[need]:
        r = df.loc[i]
        for d in run_dirs:
            f = Path(d) / "predictions" / str(r["dataset"]) / f"{r['model']}__s{int(r['seed'])}.npz"
            if f.exists():
                z = np.load(f)
                for k, v in trajectory_skill(z["y"], z["p"], z["u"], z["t"] if "t" in z.files else None).items():
                    df.loc[i, k] = v
                filled += 1
                break
    if filled:
        print(f"[skill] back-filled consistency skill for {filled} run(s) from saved predictions")
    return df


def pareto_plot(tab: pd.DataFrame, skill_col: str, path: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 6))
    for mdl, r in tab.iterrows():
        if pd.isna(r[skill_col]):
            continue
        color = "#c0392b" if mdl in PROPOSED else ("#2471a3" if "Smooth" in mdl or "Kalman" in mdl else "#2c3e50")
        ax.plot(r[skill_col], r["rmse_rel"], "o", color=color)
        ax.annotate(mdl, (r[skill_col], r["rmse_rel"]), fontsize=7, xytext=(3, 2), textcoords="offset points")
    ax.axvline(0, color="#7f8c8d", lw=1, ls="--")
    ax.set_xlabel(f"mean {skill_col} (higher = more consistent; 0 = constant predictor)")
    ax.set_ylabel("mean RMSE / best RMSE on the dataset (lower = more accurate)")
    ax.set_title("Accuracy vs. trajectory consistency")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def cruise_diagnostics(cr: pd.DataFrame, run_dir: Path, out: Path, res: dict) -> list[str]:
    """Validation-test gap, per-test-unit errors (from saved predictions) and the STAR training recipe."""
    rep = []
    trained = cr[~cr.model.isin(["MeanRUL"])]
    if "val_rmse" in trained.columns:
        g = trained.groupby(["dataset", "model"])[["val_rmse", "rmse"]].mean().reset_index()
        rows = []
        for ds, d in g.groupby("dataset"):
            rho = stats.spearmanr(d.val_rmse, d.rmse).correlation if len(d) > 2 else float("nan")
            deep = d[~d.model.isin(["Ridge", "STAR"])]
            rows.append({"dataset": ds, "val_rmse": deep.val_rmse.mean(), "test_rmse": deep.rmse.mean(),
                         "gap": deep.rmse.mean() / deep.val_rmse.mean(), "spearman_val_test": rho,
                         "val_best": d.loc[d.val_rmse.idxmin(), "model"], "test_best": d.loc[d.rmse.idxmin(), "model"]})
        gap = pd.DataFrame(rows)
        gap.to_csv(out / "cruise_val_test_gap.csv", index=False)
        res["cruise_val_test_gap"] = gap.to_dict(orient="records")
        rep += ["", "Validation-test gap (mean over the neural models except STAR; Spearman = rank agreement of "
                "validation and test RMSE over all trained models). A large gap with low rank agreement means the "
                "held-out dev units do not represent the test units:", "",
                "| Dataset | val RMSE | test RMSE | test / val | Spearman(val, test) | best on val | best on test |",
                "|---|---|---|---|---|---|---|"]
        for r in gap.itertuples():
            rep.append(f"| {r.dataset} | {r.val_rmse:.2f} | {r.test_rmse:.2f} | {r.gap:.2f} | "
                       f"{r.spearman_val_test:+.2f} | {r.val_best} | {r.test_best} |")
    # per test unit, from OUT/predictions/<dataset>/<model>__s<seed>.npz
    recs = []
    for r in trained.itertuples():
        f = run_dir / "predictions" / str(r.dataset) / f"{r.model}__s{int(r.seed)}.npz"
        if not f.exists():
            continue
        z = np.load(f)
        y, pr, u = z["y"], z["p"], z["u"]
        for un in np.unique(u):
            m = u == un
            e = pr[m] - y[m]
            recs.append({"dataset": r.dataset, "model": r.model, "seed": r.seed, "unit": int(un), "n": int(m.sum()),
                         "rmse": float(np.sqrt(np.mean(e ** 2))), "bias": float(np.mean(e)),
                         "sse": float(np.sum(e ** 2))})
    if recs:
        pu = pd.DataFrame(recs).groupby(["dataset", "model", "unit"])[["n", "rmse", "bias", "sse"]].mean().reset_index()
        pu.to_csv(out / "cruise_per_unit.csv", index=False)
        deep = pu[~pu.model.isin(["Ridge", "STAR"])]
        u_tab = deep.groupby(["dataset", "unit"]).agg(n=("n", "first"), rmse=("rmse", "mean"), bias=("bias", "mean"),
                                                       sse=("sse", "mean")).reset_index()
        u_tab["sse_share"] = u_tab.sse / u_tab.groupby("dataset").sse.transform("sum")
        rep += ["", "Per test unit (mean over the neural models except STAR and over seeds; bias < 0 = RUL "
                "under-predicted; `cruise_per_unit.csv` has every model):", "",
                "| Dataset | unit | windows | RMSE | bias | share of squared error |", "|---|---|---|---|---|---|"]
        for r in u_tab.itertuples():
            rep.append(f"| {r.dataset} | {r.unit} | {int(r.n)} | {r.rmse:.2f} | {r.bias:+.2f} | {r.sse_share:.0%} |")
    # STAR recipe transparency: the shared-recipe runs that were replaced
    before = run_dir / "runs.before_rerun.csv"
    if "recipe" in cr.columns and before.exists():
        old = pd.read_csv(before)
        old = old[(old.status == "ok") & (old.model == "STAR")]
        const = cr[cr.model == "MeanRUL"].groupby("dataset").val_rmse.mean()
        if len(old) and len(const):
            ratio = old.val_rmse / old.dataset.map(const)
            new = cr[cr.model == "STAR"]
            rep += ["", f"STAR training recipe on the cruise track: with the shared recipe (lr 1e-3, no warmup) "
                    f"{int((ratio >= 0.8).sum())} of {len(old)} STAR runs collapsed to a near-constant predictor "
                    f"(validation RMSE >= 0.8 x the constant predictor's; mean test RMSE {old.rmse.mean():.2f}). "
                    f"The table above uses linear warmup over 2 epochs and lr 5e-4 for STAR only "
                    f"(mean test RMSE {new.rmse.mean():.2f}); the shared-recipe runs are kept in "
                    f"`cruise/runs.before_rerun.csv`."]
    return rep


def friedman(df: pd.DataFrame):
    means = df.groupby(["dataset", "model"])["rmse"].mean().unstack()
    means = means.dropna(axis=1)  # models present on every dataset
    k, n = means.shape[1], means.shape[0]
    ranks = means.rank(axis=1, method="average")
    avg_rank = ranks.mean().sort_values()
    chi2, p = stats.friedmanchisquare(*[means[c].values for c in means.columns])
    q = stats.studentized_range.ppf(0.95, k, np.inf) / np.sqrt(2)
    cd = float(q * np.sqrt(k * (k + 1) / (6.0 * n)))
    return {"n_datasets": int(n), "k_models": int(k), "chi2": float(chi2), "p": float(p), "cd_0.05": cd,
            "avg_rank": {m: float(r) for m, r in avg_rank.items()}}


def cd_diagram(fr: dict, path: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ranks = fr["avg_rank"]
    names, vals = list(ranks), list(ranks.values())
    k = fr["k_models"]
    fig, ax = plt.subplots(figsize=(10, 0.42 * len(names) + 1.6))
    ax.set_xlim(1, k)
    ax.set_ylim(-0.5, len(names) + 1)
    ax.invert_yaxis()
    for i, (n, v) in enumerate(zip(names, vals)):
        color = "#c0392b" if n in PROPOSED else "#2c3e50"
        ax.plot([v], [i + 1], "o", color=color)
        ax.text(v + 0.08, i + 1, f"{n} ({v:.2f})", va="center", fontsize=9, color=color)
    # bars joining models whose rank difference is below the CD (not significantly different)
    cd = fr["cd_0.05"]
    best = vals[0]
    ax.plot([best, min(best + cd, k)], [0, 0], color="#7f8c8d", lw=4)
    ax.text(best, -0.3, f"CD = {cd:.2f} (Nemenyi, alpha=0.05)", fontsize=9)
    ax.set_xlabel("average rank across datasets (continuous RMSE, lower is better)")
    ax.set_yticks([])
    ax.set_title(f"Friedman chi2={fr['chi2']:.1f}, p={fr['p']:.2g}  ({fr['n_datasets']} datasets)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", required=True, help="benchmark runs.csv")
    ap.add_argument("--ablation-runs", help="TCT ablation runs.csv (optional)")
    ap.add_argument("--cruise-runs", help="N-CMAPSS cruise-track runs.csv (optional)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    df = load(a.runs)
    rep = ["# CRB statistical analysis", "",
           f"Runs: {len(df)} ({df.dataset.nunique()} datasets, {df.model.nunique()} models, "
           f"seeds per model: {df.groupby('model').seed.nunique().min()}-{df.groupby('model').seed.nunique().max()})", ""]
    res = {}

    # 1. Friedman + CD
    fr = friedman(df)
    res["friedman"] = fr
    cd_diagram(fr, out / "cd_diagram.png")
    rep += ["## 1. Overall ranking (Friedman + Nemenyi)", "",
            f"Friedman chi2 = {fr['chi2']:.2f}, p = {fr['p']:.3g} over {fr['n_datasets']} datasets, "
            f"{fr['k_models']} models. Nemenyi CD (alpha=0.05) = **{fr['cd_0.05']:.2f}** rank units: models whose "
            "average ranks differ by less than the CD are not significantly different. See `cd_diagram.png`.", "",
            "| Model | Avg rank |", "|---|---|"]
    rep += [f"| {m} | {r:.2f} |" for m, r in fr["avg_rank"].items()]

    # 2. Proposed vs baselines
    baselines = [m for m in df.model.unique() if m not in PROPOSED and m != "MeanRUL"]
    rep += ["", "## 2. Proposed vs. baselines (continuous RMSE, paired over dataset x seed)", "",
            "Negative mean diff = proposed better. p: Wilcoxon signed-rank, Holm-corrected per proposed model.", "",
            "| Proposed | Baseline | pairs | mean diff | proposed better / worse | p (Holm) |", "|---|---|---|---|---|---|"]
    res["proposed_vs_baselines"] = {}
    for prop in [p for p in PROPOSED if p in df.model.unique()]:
        rows = [(b, paired(df, prop, b, "rmse")) for b in sorted(baselines)]
        rows = [(b, r) for b, r in rows if r]
        adj = holm([r["p"] for _, r in rows]) if rows else []
        for (b, r), pa in zip(rows, adj):
            r["p_holm"] = pa
            sig = " *" if pa < 0.05 else ""
            rep.append(f"| {prop} | {b} | {r['n_pairs']} | {r['mean_diff']:+.2f} | {r['a_better']} / {r['b_better']} | {pa:.3g}{sig} |")
        res["proposed_vs_baselines"][prop] = dict(rows)

    # 3. TCT effect
    rep += ["", "## 3. Effect of TCT on the same architecture (paired over dataset x seed)", "",
            "| Comparison | Metric | pairs | mean diff | with TCT better / worse | p |", "|---|---|---|---|---|---|"]
    res["tct_effect"] = {}
    for a_m, b_m in TCT_PAIRS:
        for metric, label in METRICS.items():
            if metric not in df.columns:
                continue
            r = paired(df, a_m, b_m, metric)
            if not r:
                continue
            res["tct_effect"][f"{a_m} vs {b_m} | {metric}"] = r
            sig = " *" if r["p"] < 0.05 else ""
            rep.append(f"| {a_m} vs {b_m} | {label} | {r['n_pairs']} | {r['mean_diff']:+.2f} | "
                       f"{r['a_better']} / {r['b_better']} | {r['p']:.3g}{sig} |")

    # 4. Protocol sensitivity
    rep += ["", "## 4. Continuous vs. last-window ranking", "",
            "| Dataset | Kendall tau | winner (continuous) | winner (last-window) | changed |", "|---|---|---|---|---|"]
    res["protocol"] = {}
    m = df[df.model != "MeanRUL"].groupby(["dataset", "model"])[["rmse", "last_rmse"]].mean().reset_index()
    for ds, g in m.dropna(subset=["last_rmse"]).groupby("dataset"):
        tau = float(stats.kendalltau(g.rmse, g.last_rmse)[0])
        wc, wl = g.sort_values("rmse").model.iloc[0], g.sort_values("last_rmse").model.iloc[0]
        res["protocol"][ds] = {"kendall_tau": tau, "winner_continuous": wc, "winner_last": wl}
        rep.append(f"| {ds} | {tau:.2f} | {wc} | {wl} | {'yes' if wc != wl else 'no'} |")

    # 5. TCT component ablation
    if a.ablation_runs and Path(a.ablation_runs).exists():
        # reference rows always come from the main benchmark
        ab = pd.concat([df, load(a.ablation_runs)], ignore_index=True)
        ab = ab.drop_duplicates(["dataset", "model", "seed"], keep="first")
        variants = sorted(v for v in ab.model.unique() if v.startswith("CATT+TCT-")) + ["CATT"]
        rep += ["", "## 5. TCT component ablation (variant minus full CATT+TCT, paired over dataset x seed)", "",
                "Positive diff = removing/changing the component made the metric worse (higher).", "",
                "| Variant | pairs | dRMSE | dRMSE<=30 | dTCE | dLast-PHM |", "|---|---|---|---|---|---|"]
        rows = []
        for v in variants:
            cells, rec = [], {"variant": v}
            for metric in ("rmse", "rmse_critical", "tce", "last_phm"):
                r = paired(ab, v, "CATT+TCT", metric)
                rec[metric] = r
                cells.append("–" if not r else f"{r['mean_diff']:+.2f}{' *' if r['p'] < 0.05 else ''}")
            npairs = next((r["n_pairs"] for r in (rec[k] for k in ("rmse",)) if r), 0)
            rep.append(f"| {v} | {npairs} | " + " | ".join(cells) + " |")
            rows.append({"variant": v, **{f"{k}_mean_diff": (rec[k] or {}).get("mean_diff") for k in METRICS},
                         **{f"{k}_p": (rec[k] or {}).get("p") for k in METRICS}})
        pd.DataFrame(rows).to_csv(out / "tct_ablation.csv", index=False)
        res["tct_ablation"] = rows
        rep += ["", "`*` = p < 0.05 (Wilcoxon signed-rank)."]

        # 6. Smoothing-only baselines
        smooth = [m for m in ab.model.unique() if m.endswith("+Smooth")]
        if smooth:
            rep += ["", "## 6. Smoothing-only baselines (paired over dataset x seed)", "",
                    "`X+Smooth` = plain model X + the same validation-tuned causal smoothing as TCT, no TCT loss. "
                    "Rows 'X+Smooth vs X' show what smoothing alone does; 'X+TCT vs X+Smooth' show what TCT adds "
                    "beyond smoothing. Negative diff = first model lower (better).", "",
                    "| Comparison | pairs | dRMSE | dRMSE<=30 | dTCE | dLast-PHM |", "|---|---|---|---|---|---|"]
            res["smoothing_only"] = {}
            comps = [(m, m.replace("+Smooth", "")) for m in sorted(smooth)]
            comps += [(f"{base}+TCT", f"{base}+Smooth") for base in ("CATT", "TCN")
                      if f"{base}+Smooth" in smooth and f"{base}+TCT" in ab.model.unique()]
            for x, y in comps:
                cells, rec = [], {}
                for metric in ("rmse", "rmse_critical", "tce", "last_phm"):
                    r = paired(ab, x, y, metric)
                    rec[metric] = r
                    cells.append("–" if not r else f"{r['mean_diff']:+.2f}{' *' if r['p'] < 0.05 else ''}")
                n = (rec["rmse"] or {}).get("n_pairs", 0)
                rep.append(f"| {x} vs {y} | {n} | " + " | ".join(cells) + " |")
                res["smoothing_only"][f"{x} vs {y}"] = rec

        # 7. Consistency weight lambda selected on VALIDATION (no test information used)
        cand = {"CATT+TCT-lambda0.3": 0.3, "CATT+TCT": 1.0, "CATT+TCT-lambda3": 3.0}
        pool = ab[ab.model.isin(cand)].dropna(subset=["val_rmse"])
        if pool.model.nunique() == len(cand):
            best = pool.loc[pool.groupby(["dataset", "seed"]).val_rmse.idxmin()].copy()
            best["lambda"] = best.model.map(cand)
            best["model"] = "CATT+TCT(val-lambda)"
            sel = pd.concat([ab, best.drop(columns="lambda")], ignore_index=True)
            share = best["lambda"].value_counts(normalize=True).sort_index()
            rep += ["", "## 7. Consistency weight selected on validation", "",
                    "For every (dataset, seed), lambda in {0.3, 1, 3} is chosen by the lowest **validation** RMSE; "
                    "the test metrics of that choice are reported as `CATT+TCT(val-lambda)`. "
                    "Chosen lambda: " + ", ".join(f"{k:g} in {v:.0%}" for k, v in share.items()) + ".", "",
                    "| Comparison | pairs | dRMSE | dRMSE<=30 | dTCE | dLast-PHM |", "|---|---|---|---|---|---|"]
            res["val_lambda"] = {"lambda_share": {str(k): float(v) for k, v in share.items()}}
            for y in ["CATT+TCT", "CATT", "TCN", "Transformer", "LSTM", "BiLSTM-Attn"]:
                if y not in sel.model.unique():
                    continue
                cells, rec = [], {}
                for metric in ("rmse", "rmse_critical", "tce", "last_phm"):
                    r = paired(sel, "CATT+TCT(val-lambda)", y, metric)
                    rec[metric] = r
                    cells.append("–" if not r else f"{r['mean_diff']:+.2f}{' *' if r['p'] < 0.05 else ''}")
                n = (rec["rmse"] or {}).get("n_pairs", 0)
                rep.append(f"| CATT+TCT(val-lambda) vs {y} | {n} | " + " | ".join(cells) + " |")
                res["val_lambda"][f"vs {y}"] = rec
            rep += ["", "`*` = p < 0.05, Wilcoxon signed-rank, **not** multiplicity-corrected (6 comparisons)."]
            best[["dataset", "seed", "lambda", "val_rmse", "rmse", "tce", "rmse_critical", "last_rmse", "last_phm"]] \
                .to_csv(out / "val_selected_lambda.csv", index=False)

        # 8. Published consistency / filtering methods vs. simple causal smoothing (decisive experiment)
        present = set(ab.model.unique())
        pairs8 = []
        for base in ("Transformer", "TCN", "TGRN"):
            for meth in ("MVC", "Mono", "Kalman"):
                m8 = f"{base}+{meth}"
                if m8 in present:
                    pairs8.append((m8, base))
                    if f"{base}+Smooth" in present:
                        pairs8.append((m8, f"{base}+Smooth"))
            if f"{base}+TCT" in present and f"{base}+MVC" in present:
                pairs8.append((f"{base}+TCT", f"{base}+MVC"))
        if pairs8:
            rep += ["", "## 8. Published consistency / filtering methods vs. simple causal smoothing", "",
                    "MVC = multi-view temporal structure-aware learning (Li, Xia & Liu, Appl. Sci. 2026, 16, 8865: "
                    "+-3-cycle shifted views, variance consistency + margin ordering loss, paper weights); TGRN = "
                    "that paper's dual-branch Transformer-GRN backbone; Mono = monotonicity constraint; Kalman = causal "
                    "2-state Kalman filter; Smooth = causal exponential smoothing. Paired over dataset x seed; "
                    "negative diff = first model lower (better); p Holm-corrected over all rows x metrics.", "",
                    "| Comparison | pairs | dRMSE | dRMSE<=30 | dTCE | dLast-PHM |", "|---|---|---|---|---|---|"]
            recs, flat = [], []
            for x, y in pairs8:
                rec = {m: paired(ab, x, y, m) for m in ("rmse", "rmse_critical", "tce", "last_phm")}
                recs.append((x, y, rec))
                flat += [r["p"] for r in rec.values() if r]
            adj = iter(holm(flat))
            res["published_vs_smoothing"] = {}
            for x, y, rec in recs:
                cells = []
                for m in ("rmse", "rmse_critical", "tce", "last_phm"):
                    r = rec[m]
                    if not r:
                        cells.append("–")
                        continue
                    r["p_holm"] = next(adj)
                    cells.append(f"{r['mean_diff']:+.2f}{' *' if r['p_holm'] < 0.05 else ''}")
                n = (rec["rmse"] or {}).get("n_pairs", 0)
                rep.append(f"| {x} vs {y} | {n} | " + " | ".join(cells) + " |")
                res["published_vs_smoothing"][f"{x} vs {y}"] = rec
            rep += ["", "`*` = p < 0.05 after Holm correction."]

    # 9. Prognostic (Saxena-style) metrics, mean over datasets where defined
    pm = [c for c in ("alpha_acc", "ra_mean", "ph_mean", "alpha_lambda") if c in df.columns]
    if pm:
        allr = pd.concat([df, load(a.ablation_runs)], ignore_index=True) \
            if a.ablation_runs and Path(a.ablation_runs).exists() else df
        allr = allr.drop_duplicates(["dataset", "model", "seed"], keep="first")
        per_ds = allr.groupby(["model", "dataset"])[pm].mean()
        tab = per_ds.groupby("model").mean().sort_values(pm[0], ascending=False)
        tab.to_csv(out / "prognostic_metrics.csv")
        rep += ["", "## 9. Prognostic metrics (Saxena-style, alpha = 0.2; mean over datasets where defined)", "",
                "alpha_acc: share of windows within +-20% of true RUL; RA: mean relative accuracy; PH: prognostic "
                "horizon in cycles (run-to-failure units only: PHM08, N-CMAPSS); alpha-lambda: share of "
                "run-to-failure units within +-20% at lambda = 0.5. Higher is better for all.", "",
                "| Model | " + " | ".join(pm) + " |", "|---|" + "---|" * len(pm)]
        for mdl, r in tab.iterrows():
            rep.append(f"| {mdl} | " + " | ".join("–" if pd.isna(v) else f"{v:.3f}" for v in r.values) + " |")
        res["prognostic_metrics"] = tab.reset_index().to_dict(orient="records")

    # 10. Stability metrics of the multi-view paper vs. TCE
    sm = [c for c in ("tce", "order_rel_k3", "order_rel_k3_dec", "view_var_k3") if c in df.columns]
    if len(sm) > 1:
        has_abl = bool(a.ablation_runs) and Path(a.ablation_runs).exists()
        allr = pd.concat([df, load(a.ablation_runs)], ignore_index=True) if has_abl else df
        allr = allr.drop_duplicates(["dataset", "model", "seed"], keep="first")
        tab = allr.groupby(["model", "dataset"])[sm].mean().groupby("model").mean().sort_values("tce")
        tab.to_csv(out / "stability_metrics.csv")
        rep += ["", "## 10. Temporal stability: TCE vs. the multi-view paper's metrics (mean over datasets)", "",
                "TCE (lower better) is 0 for perfect predictions. R = share of windows with p[t-3] > p[t] > p[t+3] "
                "(Li et al. 2026; higher better) - cannot reach 1 on the capped plateau even for perfect predictions, "
                "hence also R on strictly decreasing truth. View variance = mean Var(p[t-3], p[t], p[t+3]) (lower "
                "better) - nonzero for perfect predictions because the true RUL changes between the windows.", "",
                "| Model | " + " | ".join(sm) + " |", "|---|" + "---|" * len(sm)]
        for mdl, r in tab.iterrows():
            rep.append(f"| {mdl} | " + " | ".join("–" if pd.isna(v) else f"{v:.3f}" for v in r.values) + " |")
        res["stability_metrics"] = tab.reset_index().to_dict(orient="records")

    # 11. TCE skill (vs. the constant predictor) and the RMSE-TCE Pareto front
    has_abl = bool(a.ablation_runs) and Path(a.ablation_runs).exists()
    pool = pd.concat([df, load(a.ablation_runs)], ignore_index=True) if has_abl else df.copy()
    pool = pool.drop_duplicates(["dataset", "model", "seed"], keep="first")
    pool = backfill_skill(pool, [Path(a.runs).parent] + ([Path(a.ablation_runs).parent] if has_abl else []))
    sk = [c for c in ("tce_skill_h1", "tce_skill_h10", "tce_skill_h30") if c in pool.columns]
    if sk and pool[sk].notna().any().any():
        means = pool.groupby(["dataset", "model"])[["rmse", "tce", *sk]].mean().reset_index()
        means["pareto"] = False
        for ds, g in means.groupby("dataset"):
            for i, r in g.iterrows():
                dom = ((g.rmse <= r.rmse) & (g.tce <= r.tce) & ((g.rmse < r.rmse) | (g.tce < r.tce))).any()
                means.loc[i, "pareto"] = not dom
        means["rmse_rel"] = means.rmse / means.groupby("dataset").rmse.transform("min")
        tab = means.groupby("model").agg(rmse_rel=("rmse_rel", "mean"), tce=("tce", "mean"),
                                         **{c: (c, "mean") for c in sk},
                                         pareto_datasets=("pareto", "sum"), datasets=("dataset", "nunique"))
        tab = tab.sort_values(sk[min(1, len(sk) - 1)], ascending=False)
        tab.to_csv(out / "tce_skill.csv")
        means.to_csv(out / "tce_skill_per_dataset.csv", index=False)
        rep += ["", "## 11. Consistency skill and the accuracy-consistency Pareto front", "",
                "TCE alone rewards a constant predictor (MeanRUL has the lowest TCE: its predicted change is 0 and "
                "the true change is at most 1 cycle). Skill@h = 1 - TCE_h / TCE_h(constant), over pairs of cycles h "
                "apart in the same unit (predictions averaged per cycle): 1 = predicted changes match the true "
                "ones, 0 = no better than a constant (MeanRUL is exactly 0), < 0 = jitter exceeds the true change. "
                "TCE_1 equals the window TCE on cycle-level data. rmse_rel = RMSE / best RMSE on the dataset (mean). "
                "pareto_datasets = datasets where the model is on the (RMSE, TCE) Pareto front of seed means.", "",
                "| Model | rmse_rel | TCE | " + " | ".join(sk) + " | Pareto (datasets) |",
                "|---|---|---|" + "---|" * len(sk) + "---|"]
        for mdl, r in tab.iterrows():
            rep.append(f"| {mdl} | {r.rmse_rel:.3f} | {r.tce:.3f} | "
                       + " | ".join("–" if pd.isna(r[c]) else f"{r[c]:+.3f}" for c in sk)
                       + f" | {int(r.pareto_datasets)}/{int(r.datasets)} |")
        res["tce_skill"] = tab.reset_index().to_dict(orient="records")
        pareto_plot(tab, sk[min(1, len(sk) - 1)], out / "pareto_skill.png")
        rep += ["", f"`pareto_skill.png`: mean relative RMSE vs. mean {sk[min(1, len(sk) - 1)]} per model."]

    # 12. N-CMAPSS cruise track (CruiseBench protocol)
    if a.cruise_runs and Path(a.cruise_runs).exists():
        cr = load(a.cruise_runs)
        cr = cr[cr.model != "-"]
        cr = backfill_skill(cr, [Path(a.cruise_runs).parent])
        if not cr.empty:
            rep += ["", "## 12. N-CMAPSS cruise stage at native resolution (CruiseBench-eta5-W256-S10 protocol)", "",
                    "Cruise-stage rows from the released CPM-N-CMAPSS mask, W + X_s (18 channels), 256-sample "
                    "windows at stride 10 (never crossing a flight), RUL capped at the eta = 5 % cap, every test "
                    "window scored. Unlike CruiseBench, which reports the best *test* RMSE over epochs and has no "
                    "validation split, CRB holds out 20 % of the dev units for early stopping and post-processing "
                    "selection, so CRB numbers are conservative. CruiseBench columns: their Table 6.1 (eta = 5 %, "
                    "mean +- SD over 5 runs).", ""]
            cbm = cr.groupby(["dataset", "model"]).rmse.agg(["mean", "std"]).reset_index()
            models_c = cr.groupby("model").rmse.mean().sort_values().index.tolist()
            dsets = sorted(cr.dataset.unique())
            rep += ["| Model | " + " | ".join(dsets) + " |", "|---|" + "---|" * len(dsets)]
            for mdl in models_c:
                cells = []
                for ds in dsets:
                    r = cbm[(cbm.dataset == ds) & (cbm.model == mdl)]
                    cells.append("–" if r.empty else f"{r['mean'].iloc[0]:.2f} ± {0 if pd.isna(r['std'].iloc[0]) else r['std'].iloc[0]:.2f}")
                rep.append(f"| {mdl} | " + " | ".join(cells) + " |")
            for name, vals in CRUISEBENCH_ETA5.items():
                rep.append(f"| *CruiseBench {name}* | " + " | ".join(vals.get(ds, "–") for ds in dsets) + " |")
            if cr.dataset.nunique() >= 3 and cr.model.nunique() >= 3:
                try:
                    frc = friedman(cr)
                    res["cruise_friedman"] = frc
                    cd_diagram(frc, out / "cd_diagram_cruise.png")
                    rep += ["", f"Friedman chi2 = {frc['chi2']:.2f}, p = {frc['p']:.3g} over {frc['n_datasets']} "
                            f"cruise datasets, {frc['k_models']} models; Nemenyi CD = {frc['cd_0.05']:.2f} "
                            "(`cd_diagram_cruise.png`). Average ranks: "
                            + ", ".join(f"{m} {r:.2f}" for m, r in frc["avg_rank"].items()) + "."]
                except ValueError as exc:
                    rep += ["", f"(Friedman test not computed: {exc})"]
            pairs_c = [(m, m.replace("+Smooth", "")) for m in sorted(cr.model.unique()) if m.endswith("+Smooth")]
            pairs_c += [(f"{b}+TCT", b) for b in ("CATT", "TCN") if f"{b}+TCT" in set(cr.model)]
            pairs_c += [("TCN+TCT", "TCN+Smooth")] if {"TCN+TCT", "TCN+Smooth"} <= set(cr.model) else []
            if pairs_c:
                rep += ["", "Smoothing / TCT effects on the cruise track (paired over dataset x seed, Holm over all "
                        "rows x metrics; negative = first lower):", "",
                        "| Comparison | pairs | dRMSE | dRMSE<=30 | dTCE | dSkill@10 |", "|---|---|---|---|---|---|"]
                mets = ["rmse", "rmse_critical", "tce", "tce_skill_h10"]
                recs, flat = [], []
                for x, y in pairs_c:
                    rec = {m: paired(cr, x, y, m) if m in cr.columns else None for m in mets}
                    recs.append((x, y, rec))
                    flat += [r["p"] for r in rec.values() if r]
                adj = iter(holm(flat)) if flat else iter(())
                res["cruise_effects"] = {}
                for x, y, rec in recs:
                    cells = []
                    for m in mets:
                        r = rec[m]
                        if not r:
                            cells.append("–")
                            continue
                        r["p_holm"] = next(adj)
                        cells.append(f"{r['mean_diff']:+.2f}{' *' if r['p_holm'] < 0.05 else ''}")
                    rep.append(f"| {x} vs {y} | {(rec['rmse'] or {}).get('n_pairs', 0)} | " + " | ".join(cells) + " |")
                    res["cruise_effects"][f"{x} vs {y}"] = rec
            sk_c = [c for c in ("tce", "tce_skill_h1", "tce_skill_h10", "tce_skill_h30") if c in cr.columns]
            st = cr.groupby(["model", "dataset"])[["rmse", *sk_c]].mean().groupby("model").mean().sort_values("rmse")
            st.to_csv(out / "cruise_summary.csv")
            rep += ["", "Mean over cruise datasets:", "", "| Model | RMSE | " + " | ".join(sk_c) + " |",
                    "|---|---|" + "---|" * len(sk_c)]
            for mdl, r in st.iterrows():
                rep.append(f"| {mdl} | {r.rmse:.2f} | " + " | ".join(
                    "–" if pd.isna(r[c]) else (f"{r[c]:.3f}" if c == "tce" else f"{r[c]:+.3f}") for c in sk_c) + " |")
            rep += cruise_diagnostics(cr, Path(a.cruise_runs).parent, out, res)

    (out / "stats.json").write_text(json.dumps(res, indent=2, default=float))
    (out / "REPORT.md").write_text("\n".join(rep) + "\n", encoding="utf-8")
    print("\n".join(rep))
    print(f"\nSaved -> {out}")


if __name__ == "__main__":
    main()
