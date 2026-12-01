#!/usr/bin/env python3
"""
RESS revision reanalysis — uses ONLY the stored per-window test predictions of the finished runs
(OUT/benchmark/predictions and OUT/tct_ablation/predictions, files <dataset>/<model>__s<seed>.npz with
arrays y, p, u[, t]). No model is trained.

  B1  cap sensitivity: TCE and Skill@h (h = 1, 10, 30) on windows below the RUL cap only (plateau excluded),
      for every configuration, and the key paired comparisons on that subset
  B2  decision-level analysis: threshold crossings, re-alarms (flip-flops), false alarms and lead time of the
      first stable alarm for thresholds 20 / 30 / 50 cycles; DAST, TSMixer, Transformer vs. their +Smooth versions
  B3  statistical robustness: data-set-level sign test, Wilcoxon over the 10 data-set means and a mixed model
      (random intercept per data set) for the smoothing / consistency-method claims (full and below-cap)
  B4  per-data-set Skill@10 of the 7 backbones with and without smoothing

Skill@h is computed with a verbatim copy of benchmark.trajectory_skill (same definition as the paper).
The predictions of X+Smooth / X+Kalman files are the post-processed (smoothed) predictions, exactly as scored.

Usage (Colab CPU runtime is enough, ~10-30 min reading ~1,750 files from Drive):
  python ml_pipeline/reanalysis_ress.py --results /content/drive/MyDrive/CRB_v2/results
Outputs: RESULTS/reanalysis/{per_run.csv, decision_per_run.csv, REANALYSIS.md, *.csv}
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HORIZONS = (1, 10, 30)
CAP = {"FD001": 125, "FD002": 125, "FD003": 125, "FD004": 125, "PHM08": 125,
       "NCMAPSS-DS01": 100, "NCMAPSS-DS02": 100, "NCMAPSS-DS03": 100, "NCMAPSS-DS05": 100, "NCMAPSS-DS07": 100}
DATASETS = list(CAP)
BACKBONES = ["DAST", "TSMixer", "Transformer", "TCN", "LSTM", "CATT", "TGRN"]
DECISION_BACKBONES = ["DAST", "TSMixer", "Transformer"]
THRESHOLDS = (20, 30, 50)
FALSE_ALARM_MARGIN = 10  # an alarm raised while the true RUL is above threshold + margin is a false alarm
SMOOTH_PAIRS = [(f"{b}+Smooth", b) for b in BACKBONES]
METHOD_PAIRS = [("Transformer+MVC", "Transformer+Smooth"), ("Transformer+Mono", "Transformer+Smooth"),
                ("Transformer+Kalman", "Transformer+Smooth"), ("TCN+MVC", "TCN+Smooth"), ("TCN+Mono", "TCN+Smooth"),
                ("TCN+Kalman", "TCN+Smooth"), ("TGRN+MVC", "TGRN+Smooth"),
                ("Transformer+MVC", "Transformer"), ("TCN+MVC", "TCN"), ("TGRN+MVC", "TGRN")]


# ----------------------------------------------------------------- verbatim copies from ml_pipeline/benchmark.py
def cycle_index(units: np.ndarray) -> np.ndarray:
    units = np.asarray(units)
    if len(units) == 0:
        return np.zeros(0, dtype=np.int64)
    starts = np.flatnonzero(np.r_[True, units[1:] != units[:-1]])
    return np.arange(len(units)) - np.repeat(starts, np.diff(np.r_[starts, len(units)]))


def trajectory_skill(y, p, units, times=None, horizons=HORIZONS) -> dict:
    y, p, units = np.asarray(y, float), np.asarray(p, float), np.asarray(units).astype(np.int64)
    times = cycle_index(units) if times is None else np.asarray(times).astype(np.int64)
    out = {}
    if len(y) < 2:
        return out
    order = np.lexsort((times, units))
    u, t, ys, ps = units[order], times[order], y[order], p[order]
    brk = np.flatnonzero(np.r_[True, (u[1:] != u[:-1]) | (t[1:] != t[:-1])])
    cnt = np.diff(np.r_[brk, len(u)])
    U, T = u[brk], t[brk]
    Y, P = np.add.reduceat(ys, brk) / cnt, np.add.reduceat(ps, brk) / cnt
    key = U * 10_000_000 + T
    for h in horizons:
        j = np.searchsorted(key, key + h)
        ok = j < len(key)
        ok[ok] = key[j[ok]] == key[ok] + h
        if not ok.any():
            continue
        i, jj = np.flatnonzero(ok), j[ok]
        dy, dp = Y[jj] - Y[i], P[jj] - P[i]
        tce_h, ref = float(np.mean(np.abs(dp - dy))), float(np.mean(np.abs(dy)))
        out[f"tce_h{h}"] = tce_h
        out[f"tce_h{h}_ref"] = ref
        out[f"tce_skill_h{h}"] = 1.0 - tce_h / ref if ref > 0 else float("nan")
    return out


def window_tce(y, p, u) -> float:
    """Window TCE of the paper (Eq. 3): consecutive windows of the same unit (file order = time order)."""
    same = u[1:] == u[:-1]
    d = np.abs(np.diff(p) - np.diff(y))[same]
    return float(d.mean()) if len(d) else float("nan")


# ----------------------------------------------------------------- decision-level metrics (B2)
def decision_metrics(y, p, u, t, theta):
    """Per-engine alarm statistics for one threshold. Order within an engine = time order."""
    rows = []
    for un in np.unique(u):
        m = u == un
        o = np.argsort(t[m], kind="stable")
        yy, pp = y[m][o], p[m][o]
        below = pp < theta
        # alarm events = transitions into 'below' (an engine that starts below counts one event at its first window)
        ev = np.flatnonzero(below & np.r_[True, ~below[:-1]])
        crossings = int(np.sum(below[1:] != below[:-1]))
        false_alarms = int(np.sum(yy[ev] > theta + FALSE_ALARM_MARGIN))
        eligible = bool(yy[-1] < theta)  # the true RUL reaches the threshold inside the observed trajectory
        lead, missed = np.nan, np.nan
        if eligible:
            if below[-1]:
                k = len(below) - 1
                while k > 0 and below[k - 1]:
                    k -= 1  # first index of the final, uninterrupted alarm = first stable alarm
                lead, missed = float(yy[k]), 0.0
            else:
                missed = 1.0
        rows.append({"unit": int(un), "alarm_events": len(ev), "flipflops": max(len(ev) - 1, 0),
                     "crossings": crossings, "false_alarms": false_alarms, "any_false_alarm": float(false_alarms > 0),
                     "eligible": eligible, "lead": lead, "lead_error": lead - theta if np.isfinite(lead) else np.nan,
                     "missed": missed})
    return rows


# ----------------------------------------------------------------- statistics
def holm(p):
    p = np.asarray(p, float)
    out = np.full(len(p), np.nan)
    ok = np.isfinite(p)
    idx = np.argsort(p[ok])
    pv = p[ok][idx]
    adj = np.maximum.accumulate((len(pv) - np.arange(len(pv))) * pv).clip(max=1)
    tmp = np.empty(len(pv))
    tmp[idx] = adj
    out[ok] = tmp
    return out


def paired(df, a, b, metric):
    """df: rows dataset, model, seed, metric. Returns pair-level and data-set-level tests of a - b."""
    x = df[df.model == a].set_index(["dataset", "seed"])[metric]
    z = df[df.model == b].set_index(["dataset", "seed"])[metric]
    d = (x - z).dropna()
    res = {"comparison": f"{a} vs {b}", "metric": metric, "n_pairs": len(d), "mean_diff": d.mean() if len(d) else np.nan,
           "first_lower": int((d < 0).sum()), "first_higher": int((d > 0).sum())}
    res["p_wilcoxon_pairs"] = stats.wilcoxon(d).pvalue if len(d) >= 6 and (d != 0).any() else np.nan
    dm = d.groupby(level=0).mean()  # one value per data set (seeds are not independent)
    res["n_datasets"] = len(dm)
    res["datasets_first_lower"] = int((dm < 0).sum())
    nz = int((dm != 0).sum())
    res["p_sign_datasets"] = stats.binomtest(int((dm < 0).sum()), nz, 0.5).pvalue if nz else np.nan
    res["p_wilcoxon_datasets"] = stats.wilcoxon(dm).pvalue if len(dm) >= 6 and (dm != 0).any() else np.nan
    try:
        import statsmodels.formula.api as smf
        md = smf.mixedlm("d ~ 1", d.rename("d").reset_index(), groups=d.reset_index()["dataset"]).fit(reml=True)
        res["mixed_intercept"], res["p_mixed"] = float(md.params["Intercept"]), float(md.pvalues["Intercept"])
    except Exception as exc:  # statsmodels missing or no convergence
        res["mixed_intercept"], res["p_mixed"] = np.nan, np.nan
        res["mixed_note"] = type(exc).__name__
    return res


def fmt(v, nd=3, sign=True):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "–"
    return f"{v:+.{nd}f}" if sign else f"{v:.{nd}f}"


def pfmt(p):
    return "–" if not np.isfinite(p) else ("<0.001" if p < 1e-3 else f"{p:.3f}")


def md_table(df, cols, header=None):
    header = header or cols
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


# ----------------------------------------------------------------- main
def index_files(results: Path):
    files = {}
    for stage in ("benchmark", "tct_ablation"):  # benchmark first: it wins if a model is in both
        root = results / stage / "predictions"
        if not root.exists():
            print(f"[warn] {root} missing", flush=True)
            continue
        for f in root.glob("*/*.npz"):
            m = re.match(r"(.+)__s(\d+)\.npz$", f.name)
            if not m or f.parent.name not in CAP:
                continue
            key = (f.parent.name, m.group(1), int(m.group(2)))
            files.setdefault(key, f)
    return files


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, required=True, help="CRB results folder (contains benchmark/, tct_ablation/)")
    ap.add_argument("--out", type=Path, help="default RESULTS/reanalysis")
    a = ap.parse_args()
    try:
        sys.stdout.reconfigure(errors="replace")
    except Exception:
        pass
    out = a.out or a.results / "reanalysis"
    out.mkdir(parents=True, exist_ok=True)
    files = index_files(a.results)
    print(f"{len(files)} prediction files", flush=True)

    rows, drows = [], []
    dec_models = set(DECISION_BACKBONES) | {f"{b}+Smooth" for b in DECISION_BACKBONES}
    for n, ((ds, model, seed), f) in enumerate(sorted(files.items())):
        z = np.load(f)
        y, p, u = z["y"].astype(float), z["p"].astype(float), z["u"].astype(np.int64)
        t = z["t"].astype(np.int64) if "t" in z.files else cycle_index(u)
        r = {"dataset": ds, "model": model, "seed": seed, "n_windows": len(y),
             "rmse": float(np.sqrt(np.mean((p - y) ** 2))), "tce": window_tce(y, p, u)}
        r.update({f"full_{k}": v for k, v in trajectory_skill(y, p, u, t).items()})
        below = y < CAP[ds] - 0.5
        r["n_below_cap"] = int(below.sum())
        if below.sum() > 1:
            yb, pb, ub, tb = y[below], p[below], u[below], t[below]
            r["cap_rmse"] = float(np.sqrt(np.mean((pb - yb) ** 2)))
            r["cap_tce"] = window_tce(yb, pb, ub)
            r.update({f"cap_{k}": v for k, v in trajectory_skill(yb, pb, ub, tb).items()})
        rows.append(r)
        if model in dec_models:
            for th in THRESHOLDS:
                for e in decision_metrics(y, p, u, t, th):
                    drows.append({"dataset": ds, "model": model, "seed": seed, "theta": th, **e})
        if n % 100 == 0:
            print(f"  {n}/{len(files)}", flush=True)
    runs = pd.DataFrame(rows)
    runs.to_csv(out / "per_run.csv", index=False)
    dec = pd.DataFrame(drows)
    dec.to_csv(out / "decision_per_engine.csv", index=False)

    rep = ["# RESS revision reanalysis (stored predictions only; no training)", "",
           f"{len(runs)} runs, {runs.model.nunique()} configurations, {runs.dataset.nunique()} data sets.", ""]
    # sanity: recomputed full-trajectory skill vs. paper Table 4 (means over data sets)
    seedmean = runs.groupby(["model", "dataset"]).mean(numeric_only=True)
    permodel = seedmean.groupby("model").mean()

    # ---------------- B1 cap sensitivity
    cols = ["full_tce_skill_h10", "cap_tce", "cap_tce_skill_h1", "cap_tce_skill_h10", "cap_tce_skill_h30", "cap_rmse"]
    t1 = permodel[[c for c in cols if c in permodel]].sort_values("cap_tce_skill_h10", ascending=False).reset_index()
    t1.to_csv(out / "B1_cap_sensitivity_per_model.csv", index=False)
    rho = stats.spearmanr(permodel["full_tce_skill_h10"], permodel["cap_tce_skill_h10"], nan_policy="omit")
    n_pos_full = int((permodel["full_tce_skill_h10"] > 0).sum())
    n_pos_cap = int((permodel["cap_tce_skill_h10"] > 0).sum())
    rep += ["## B1. Cap sensitivity (windows with true RUL below the cap only)", "",
            f"Spearman rank correlation of Skill@10 (full vs. below-cap) over {len(permodel)} configurations: "
            f"rho = {rho.correlation:.3f} (p = {pfmt(rho.pvalue)}). Configurations with positive Skill@10: "
            f"{n_pos_full} (full) vs {n_pos_cap} (below cap).", ""]
    show = t1.copy()
    for c in cols:
        if c in show:
            show[c] = show[c].map(lambda v: fmt(v, 3, sign=c != "cap_tce" and c != "cap_rmse"))
    rep.append(md_table(show, ["model"] + [c for c in cols if c in show]))
    plain_unsmoothed = [m for m in permodel.index if not re.search(r"Smooth|TCT|MeanRUL", m)]
    neg_cap = [m for m in plain_unsmoothed if permodel.loc[m, "cap_tce_skill_h10"] < 0]
    rep += ["", f"Unsmoothed configurations with negative below-cap Skill@10: {len(neg_cap)} of {len(plain_unsmoothed)}.", ""]

    # ---------------- B1 + B3 paired comparisons
    tests = []
    for a_, b_ in SMOOTH_PAIRS + METHOD_PAIRS:
        for metric in ("tce", "full_tce_skill_h10", "cap_tce", "cap_tce_skill_h10"):
            if metric in runs:
                tests.append(paired(runs, a_, b_, metric))
    tt = pd.DataFrame(tests)
    for fam in ("tce", "full_tce_skill_h10", "cap_tce", "cap_tce_skill_h10"):
        mk = tt.metric == fam
        tt.loc[mk, "p_holm_pairs"] = holm(tt.loc[mk, "p_wilcoxon_pairs"].values)
        tt.loc[mk, "p_holm_datasets"] = holm(tt.loc[mk, "p_wilcoxon_datasets"].values)
    tt.to_csv(out / "B1_B3_paired_tests.csv", index=False)
    for fam, title in (("tce", "full-trajectory TCE"), ("full_tce_skill_h10", "full-trajectory Skill@10"),
                       ("cap_tce", "below-cap TCE"), ("cap_tce_skill_h10", "below-cap Skill@10")):
        s = tt[tt.metric == fam].copy()
        s["mean"] = s.mean_diff.map(lambda v: fmt(v, 3))
        s["pairs (lower/higher)"] = s.first_lower.astype(str) + "/" + s.first_higher.astype(str)
        s["p Holm (50 pairs)"] = s.p_holm_pairs.map(pfmt)
        s["data sets lower"] = s.datasets_first_lower.astype(str) + "/" + s.n_datasets.astype(str)
        s["p sign (data sets)"] = s.p_sign_datasets.map(pfmt)
        s["p Holm Wilcoxon (data sets)"] = s.p_holm_datasets.map(pfmt)
        s["p mixed model"] = s.p_mixed.map(pfmt)
        rep += ["", f"### Paired tests on {title} (first minus second)", "",
                md_table(s, ["comparison", "mean", "pairs (lower/higher)", "p Holm (50 pairs)", "data sets lower",
                             "p sign (data sets)", "p Holm Wilcoxon (data sets)", "p mixed model"])]

    # ---------------- B4 per-data-set Skill@10
    b4 = seedmean["full_tce_skill_h10"].unstack("dataset")
    keep = [m for pair in SMOOTH_PAIRS for m in pair[::-1] if m in b4.index]
    b4 = b4.loc[keep, [d for d in DATASETS if d in b4.columns]]
    b4.to_csv(out / "B4_skill10_per_dataset.csv")
    b4s = b4.apply(lambda col: col.map(lambda v: fmt(v, 3))).reset_index()
    rep += ["", "## B4. Skill@10 per data set (mean over seeds)", "", md_table(b4s, list(b4s.columns))]
    imp = {b: int((b4.loc[f"{b}+Smooth"] > b4.loc[b]).sum()) for b in BACKBONES
           if b in b4.index and f"{b}+Smooth" in b4.index}
    rep += ["", "Data sets on which smoothing raises Skill@10: " + ", ".join(f"{k} {v}/{b4.shape[1]}" for k, v in imp.items())]

    # ---------------- B2 decision level
    if len(dec):
        per = (dec.groupby(["dataset", "model", "seed", "theta"])
               .agg(crossings=("crossings", "mean"), flipflops=("flipflops", "mean"), false_alarms=("false_alarms", "mean"),
                    any_false_alarm=("any_false_alarm", "mean"), lead=("lead", "mean"), lead_error=("lead_error", "mean"),
                    missed=("missed", "mean"), eligible=("eligible", "sum")).reset_index())
        per.to_csv(out / "B2_decision_per_run.csv", index=False)
        rep += ["", "## B2. Decision-level analysis (alarm when predicted RUL < threshold)", "",
                f"False alarm = alarm raised while true RUL > threshold + {FALSE_ALARM_MARGIN}. Lead = true RUL at the "
                "first stable alarm (alarm that is never cleared afterwards), engines whose true RUL falls below the "
                "threshold inside the observed trajectory only. Mean over engines per run; mean ± s.d. over the five "
                "seeds of the per-seed average over the ten data sets.", ""]
        lines = ["| Backbone | θ | Metric | plain | + Smooth | pairs lower/higher | p Wilcoxon (50 pairs) | data sets lower | p sign (data sets) |",
                 "|---|---|---|---|---|---|---|---|---|"]
        b2tests = []
        for b in DECISION_BACKBONES:
            for th in THRESHOLDS:
                sub = per[per.theta == th]
                for metric in ("crossings", "flipflops", "false_alarms", "lead", "missed"):
                    def ms(model):
                        v = sub[sub.model == model].groupby("seed")[metric].mean()
                        return f"{v.mean():.2f} ± {v.std():.2f}" if len(v) else "–"
                    r = paired(sub, f"{b}+Smooth", b, metric)
                    b2tests.append({**r, "theta": th})
                    lines.append(f"| {b} | {th} | {metric} | {ms(b)} | {ms(b + '+Smooth')} | {r['first_lower']}/"
                                 f"{r['first_higher']} | {pfmt(r['p_wilcoxon_pairs'])} | {r['datasets_first_lower']}/"
                                 f"{r['n_datasets']} | {pfmt(r['p_sign_datasets'])} |")
        pd.DataFrame(b2tests).to_csv(out / "B2_decision_tests.csv", index=False)
        rep += lines

    (out / "REANALYSIS.md").write_text("\n".join(rep) + "\n", encoding="utf-8")
    print("\n".join(rep))
    print(f"\nSaved -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
