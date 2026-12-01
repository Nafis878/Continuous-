#!/usr/bin/env python3
"""
Alarm-definition sensitivity for the RESS revision (Section 5.5 / Appendix A.5). Self-contained: numpy, pandas, scipy.
Reads ONLY the stored per-window test predictions; nothing is trained.

For DAST, TSMixer and Transformer, three alarm variants per run:
  plain      alarm active whenever the (unsmoothed) predicted RUL < theta
  hysteresis unsmoothed predictions; the alarm is raised when the prediction drops below theta and cleared only after
             the prediction stays above theta + 5 for 3 consecutive cycles
  smooth     the stored +Smooth predictions (causal exponential smoothing) with the plain rule
Metrics per engine (then averaged per run):
  re-alarms        alarm events after the first one
  false alarms     alarm events raised while the true RUL > theta + m, for margins m in {0, 5, 10, 20}
  lead             true RUL at the first stable alarm (alarm never cleared afterwards); engines whose true RUL falls
                   below theta inside the observed trajectory only; the ideal value is theta
  missed           share of those engines without a stable alarm
Thresholds theta in {20, 30, 50}. Comparisons per cell: smooth vs plain, hysteresis vs plain, smooth vs hysteresis;
paired Wilcoxon over the (data set, seed) pairs and data-set-level counts k/10 of data sets on which the first variant
is improved (lower; for lead: closer to theta), with a two-sided sign test.

  python ml_pipeline/alarm_sensitivity.py --results /content/drive/MyDrive/CRB_v2/results
Outputs (RESULTS/alarm_sensitivity/): per_run.csv (tidy), cells.csv (tidy tests), ALARM_SENSITIVITY.md
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

BACKBONES = ("DAST", "TSMixer", "Transformer")
THETAS = (20, 30, 50)
MARGINS = (0, 5, 10, 20)
HYST_UP, HYST_N = 5, 3
DATASETS = ("FD001", "FD002", "FD003", "FD004", "PHM08", "NCMAPSS-DS01", "NCMAPSS-DS02", "NCMAPSS-DS03",
            "NCMAPSS-DS05", "NCMAPSS-DS07")
COMPARISONS = (("smooth", "plain"), ("hysteresis", "plain"), ("smooth", "hysteresis"))


def cycle_index(units):
    units = np.asarray(units)
    starts = np.flatnonzero(np.r_[True, units[1:] != units[:-1]])
    return np.arange(len(units)) - np.repeat(starts, np.diff(np.r_[starts, len(units)]))


def alarm_states(p, theta, hysteresis=False):
    if not hysteresis:
        return p < theta
    out = np.zeros(len(p), dtype=bool)
    on, above = False, 0
    for i, v in enumerate(p):
        if not on:
            if v < theta:
                on, above = True, 0
        else:
            above = above + 1 if v > theta + HYST_UP else 0
            if above >= HYST_N:
                on, above = False, 0
        out[i] = on
    return out


def engine_metrics(y, a, theta):
    ev = np.flatnonzero(a & np.r_[True, ~a[:-1]])
    r = {"realarms": max(len(ev) - 1, 0)}
    for m in MARGINS:
        r[f"false_alarms_m{m}"] = int(np.sum(y[ev] > theta + m))
    r["eligible"] = bool(y[-1] < theta)
    r["lead"], r["missed"] = np.nan, np.nan
    if r["eligible"]:
        if a[-1]:
            k = len(a) - 1
            while k > 0 and a[k - 1]:
                k -= 1
            r["lead"], r["missed"] = float(y[k]), 0.0
        else:
            r["missed"] = 1.0
    return r


def find(results, ds, model, seed):
    for stage in ("benchmark", "tct_ablation"):
        f = results / stage / "predictions" / ds / f"{model}__s{seed}.npz"
        if f.exists():
            return f
    return None


def run_metrics(f, theta_list, hysteresis):
    z = np.load(f)
    y, p, u = z["y"].astype(float), z["p"].astype(float), z["u"].astype(np.int64)
    t = z["t"].astype(np.int64) if "t" in z.files else cycle_index(u)
    out = {th: [] for th in theta_list}
    for un in np.unique(u):
        m = u == un
        o = np.argsort(t[m], kind="stable")
        yy, pp = y[m][o], p[m][o]
        for th in theta_list:
            out[th].append(engine_metrics(yy, alarm_states(pp, th, hysteresis), th))
    rows = []
    for th, recs in out.items():
        df = pd.DataFrame(recs)
        row = {"theta": th, "n_engines": len(df), "n_eligible": int(df.eligible.sum())}
        for c in ["realarms"] + [f"false_alarms_m{m}" for m in MARGINS] + ["lead", "missed"]:
            row[c] = float(df[c].mean()) if df[c].notna().any() else np.nan
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    try:
        sys.stdout.reconfigure(errors="replace")
    except Exception:
        pass
    out = a.out or a.results / "alarm_sensitivity"
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    for ds in DATASETS:
        for b in BACKBONES:
            for seed in range(42, 47):
                for variant, model, hyst in (("plain", b, False), ("hysteresis", b, True),
                                             ("smooth", f"{b}+Smooth", False)):
                    f = find(a.results, ds, model, seed)
                    if f is None:
                        continue
                    for r in run_metrics(f, THETAS, hyst):
                        rows.append({"dataset": ds, "backbone": b, "variant": variant, "seed": seed, **r})
        print(f"  {ds} done", flush=True)
    wide = pd.DataFrame(rows)
    metric_cols = ["realarms"] + [f"false_alarms_m{m}" for m in MARGINS] + ["lead", "missed"]
    tidy = wide.melt(id_vars=["dataset", "backbone", "variant", "seed", "theta", "n_engines", "n_eligible"],
                     value_vars=metric_cols, var_name="metric", value_name="value")
    tidy["margin"] = tidy.metric.str.extract(r"_m(\d+)$").astype(float)
    tidy["metric"] = tidy.metric.str.replace(r"_m\d+$", "", regex=True)
    tidy.to_csv(out / "per_run.csv", index=False)

    cells = []
    keys = ["backbone", "theta", "metric", "margin"]
    for (b, th, met, mg), g in tidy.groupby(keys, dropna=False):
        piv = g.pivot_table(index=["dataset", "seed"], columns="variant", values="value")
        for v1, v2 in COMPARISONS:
            if v1 not in piv or v2 not in piv:
                continue
            pair = piv[[v1, v2]].dropna()
            d = pair[v1] - pair[v2]
            if met == "lead":
                d_imp = (pair[v2] - th).abs() - (pair[v1] - th).abs()  # > 0: v1 closer to theta
            else:
                d_imp = -d  # > 0: v1 lower
            p = stats.wilcoxon(d).pvalue if len(d) >= 6 and (d != 0).any() else np.nan
            dm = d_imp.groupby(level=0).mean()
            nz = int((dm != 0).sum())
            k = int((dm > 0).sum())
            seedmeans = lambda v: pair[v].groupby(level=1).mean()  # noqa: E731 (per-seed mean over data sets)
            cells.append({"backbone": b, "theta": th, "metric": met, "margin": mg, "first": v1, "second": v2,
                          "mean_first": pair[v1].mean(), "sd_first": seedmeans(v1).std(),
                          "mean_second": pair[v2].mean(), "sd_second": seedmeans(v2).std(),
                          "mean_diff": d.mean(), "n_pairs": len(d), "p_wilcoxon": p,
                          "k_improved": k, "n_datasets": len(dm),
                          "p_sign": stats.binomtest(k, nz, 0.5).pvalue if nz else np.nan})
    cells = pd.DataFrame(cells)
    cells.to_csv(out / "cells.csv", index=False)

    # human-readable summary
    lines = ["# Alarm-definition sensitivity (stored predictions only)", "",
             f"{len(wide)} run-level rows; variants plain / hysteresis (clear after {HYST_N} cycles above theta+"
             f"{HYST_UP}) / smooth.", ""]
    for (v1, v2) in COMPARISONS:
        s = cells[(cells["first"] == v1) & (cells["second"] == v2)]
        sig_better = s[(s.p_wilcoxon < 0.05) & (s.k_improved >= 0) &
                       (((s.metric == "lead") & (s.k_improved > s.n_datasets / 2)) |
                        ((s.metric != "lead") & (s.mean_diff < 0)))]
        lines.append(f"- {v1} vs {v2}: {len(sig_better)} of {len(s)} cells with significant improvement of {v1}")
    lines += ["", "| backbone | theta | metric | margin | first | second | mean first | mean second | p | k/10 |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in cells.iterrows():
        lines.append(f"| {r.backbone} | {r.theta} | {r.metric} | {'' if pd.isna(r.margin) else int(r.margin)} | "
                     f"{r['first']} | {r['second']} | {r.mean_first:.3f} | {r.mean_second:.3f} | "
                     f"{'–' if pd.isna(r.p_wilcoxon) else f'{r.p_wilcoxon:.3g}'} | {r.k_improved}/{r.n_datasets} |")
    (out / "ALARM_SENSITIVITY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:8]))
    print(f"Saved -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
