#!/usr/bin/env python3
"""
Field-data track (SCANIA Component X, time-to-repair as RUL): analysis of the stored per-window predictions.

Reads RESULTS/benchmark/predictions/SCANIA-TTE/*.npz and RESULTS/tct_ablation/predictions/SCANIA-TTE/*.npz
(written by run_benchmark.py --datasets SCANIA-TTE). Readouts are irregular in time: Skill@h pairs readouts h steps
apart (array "t" = readout index); the true change over those readouts is taken from the labels, so the skill score
is defined exactly as in the paper. Nothing is trained here.

Per run:      RMSE, RMSE<=30, window TCE, Skill@1/10/30 (full and below the RUL cap), decision metrics for
              thresholds 20/30/50 (re-alarms, false alarms with margin 10, stable-alarm lead, missed stable alarms);
              DAST / TSMixer / Transformer also with an alarm-hysteresis rule (clear after 3 readouts above theta+5).
Statistics:   paired Wilcoxon over seeds AND over test vehicles (each vehicle averaged over seeds; the vehicle is the
              independent unit on a single data set).

  python ml_pipeline/scania_track_analysis.py --results /content/drive/MyDrive/CRB_v2/results/scania
Outputs (RESULTS/scania_analysis/): per_run.csv, per_vehicle.csv, tests.csv, SCANIA_TRACK.md
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from alarm_sensitivity import alarm_states, engine_metrics  # noqa: E402
from reanalysis_ress import trajectory_skill, window_tce  # noqa: E402

DS = "SCANIA-TTE"
CAP = 100.0
THETAS = (20, 30, 50)
BACKBONES = ["DAST", "TSMixer", "Transformer", "TCN", "LSTM", "CATT", "TGRN"]
DEC_BACKBONES = ["DAST", "TSMixer", "Transformer"]
SMOOTH_PAIRS = [(f"{b}+Smooth", b) for b in BACKBONES]
METHOD_PAIRS = [("Transformer+MVC", "Transformer+Smooth"), ("Transformer+Mono", "Transformer+Smooth"),
                ("Transformer+Kalman", "Transformer+Smooth"), ("TCN+MVC", "TCN+Smooth"), ("TCN+Mono", "TCN+Smooth"),
                ("TCN+Kalman", "TCN+Smooth"), ("TGRN+MVC", "TGRN+Smooth")]
HYST_PAIRS = [(f"{b}+Smooth", f"{b}+Hysteresis") for b in DEC_BACKBONES] + \
             [(f"{b}+Hysteresis", b) for b in DEC_BACKBONES]


def load_runs(results: Path):
    files = {}
    for stage in ("benchmark", "tct_ablation"):
        for f in sorted((results / stage / "predictions" / DS).glob("*.npz")):
            model, seed = f.stem.rsplit("__s", 1)
            files.setdefault((model, int(seed)), f)
    return files


def unit_slices(u):
    starts = np.flatnonzero(np.r_[True, u[1:] != u[:-1]])
    return list(zip(starts, np.r_[starts[1:], len(u)]))


def analyse(model, seed, y, p, u, t, hysteresis=False):
    """Run-level row plus per-vehicle rows."""
    order = np.lexsort((t, u))
    y, p, u, t = y[order], p[order], u[order], t[order]
    run = {"model": model, "seed": seed, "n_windows": len(y), "n_vehicles": len(np.unique(u))}
    if not hysteresis:
        run["rmse"] = float(np.sqrt(np.mean((p - y) ** 2)))
        crit = y <= 30
        run["rmse_critical"] = float(np.sqrt(np.mean((p[crit] - y[crit]) ** 2))) if crit.any() else np.nan
        run["tce"] = window_tce(y, p, u)
        run.update({f"full_{k}": v for k, v in trajectory_skill(y, p, u, t).items()})
        b = y < CAP - 0.5
        if b.sum() > 1:
            run.update({f"cap_{k}": v for k, v in trajectory_skill(y[b], p[b], u[b], t[b]).items()})
    veh = []
    dec = {th: [] for th in THETAS}
    for a, e in unit_slices(u):
        yy, pp, tt = y[a:e], p[a:e], t[a:e]
        r = {"model": model, "seed": seed, "vehicle": int(u[a])}
        if not hysteresis and e - a > 1:
            r["tce"] = float(np.mean(np.abs(np.diff(pp) - np.diff(yy))))
            sk = trajectory_skill(yy, pp, np.zeros(len(yy), dtype=np.int64), tt)
            r["tce_h10"] = sk.get("tce_h10", np.nan)
        for th in THETAS:
            m = engine_metrics(yy, alarm_states(pp, th, hysteresis), th)
            dec[th].append(m)
            if th == 30:
                r.update({"realarms": m["realarms"], "false_alarms": m["false_alarms_m10"], "lead": m["lead"],
                          "missed": m["missed"]})
        veh.append(r)
    for th, recs in dec.items():
        df = pd.DataFrame(recs)
        run[f"realarms_{th}"] = df.realarms.mean()
        run[f"false_alarms_{th}"] = df.false_alarms_m10.mean()
        run[f"lead_{th}"] = df.lead.mean()
        run[f"missed_{th}"] = df.missed.mean()
    return run, veh


def wil(d):
    d = pd.Series(d).dropna()
    return stats.wilcoxon(d).pvalue if len(d) >= 6 and (d != 0).any() else np.nan


def pair_tests(runs, veh, a, b, metrics_run, metrics_veh):
    out = []
    for m in metrics_run:
        if m not in runs:
            continue
        x = runs[runs.model == a].set_index("seed")[m]
        z = runs[runs.model == b].set_index("seed")[m]
        d = (x - z).dropna()
        if m.startswith("lead"):
            th = float(m.split("_")[1])
            d = ((x - th).abs() - (z - th).abs()).dropna()  # < 0: first closer to theta
        out.append({"comparison": f"{a} vs {b}", "metric": m, "unit": "seed", "n": len(d), "mean_first": x.mean(),
                    "mean_second": z.mean(), "mean_diff": d.mean(), "first_better": int((d < 0).sum()),
                    "p": wil(d)})
    for m in metrics_veh:
        if m not in veh:
            continue
        x = veh[veh.model == a].groupby("vehicle")[m].mean()
        z = veh[veh.model == b].groupby("vehicle")[m].mean()
        j = pd.concat([x.rename("x"), z.rename("z")], axis=1).dropna()
        d = ((j.x - 30).abs() - (j.z - 30).abs()) if m == "lead" else (j.x - j.z)
        out.append({"comparison": f"{a} vs {b}", "metric": m, "unit": "vehicle", "n": len(d),
                    "mean_first": j.x.mean(), "mean_second": j.z.mean(), "mean_diff": d.mean(),
                    "first_better": int((d < 0).sum()), "p": wil(d)})
    return out


def fmt(v, nd=3, sign=False):
    if v is None or not np.isfinite(v):
        return "–"
    s = f"{v:+.{nd}f}" if sign else f"{v:.{nd}f}"
    return s.replace("-", "−")


def fp(p):
    return "–" if p is None or not np.isfinite(p) else ("< 0.001" if p < 1e-3 else f"{p:.3f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, required=True, help="folder with benchmark/ and tct_ablation/")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    try:
        sys.stdout.reconfigure(errors="replace")
    except Exception:
        pass
    out = a.out or a.results / "scania_analysis"
    out.mkdir(parents=True, exist_ok=True)
    files = load_runs(a.results)
    print(f"{len(files)} SCANIA prediction files", flush=True)
    if not files:
        raise SystemExit("no SCANIA-TTE predictions found")

    runs, vehs = [], []
    for (model, seed), f in sorted(files.items()):
        z = np.load(f)
        y, p, u = z["y"].astype(float), z["p"].astype(float), z["u"].astype(np.int64)
        t = z["t"].astype(np.int64)
        r, v = analyse(model, seed, y, p, u, t)
        runs.append(r)
        vehs += v
        if model in DEC_BACKBONES:
            r, v = analyse(f"{model}+Hysteresis", seed, y, p, u, t, hysteresis=True)
            runs.append(r)
            vehs += v
    runs, veh = pd.DataFrame(runs), pd.DataFrame(vehs)
    runs.to_csv(out / "per_run.csv", index=False)
    veh.to_csv(out / "per_vehicle.csv", index=False)

    tests = []
    cons_run = ["rmse", "rmse_critical", "tce", "full_tce_skill_h10", "cap_tce_skill_h10"]
    for x, y in SMOOTH_PAIRS + METHOD_PAIRS:
        tests += pair_tests(runs, veh, x, y, cons_run, ["tce", "tce_h10"])
    dec_run = [f"{m}_30" for m in ("realarms", "false_alarms", "lead", "missed")]
    for b in DEC_BACKBONES:
        tests += pair_tests(runs, veh, f"{b}+Smooth", b, dec_run, ["realarms", "false_alarms", "lead", "missed"])
    for x, y in HYST_PAIRS:
        tests += pair_tests(runs, veh, x, y, dec_run, ["realarms", "false_alarms", "lead", "missed"])
    tests = pd.DataFrame(tests)
    tests.to_csv(out / "tests.csv", index=False)

    # ------------------------------------------------------------------ report
    L = ["# SCANIA Component X field track (stored predictions; no training)", "",
         f"{runs[~runs.model.str.endswith('+Hysteresis')].model.nunique()} configurations, "
         f"{runs.seed.nunique()} seeds, {int(runs.n_vehicles.max())} test vehicles, "
         f"{int(runs.n_windows.max())} scored windows per run.", "",
         "## S1. Accuracy and consistency (mean ± s.d. over seeds)", "",
         "| Configuration | RMSE | RMSE≤30 | TCE | Skill@1 | Skill@10 | Skill@30 | Skill@10 below cap |",
         "|---|---|---|---|---|---|---|---|"]
    g = runs[~runs.model.str.endswith("+Hysteresis")].groupby("model")
    for mdl, d in sorted(g, key=lambda kv: kv[1]["rmse"].mean()):
        cell = lambda c, nd=2, sg=False: (f"{fmt(d[c].mean(), nd, sg)} ± {fmt(d[c].std(), nd)}"  # noqa: E731
                                         if c in d else "–")
        L.append(f"| {mdl} | {cell('rmse')} | {cell('rmse_critical')} | {cell('tce')} | "
                 f"{cell('full_tce_skill_h1', 3, True)} | {cell('full_tce_skill_h10', 3, True)} | "
                 f"{cell('full_tce_skill_h30', 3, True)} | {cell('cap_tce_skill_h10', 3, True)} |")
    for title, sel in (("S2. Smoothing and consistency methods", SMOOTH_PAIRS + METHOD_PAIRS),):
        L += ["", f"## {title} (first minus second; p: Wilcoxon over seeds / over vehicles)", "",
              "| Comparison | ΔRMSE (p seeds) | ΔTCE (p seeds) | ΔSkill@10 (p seeds) | ΔTCE per vehicle (p) | "
              "ΔTCE₁₀ per vehicle (p) |", "|---|---|---|---|---|---|"]
        for x, y in sel:
            def c(metric, unit):
                r = tests[(tests.comparison == f"{x} vs {y}") & (tests.metric == metric) & (tests.unit == unit)]
                return "–" if r.empty else f"{fmt(r.iloc[0].mean_diff, 3, True)} ({fp(r.iloc[0].p)})"
            L.append(f"| {x} vs {y} | {c('rmse', 'seed')} | {c('tce', 'seed')} | {c('full_tce_skill_h10', 'seed')} | "
                     f"{c('tce', 'vehicle')} | {c('tce_h10', 'vehicle')} |")
    L += ["", "## S3. Decision level, θ = 30 (per-run means; p: Wilcoxon over vehicles)", "",
          "| Backbone | Metric | plain | hysteresis | Smooth | p Smooth vs plain | p Smooth vs hysteresis |",
          "|---|---|---|---|---|---|---|"]
    for b in DEC_BACKBONES:
        for m, lab in (("realarms", "re-alarms"), ("false_alarms", "false alarms (m = 10)"),
                       ("lead", "stable-alarm lead"), ("missed", "missed stable alarms")):
            mv = lambda mdl: runs[runs.model == mdl][f"{m}_30"].mean()  # noqa: E731

            def pv(x, y):
                r = tests[(tests.comparison == f"{x} vs {y}") & (tests.metric == m) & (tests.unit == "vehicle")]
                return "–" if r.empty else fp(r.iloc[0].p)
            L.append(f"| {b} | {lab} | {fmt(mv(b), 3)} | {fmt(mv(b + '+Hysteresis'), 3)} | "
                     f"{fmt(mv(b + '+Smooth'), 3)} | {pv(b + '+Smooth', b)} | {pv(b + '+Smooth', b + '+Hysteresis')} |")
    (out / "SCANIA_TRACK.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print(f"\nSaved -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
