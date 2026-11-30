#!/usr/bin/env python3
"""
Continuous RUL Benchmark (CRB) runner.

Runs every (dataset, model, seed) under the CRB protocol (see benchmark.py /
BENCHMARK.md), appends each result to runs.csv immediately, and rebuilds the
leaderboards after every run. Re-running the same command resumes: finished
(dataset, model, seed) runs are skipped — safe for Colab disconnects.

Examples
--------
  python ml_pipeline/run_benchmark.py --quick                      # 1-epoch smoke test
  python ml_pipeline/run_benchmark.py                              # full benchmark, 3 seeds
  python ml_pipeline/run_benchmark.py --models CATT+TCT TCN --datasets FD001 FD004
  python ml_pipeline/run_benchmark.py --out results/crb             # custom output dir (resumable)
  python ml_pipeline/run_benchmark.py --datasets CRUISE-DS01 CRUISE-DS02 --models TSMixer DAST \
      --out results/cruise                                         # N-CMAPSS cruise track (CruiseBench)
"""

from __future__ import annotations

import argparse
import os
import shutil
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
for _stream in (sys.stdout, sys.stderr):  # never crash on console encoding (e.g. Windows cp1252)
    try:
        _stream.reconfigure(errors="replace")
    except AttributeError:
        pass

import torch  # noqa: E402

from benchmark import ALL_DATASETS, CRUISE_DATASETS, DATASETS, build_bundle, evaluate  # noqa: E402
from models import ConstantModel, make_gradient_boosting, make_linear, make_random_forest  # noqa: E402
from models.deep import DeepRUL  # noqa: E402

SEEDS = [42, 43, 44]
EPOCHS = 40
PATIENCE = 8

# TCT (Trajectory-Consistent Training) hyper-parameters — fixed for all datasets
TCT = dict(consistency=1.0, max_offset=10, late_penalty=0.5, smoothing="auto")

BASELINES = ["MeanRUL", "Ridge", "HistGB", "LSTM", "BiLSTM-Attn", "CNN1D", "CNN-LSTM", "TCN", "Transformer"]
PROPOSED = ["CATT", "CATT+TCT"]          # architecture alone, architecture + method
METHOD_ABLATION = ["TCN+TCT"]           # TCT applied to a strong baseline
# Published RUL architectures, re-implemented and trained with the shared CRB trainer/budget:
#   DAST    Zhang, Song & Li, IEEE Trans. Instrum. Meas. 71 (2022) - dual-aspect self-attention
#   STAR    Fan, Li & Chang, Sensors 24(3):824 (2024) - two-stage attention hierarchical Transformer
#   TSMixer Chen et al., TMLR (2023); best model of CruiseBench (Cheng & Miao, 2026)
PUBLISHED_SOTA = ["DAST", "STAR", "TSMixer"]
DEFAULT_MODELS = BASELINES + PUBLISHED_SOTA + PROPOSED + METHOD_ABLATION
# N-CMAPSS cruise track (CruiseBench protocol, 256-sample native-resolution windows). Tree models are
# left out (4608 flattened inputs); Ridge is fitted on a fixed 20k-window subset.
CRUISE_MODELS = ["MeanRUL", "Ridge", "LSTM", "TCN", "Transformer", "TSMixer", "DAST", "STAR",
                 "CATT", "CATT+TCT", "TCN+TCT", "TCN+Smooth", "Transformer+Smooth", "TSMixer+Smooth"]
CRUISE_TRAIN_PER_EPOCH = 32768  # windows visited per epoch on the cruise track (random subset each epoch)
# STAR on the cruise track: with the shared recipe (lr 1e-3, no warmup) 13 of 15 STAR runs collapsed to a
# constant predictor (validation RMSE >= 0.8 x the constant predictor's), which no other architecture did.
# Its 20 post-LN attention blocks over 256-step windows need the usual Transformer warmup; this recipe is
# used for STAR on the cruise track only (the cycle-level STAR runs did not collapse and are unchanged).
CRUISE_STAR_RECIPE = dict(lr=5e-4, warmup_epochs=2)
COLLAPSE_RATIO = 0.8  # --gate: validation RMSE >= this x the constant predictor's = collapsed
OPTIONAL_MODELS = ["RandomForest"]      # slow on Colab's 2 CPU cores
# TCT component ablation (run into a separate output folder, compared against CATT / CATT+TCT):
# each variant changes exactly one thing relative to CATT+TCT.
TCT_ABLATION = {
    "CATT+TCT-noConsistency": dict(TCT, consistency=0.0),   # no trajectory-consistency loss
    "CATT+TCT-noLatePenalty": dict(TCT, late_penalty=0.0),  # symmetric loss
    "CATT+TCT-noSmoothing": dict(TCT, smoothing=None),      # no causal smoothing at inference
    "CATT+TCT-lambda0.3": dict(TCT, consistency=0.3),       # weaker consistency weight
    "CATT+TCT-lambda3": dict(TCT, consistency=3.0),         # stronger consistency weight
}
# Published consistency / filtering baselines (decisive experiment: does simple causal smoothing
# match learned consistency methods?).
#   MVC    multi-view temporal structure-aware learning (Li, Xia & Liu, Appl. Sci. 2026, 16, 8865):
#          shifted views (+-k cycles of the same trajectory), variance consistency loss and margin
#          ordering loss with the paper's values k = 3, lambda1 = 0.1, lambda2 = 0.2, m = 0.5.
#          TGRN = the paper's dual-branch Transformer-GRN backbone (TGRN+MVC = full method).
#   Mono   monotonicity constraint (e.g. Avendano et al., Sensors 2022): relu(pred_later - pred_earlier)^2
#   Kalman causal 2-state constant-velocity Kalman filter on the predictions (classical prognostics)
MVC_PAPER = dict(mvc_shift=3, mvc_cons=0.1, mvc_order=0.2, mvc_margin=0.5)
PUBLISHED_BASELINES = {
    f"{arch_name}+{method}": (arch, cfg)
    for arch_name, arch in (("Transformer", "transformer"), ("TCN", "tcn"))
    for method, cfg in (("MVC", MVC_PAPER), ("Mono", dict(monotonic=1.0)), ("Kalman", dict(smoothing="kalman")))
}
PUBLISHED_BASELINES.update({
    "TGRN": ("tgrn", {}),                        # paper backbone alone
    "TGRN+MVC": ("tgrn", MVC_PAPER),             # paper's full method
    "TGRN+Smooth": ("tgrn", dict(smoothing="auto")),  # paper backbone + simple causal smoothing
})
# Smoothing-only baselines: the plain model + the same validation-tuned causal smoothing as TCT,
# without the consistency loss or late penalty. Answers "does TCT add anything beyond smoothing?"
SMOOTH_ONLY = {
    "CATT+Smooth": ("catt", True, {}),
    "TCN+Smooth": ("tcn", False, {}),
    "LSTM+Smooth": ("lstm", False, {"hidden": 64, "layers": 2}),
    "Transformer+Smooth": ("transformer", False, {}),
    # smoothing on the published SOTA architectures
    "DAST+Smooth": ("dast", False, {}),
    "STAR+Smooth": ("star", False, {}),
    "TSMixer+Smooth": ("tsmixer", False, {}),
}


def make_model(name: str, seed: int, bundle: dict, epochs: int, patience: int):
    deep = dict(epochs=epochs, patience=patience, seed=seed)
    star = {}
    if getattr(bundle["X_train"], "is_lazy", False):
        deep["max_train_per_epoch"] = CRUISE_TRAIN_PER_EPOCH
        deep["amp"] = True  # float16 autocast on CUDA for the 256-step cruise windows (whole track)
        star = CRUISE_STAR_RECIPE
    cond = {"cond_idx": bundle["cond_idx"]}
    registry = {
        "MeanRUL": lambda: ConstantModel("regression"),
        "Ridge": lambda: make_linear("regression", seed=seed),
        "HistGB": lambda: make_gradient_boosting("regression", seed=seed),
        "RandomForest": lambda: make_random_forest("regression", seed=seed),
        "LSTM": lambda: DeepRUL("lstm", {"hidden": 64, "layers": 2}, **deep),
        "BiLSTM-Attn": lambda: DeepRUL("lstm", {"hidden": 64, "layers": 2, "bidirectional": True, "attention": True}, **deep),
        "CNN1D": lambda: DeepRUL("cnn1d", {}, **deep),
        "CNN-LSTM": lambda: DeepRUL("cnn_lstm", {}, **deep),
        "TCN": lambda: DeepRUL("tcn", {}, **deep),
        "Transformer": lambda: DeepRUL("transformer", {}, **deep),
        "CATT": lambda: DeepRUL("catt", cond, **deep),
        "CATT+TCT": lambda: DeepRUL("catt", cond, **deep, **TCT),
        "TCN+TCT": lambda: DeepRUL("tcn", {}, **deep, **TCT),
        "DAST": lambda: DeepRUL("dast", {}, **deep),
        "STAR": lambda: DeepRUL("star", {}, **deep, **star),
        "TSMixer": lambda: DeepRUL("tsmixer", {}, **deep),
    }
    for abl_name, abl_cfg in TCT_ABLATION.items():
        registry[abl_name] = (lambda cfg=abl_cfg: DeepRUL("catt", cond, **deep, **cfg))
    for sm_name, (arch, uses_cond, kw) in SMOOTH_ONLY.items():
        registry[sm_name] = (lambda a=arch, c=uses_cond, k=kw:
                             DeepRUL(a, {**k, **(cond if c else {})}, **deep, **(star if a == "star" else {}),
                                     smoothing="auto"))
    for pb_name, (arch, cfg) in PUBLISHED_BASELINES.items():
        registry[pb_name] = (lambda a=arch, c=cfg: DeepRUL(a, {}, **deep, **c))
    if name not in registry:
        raise SystemExit(f"Unknown model {name!r}. Available: {', '.join(registry)}")
    model = registry[name]()
    model.recipe = "warmup2-lr5e-4" if star and getattr(model, "arch", None) == "star" else "shared"
    return model


# --------------------------------------------------------------------------- #
# Leaderboards
# --------------------------------------------------------------------------- #

METRICS = ["rmse", "mae", "r2", "rmse_critical", "tce", "tce_skill_h1", "tce_skill_h10", "phm_per_window",
           "last_rmse", "last_phm", "val_rmse", "alpha_acc", "ra_mean", "ph_mean", "alpha_lambda"]


def _fmt(m, s, nd=2):
    if pd.isna(m):
        return "–"
    return f"{m:.{nd}f}" if pd.isna(s) else f"{m:.{nd}f} ± {s:.{nd}f}"


def build_leaderboards(runs: pd.DataFrame, out: Path, quick: bool):
    ok = runs[runs["status"] == "ok"].copy()
    if ok.empty:
        return
    cols = [c for c in METRICS if c in ok.columns]
    agg = ok.groupby(["dataset", "model"])[cols].agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg["n_seeds"] = ok.groupby(["dataset", "model"])["seed"].nunique()
    agg = agg.reset_index()
    agg["rank"] = agg.groupby("dataset")["rmse_mean"].rank(method="min")
    agg = agg.sort_values(["dataset", "rank"])
    agg.to_csv(out / "leaderboard.csv", index=False)

    # average rank over datasets where the model ran (within the RUL family)
    avg = (agg.groupby("model").agg(avg_rank=("rank", "mean"), datasets=("dataset", "nunique"),
                                    mean_rmse=("rmse_mean", "mean")).sort_values("avg_rank").reset_index())
    avg.to_csv(out / "leaderboard_avg_rank.csv", index=False)

    lines = ["# Continuous RUL Benchmark (CRB) — leaderboard", ""]
    if quick:
        lines += ["> **QUICK MODE (smoke test, 1 epoch, subsampled) — numbers are not meaningful.**", ""]
    lines += [
        "Primary metric: **continuous RMSE** over every test window (mean ± std over seeds). "
        "RMSE≤30: RMSE where true RUL ≤ 30. TCE: trajectory consistency error "
        "(mean |Δpred − Δtrue| between consecutive windows). Skill@h: 1 − TCE_h / TCE_h(constant predictor) "
        "over cycle pairs h apart (0 = no better than never changing the prediction). "
        "Last: classic last-window RMSE / PHM score.",
        "",
        "## Average rank across datasets", "",
        "| Model | Avg rank | Datasets | Mean RMSE |", "|---|---|---|---|",
    ]
    for _, r in avg.iterrows():
        lines.append(f"| {r['model']} | {r['avg_rank']:.2f} | {int(r['datasets'])} | {r['mean_rmse']:.2f} |")
    for ds, g in agg.groupby("dataset", sort=True):
        lines += ["", f"## {ds}", "",
                  "| # | Model | RMSE | MAE | R² | RMSE≤30 | TCE | Skill@1 | Skill@10 | Last RMSE | Last PHM | Seeds |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for _, r in g.iterrows():
            lines.append(
                f"| {int(r['rank'])} | {r['model']} | {_fmt(r['rmse_mean'], r['rmse_std'])} | "
                f"{_fmt(r['mae_mean'], r['mae_std'])} | {_fmt(r['r2_mean'], r['r2_std'], 3)} | "
                f"{_fmt(r.get('rmse_critical_mean'), r.get('rmse_critical_std'))} | "
                f"{_fmt(r.get('tce_mean'), r.get('tce_std'))} | "
                f"{_fmt(r.get('tce_skill_h1_mean', np.nan), r.get('tce_skill_h1_std', np.nan))} | "
                f"{_fmt(r.get('tce_skill_h10_mean', np.nan), r.get('tce_skill_h10_std', np.nan))} | "
                f"{_fmt(r.get('last_rmse_mean', np.nan), r.get('last_rmse_std', np.nan))} | "
                f"{_fmt(r.get('last_phm_mean', np.nan), r.get('last_phm_std', np.nan), 0)} | {int(r['n_seeds'])} |"
            )
    (out / "LEADERBOARD.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS),
                    help=f"subset of {list(DATASETS)}; cruise track: {list(CRUISE_DATASETS)}")
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS,
                    help=f"default: {DEFAULT_MODELS}; optional: {OPTIONAL_MODELS}")
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--patience", type=int, default=PATIENCE)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "benchmark")
    ap.add_argument("--quick", action="store_true", help="smoke test: 1 epoch, subsampled windows, 1 seed")
    ap.add_argument("--fresh", action="store_true", help="ignore existing runs.csv (do not resume)")
    ap.add_argument("--no-save-predictions", action="store_true",
                    help="do not save per-window test predictions (OUT/predictions/<dataset>/<model>__s<seed>.npz)")
    ap.add_argument("--rerun", action="store_true",
                    help="retrain the selected datasets x models x seeds even if finished (old rows are "
                         "replaced; runs.csv is backed up to runs.before_rerun.csv first)")
    ap.add_argument("--gate", action="store_true",
                    help=f"stop (exit 3) if the first trained deep run collapses: validation RMSE >= "
                         f"{COLLAPSE_RATIO} x the constant predictor's")
    args = ap.parse_args()

    if args.quick:
        args.epochs, args.patience = 1, 1
        if args.seeds == SEEDS:
            args.seeds = [42]
    unknown = [d for d in args.datasets if d not in ALL_DATASETS]
    if unknown:
        raise SystemExit(f"Unknown dataset(s) {unknown}. Available: {list(ALL_DATASETS)}")

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    runs_path = out / "runs.csv"
    runs = pd.read_csv(runs_path) if runs_path.exists() and not args.fresh else pd.DataFrame()
    done = set()
    if not runs.empty:
        runs = runs[runs["status"] == "ok"].copy()  # failed runs are retried
        done = set(zip(runs["dataset"], runs["model"], runs["seed"].astype(int)))
    if args.rerun and not runs.empty:
        redo = {(d, m, s) for d in args.datasets for m in args.models for s in args.seeds}
        drop = [k in redo for k in zip(runs["dataset"], runs["model"], runs["seed"].astype(int))]
        if any(drop):
            shutil.copyfile(runs_path, out / "runs.before_rerun.csv")
            print(f"[rerun] retraining {sum(drop)} finished run(s); backup: {out / 'runs.before_rerun.csv'}")
            runs = runs[[not x for x in drop]].copy()
            done -= redo
    gate_pending = args.gate

    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu = torch.cuda.get_device_name(0) if device == "cuda" else "none"
    print(f"CRB | device={device} ({gpu}) | torch {torch.__version__} | seeds={args.seeds} | "
          f"epochs={args.epochs} | quick={args.quick}")
    print(f"models: {args.models}")
    print(f"output: {out}  (resuming {len(done)} finished runs)" if done else f"output: {out}")
    (out / "config.json").write_text(json.dumps({
        "datasets": args.datasets, "models": args.models, "seeds": args.seeds, "epochs": args.epochs,
        "patience": args.patience, "quick": args.quick, "tct": TCT, "device": device, "gpu": gpu,
        "torch": torch.__version__,
    }, indent=2))

    t_start = time.time()
    rows = runs.to_dict("records") if not runs.empty else []
    for ds in args.datasets:
        todo = [(m, s) for m in args.models for s in args.seeds if (ds, m, s) not in done]
        if not todo:
            print(f"\n=== {ds}: all runs already done ===")
            continue
        try:
            bundle = build_bundle(ALL_DATASETS[ds](), quick=args.quick)
        except (FileNotFoundError, OSError) as exc:
            if ds in CRUISE_DATASETS:
                # the cruise track was requested explicitly: a missing file / mask is an error
                print(f"\n=== {ds}: FAILED to load ({exc}) ===")
                rows.append({"dataset": ds, "model": "-", "seed": -1, "status": f"error: {exc}"})
                continue
            print(f"\n=== {ds}: SKIPPED ({exc}) ===")
            continue
        print(f"\n=== {ds} ({bundle['name']}) | features={bundle['feature_set']}({len(bundle['features'])}) "
              f"seq={bundle['seq_len']} | windows train/val/test = {len(bundle['y_train'])}/"
              f"{len(bundle['y_val'])}/{len(bundle['y_test'])} ===")
        for model_name, seed in todo:
            t0 = time.time()
            print(f"  {model_name:12s} seed={seed} ...", end=" ", flush=True)
            row = {"dataset": ds, "model": model_name, "seed": seed}
            try:
                model = make_model(model_name, seed, bundle, args.epochs, args.patience)
                res, preds = evaluate(model, bundle, return_predictions=True)
                row.update(res)
                if not args.no_save_predictions:
                    pdir = out / "predictions" / ds
                    pdir.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(pdir / f"{model_name}__s{seed}.npz", **preds)
                row["backend"] = getattr(model, "backend", "torch" if isinstance(model, DeepRUL) else "sklearn")
                if isinstance(model, DeepRUL):
                    row["recipe"] = getattr(model, "recipe", "shared")
                row["status"] = "ok"
                last = f" last={row['last_rmse']:.2f}" if "last_rmse" in row else ""
                print(f"RMSE={row['rmse']:.2f} <=30:{row['rmse_critical']:.2f} TCE={row['tce']:.2f}{last} "
                      f"({time.time() - t0:.0f}s)", flush=True)
            except Exception as exc:  # keep the benchmark going; record the failure
                row["status"] = f"error: {type(exc).__name__}: {exc}"
                print(f"FAILED: {exc}", flush=True)
                traceback.print_exc()
            finally:
                if device == "cuda":
                    torch.cuda.empty_cache()
            rows.append(row)
            tmp = runs_path.with_name("runs.csv.tmp")  # atomic replace: never a half-written runs.csv
            pd.DataFrame(rows).to_csv(tmp, index=False)
            os.replace(tmp, runs_path)
            build_leaderboards(pd.DataFrame(rows), out, args.quick)
            if gate_pending and row.get("status") == "ok" and row.get("backend") == "torch":
                gate_pending = False
                yv, yt = np.asarray(bundle["y_val"], float), np.asarray(bundle["y_train"], float)
                const = float(np.sqrt(np.mean((yv - yt.mean()) ** 2)))
                if const <= 1e-9:
                    print("[gate] constant validation target -> cannot judge, gate skipped.", flush=True)
                    continue
                ratio = row["val_rmse"] / const
                print(f"[gate] {model_name} {ds} seed {seed}: val RMSE {row['val_rmse']:.2f} vs constant "
                      f"{const:.2f} (ratio {ratio:.2f})", flush=True)
                if ratio >= COLLAPSE_RATIO:
                    rows[-1]["status"] = f"error: gate collapse (val/constant {ratio:.2f})"  # retried next time
                    pd.DataFrame(rows).to_csv(tmp, index=False)
                    os.replace(tmp, runs_path)
                    backup = out / "runs.before_rerun.csv"
                    if args.rerun and backup.exists():
                        shutil.copyfile(backup, runs_path)  # put the replaced runs back
                        print(f"[gate] restored {runs_path} from {backup.name}", flush=True)
                    print("[gate] COLLAPSED -> stopping before the remaining runs (exit 3).", flush=True)
                    sys.exit(3)
                print("[gate] passed -> continuing.", flush=True)

    all_runs = pd.DataFrame(rows)
    if all_runs.empty:
        print("\nNo runs executed.")
        return
    build_leaderboards(all_runs, out, args.quick)
    failed = all_runs[all_runs["status"] != "ok"]
    print(f"\nDone in {(time.time() - t_start) / 60:.1f} min. Leaderboard: {out / 'LEADERBOARD.md'}")
    if len(failed):
        print(f"WARNING: {len(failed)} run(s) failed:")
        print(failed[["dataset", "model", "seed", "status"]].to_string(index=False))
        sys.exit(1)


if __name__ == "__main__":
    main()
