"""
Continuous RUL Benchmark (CRB) — protocol.

Defines, for every dataset, exactly how windows are built, scaled, scored, so
all models are compared on identical inputs. See BENCHMARK.md for the spec.

Protocol summary
----------------
* Splits: fixed unit-level splits (seed 42) from ``datasets.ablation_data``.
* Windows: continuous sliding windows, step 1, fixed length per dataset
  (CMAPSS/PHM08: 30, N-CMAPSS: 20); units shorter than the window are
  left-padded with their first row.
* Scaling: StandardScaler fit on training windows only.
* Features: CMAPSS FD001/FD003 "selected" (17), FD002/FD004/PHM08 "all" (24),
  N-CMAPSS W + X_s.
* Targets: piece-wise linear RUL, capped (125; N-CMAPSS 100).
* Scoring:
    continuous  - every test window (primary)
    last-window - last window of every test unit (classic CMAPSS benchmark;
                  PHM08 test units are cut at random pre-failure cycles first;
                  not defined for N-CMAPSS, whose last window is always RUL 0)
* Seeds: model seeds vary; data splits never do.
* N-CMAPSS cruise track (CRUISE_DATASETS): native-resolution cruise-stage windows under the
  CruiseBench protocol (datasets/cruise.py), scored on every test window.
"""

from __future__ import annotations

import time

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

from datasets.ablation_data import load_raw_cmapss, load_raw_n_cmapss, load_raw_phm08, load_raw_scania_tte
from datasets.cruise import load_cruise_bundle
from datasets.sequence_utils import build_windows_from_units
from metrics import phm_score

HARD = {"CMAPSS-FD002", "CMAPSS-FD004", "PHM08"}
CRITICAL_RUL = 30.0

# name -> loader. N-CMAPSS entries are skipped automatically if the .h5 is missing.
DATASETS = {
    "FD001": lambda: load_raw_cmapss("FD001"),
    "FD002": lambda: load_raw_cmapss("FD002"),
    "FD003": lambda: load_raw_cmapss("FD003"),
    "FD004": lambda: load_raw_cmapss("FD004"),
    "PHM08": load_raw_phm08,
    "NCMAPSS-DS01": lambda: load_raw_n_cmapss("N-CMAPSS_DS01-005.h5"),
    "NCMAPSS-DS02": lambda: load_raw_n_cmapss("N-CMAPSS_DS02-006.h5"),
    "NCMAPSS-DS03": lambda: load_raw_n_cmapss("N-CMAPSS_DS03-012.h5"),
    "NCMAPSS-DS05": lambda: load_raw_n_cmapss("N-CMAPSS_DS05.h5"),
    "NCMAPSS-DS07": lambda: load_raw_n_cmapss("N-CMAPSS_DS07.h5"),
}
# Field data, not a turbofan: SCANIA Component X trucks with an in-study repair (time-to-repair as RUL).
# Readouts are irregular in time, so the pack declares `time_col`: smoothing/Kalman priors decrease by the real
# elapsed time and Skill@h pairs readouts h steps apart. Not part of the default ten-data-set benchmark.
FIELD_DATASETS = {"SCANIA-TTE": lambda: load_raw_scania_tte(continuous=True)}
# N-CMAPSS cruise stage at native resolution (CruiseBench-eta5-W256-S10 protocol). Loaders return a
# finished bundle (lazy windows); run them with --datasets CRUISE-DS01 ... (separate output folder).
CRUISE_DATASETS = {
    f"CRUISE-{tag}": (lambda f=f: {"prebuilt": f})
    for tag, f in (("DS01", "N-CMAPSS_DS01-005.h5"), ("DS02", "N-CMAPSS_DS02-006.h5"),
                   ("DS03", "N-CMAPSS_DS03-012.h5"), ("DS05", "N-CMAPSS_DS05.h5"), ("DS07", "N-CMAPSS_DS07.h5"))
}
ALL_DATASETS = {**DATASETS, **CRUISE_DATASETS, **FIELD_DATASETS}


def _windows(df, feats, seq_len):
    X, y, u = build_windows_from_units(df, feats, "RUL", seq_len=seq_len, last_only=False)
    return X, y.astype(np.float32), np.asarray(u).astype(np.int64)


def _head(arrs, n):
    """Keep the first n windows (units stay contiguous) — quick mode only."""
    return tuple(a[:n] for a in arrs)


def cycle_index(units: np.ndarray) -> np.ndarray:
    """Position of each window within its unit (windows are one cycle apart for step-1 cycle data)."""
    units = np.asarray(units)
    if len(units) == 0:
        return np.zeros(0, dtype=np.int64)
    starts = np.flatnonzero(np.r_[True, units[1:] != units[:-1]])
    return np.arange(len(units)) - np.repeat(starts, np.diff(np.r_[starts, len(units)]))


def build_bundle(pack: dict, quick: bool = False) -> dict:
    if "prebuilt" in pack:
        return load_cruise_bundle(pack["prebuilt"], quick=quick)
    name = pack["name"]
    feat_key = "all" if name in HARD and "all" in pack["feature_presets"] else pack["default_features"]
    feats = list(pack["feature_presets"][feat_key])
    seq = int(pack["default_seq_len"])

    tr = _windows(pack["train_df"], feats, seq)
    va = _windows(pack["val_df"], feats, seq)
    has_cont_df = "test_cont_df" in pack
    tc = _windows(pack["test_cont_df"] if has_cont_df else pack["test_df"], feats, seq)
    last_eval = bool(pack.get("last_window_eval", True))
    tl = _windows(pack["test_df"], feats, seq) if (last_eval and has_cont_df) else None

    if quick:
        tr, va, tc = _head(tr, 3000), _head(va, 1500), _head(tc, 2000)
        tl = _head(tl, 2000) if tl is not None else None

    f = tr[0].shape[-1]
    scaler = StandardScaler().fit(tr[0].reshape(-1, f))

    def sc(X):
        return scaler.transform(X.reshape(-1, f)).reshape(X.shape).astype(np.float32) if len(X) else X

    b = {
        "name": name,
        "features": feats,
        "feature_set": feat_key,
        "seq_len": seq,
        "cond_idx": [feats.index(c) for c in pack.get("cond_features", []) if c in feats],
        "X_train": sc(tr[0]), "y_train": tr[1], "u_train": tr[2],
        "X_val": sc(va[0]), "y_val": va[1], "u_val": va[2],
        "X_test": sc(tc[0]), "y_test": tc[1], "u_test": tc[2],
        "last_window_eval": last_eval,
        "last_from_cont": last_eval and not has_cont_df,  # last windows = end of continuous trajectories
        "note": pack.get("note"),
    }
    for part in ("train", "val", "test"):
        b[f"t_{part}"] = cycle_index(b[f"u_{part}"])
    if tl is not None:
        b.update({"X_test_last": sc(tl[0]), "y_test_last": tl[1], "u_test_last": tl[2]})
    tcol = pack.get("time_col")
    if tcol:  # irregular sampling: real elapsed time for post-processing, readout index for Skill@h
        def _times(df):
            return _windows(df, [tcol], seq)[0][:, -1, 0].astype(np.float64)
        srcs = {"train": pack["train_df"], "val": pack["val_df"],
                "test": pack["test_cont_df"] if has_cont_df else pack["test_df"]}
        for part, df in srcs.items():
            t = _times(df)
            if quick:
                t = t[: len(b[f"y_{part}"])]
            b[f"c_{part}"] = b[f"t_{part}"]
            b[f"t_{part}"] = t
        if tl is not None:
            b["t_test_last"] = _times(pack["test_df"])[: len(tl[1])]
    return b


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #


def last_index(units: np.ndarray) -> np.ndarray:
    units = np.asarray(units)
    if len(units) == 0:
        return np.zeros(0, dtype=int)
    return np.flatnonzero(np.r_[units[1:] != units[:-1], True])


SKILL_HORIZONS = (1, 10, 30)


def trajectory_skill(y, p, units, times=None, horizons=SKILL_HORIZONS) -> dict:
    """
    Horizon-h trajectory consistency and its skill against the constant predictor.

    Predictions are first averaged per (unit, cycle) (cruise data has many windows per flight;
    cycle-level data has one), then for every pair of cycles h apart in the same unit:
      tce_h{h}       mean |(p_{c+h} - p_c) - (y_{c+h} - y_c)|     (h = 1: the window TCE on cycle data)
      tce_h{h}_ref   mean |y_{c+h} - y_c| = tce_h of ANY constant predictor (e.g. MeanRUL)
      tce_skill_h{h} 1 - tce_h / tce_h_ref: 1 = predicted changes match the true ones exactly,
                     0 = no better than never changing the prediction, < 0 = worse (jitter exceeds
                     the true change). Unlike TCE itself, it cannot be won by a constant predictor.
    """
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


def continuous_metrics(y, p, units, times=None) -> dict:
    y, p, units = np.asarray(y, float), np.asarray(p, float), np.asarray(units)
    d = p - y
    crit = y <= CRITICAL_RUL
    same = units[1:] == units[:-1]
    tce = np.abs(np.diff(p) - np.diff(y))[same]
    # Stability metrics of Li, Xia & Liu (Appl. Sci. 2026) on windows shifted by k = 3 cycles:
    # R = share with p[t-k] > p[t] > p[t+k]; also restricted to strictly decreasing truth (on the
    # capped plateau even perfect predictions cannot be strictly ordered); view variance =
    # mean Var(p[t-k], p[t], p[t+k]) (the paper's "uncertainty" uses -log of it; plain variance here).
    k = 3
    if len(y) > 2 * k:
        c = np.arange(k, len(y) - k)
        okv = (units[c - k] == units[c]) & (units[c + k] == units[c])
        c = c[okv]
    else:
        c = np.zeros(0, dtype=int)
    if len(c):
        r_all = (p[c - k] > p[c]) & (p[c] > p[c + k])
        dec = (y[c - k] > y[c]) & (y[c] > y[c + k])
        view_var = np.var(np.stack([p[c - k], p[c], p[c + k]]), axis=0)
    out_stab = {
        "order_rel_k3": float(r_all.mean()) if len(c) else float("nan"),
        "order_rel_k3_dec": float(r_all[dec].mean()) if len(c) and dec.any() else float("nan"),
        "view_var_k3": float(view_var.mean()) if len(c) else float("nan"),
    }
    return {
        **out_stab,
        **trajectory_skill(y, p, units, times),
        "rmse": float(np.sqrt(mean_squared_error(y, p))),
        "mae": float(mean_absolute_error(y, p)),
        "r2": float(r2_score(y, p)) if len(y) > 1 and np.ptp(y) > 0 else float("nan"),
        "phm_per_window": phm_score(y, p) / max(len(y), 1),
        "rmse_critical": float(np.sqrt(np.mean(d[crit] ** 2))) if crit.any() else float("nan"),
        "late_rate": float(np.mean(d > 0)),
        "tce": float(tce.mean()) if len(tce) else float("nan"),
        "n_windows": int(len(y)),
        "n_units": int(len(np.unique(units))),
    }


ALPHA = 0.2  # Saxena et al. alpha for the prognostic metrics below


def prognostic_metrics(y, p, units, cap: float, alpha: float = ALPHA) -> dict:
    """
    Prognostics metrics in the spirit of Saxena et al. (alpha = 0.2):
      ra_mean        mean relative accuracy 1 - |p - y| / y over windows with y > 0
      alpha_acc      share of windows with |p - y| <= alpha * y (y > 0)
    For units observed until failure (true RUL reaches 0 in the test trajectory):
      ph_mean        prognostic horizon: true RUL at the earliest window from which every later
                     prediction stays within +-alpha * cap of the truth (0 if never); mean over units
      alpha_lambda   share of units whose prediction at lambda = 0.5 (halfway between first
                     window and failure) satisfies |p - y| <= alpha * y
      n_rtf_units    number of run-to-failure units (PH / alpha-lambda undefined if 0, e.g. CMAPSS test)
    """
    y, p, units = np.asarray(y, float), np.asarray(p, float), np.asarray(units)
    pos = y > 0
    out = {
        "ra_mean": float(np.mean(1.0 - np.abs(p[pos] - y[pos]) / y[pos])) if pos.any() else float("nan"),
        "alpha_acc": float(np.mean(np.abs(p[pos] - y[pos]) <= alpha * y[pos])) if pos.any() else float("nan"),
    }
    starts = np.flatnonzero(np.r_[True, units[1:] != units[:-1]])
    ends = np.r_[starts[1:], len(y)]
    phs, al = [], []
    for a, b in zip(starts, ends):
        yy, pp = y[a:b], p[a:b]
        if yy.min() > 0:  # unit not observed until failure
            continue
        inside = np.abs(pp - yy) <= alpha * cap
        # earliest index from which all remaining predictions are inside the band
        tail_ok = np.flip(np.cumprod(np.flip(inside).astype(int))).astype(bool)
        first = np.flatnonzero(tail_ok)
        phs.append(float(yy[first[0]]) if len(first) else 0.0)
        mid = len(yy) // 2
        al.append(bool(yy[mid] > 0 and abs(pp[mid] - yy[mid]) <= alpha * yy[mid]))
    out["ph_mean"] = float(np.mean(phs)) if phs else float("nan")
    out["alpha_lambda"] = float(np.mean(al)) if al else float("nan")
    out["n_rtf_units"] = int(len(phs))
    return out


def last_metrics(y, p, units) -> dict:
    idx = last_index(units)
    y, p = np.asarray(y, float)[idx], np.asarray(p, float)[idx]
    return {
        "last_rmse": float(np.sqrt(np.mean((p - y) ** 2))),
        "last_mae": float(np.mean(np.abs(p - y))),
        "last_phm": phm_score(y, p),
        "last_n": int(len(y)),
    }


# --------------------------------------------------------------------------- #
# Evaluation of one (model, dataset)
# --------------------------------------------------------------------------- #


def _predict(model, X, units, times=None):
    p = np.maximum(np.asarray(model.predict(X), dtype=float).ravel(), 0.0)
    if hasattr(model, "postprocess"):
        p = np.maximum(model.postprocess(p, units, times=times), 0.0)
    return p


def evaluate(model, b: dict, return_predictions: bool = False):
    """Fit + score one model. With return_predictions=True returns (row, predictions dict)."""
    t0 = time.time()
    if getattr(model, "uses_units", False):
        model.fit(b["X_train"], b["y_train"], b["X_val"], b["y_val"],
                  units=b["u_train"], val_units=b["u_val"], val_times=b.get("t_val"))
    else:
        model.fit(b["X_train"], b["y_train"], b["X_val"], b["y_val"])
    fit_s = time.time() - t0

    pv = _predict(model, b["X_val"], b["u_val"], b.get("t_val"))
    pt = _predict(model, b["X_test"], b["u_test"], b.get("t_test"))
    row = continuous_metrics(b["y_test"], pt, b["u_test"], b.get("c_test", b.get("t_test")))
    row.update(prognostic_metrics(b["y_test"], pt, b["u_test"], cap=float(np.max(b["y_train"]))))
    row["val_rmse"] = float(np.sqrt(np.mean((pv - b["y_val"]) ** 2)))
    if b["last_window_eval"]:
        if b["last_from_cont"]:
            row.update(last_metrics(b["y_test"], pt, b["u_test"]))
        elif "X_test_last" in b:
            pl = _predict(model, b["X_test_last"], b["u_test_last"],
                          b.get("t_test_last", cycle_index(b["u_test_last"])))
            row.update(last_metrics(b["y_test_last"], pl, b["u_test_last"]))
    row["fit_seconds"] = round(fit_s, 2)
    row["seconds"] = round(time.time() - t0, 2)
    if hasattr(model, "n_params"):
        row["n_params"] = int(model.n_params())
    if getattr(model, "alpha_", None) is not None:
        row["smoothing_alpha"] = float(model.alpha_)
    if getattr(model, "kalman_", None) is not None:
        row["kalman_q"] = f"{model.kalman_[0]:g}/{model.kalman_[1]:g}"
    if return_predictions:
        return row, {"y": b["y_test"].astype(np.float32), "p": pt.astype(np.float32),
                     "u": np.asarray(b["u_test"]).astype(np.int64),
                     "t": np.asarray(b.get("c_test", b.get("t_test", cycle_index(b["u_test"])))).astype(np.int64),
                     **({"time": np.asarray(b["t_test"]).astype(np.float32)} if "c_test" in b else {})}
    return row
