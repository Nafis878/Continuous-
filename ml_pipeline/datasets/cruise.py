"""
N-CMAPSS cruise-stage track following the CruiseBench protocol
(Cheng & Miao, "CruiseBench: A Real-Flight-Aligned N-CMAPSS Benchmark for Engine RUL
Prediction", arXiv:2607.19380, 2026; setting CruiseBench-eta5-W256-S10).

Protocol (as published; deviations are marked DEVIATION):
* Rows: native 1 Hz N-CMAPSS samples inside the released CPM-N-CMAPSS cruise mask
  (common-altitude method, one inclusive interval per (unit, cycle); cycles without an accepted
  interval are dropped). The mask is downloaded from the CruiseBench repository at a pinned commit
  and verified by SHA-256; the raw N-CMAPSS arrays come from NASA as for the rest of CRB.
* Inputs: W (4) + X_s (14) = 18 channels. X_v, theta, A and hs are not inputs.
* Windows: length 256 samples, stride 10, never crossing a (unit, cycle) boundary; groups shorter
  than 256 samples give no windows; label = RUL at the window's last sample, capped at the
  eta = 5 % cap of the sub-dataset (Table 4.1: DS01 38, DS02 34, DS03 34, DS04 43, DS05 38,
  DS06 41, DS07 39, DS08a 34, DS08c 28).
* Scaling: min-max, fitted on training rows only.
* Split: official dev / test.
  DEVIATION: CruiseBench has no validation split and reports the best *test* RMSE over epochs.
  CRB never selects on test: 20 % of the dev units (seed 42, the same unit split as the
  cycle-level N-CMAPSS sets) are held out for early stopping and post-processing selection, so
  models train on fewer units and CRB numbers are conservative relative to CruiseBench's.
* Scoring: every test window (RMSE over windows, as CruiseBench).

Windows are not materialised: a ``WindowSet`` keeps the scaled row matrix plus the index of each
window's last row, so ~10^5 windows of 256 x 18 cost only the row matrix in memory (and on the GPU).
"""

from __future__ import annotations

import hashlib
import os
import urllib.request
from pathlib import Path

import h5py
import numpy as np

WINDOW = 256
STRIDE = 10
ETA5_CAPS = {"DS01-005": 38, "DS02-006": 34, "DS03-012": 34, "DS04": 43, "DS05": 38, "DS06": 41,
             "DS07": 39, "DS08a-009": 34, "DS08c-008": 28}
MASK_COMMIT = "ef26d40fe06b75ce8f0d0159a05bbc5cb1be298a"
MASK_URL = (f"https://raw.githubusercontent.com/NostalgiaJohn/CruiseBench/{MASK_COMMIT}/"
            "dataset/cruise_mask/common_altitude_cruise_mask.h5")
MASK_SHA256 = "c04cf1ce19f1f8a0ad0ca804fd8d818bd188f3281a4629b0edb380265914d090"
MASK_NAME = "cruisebench_common_altitude_cruise_mask.h5"


class WindowSet:
    """Lazy sliding windows: window i = rows[ends[i] - T + 1 : ends[i] + 1]."""

    is_lazy = True

    def __init__(self, rows: np.ndarray, ends: np.ndarray, T: int):
        self.rows = np.ascontiguousarray(rows, dtype=np.float32)
        self.ends = np.asarray(ends, dtype=np.int64)
        self.T = int(T)
        self.shape = (len(self.ends), self.T, self.rows.shape[1])

    def __len__(self):
        return len(self.ends)

    def __getitem__(self, idx) -> np.ndarray:
        """Materialise windows idx -> (n, T, F) float32 array."""
        e = self.ends[idx]
        off = np.arange(-self.T + 1, 1, dtype=np.int64)
        return self.rows[np.asarray(e).reshape(-1, 1) + off]

    def take(self, idx) -> "WindowSet":
        return WindowSet(self.rows, self.ends[idx], self.T)


def mask_path() -> Path:
    root = Path(os.environ.get("NCMAPSS_DIR", Path(__file__).resolve().parents[2] / "N-CMAPSS" / "data_set"))
    return root / MASK_NAME


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_mask(path: Path | None = None) -> Path:
    """Download the released CPM-N-CMAPSS mask (pinned commit) once and verify its SHA-256."""
    path = Path(path or mask_path())
    if path.exists() and _sha256(path) == MASK_SHA256:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    req = urllib.request.Request(MASK_URL, headers={"User-Agent": "crb-pipeline"})
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as fh:
        fh.write(r.read())
    got = _sha256(tmp)
    if got != MASK_SHA256:
        tmp.unlink(missing_ok=True)
        raise OSError(f"cruise mask SHA-256 mismatch ({got} != {MASK_SHA256}) from {MASK_URL}")
    os.replace(tmp, path)
    return path


def read_mask(path: Path, dataset: str, split: str):
    """Sorted (keys, start, end) of accepted intervals; key = unit * 100000 + cycle."""
    with h5py.File(path, "r") as hdf:
        rows = hdf["cycles"][()]
    ds = rows["dataset"].astype(str)
    sp = rows["split"].astype(str)
    sel = (ds == dataset) & (sp == split) & (rows["detected"].astype(bool))
    r = rows[sel]
    keys = r["unit"].astype(np.int64) * 100_000 + r["cycle"].astype(np.int64)
    order = np.argsort(keys)
    return keys[order], r["start_sample"].astype(np.int64)[order], r["end_sample"].astype(np.int64)[order]


def _decode(arr) -> list[str]:
    return [x.decode() if isinstance(x, (bytes, np.bytes_)) else str(x) for x in np.array(arr)]


def _cumcount(keys: np.ndarray) -> np.ndarray:
    """Position of each row within its key group, in order of appearance (pandas cumcount)."""
    order = np.argsort(keys, kind="stable")
    ks = keys[order]
    start = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1]])
    grp_start = np.repeat(start, np.diff(np.r_[start, len(ks)]))
    out = np.empty(len(keys), dtype=np.int64)
    out[order] = np.arange(len(ks)) - grp_start
    return out


def read_cruise_rows(h5_path: Path, split: str, mask: Path, dataset: str):
    """Rows inside the cruise mask, sorted by (unit, cycle, sample)."""
    with h5py.File(h5_path, "r") as hdf:
        A = np.array(hdf[f"A_{split}"])
        A_var = _decode(hdf["A_var"])
        unit = A[:, A_var.index("unit")].astype(np.int64)
        cycle = A[:, A_var.index("cycle")].astype(np.int64)
        del A
        key = unit * 100_000 + cycle
        sample = _cumcount(key)
        mk, ms, me = read_mask(mask, dataset, split)
        if len(mk) == 0:
            raise ValueError(f"cruise mask has no accepted intervals for {dataset} {split}")
        pos = np.searchsorted(mk, key).clip(max=max(len(mk) - 1, 0))
        keep = (mk[pos] == key) & (sample >= ms[pos]) & (sample <= me[pos])
        idx = np.flatnonzero(keep)
        feats = np.concatenate([np.array(hdf[f"W_{split}"])[idx], np.array(hdf[f"X_s_{split}"])[idx]], axis=1)
        rul = np.array(hdf[f"Y_{split}"]).ravel()[idx]
        names = _decode(hdf["W_var"]) + _decode(hdf["X_s_var"])
    order = np.lexsort((sample[idx], cycle[idx], unit[idx]))
    return (feats[order].astype(np.float64), rul[order].astype(np.float32),
            unit[idx][order], cycle[idx][order], names)


def make_windows(unit, cycle, rul, cap, T=WINDOW, stride=STRIDE):
    """Window end indices per (unit, cycle) group, never crossing a group."""
    key = unit * 100_000 + cycle
    starts = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
    stops = np.r_[starts[1:], len(key)]
    ends = [np.arange(a + T - 1, b, stride, dtype=np.int64) for a, b in zip(starts, stops) if b - a >= T]
    ends = np.concatenate(ends) if ends else np.zeros(0, dtype=np.int64)
    return ends, np.minimum(rul[ends], cap).astype(np.float32), unit[ends], cycle[ends]


CACHE_KEYS = ("rows_tr", "ends_tr", "y_tr", "u_tr", "c_tr", "rows_va", "ends_va", "y_va", "u_va", "c_va",
              "rows_te", "ends_te", "y_te", "u_te", "c_te", "names")


def cache_file(dataset: str) -> Path | None:
    """$CRB_CRUISE_CACHE/cruise_<dataset>.npz, or None when no cache directory is configured."""
    d = os.environ.get("CRB_CRUISE_CACHE")
    return Path(d) / f"cruise_{dataset}.npz" if d else None


def _from_cache(f: Path, cap: float):
    """The exact scaled float32 rows / window ends / labels of a previous build (no .h5 needed)."""
    z = np.load(f, allow_pickle=False)
    if (str(z["mask_sha256"]) != MASK_SHA256 or int(z["window"]) != WINDOW or int(z["stride"]) != STRIDE
            or float(z["cap"]) != cap):
        return None
    out = []
    for s in ("tr", "va", "te"):
        out.append((WindowSet(z[f"rows_{s}"], z[f"ends_{s}"], WINDOW), z[f"y_{s}"], z[f"u_{s}"], z[f"c_{s}"]))
    return out, [str(x) for x in z["names"]]


def _to_cache(f: Path, parts, names, cap: float):
    f.parent.mkdir(parents=True, exist_ok=True)
    arrs = {"mask_sha256": np.array(MASK_SHA256), "window": np.array(WINDOW), "stride": np.array(STRIDE),
            "cap": np.array(cap), "names": np.array(names)}
    for s, (ws, y, u, c) in zip(("tr", "va", "te"), parts):
        arrs.update({f"rows_{s}": ws.rows, f"ends_{s}": ws.ends, f"y_{s}": y, f"u_{s}": u, f"c_{s}": c})
    tmp = f.with_name(f.stem + ".part.npz")
    np.savez(tmp, **arrs)
    os.replace(tmp, f)


def load_cruise_bundle(filename: str, quick: bool = False) -> dict:
    """CRB bundle (same keys as benchmark.build_bundle) with lazy WindowSets.

    With $CRB_CRUISE_CACHE set, the scaled rows and windows are read from / written to
    $CRB_CRUISE_CACHE/cruise_<dataset>.npz (bit-identical to a fresh build), so a GPU session does not
    need the 15 GB N-CMAPSS download once the cache was built (e.g. on a CPU runtime)."""
    dataset = filename.replace("N-CMAPSS_", "").replace(".h5", "")
    cap = float(ETA5_CAPS[dataset])
    cf = cache_file(dataset)
    cached = _from_cache(cf, cap) if cf is not None and cf.exists() else None
    if cached is not None:
        (Xtr, ytr, utr, ctr), (Xva, yva, uva, cva), (Xte, yte, ute, cte) = cached[0]
        names = cached[1]
        print(f"[cruise] {dataset}: loaded cache {cf}", flush=True)
        return _finish(dataset, names, cap, quick, Xtr, ytr, utr, ctr, Xva, yva, uva, cva, Xte, yte, ute, cte)
    return _build(filename, dataset, cap, quick, cf)


def _build(filename, dataset, cap, quick, cf):
    from .ablation_data import _unit_splits  # same deterministic unit split as the other N-CMAPSS sets

    root = Path(os.environ.get("NCMAPSS_DIR", Path(__file__).resolve().parents[2] / "N-CMAPSS" / "data_set"))
    path = root / filename
    if not path.exists():
        raise FileNotFoundError(f"{path} (download N-CMAPSS with run_pipeline.py --with-ncmapss, "
                                f"or point CRB_CRUISE_CACHE at a built cache)")
    mask = ensure_mask()

    Xd, yd, ud, cd, names = read_cruise_rows(path, "dev", mask, dataset)
    Xt, yt, ut, ct, _ = read_cruise_rows(path, "test", mask, dataset)
    train_u, val_u, _ = _unit_splits(np.unique(ud), val_frac=0.2, test_frac=None)
    tr = np.isin(ud, list(train_u))
    lo, hi = Xd[tr].min(axis=0), Xd[tr].max(axis=0)
    span = np.where(hi > lo, hi - lo, 1.0)

    def part(X, y, u, c):
        rows = ((X - lo) / span).astype(np.float32)
        e, yy, uu, cc = make_windows(u, c, y, cap)
        return WindowSet(rows, e, WINDOW), yy, uu, cc

    va = ~tr
    Xtr, ytr, utr, ctr = part(Xd[tr], yd[tr], ud[tr], cd[tr])
    Xva, yva, uva, cva = part(Xd[va], yd[va], ud[va], cd[va])
    Xte, yte, ute, cte = part(Xt, yt, ut, ct)
    del Xd, Xt
    if cf is not None:
        _to_cache(cf, [(Xtr, ytr, utr, ctr), (Xva, yva, uva, cva), (Xte, yte, ute, cte)], names, cap)
        print(f"[cruise] {dataset}: wrote cache {cf}", flush=True)
    return _finish(dataset, names, cap, quick, Xtr, ytr, utr, ctr, Xva, yva, uva, cva, Xte, yte, ute, cte)


def _finish(dataset, names, cap, quick, Xtr, ytr, utr, ctr, Xva, yva, uva, cva, Xte, yte, ute, cte):
    def head(ws, *arrs, n):
        return (ws.take(np.arange(min(n, len(ws)))), *(a[:n] for a in arrs))

    if quick:
        Xtr, ytr, utr, ctr = head(Xtr, ytr, utr, ctr, n=3000)
        Xva, yva, uva, cva = head(Xva, yva, uva, cva, n=1500)
        Xte, yte, ute, cte = head(Xte, yte, ute, cte, n=2000)
    return {
        "name": f"N-CMAPSS-cruise-{dataset}",
        "features": names,
        "feature_set": "W+X_s",
        "seq_len": WINDOW,
        "cond_idx": [0, 1, 2, 3],  # W = flight conditions (alt, Mach, TRA, T2)
        "X_train": Xtr, "y_train": ytr, "u_train": utr, "t_train": ctr,
        "X_val": Xva, "y_val": yva, "u_val": uva, "t_val": cva,
        "X_test": Xte, "y_test": yte, "u_test": ute, "t_test": cte,
        "last_window_eval": False,
        "last_from_cont": False,
        "rul_cap": cap,
        "note": "CruiseBench-eta5-W256-S10 protocol (validation units held out of dev; no test-based selection)",
    }
