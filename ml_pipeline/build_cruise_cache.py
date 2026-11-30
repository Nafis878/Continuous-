#!/usr/bin/env python3
"""
Build the N-CMAPSS cruise-track cache (CPU only, no GPU needed).

Downloads the needed N-CMAPSS .h5 files once (streamed from NASA, ~40 min), builds the scaled cruise
rows / windows of every cruise dataset exactly as the benchmark does, and saves them to
CACHE/cruise_<dataset>.npz (~0.2-0.4 GB each). A later GPU session that sets CRB_CRUISE_CACHE=CACHE
trains on the cruise track without downloading N-CMAPSS. Valid caches are skipped; the .h5 files are
deleted afterwards unless --keep-h5.

  python ml_pipeline/build_cruise_cache.py --cache /content/drive/MyDrive/CRB_v2/cruise_cache
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ML = Path(__file__).resolve().parent
sys.path.insert(0, str(ML))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", required=True, help="cache directory (e.g. in Google Drive)")
    ap.add_argument("--ncmapss-dir", default="/content/N-CMAPSS", help="where the .h5 files are downloaded")
    ap.add_argument("--datasets", nargs="+", default=None, help="cruise datasets (default: all five)")
    ap.add_argument("--keep-h5", action="store_true")
    ap.add_argument("--check-only", action="store_true", help="exit 2 if any cache is missing; build nothing")
    a = ap.parse_args()

    os.environ["CRB_CRUISE_CACHE"] = str(Path(a.cache).resolve())
    os.environ["NCMAPSS_DIR"] = str(Path(a.ncmapss_dir).resolve())
    from benchmark import CRUISE_DATASETS
    from datasets.cruise import ETA5_CAPS, _from_cache, cache_file, load_cruise_bundle
    from datasets.ncmapss_download import ensure_ncmapss

    names = a.datasets or list(CRUISE_DATASETS)
    files = {ds: CRUISE_DATASETS[ds]()["prebuilt"] for ds in names}

    def tag(f):
        return f.replace("N-CMAPSS_", "").replace(".h5", "")

    def valid(f):
        cf = cache_file(tag(f))
        return cf.exists() and _from_cache(cf, float(ETA5_CAPS[tag(f)])) is not None

    todo = {ds: f for ds, f in files.items() if not valid(f)}
    for ds in files:
        if ds not in todo:
            print(f"[cache] {ds}: valid cache present -> skip", flush=True)
    if not todo:
        print("[cache] all cruise caches present.")
        return 0
    if a.check_only:
        print(f"[cache] missing: {sorted(todo)}")
        return 2
    print(f"[cache] downloading {sorted(set(todo.values()))} -> {a.ncmapss_dir} (one pass over NASA's archive)",
          flush=True)
    ensure_ncmapss(a.ncmapss_dir, sorted(set(todo.values())))
    for ds, f in todo.items():
        b = load_cruise_bundle(f)  # builds and writes the cache
        print(f"[cache] {ds}: windows train/val/test = {len(b['y_train'])}/{len(b['y_val'])}/{len(b['y_test'])}",
              flush=True)
        del b
        if not a.keep_h5:
            (Path(a.ncmapss_dir) / f).unlink(missing_ok=True)
    bad = [ds for ds, f in files.items() if not valid(f)]
    if bad:
        print(f"[cache] FAILED for {bad}")
        return 1
    print("[cache] done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
