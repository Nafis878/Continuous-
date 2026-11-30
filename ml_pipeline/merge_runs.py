#!/usr/bin/env python3
"""
Merge re-run results (e.g. per-seed output folders trained in parallel) into an existing results folder.

For every finished (dataset, model, seed) in the source folders, the matching row of TARGET/runs.csv is
replaced and the per-window predictions are copied. TARGET/runs.csv is backed up once to
runs.before_rerun.csv (an existing backup is kept, so the original runs are never lost).

  python ml_pipeline/merge_runs.py --target RESULTS/cruise --sources RESULTS/star_s42 RESULTS/star_s43
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", type=Path, required=True)
    ap.add_argument("--sources", type=Path, nargs="+", required=True)
    a = ap.parse_args()

    tgt = a.target / "runs.csv"
    runs = pd.read_csv(tgt)
    backup = a.target / "runs.before_rerun.csv"
    if not backup.exists():
        shutil.copyfile(tgt, backup)
        print(f"[merge] backup -> {backup}")
    new = []
    for src in a.sources:
        f = src / "runs.csv"
        if not f.exists():
            print(f"[merge] {src}: no runs.csv -> skip")
            continue
        r = pd.read_csv(f)
        r = r[r.status == "ok"]
        new.append(r)
        for row in r.itertuples():
            p = src / "predictions" / str(row.dataset) / f"{row.model}__s{int(row.seed)}.npz"
            if p.exists():
                d = a.target / "predictions" / str(row.dataset)
                d.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(p, d / p.name)
    if not new:
        print("[merge] nothing to merge.")
        return 1
    new = pd.concat(new, ignore_index=True).drop_duplicates(["dataset", "model", "seed"], keep="last")
    keys = set(zip(new.dataset, new.model, new.seed.astype(int)))
    keep = [k not in keys for k in zip(runs.dataset, runs.model, runs.seed.astype(int))]
    out = pd.concat([runs[keep], new], ignore_index=True)
    tmp = tgt.with_name("runs.csv.tmp")
    out.to_csv(tmp, index=False)
    os.replace(tmp, tgt)
    from run_benchmark import build_leaderboards
    build_leaderboards(out, a.target, False)
    print(f"[merge] replaced {sum(not k for k in keep)} and added {len(new) - sum(not k for k in keep)} run(s) "
          f"in {tgt} ({len(new)} merged)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
