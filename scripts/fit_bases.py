#!/usr/bin/env python
"""Fit the classical base forecasters (EWMA, quantile-HAR) and write the shared base-prediction parquet.

Phase 3, task 3.1. Reads ONLY data/processed/train.parquet and data/processed/val.parquet (every input path
goes through ``evf.sealed.assert_not_sealed``; nothing under data/processed/test is ever opened). Parameters
(the EWMA multipliers, the QHAR design scaling and coefficients, the ADR-001 clip range) are fitted on TRAIN
rows only; predictions are emitted for every origin of train and val.

Outputs (a new directory results/fit_bases_<UTC stamp>_seed<seed>[_quick]/, never overwritten)
    base_preds.parquet   columns symbol, bar_id, close_time, horizon, level, model, seed, b, split
                         (the base-prediction contract of evf.bases; b is the CLIPPED predicted log upper
                         bound of Y_{k,H}, NaN where the origin's features are not all finite)
    summary.csv          per (model, horizon, level, split): n_eval, raw exceedance, B_hat, clip counts,
                         mean log-scale pinball loss
    meta.json            git SHA (subprocess), config, seed, versions, device, wall time, input sha256,
                         clip ranges, EWMA multipliers, QHAR coefficients and convergence, the summary table

``--quick`` fits the parameters on a seeded random subset of ``--quick-rows`` finite-feature train rows
(default 4000) -- a smoke test of the pipeline; predictions are still emitted for all rows.

BLAS/OpenMP threads default to 2 (override by setting the variables before running).

Usage:
    .venv/bin/python scripts/fit_bases.py --config configs/base.yaml --data data/processed --out results \
        --models ewma qhar [--quick] [--seed 0]
"""
from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "2")           # at most ~2 cores for this job (set before numpy loads)

import argparse
import datetime as dt
import hashlib
import json
import math
import platform
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from evf import bases as B
from evf.sealed import assert_not_sealed

SCRIPT_NAME = "fit_bases"
DEFAULT_QUICK_ROWS = 4000
MAX_RUN_DIR_SUFFIX = 1000
GIT_TIMEOUT_S = 30.0
TRAIN_FILE, VAL_FILE = "train.parquet", "val.parquet"
EXIT_OK = 0


# --------------------------------------------------------------------------------------- provenance
def git_info(cwd: Path = ROOT) -> dict[str, Any]:
    """``{"sha": <HEAD or 'unknown'>, "dirty": bool | None}`` via subprocess (read-only); never raises."""

    def _git(*cmd: str) -> str | None:
        try:
            res = subprocess.run(["git", *cmd], cwd=cwd, capture_output=True, text=True,
                                 timeout=GIT_TIMEOUT_S, check=False)
        except (OSError, subprocess.SubprocessError):
            return None
        return res.stdout.strip() if res.returncode == 0 else None

    sha = _git("rev-parse", "HEAD")
    status = _git("status", "--porcelain")
    return {"sha": sha or "unknown", "dirty": None if status is None else bool(status)}


def versions() -> dict[str, str]:
    import pyarrow
    import scipy
    import statsmodels

    return {"python": platform.python_version(), "platform": platform.platform(), "numpy": np.__version__,
            "pandas": pd.__version__, "pyarrow": pyarrow.__version__, "scipy": scipy.__version__,
            "statsmodels": statsmodels.__version__}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def jsonable(obj: Any) -> Any:
    """Recursively convert numpy/pandas scalars and arrays; non-finite floats become null (valid JSON)."""
    if isinstance(obj, Mapping):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return jsonable(obj.tolist())
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        return float(obj) if math.isfinite(float(obj)) else None
    if isinstance(obj, (pd.Timestamp, dt.datetime)):
        return obj.isoformat()
    return obj


def make_run_dir(out: Path, seed: int, quick: bool) -> Path:
    """results/fit_bases_<UTC stamp>_seed<seed>[_quick] (a numeric suffix on a same-second collision)."""
    stamp = dt.datetime.now(dt.UTC).strftime("%Y%m%dT%H%M%SZ")
    base = f"{SCRIPT_NAME}_{stamp}_seed{seed}{'_quick' if quick else ''}"
    out.mkdir(parents=True, exist_ok=True)
    for i in range(MAX_RUN_DIR_SUFFIX):
        run_dir = out / (base if i == 0 else f"{base}_{i}")
        try:
            run_dir.mkdir(exist_ok=False)
        except FileExistsError:
            continue
        return run_dir
    raise RuntimeError(f"could not create a fresh run directory under {out}")


# --------------------------------------------------------------------------------------- I/O
def read_table(path: Path) -> pd.DataFrame:
    """Read one processed parquet after the sealed-path check; refuses anything but train/val rows."""
    assert_not_sealed(path)
    frame = pd.read_parquet(path)
    if "split" in frame.columns and not set(frame["split"].unique()) <= {"train", "val"}:
        raise ValueError(f"{path}: unexpected split values {sorted(frame['split'].unique())}")
    return frame


def format_summary(summary: pd.DataFrame) -> str:
    """Compact fixed-width table: raw exceedance, B_hat and clip counts per (model, horizon, level, split)."""
    view = pd.DataFrame({
        "model": summary["model"], "H": summary["horizon"], "level": summary["level"], "split": summary["split"],
        "n_eval": summary["n_eval"], "exceed": summary["exceedance"].round(4),
        "target": (1.0 - summary["level"]).round(2), "B_hat": summary["b_hat"].round(3),
        "clip_lo": summary["n_clip_lo"], "clip_hi": summary["n_clip_hi"],
        "pinball": summary["mean_pinball"].round(4)})
    return view.to_string(index=False)


# --------------------------------------------------------------------------------------- main
def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=ROOT / "configs" / "base.yaml")
    p.add_argument("--data", type=Path, default=ROOT / "data" / "processed")
    p.add_argument("--out", type=Path, default=ROOT / "results")
    p.add_argument("--models", nargs="+", default=list(B.MODELS), choices=list(B.MODELS))
    p.add_argument("--seed", type=int, default=None, help="run seed (default: config seed); drives --quick only")
    p.add_argument("--quick", action="store_true", help="fit parameters on a small seeded subset (smoke test)")
    p.add_argument("--quick-rows", type=int, default=DEFAULT_QUICK_ROWS)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    t0 = time.time()
    started = dt.datetime.now(dt.UTC)
    assert_not_sealed(args.config)
    cfg = yaml.safe_load(args.config.read_text())
    seed = int(cfg.get("seed", 0)) if args.seed is None else args.seed
    horizons = [int(h) for h in cfg["horizons_bars"]]
    levels = [float(v) for v in cfg["levels"]]
    settings = B.BaseSettings.from_config(cfg)

    train_path, val_path = args.data / TRAIN_FILE, args.data / VAL_FILE
    train, val = read_table(train_path), read_table(val_path)

    fit_mask = B.subsample_fit_mask(train, args.quick_rows, seed) if args.quick else None
    result = B.build_base_predictions(train, val, args.models, horizons, levels, settings, fit_mask)

    run_dir = make_run_dir(args.out, seed, args.quick)
    preds_path = run_dir / "base_preds.parquet"
    result.preds.to_parquet(preds_path, index=False)
    result.summary.drop(columns=["exceedance_by_symbol"]).to_csv(run_dir / "summary.csv", index=False)

    val_summary = result.summary[result.summary["split"] == "val"]
    git = git_info()
    meta = {
        "run_id": run_dir.name, "script": SCRIPT_NAME, "seed": seed, "quick": bool(args.quick),
        "started_utc": started.strftime("%Y-%m-%dT%H:%M:%SZ"), "wall_time_s": round(time.time() - t0, 3),
        "git_sha": git["sha"], "git_dirty": git["dirty"],
        "argv": list(sys.argv if argv is None else [sys.argv[0], *argv]),
        "device": "cpu", "threads": {v: os.environ.get(v) for v in
                                     ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")},
        "versions": versions(), "config_path": str(args.config), "config": cfg,
        "settings": asdict(settings), "models": list(args.models), "horizons": horizons, "levels": levels,
        "inputs": {name: {"path": str(path), "sha256": sha256_file(path), "rows": len(frame)}
                   for name, path, frame in (("train", train_path, train), ("val", val_path, val))},
        "sealed_test_read": False,
        "quick_fit_rows": int(fit_mask.sum()) if fit_mask is not None else None,
        "clip_ranges": result.info["clip"],
        "clip_active_on_val": {"n_clip_lo": int(val_summary["n_clip_lo"].sum()),
                               "n_clip_hi": int(val_summary["n_clip_hi"].sum())},
        "base_info": {k: v for k, v in result.info.items() if k in ("ewma", "qhar", "crossing")},
        "summary": result.summary.to_dict(orient="records"),
        "outputs": sorted(p.name for p in run_dir.iterdir()) + ["meta.json"],
    }
    (run_dir / "meta.json").write_text(json.dumps(jsonable(meta), indent=2, default=str))

    print(f"run dir: {run_dir}")
    print(f"rows: train {len(train)}  val {len(val)}  -> base_preds {len(result.preds)} rows"
          + (f"  (quick: parameters fitted on {int(fit_mask.sum())} train rows)" if fit_mask is not None else ""))
    print(format_summary(result.summary))
    print(f"clip active on val: lo {meta['clip_active_on_val']['n_clip_lo']}, hi {meta['clip_active_on_val']['n_clip_hi']}")
    print(f"wall time {time.time() - t0:.1f}s")
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
