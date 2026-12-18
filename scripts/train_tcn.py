#!/usr/bin/env python
"""Train the pooled TCN base forecaster and write its base predictions (docs/phase_plan.md task 3.2).

One run = one seed. The model is a dilated causal TCN over the last 168 hourly steps (7 days) of the same
symbol's origin features plus static features, with monotone quantile heads for every horizon in
configs/base.yaml (12/72/288 bars) and level in configs/model_tcn.yaml (0.90/0.95); see ``src/evf/tcn.py``.
Training uses data/processed/train.parquet only; validation pinball (data/processed/val.parquet) drives early
stopping. Nothing under data/processed/test is ever opened (``evf.sealed.assert_not_sealed`` on every path).

Outputs under ``<out>/<run_id>/`` (run_id = tcn_<UTC stamp>_seed<seed>[_quick|_subset]; the directory must not
exist, so nothing is ever overwritten):
    base_predictions.parquet   long table, the base-prediction contract: symbol, bar_id, close_time, horizon,
                               level, model ('tcn'), seed, b (log upper bound, clipped per ADR-001; NaN when the
                               origin has no complete sequence / finite features), split ('train'|'val')
    tcn_seed<seed>.pt          checkpoint (best-validation weights + the full input pipeline)
    training_curve.csv         per-epoch train / validation pinball (per horizon and level) and seconds
    train.log                  the console log
    meta.json                  git SHA, config, seed, versions, device, wall time, data hashes, dropped-sequence
                               counts, clip range and clip-active counts, per (model, horizon, level, split)
                               B_hat = max |log_y - b| and raw-base exceedance

Usage:
    .venv/bin/python scripts/train_tcn.py --config configs/model_tcn.yaml --data data/processed --out results \\
        --seed 0 [--device auto|mps|cuda|cpu] [--quick] [--epochs N] [--max-train-rows N] [--max-val-rows N]

--quick: 2 epochs, ~3000 train and ~1000 validation rows, tiny channels (the ``quick`` block of the config).
Reproducibility: explicit numpy / torch generators only; on CPU a forward pass is bit-reproducible per seed,
MPS/CUDA training is seeded but not guaranteed bit-exact.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import platform
import subprocess
import sys
import time
import traceback
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from evf import tcn as T
from evf.sealed import assert_not_sealed


def git_sha(root: Path) -> tuple[str, bool]:
    """(HEAD sha, dirty flag) via subprocess; ('unavailable: ...', True) when git or the repo is missing."""
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(root), capture_output=True, text=True,
                             check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=str(root), capture_output=True,
                                    text=True, check=True).stdout.strip())
        return sha, dirty
    except Exception as exc:  # pragma: no cover - depends on the environment
        return f"unavailable: {exc}", True


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def make_run_dir(out: Path, seed: int, suffix: str) -> Path:
    """<out>/tcn_<UTC stamp>_seed<seed><suffix>; fails if it exists (never overwrites)."""
    stamp = dt.datetime.now(dt.UTC).strftime("%Y%m%dT%H%M%SZ")
    run_dir = out / f"tcn_{stamp}_seed{seed}{suffix}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, (Path, torch.device)):
        return str(obj)
    return obj


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None, help="model config (default: <repo>/configs/model_tcn.yaml)")
    ap.add_argument("--base-config", default=None, help="base config with horizons and splits "
                    "(default: <repo>/configs/base.yaml)")
    ap.add_argument("--data", default=None, help="processed data dir (default: <repo>/data/processed)")
    ap.add_argument("--out", default=None, help="results root (default: <repo>/results)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto", help="auto (mps > cuda > cpu), mps, cuda or cpu")
    ap.add_argument("--threads", type=int, default=2, help="torch CPU threads (default 2)")
    ap.add_argument("--quick", action="store_true", help="smoke run: the config's `quick` block")
    ap.add_argument("--epochs", type=int, default=None, help="override max_epochs")
    ap.add_argument("--max-train-rows", type=int, default=None, help="random subset of scorable train rows")
    ap.add_argument("--max-val-rows", type=int, default=None, help="random subset of scorable validation rows")
    return ap.parse_args(argv)


def effective_config(args: argparse.Namespace, model_cfg: dict, base_cfg: dict) -> tuple[T.TCNConfig, dict]:
    """TCNConfig after the --quick / --epochs overrides, plus the dict of overrides that were applied."""
    cfg = T.TCNConfig.from_mappings(model_cfg, base_cfg)
    ov: dict[str, Any] = {}
    if args.quick:
        q = dict(model_cfg.get("quick", {}))
        ov["max_epochs"] = int(q.get("epochs", 2))
        ov["channels"] = tuple(int(c) for c in q.get("channels", [8, 8]))
        ov["dilations"] = tuple(int(d) for d in q.get("dilations", [1, 3][: len(ov["channels"])]))
        ov["max_train_rows"] = q.get("max_train_rows", 3000)
        ov["max_val_rows"] = q.get("max_val_rows", 1000)
    if args.epochs is not None:
        ov["max_epochs"] = int(args.epochs)
    if args.max_train_rows is not None:
        ov["max_train_rows"] = int(args.max_train_rows)
    if args.max_val_rows is not None:
        ov["max_val_rows"] = int(args.max_val_rows)
    cfg_kw = {k: v for k, v in ov.items() if k in ("max_epochs", "channels", "dilations")}
    return (T.with_overrides(cfg, **cfg_kw) if cfg_kw else cfg), ov


def main(argv: list[str] | None = None) -> int:
    t_start = time.perf_counter()
    args = parse_args(argv)
    config_path = Path(args.config) if args.config else ROOT / "configs" / "model_tcn.yaml"
    base_path = Path(args.base_config) if args.base_config else ROOT / "configs" / "base.yaml"
    data_dir = Path(args.data) if args.data else ROOT / "data" / "processed"
    out_root = Path(args.out) if args.out else ROOT / "results"
    for p in (data_dir / "train.parquet", data_dir / "val.parquet", data_dir / "scaler.json"):
        assert_not_sealed(p)                                  # CLAUDE.md rule 1, before anything is opened

    model_cfg = yaml.safe_load(config_path.read_text())
    base_cfg = yaml.safe_load(base_path.read_text())
    cfg, overrides = effective_config(args, model_cfg, base_cfg)
    capped = overrides.get("max_train_rows") is not None or overrides.get("max_val_rows") is not None
    suffix = "_quick" if args.quick else ("_subset" if capped else "")
    run_dir = make_run_dir(out_root, args.seed, suffix)
    log_fh = open(run_dir / "train.log", "w", buffering=1)

    def say(msg: str) -> None:
        line = f"[{dt.datetime.now(dt.UTC).strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        log_fh.write(line + "\n")

    sha, dirty = git_sha(ROOT)
    meta: dict[str, Any] = {
        "run_id": run_dir.name, "model": T.MODEL_NAME, "seed": int(args.seed), "status": "running",
        "quick": bool(args.quick), "argv": list(sys.argv if argv is None else argv),
        "git_sha": sha, "git_dirty": dirty,
        "config": {"model_yaml": str(config_path), "base_yaml": str(base_path), "model": model_cfg, "base": base_cfg,
                   "effective": asdict(cfg), "overrides": overrides},
        "versions": {"python": sys.version, "torch": torch.__version__, "numpy": np.__version__,
                     "pandas": pd.__version__, "yaml": yaml.__version__, "platform": platform.platform()},
    }
    try:
        torch.set_num_threads(max(1, int(args.threads)))
        device = T.pick_device(args.device)
        meta["device"] = {"requested": args.device, "used": str(device), "threads": torch.get_num_threads(),
                          "mps_available": bool(torch.backends.mps.is_available()),
                          "cuda_available": bool(torch.cuda.is_available())}
        say(f"run {run_dir.name}  device={device}  seed={args.seed}  git={sha[:10]}{'+dirty' if dirty else ''}")

        train_df, val_df, scaler = T.load_inputs(data_dir, base_cfg)
        meta["data"] = {"dir": str(data_dir), "sha256": {n: file_sha256(data_dir / n) for n in
                                                          ("train.parquet", "val.parquet", "scaler.json")},
                        "n_rows": {"train": len(train_df), "val": len(val_df)}}
        data = T.build_tcn_data(train_df, val_df, scaler, cfg)
        report = T.data_report(data)
        meta["data_report"] = report
        for split in ("train", "val"):
            for sym, r in report[split].items():
                say(f"{split:5s} {sym}: rows {r['n_rows']}, static non-finite {r['n_static_nonfinite']}, "
                    f"sequences dropped {r['n_sequence_dropped']} {r['sequence_dropped_by_cause']}, "
                    f"scorable {r['n_scorable']}")
        say(f"clipped standardised step entries (|z| > {cfg.input_clip}): {report['n_input_entries_clipped']}")

        sub_rng = np.random.default_rng([int(args.seed), 2])
        train_rows = T.subsample_rows(data.train, overrides.get("max_train_rows"), sub_rng)
        val_rows = T.subsample_rows(data.val, overrides.get("max_val_rows"), sub_rng)
        if capped:
            say(f"row caps: train {len(train_rows)} / val {len(val_rows)} rows kept (random, seeded)")
        rf = T.receptive_field(cfg.kernel_size, cfg.dilations)
        say(f"sequence length {cfg.seq_len} steps, receptive field {rf}, channels {cfg.channels}, "
            f"dilations {cfg.dilations}")

        fit = T.fit_tcn(data, train_rows, val_rows, cfg, args.seed, device, log=say)
        pd.DataFrame(fit.curve).to_csv(run_dir / "training_curve.csv", index=False)
        T.save_checkpoint(run_dir / f"tcn_seed{args.seed}.pt", fit, data, args.seed,
                          extra={"git_sha": sha, "run_id": run_dir.name})

        t_pred = time.perf_counter()
        meta_rows = pd.concat([train_rows.meta, val_rows.meta], ignore_index=True)
        out_rows = T.RowSet(meta_rows, np.concatenate([train_rows.sym, val_rows.sym]),
                            np.concatenate([train_rows.g, val_rows.g]),
                            np.concatenate([train_rows.static, val_rows.static]),
                            np.concatenate([train_rows.static_ok, val_rows.static_ok]),
                            np.concatenate([train_rows.seq_status, val_rows.seq_status]),
                            np.concatenate([train_rows.y, val_rows.y]),
                            np.concatenate([train_rows.label_ok, val_rows.label_ok]))
        b_raw = T.predict_log_bounds(fit.model, data, out_rows, device, cfg.eval_batch_size)
        b, active = T.apply_clip(b_raw, data.clip_bounds, cfg.horizons)
        table = T.predictions_table(meta_rows, b, cfg.horizons, cfg.levels, T.MODEL_NAME, args.seed)
        table.to_parquet(run_dir / "base_predictions.parquet", index=False)
        summary = T.summarize_base(meta_rows, b, active, out_rows.y, out_rows.label_ok, cfg.horizons, cfg.levels)
        pred_seconds = time.perf_counter() - t_pred

        curve = pd.DataFrame(fit.curve)
        meta.update({
            "clip": {"definition": "[q_lo - margin, q_hi + margin] of train log_y_H, non-void finite rows",
                     "lo_quantile": cfg.clip_lo_quantile, "hi_quantile": cfg.clip_hi_quantile,
                     "margin": cfg.clip_margin,
                     "bounds": {str(h): {"lo": lo, "hi": hi} for h, (lo, hi) in data.clip_bounds.items()},
                     "labels_outside_range": {
                         "train": T.labels_outside_clip(train_rows, data.clip_bounds, cfg.horizons),
                         "val": T.labels_outside_clip(val_rows, data.clip_bounds, cfg.horizons)},
                     "n_active_val_total": int(sum(r["n_clip_active"] for r in summary
                                                   if r["split"] == "val" and r["symbol"] == "ALL")),
                     "n_active_train_total": int(sum(r["n_clip_active"] for r in summary
                                                     if r["split"] == "train" and r["symbol"] == "ALL"))},
            "base_summary": [r for r in summary if r["symbol"] == "ALL"],
            "base_summary_by_symbol": [r for r in summary if r["symbol"] != "ALL"],
            "model_info": {"n_parameters": int(sum(p.numel() for p in fit.model.parameters())),
                           "receptive_field_steps": rf, "seq_len": cfg.seq_len,
                           "static_features": data.static_names, "step_features": list(cfg.step_features),
                           "init_quantiles_train": fit.init_quantiles,
                           "static_log_mean": data.static_mean, "static_log_std": data.static_std},
            "training": {"epochs_run": fit.epochs_run, "best_epoch": fit.best_epoch,
                         "best_val_pinball": fit.best_val_pinball, "stopped_early": fit.stopped_early,
                         "n_train_rows": fit.n_train_rows, "n_val_rows": fit.n_val_rows,
                         "final_train_pinball": float(curve["train_pinball"].iloc[-1])},
            "timing": {"fit_seconds": fit.train_seconds, "predict_seconds": pred_seconds,
                       "seconds_per_epoch_train": float(curve["train_seconds"].mean()),
                       "seconds_per_epoch_val": float(curve["val_seconds"].mean()),
                       "seconds_per_epoch_total": float((curve["train_seconds"] + curve["val_seconds"]).mean()),
                       "train_steps_per_epoch": int(np.ceil(fit.n_train_rows / cfg.batch_size))},
            "outputs_note": "base_predictions.parquet follows the base-prediction contract; b is clipped",
            "status": "ok",
        })
        for r in meta["base_summary"]:
            if r["split"] == "val":
                say(f"val  H={r['horizon']:3d} level={r['level']:.2f}: exceedance {r['exceedance']}  "
                    f"B_hat {r['b_hat']}  n={r['n_scored']}  clip_active={r['n_clip_active']}")
    except BaseException as exc:
        meta["status"] = "failed"
        meta["error"] = "".join(traceback.format_exception_only(type(exc), exc)).strip()
        say(f"FAILED: {meta['error']}")
        meta["wall_seconds"] = time.perf_counter() - t_start
        (run_dir / "meta.json").write_text(json.dumps(jsonable(meta), indent=2, default=str))
        log_fh.close()
        raise
    meta["wall_seconds"] = time.perf_counter() - t_start
    say(f"done in {meta['wall_seconds']:.1f}s; outputs in {run_dir}")
    log_fh.close()
    meta["outputs"] = sorted(str(p.relative_to(run_dir)) for p in run_dir.rglob("*") if p.is_file())
    meta["outputs"] = sorted(set(meta["outputs"]) | {"meta.json"})
    (run_dir / "meta.json").write_text(json.dumps(jsonable(meta), indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
